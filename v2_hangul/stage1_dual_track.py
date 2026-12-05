"""Stage 1: Dual-Track "AI의 한글" (Concept Jamo + Exact Symbolic Register) & Abstract-CoT Bottleneck SFT.

Implements Two-Pass Physical Bottleneck Isolation on Qwen3.5-0.8B (M=64 vs M=128) and
Qwen3.5-2B (M=128, 4-bit NF4 QLoRA) with AdamW 8-bit:
  - Pass 1: Compressor maps [x; c] step hidden states -> FSQ Jamo codes + TypeEntropyGate + SIGReg
  - Pass 2 (Physical Bottleneck): [x; z_ste] -> y with zero attention path to c
  - Pass 3 (Autoregressive Self-Gen): [x] -> [z; y] with discrete Jamo + <REG> pivot tokens
Evaluated on Task 1B Relay (120), Task 1B Solve (120), and GSM8K (100) with mandatory
4-way causal audit, Zipf alpha, codebook utilization, eRank, Wall-Clock, and FLOPs.

Usage:
    python -u -m v2_hangul.stage1_dual_track --output results/v2_hangul/stage1_dual_track.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from peft import prepare_model_for_kbit_training

from ai_lang.models import (
    apply_text_lora,
    get_text_hidden_size,
    load_causal_lm,
)
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_hangul.data import (
    CommExample,
    DualTrackStep,
    extract_cot_steps_and_pivots,
    get_disjoint_train_pools,
    get_frozen_eval_suites,
    verify_answer,
)
from v2_hangul.dual_track import (
    ID_JAMO_BASE,
    ID_REG,
    ID_Z_END,
    ID_Z_START,
    DualTrackCompressor,
    DualTrackEmbedWrapper,
    DualTrackLMHeadWrapper,
    _get_inner_backbone,
    compute_sparse_causal_loss,
    install_dual_track_overlay,
    intervene_z_tokens,
    split_generated_z_and_answer,
)
from v2_hangul.metrics import (
    bits_for_text_or_dual_track,
    compute_efficiency_metrics,
    compute_geometry_vocab_audit,
    estimate_train_tflops,
    run_four_way_causal_audit,
)

_SYS_S1_SOLVE = (
    "Think using Dual-Track AI-Lang (<Z_START> Jamo concepts + <REG> exact pivots <Z_END>), "
    "then output 'Answer: <final>'."
)
_SYS_S1_TX = (
    "Compress the private multi-node ledger into Dual-Track AI-Lang (<Z_START> ... <Z_END>)."
)
_SYS_S1_RX = (
    "Use the Dual-Track AI-Lang block to answer the question with 'Answer: <final>'."
)


def _format_chat(tok: Any, sys_msg: str, user_msg: str) -> str:
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _steps_for_dual_track(ex: CommExample) -> list[DualTrackStep]:
    """Build ordered (concept, exact_pivot) steps; preserve Node=Val for asymmetric relay."""
    raw = extract_cot_steps_and_pivots(ex)
    if ex.task_type in ("asymmetric_multihop", "task1b_relay"):
        out: list[DualTrackStep] = []
        for st in raw:
            m = re.match(r"^([A-Za-z가-힣0-9_]+)\s*=", st.concept_text)
            piv = f"{m.group(1)}={st.exact_pivot}" if m else st.exact_pivot
            out.append(DualTrackStep(concept_text=st.concept_text, exact_pivot=piv))
        return out
    return raw


def _build_pass1_step_hiddens(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    device: torch.device,
) -> tuple[list[list[DualTrackStep]], list[torch.Tensor], int]:
    """Pass 1: Encode [x; c] and extract hidden states at the boundary of each reasoning step."""
    steps_per_ex = [_steps_for_dual_track(ex) for ex in examples]
    ids_batch: list[list[int]] = []
    pos_per_ex: list[list[int]] = []
    tot_tokens = 0

    for ex, steps in zip(examples, steps_per_ex):
        prompt_str = (
            _format_chat(tok, _SYS_S1_TX, ex.sender_input)
            if ex.task_type in ("asymmetric_multihop", "task1b_relay")
            else _format_chat(tok, _SYS_S1_SOLVE, ex.receiver_query)
        )
        cur_ids = tok.encode(prompt_str, add_special_tokens=False)[:300]
        step_positions: list[int] = []
        for st in steps:
            seg_txt = f" {st.concept_text}"
            seg_ids = tok.encode(seg_txt, add_special_tokens=False)[:24]
            if not seg_ids:
                seg_ids = [tok.eos_token_id]
            cur_ids.extend(seg_ids)
            step_positions.append(len(cur_ids) - 1)
        ids_batch.append(cur_ids)
        pos_per_ex.append(step_positions)
        tot_tokens += len(cur_ids)

    max_l = max(len(x) for x in ids_batch)
    inp = torch.full((len(examples), max_l), tok.pad_token_id, dtype=torch.long, device=device)
    msk = torch.zeros((len(examples), max_l), dtype=torch.long, device=device)
    for bi, seq in enumerate(ids_batch):
        inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        msk[bi, : len(seq)] = 1

    with torch.no_grad():
        _reset_stale_rope_deltas(model)
        inner = _get_inner_backbone(model)
        out = inner(input_ids=inp, attention_mask=msk, use_cache=False)
        last_h = out.last_hidden_state  # [B, T, D]

    h_list: list[torch.Tensor] = []
    for bi, pos_list in enumerate(pos_per_ex):
        idx_t = torch.tensor(pos_list, dtype=torch.long, device=device)
        h_list.append(last_h[bi, idx_t, :].detach())
    return steps_per_ex, h_list, tot_tokens


def train_dual_track_model(
    model_id: str,
    codebook_size: int,
    train_examples: list[CommExample],
    load_in_4bit: bool,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    seed: int = 42,
    ckpt_dir: Path | None = None,
) -> tuple[Any, Any, DualTrackEmbedWrapper, DualTrackLMHeadWrapper, DualTrackCompressor, dict[str, Any]]:
    """Train Dual-Track AI-Lang via Abstract-CoT Two-Pass Physical Bottleneck SFT."""
    seed_everything(seed)
    clear_cuda_cache()

    model, tok = load_causal_lm(
        model_id, dtype=torch.bfloat16, load_in_4bit=load_in_4bit, gradient_checkpointing=True
    )
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = apply_text_lora(model, r=16, alpha=32)

    dim = get_text_hidden_size(model)
    emb_wrap, head_wrap = install_dual_track_overlay(model, codebook_size=codebook_size)
    compressor = DualTrackCompressor(
        hidden_size=dim, codebook_size=codebook_size, bottleneck_dim=128
    ).to(device="cuda", dtype=torch.float32)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    overlay_params = list(emb_wrap.jamo_embed.parameters()) + list(head_wrap.jamo_head.parameters())
    comp_params = list(compressor.parameters())

    opt = bnb.optim.AdamW8bit(
        [
            {"params": comp_params, "lr": 1.2e-3},
            {"params": overlay_params, "lr": 8.0e-4},
            {"params": lora_params, "lr": 1.5e-4},
        ],
        weight_decay=0.01,
    )
    all_trainable = comp_params + overlay_params + lora_params
    n_active = sum(p.numel() for p in all_trainable)

    device = torch.device("cuda")
    total_tokens = 0
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    for ep in range(epochs):
        model.train()
        compressor.train()
        perm = torch.randperm(len(train_examples)).tolist()
        n_batches = (len(train_examples) + batch_size - 1) // batch_size
        opt.zero_grad(set_to_none=True)

        for b_idx, start in enumerate(range(0, len(train_examples), batch_size)):
            sub = [train_examples[i] for i in perm[start : start + batch_size]]

            # Pass 1: Compressor reads [x; c] -> step hiddens
            steps_per_ex, h_list, p1_toks = _build_pass1_step_hiddens(model, tok, sub, device)
            total_tokens += p1_toks
            flat_h = torch.cat(h_list, dim=0)  # [N_steps, D]
            comp_out = compressor(flat_h, emb_wrap.jamo_code_table())

            # TypeEntropyGate supervision (1 if step carries exact symbolic pivot else 0)
            type_tgts = torch.tensor(
                [1 if st.exact_pivot.strip() else 0 for steps in steps_per_ex for st in steps],
                dtype=torch.long,
                device=device,
            )
            gate_loss = F.cross_entropy(comp_out.type_logits, type_tgts)

            # Pass 2: Physical Bottleneck Isolation [x; z_ste] -> y (c is physically absent!)
            # Also collect discrete ID sequences for Pass 3 autoregressive [x] -> [z; y]
            p2_embeds_list: list[torch.Tensor] = []
            p2_labels_list: list[torch.Tensor] = []
            p3_ids_list: list[list[int]] = []
            p3_lbl_list: list[list[int]] = []

            e_z_start = emb_wrap.structural_embed(ID_Z_START).unsqueeze(0)
            e_z_end = emb_wrap.structural_embed(ID_Z_END).unsqueeze(0)
            e_reg = emb_wrap.structural_embed(ID_REG).unsqueeze(0)

            offset = 0
            for ex, steps in zip(sub, steps_per_ex):
                n_s = len(steps)
                ste_s = comp_out.ste_embeds[offset : offset + n_s]
                tok_s = comp_out.token_ids[offset : offset + n_s].detach().tolist()
                offset += n_s

                if ex.task_type in ("asymmetric_multihop", "task1b_relay"):
                    p2_prompt = _format_chat(tok, _SYS_S1_RX, ex.receiver_query)
                    p3_prompt = _format_chat(tok, _SYS_S1_TX, ex.sender_input)
                else:
                    p2_prompt = _format_chat(tok, _SYS_S1_SOLVE, ex.receiver_query)
                    p3_prompt = p2_prompt

                p2_x_ids = tok.encode(p2_prompt, add_special_tokens=False)[:320]
                p3_x_ids = tok.encode(p3_prompt, add_special_tokens=False)[:320]
                y_ids = tok.encode(f"Answer: {ex.answer}{tok.eos_token}", add_special_tokens=False)

                z_emb_parts: list[torch.Tensor] = [e_z_start]
                z_id_seq: list[int] = [ID_Z_START]
                for si, st in enumerate(steps):
                    z_emb_parts.append(ste_s[si : si + 1])
                    z_id_seq.append(int(tok_s[si]))
                    if st.exact_pivot.strip():
                        piv_ids = tok.encode(f" {st.exact_pivot.strip()}", add_special_tokens=False)[:16]
                        if piv_ids:
                            piv_t = torch.tensor(piv_ids, dtype=torch.long, device=device)
                            z_emb_parts.append(e_reg)
                            z_emb_parts.append(emb_wrap(piv_t))
                            z_id_seq.append(ID_REG)
                            z_id_seq.extend(piv_ids)
                z_emb_parts.append(e_z_end)
                z_id_seq.append(ID_Z_END)

                e_p2_x = emb_wrap(torch.tensor(p2_x_ids, dtype=torch.long, device=device))
                e_y = emb_wrap(torch.tensor(y_ids, dtype=torch.long, device=device))
                seq_p2_emb = torch.cat([e_p2_x] + z_emb_parts + [e_y], dim=0)
                z_len = len(z_id_seq)
                lbl_p2 = torch.tensor(
                    [-100] * (len(p2_x_ids) + z_len) + y_ids, dtype=torch.long, device=device
                )
                p2_embeds_list.append(seq_p2_emb)
                p2_labels_list.append(lbl_p2)

                if ex.task_type in ("asymmetric_multihop", "task1b_relay"):
                    p3_full = p3_x_ids + z_id_seq + [tok.eos_token_id]
                    p3_lbl = [-100] * len(p3_x_ids) + z_id_seq + [tok.eos_token_id]
                else:
                    p3_full = p3_x_ids + z_id_seq + y_ids
                    p3_lbl = [-100] * len(p3_x_ids) + z_id_seq + y_ids
                p3_ids_list.append(p3_full)
                p3_lbl_list.append(p3_lbl)
                total_tokens += seq_p2_emb.shape[0] + len(p3_full)

            # Sequential backward A: Pass 2 Bottleneck Loss -> trains Compressor + Jamo + LoRA
            max_l2 = max(e.shape[0] for e in p2_embeds_list)
            d_emb = p2_embeds_list[0].shape[1]
            dt_emb = p2_embeds_list[0].dtype
            pad_e = emb_wrap(torch.tensor([[pad_id]], dtype=torch.long, device=device))[0, 0]
            b_p2_emb = pad_e.view(1, 1, d_emb).expand(len(sub), max_l2, d_emb).clone()
            b_p2_msk = torch.zeros((len(sub), max_l2), dtype=torch.long, device=device)
            b_p2_lbl = torch.full((len(sub), max_l2), -100, dtype=torch.long, device=device)
            for bi, (e_s, l_s) in enumerate(zip(p2_embeds_list, p2_labels_list)):
                b_p2_emb[bi, : e_s.shape[0]] = e_s.to(dtype=dt_emb)
                b_p2_msk[bi, : e_s.shape[0]] = 1
                b_p2_lbl[bi, : l_s.shape[0]] = l_s

            _reset_stale_rope_deltas(model)
            ce_p2 = compute_sparse_causal_loss(
                model,
                emb_wrap,
                head_wrap,
                attention_mask=b_p2_msk,
                labels=b_p2_lbl,
                inputs_embeds=b_p2_emb,
            )
            loss_p2 = (
                ce_p2 + 0.5 * comp_out.sigreg_loss + 0.3 * gate_loss
            ) / float(grad_accum)
            loss_p2.backward()

            # Sequential backward B: Pass 3 Autoregressive Generation [x] -> [z; y]
            max_l3 = max(len(x) for x in p3_ids_list)
            b_p3_ids = torch.full((len(sub), max_l3), pad_id, dtype=torch.long, device=device)
            b_p3_msk = torch.zeros((len(sub), max_l3), dtype=torch.long, device=device)
            b_p3_lbl = torch.full((len(sub), max_l3), -100, dtype=torch.long, device=device)
            for bi, (s, l) in enumerate(zip(p3_ids_list, p3_lbl_list)):
                b_p3_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                b_p3_msk[bi, : len(s)] = 1
                b_p3_lbl[bi, : len(s)] = torch.tensor(l, dtype=torch.long, device=device)

            _reset_stale_rope_deltas(model)
            ce_p3 = compute_sparse_causal_loss(
                model,
                emb_wrap,
                head_wrap,
                attention_mask=b_p3_msk,
                labels=b_p3_lbl,
                input_ids=b_p3_ids,
            )
            (ce_p3 / float(grad_accum)).backward()

            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        clear_cuda_cache()

    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_dir / "lora"))
        torch.save(
            {
                "jamo_embed": emb_wrap.jamo_embed.state_dict(),
                "jamo_head": head_wrap.jamo_head.state_dict(),
                "compressor": compressor.state_dict(),
                "codebook_size": codebook_size,
            },
            ckpt_dir / "dual_track_state.pt",
        )

    train_tflops = estimate_train_tflops(n_active, total_tokens)
    meta = {"active_params": n_active, "total_tokens": total_tokens, "train_tflops": train_tflops}
    return model, tok, emb_wrap, head_wrap, compressor, meta


@torch.no_grad()
def evaluate_dual_track_domain(
    model: Any,
    tok: Any,
    compressor: DualTrackCompressor,
    examples: list[CommExample],
    codebook_size: int,
    train_tflops: float,
    pat_acc: float | None = None,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate Dual-Track AI-Lang on a domain with full 4-way causal audit & Zipf/eRank audit."""
    model.eval()
    compressor.eval()
    device = torch.device("cuda")
    is_relay = examples[0].task_type in ("asymmetric_multihop", "task1b_relay")

    # 1) Generate clean [z; y] (or Sender z -> Receiver y for relay)
    correct_flags: list[bool] = []
    tok_counts: list[int] = []
    bits_list: list[float] = []
    lats: list[float] = []
    z_blocks: list[list[int]] = []
    all_jamo_ids: list[int] = []

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        sys_p = _SYS_S1_TX if is_relay else _SYS_S1_SOLVE
        src_texts = [ex.sender_input if is_relay else ex.receiver_query for ex in batch]
        prompts = [_format_chat(tok, sys_p, t) for t in src_texts]
        enc = tok(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=384, add_special_tokens=False
        ).to(device)
        plen = enc["input_ids"].shape[1]

        _reset_stale_rope_deltas(model)
        t0 = time.perf_counter()
        gen = model.generate(
            **enc,
            max_new_tokens=96 if is_relay else 128,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=ID_Z_END if is_relay else tok.eos_token_id,
        )

        if is_relay:
            batch_z: list[list[int]] = []
            rx_seq_list: list[list[int]] = []
            for ex, seq in zip(batch, gen):
                raw_z = [int(t) for t in seq[plen:].tolist() if t != tok.pad_token_id]
                if ID_Z_END in raw_z:
                    raw_z = raw_z[: raw_z.index(ID_Z_END) + 1]
                if not raw_z:
                    raw_z = [ID_Z_START, ID_Z_END]
                batch_z.append(raw_z)
                rx_ids = tok.encode(_format_chat(tok, _SYS_S1_RX, ex.receiver_query), add_special_tokens=False)
                rx_seq_list.append(rx_ids + raw_z)

            max_l = max(len(x) for x in rx_seq_list)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(rx_seq_list):
                inp[bi, -len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                msk[bi, -len(s) :] = 1
            _reset_stale_rope_deltas(model)
            rx_gen = model.generate(
                input_ids=inp,
                attention_mask=msk,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

            for ex, bz, rseq in zip(batch, batch_z, rx_gen):
                _, j_ids, _ = split_generated_z_and_answer(bz, tok)
                pred = tok.decode(rseq[max_l:], skip_special_tokens=True).strip()
                z_blocks.append(bz)
                all_jamo_ids.extend(j_ids)
                correct_flags.append(verify_answer(pred, ex.answer, ex.task_type))
                tok_counts.append(len(bz))
                bits_list.append(bits_for_text_or_dual_track(bz, tok, bits_per_jamo=6.0 if codebook_size == 64 else 7.0))
                lats.append(dt_ms)
        else:
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))
            for ex, seq in zip(batch, gen):
                out_ids = []
                for tid in seq[plen:].tolist():
                    if tid in (tok.pad_token_id, tok.eos_token_id):
                        break
                    out_ids.append(int(tid))
                z_ids, j_ids, ans_txt = split_generated_z_and_answer(out_ids, tok)
                z_blocks.append(z_ids if z_ids else [ID_Z_START, ID_Z_END])
                all_jamo_ids.extend(j_ids)
                correct_flags.append(verify_answer(ans_txt, ex.answer, ex.task_type))
                tok_counts.append(len(out_ids))
                bits_list.append(
                    bits_for_text_or_dual_track(
                        out_ids, tok, bits_per_jamo=6.0 if codebook_size == 64 else 7.0
                    )
                )
                lats.append(dt_ms)

    # 2) Compute eRank over Compressor pre-FSQ latents on eval examples
    lat_chunks: list[torch.Tensor] = []
    for start in range(0, min(len(examples), 64), 8):
        sub = examples[start : start + 8]
        _, h_list, _ = _build_pass1_step_hiddens(model, tok, sub, device)
        flat_h = torch.cat(h_list, dim=0)
        lat_chunks.append(compressor.proj(flat_h.float()).detach().cpu())
    hidden_vecs = torch.cat(lat_chunks, dim=0) if lat_chunks else None

    # 3) Mandatory 4-Way Causal Audit (clean, ablation K->0, cross_swap, perm_shuffle)
    @torch.no_grad()
    def _audit_fn(mode: str) -> float:
        if mode == "clean":
            return float(sum(correct_flags)) / float(max(1, len(examples)))
        mod_z = intervene_z_tokens(z_blocks, mode, seed=42)  # type: ignore[arg-type]
        sys_rx = _SYS_S1_RX if is_relay else _SYS_S1_SOLVE
        ok = 0
        for start in range(0, len(examples), 8):
            batch = examples[start : start + 8]
            b_z = mod_z[start : start + 8]
            seq_ids = [
                tok.encode(_format_chat(tok, sys_rx, ex.receiver_query), add_special_tokens=False) + z
                for ex, z in zip(batch, b_z)
            ]
            max_l = max(len(x) for x in seq_ids)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(seq_ids):
                inp[bi, -len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                msk[bi, -len(s) :] = 1
            _reset_stale_rope_deltas(model)
            gen_kw: dict[str, Any] = {
                "input_ids": inp,
                "attention_mask": msk,
                "max_new_tokens": 20,
                "do_sample": False,
                "pad_token_id": tok.pad_token_id,
                "eos_token_id": tok.eos_token_id,
            }
            if mode == "ablation":
                gen_kw["suppress_tokens"] = list(range(ID_Z_START, ID_Z_START + 132))
            rgen = model.generate(**gen_kw)
            for ex, rseq in zip(batch, rgen):
                pred = tok.decode(rseq[max_l:], skip_special_tokens=True).strip()
                ok += int(verify_answer(pred, ex.answer, ex.task_type))
        return float(ok) / float(max(1, len(examples)))

    audit = run_four_way_causal_audit(_audit_fn, pat_acc=pat_acc)
    eff = compute_efficiency_metrics(correct_flags, tok_counts, bits_list, lats, pat_acc=pat_acc)
    eff["train_tflops"] = train_tflops
    eff["verifier_calls"] = len(examples)
    eff["causal_audit"] = audit.to_dict()
    eff["geometry_vocab_audit"] = compute_geometry_vocab_audit(
        all_jamo_ids, codebook_size=codebook_size, hidden_vecs=hidden_vecs
    )
    return eff


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Dual-Track AI-Lang + Bottleneck SFT")
    parser.add_argument("--output", type=str, default="results/v2_hangul/stage1_dual_track.json")
    parser.add_argument("--stage0", type=str, default="results/v2_hangul/stage0_language_map.json")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--vram-limit-gb", type=float, default=14.5)
    args = parser.parse_args()

    eval_suites = get_frozen_eval_suites()
    pools = get_disjoint_train_pools(n_t1b=240, n_gsm=240, n_vr=120, seed=101)
    train_examples = pools["task1b_relay"] + pools["task1b_solve"] + pools["gsm8k"]

    stage0_data: dict[str, Any] = {}
    if Path(args.stage0).exists():
        with open(args.stage0, "r", encoding="utf-8") as f:
            stage0_data = json.load(f).get("models", {})

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"train_samples": len(train_examples), "runs": {}}

    def _flush() -> None:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    configs = [
        ("Qwen3.5-0.8B_M64", "Qwen/Qwen3.5-0.8B", 64, False),
        ("Qwen3.5-0.8B_M128", "Qwen/Qwen3.5-0.8B", 128, False),
        ("Qwen3.5-2B_M128", "Qwen/Qwen3.5-2B", 128, True),
    ]

    for tag, mid, m_size, use_4bit in configs:
        print(f"\n=== [Stage 1] Training Dual-Track AI-Lang ({tag}, codebook={m_size}) ===")
        ckpt_dir = Path("v2_hangul/checkpoints") / tag
        model, tok, _, _, compressor, meta = train_dual_track_model(
            model_id=mid,
            codebook_size=m_size,
            train_examples=train_examples,
            load_in_4bit=use_4bit,
            epochs=args.epochs,
            batch_size=2,
            grad_accum=8,
            seed=42,
            ckpt_dir=ckpt_dir,
        )
        peak_vram = check_vram_guard(args.vram_limit_gb, f"stage1_{tag}")

        run_res: dict[str, Any] = {"model": mid, "codebook_size": m_size, "peak_vram_gb": peak_vram, **meta, "domains": {}}
        pat_map = stage0_data.get(mid, {}).get("PaT", {})
        en_map = stage0_data.get(mid, {}).get("EN-CoT", {})

        for dom in ("task1b_relay", "task1b_solve", "gsm8k"):
            pat_acc = pat_map.get(dom, {}).get("accuracy")
            dom_res = evaluate_dual_track_domain(
                model=model,
                tok=tok,
                compressor=compressor,
                examples=eval_suites[dom],
                codebook_size=m_size,
                train_tflops=meta["train_tflops"],
                pat_acc=pat_acc,
                batch_size=8,
            )
            if dom in en_map:
                en_tok = max(1e-6, float(en_map[dom]["tokens_per_sample"]))
                en_lat = max(1e-6, float(en_map[dom]["wall_clock_ms"]))
                dom_res["token_reduction_vs_en_cot"] = en_tok / max(1e-6, float(dom_res["tokens_per_sample"]))
                dom_res["latency_speedup_vs_en_cot"] = en_lat / max(1e-6, float(dom_res["wall_clock_ms"]))
            run_res["domains"][dom] = dom_res
            ca = dom_res["causal_audit"]
            ga = dom_res["geometry_vocab_audit"]
            print(
                f"  [{tag} | {dom:12s}] acc={dom_res['accuracy']:.3f} | "
                f"tok={dom_res['tokens_per_sample']:.1f} (retry={dom_res['retry_adjusted_tokens']:.1f}) | "
                f"lat={dom_res['wall_clock_ms']:.1f}ms | "
                f"abl_drop={ca['ablation_drop']:+.3f} swap_drop={ca['cross_swap_drop']:+.3f} "
                f"shuf_drop={ca['perm_shuffle_drop']:+.3f} | zipf={ga['zipf_alpha']:.2f} util={ga['codebook_utilization']:.2f} eRank={ga['eRank']:.1f}"
            )

        payload["runs"][tag] = run_res
        _flush()
        del model, compressor
        clear_cuda_cache()

    print(f"\nSaved Stage 1 Dual-Track results to {out_path}")


if __name__ == "__main__":
    main()
