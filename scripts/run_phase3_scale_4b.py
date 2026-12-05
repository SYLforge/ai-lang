"""Phase 3 Experiment: 4B Scale-Up & Head-to-Head Benchmark vs. google/gemma-4-E4B-it.

Runs strictly within <= 14.5 GB VRAM on RTX 5080 (4-bit NF4 quantized bases + BF16
Dual-LoRA & AI-Lang Codec) on identical held-out GSM8K + Verifiable Multi-Step Reasoning:
  1. google/gemma-4-E4B-it (2026 target baseline)
  2. Qwen/Qwen3.5-4B (standalone base)
  3. Qwen/Qwen3.5-4B + Text-CoT LoRA (matched fine-tuned control)
  4. Qwen/Qwen3.5-4B + AI-Lang (Mutual Co-Evolved Dual-LoRA + 4-Step Flow Latent Planner)

Usage:
    python scripts/run_phase3_scale_4b.py --train-samples 160 --eval-samples 60
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import get_peft_model, prepare_model_for_kbit_training

from ai_lang.eval import (
    CommExample,
    apply_prefix_intervention,
    build_verifiable_reasoning_dataset,
    evaluate_protocol_metrics,
    extract_final_answer,
    load_gsm8k_subset,
    match_answer,
    run_causal_audit,
)
from ai_lang.models import (
    apply_text_lora,
    extract_speaker_slots,
    forward_in_turn_ailang,
    generate_in_turn_ailang,
    get_embed_rms,
    get_text_hidden_size,
    load_causal_lm,
    make_text_lora_config,
)
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.protocol import AILangCodec, text_bits
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything

_MARKER = "<<<AI_LANG_SLOTS>>>"
_SYS_COT = "Solve concisely step-by-step, then end with 'Answer: <number>'."
_SYS_TX = "Encode the reasoning plan and verified answer into the trailing AI-Lang slots."
_SYS_RX_EXEC = "Use the AI-Lang thought vectors to solve concisely and end with 'Answer: <number>'."


def _format_chat(tokenizer: Any, system_msg: str, user_msg: str) -> str:
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": f"{system_msg}\n\n{user_msg}"}],
                tokenize=False,
                add_generation_prompt=True,
            )


def _split_in_turn_prompts(
    tok: Any,
    sys_msg: str,
    user_queries: list[str],
) -> tuple[list[str], list[str]]:
    pre_list, post_list = [], []
    for q in user_queries:
        full = _format_chat(tok, sys_msg, f"[AI-Lang Thought]: {_MARKER}\n{q}")
        pre, post = full.split(_MARKER, 1)
        pre_list.append(pre)
        post_list.append(post)
    return pre_list, post_list


def _tok_prompts(tok: Any, prompts: list[str], max_length: int, device: torch.device) -> Any:
    return tok(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    ).to(device)


def _readable_trace(ex: CommExample) -> str:
    if ex.task_type == "gsm8k":
        return f"{ex.rationale}\nAnswer: {ex.answer}"
    steps = ex.rationale.replace("; ", "\n").replace(" | ", "\n")
    return f"Step-by-step:\n{steps}\nAnswer: {ex.answer}"


def _clamp_trace_for_sft(tok: Any, trace: str, answer: str, max_body_tokens: int = 240) -> str:
    body = trace.strip()
    if f"Answer: {answer}" not in body:
        body = f"{body}\nAnswer: {answer}"
    ids = tok.encode(body, add_special_tokens=False)
    if len(ids) > max_body_tokens:
        tail = tok.encode(f"\nAnswer: {answer}", add_special_tokens=False)
        keep = max(16, max_body_tokens - len(tail))
        body = tok.decode(ids[:keep], skip_special_tokens=True).rstrip() + f"\nAnswer: {answer}"
    return f"{body}{tok.eos_token}"


def _pack_sft_batch(
    pairs: list[tuple[CommExample, str]],
    tok: Any,
    device: torch.device,
    max_seq_len: int = 384,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full_ids_list, lbl_list = [], []
    for ex, tr in pairs:
        p_txt = _format_chat(tok, _SYS_COT, ex.receiver_query)
        t_txt = _clamp_trace_for_sft(tok, tr, ex.answer, max_body_tokens=240)
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        t_ids = tok.encode(t_txt, add_special_tokens=False)[: max(32, max_seq_len - len(p_ids))]
        full_ids_list.append(p_ids + t_ids)
        lbl_list.append([-100] * len(p_ids) + t_ids)

    max_l = max(len(x) for x in full_ids_list)
    full_ids = torch.full((len(pairs), max_l), tok.pad_token_id, dtype=torch.long, device=device)
    full_mask = torch.zeros((len(pairs), max_l), dtype=torch.long, device=device)
    labels = torch.full((len(pairs), max_l), -100, dtype=torch.long, device=device)
    for bi, (fi, lb) in enumerate(zip(full_ids_list, lbl_list)):
        full_ids[bi, : len(fi)] = torch.tensor(fi, dtype=torch.long, device=device)
        full_mask[bi, : len(fi)] = 1
        labels[bi, : len(fi)] = torch.tensor(lb, dtype=torch.long, device=device)
    return full_ids, full_mask, labels


def _adapter_params(model: Any, adapter_name: str) -> list[torch.nn.Parameter]:
    tag = f".{adapter_name}."
    return [p for n, p in model.named_parameters() if "lora_" in n and tag in n]


@torch.no_grad()
def _eval_loaded_standalone(
    model: Any,
    tok: Any,
    eval_examples: list[CommExample],
    model_label: str,
    max_new_tokens: int = 320,
    batch_size: int = 8,
) -> tuple[dict[str, Any], list[str]]:
    model.eval()
    device = torch.device("cuda")
    correct_vr, total_vr = 0, 0
    correct_gsm, total_gsm = 0, 0
    total_tokens = 0.0
    total_utf8_bits = 0.0
    latencies: list[float] = []
    preds_all: list[str] = []

    for start in range(0, len(eval_examples), batch_size):
        batch = eval_examples[start : start + batch_size]
        prompts = [_format_chat(tok, _SYS_COT, ex.receiver_query) for ex in batch]
        enc = _tok_prompts(tok, prompts, max_length=384, device=device)
        _reset_stale_rope_deltas(model)
        t0 = time.perf_counter()
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))
        plen = enc["input_ids"].shape[1]

        for ex, seq in zip(batch, gen):
            txt = tok.decode(seq[plen:], skip_special_tokens=True).strip()
            preds_all.append(txt)
            ok = int(match_answer(txt, ex.answer))
            if ex.task_type == "gsm8k":
                correct_gsm += ok
                total_gsm += 1
            else:
                correct_vr += ok
                total_vr += 1
            tb = text_bits(txt, tok)
            total_tokens += tb["token_count"]
            total_utf8_bits += tb["utf8_bits"]
            latencies.append(dt_ms)

    n = max(1, len(eval_examples))
    res = {
        "model": model_label,
        "overall_accuracy": float(correct_vr + correct_gsm) / float(n),
        "verifiable_reasoning_acc": float(correct_vr) / float(max(1, total_vr)),
        "gsm8k_acc": float(correct_gsm) / float(max(1, total_gsm)),
        "avg_tokens": total_tokens / float(n),
        "avg_utf8_bits": total_utf8_bits / float(n),
        "avg_latency_ms": sum(latencies) / max(1, len(latencies)),
    }
    return res, preds_all


@torch.no_grad()
def eval_4b_standalone(
    model_id: str,
    eval_examples: list[CommExample],
    vram_limit_gb: float = 14.5,
    max_new_tokens: int = 320,
) -> dict[str, Any]:
    """Evaluate a 4B-class model in 4-bit NF4 on the held-out benchmark."""
    clear_cuda_cache()
    model, tok = load_causal_lm(model_id, dtype=torch.bfloat16, load_in_4bit=True)
    res, _ = _eval_loaded_standalone(
        model, tok, eval_examples, model_id, max_new_tokens=max_new_tokens, batch_size=8
    )
    res["peak_vram_gb"] = check_vram_guard(vram_limit_gb, context=model_id)
    del model
    clear_cuda_cache()
    return res


def train_and_eval_4b_text_cot(
    backbone_id: str,
    train_examples: list[CommExample],
    eval_examples: list[CommExample],
    seed: int = 42,
    vram_limit_gb: float = 14.5,
) -> dict[str, Any]:
    """Matched fine-tuned control: 4-bit QLoRA Text-CoT SFT on identical training tasks."""
    seed_everything(seed)
    clear_cuda_cache()
    model, tok = load_causal_lm(
        backbone_id, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=True
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = apply_text_lora(model, r=16, alpha=32)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.0e-4, weight_decay=0.01)

    device = torch.device("cuda")
    pairs = [(ex, _readable_trace(ex)) for ex in train_examples]
    batch_size = 4
    grad_accum = 2
    n_batches = (len(pairs) + batch_size - 1) // batch_size

    model.train()
    for _ep in range(2):
        perm = torch.randperm(len(pairs)).tolist()
        opt.zero_grad(set_to_none=True)
        for b_idx, start in enumerate(range(0, len(pairs), batch_size)):
            sub = [pairs[i] for i in perm[start : start + batch_size]]
            f_ids, f_msk, lbls = _pack_sft_batch(sub, tok, device)
            _reset_stale_rope_deltas(model)
            outputs = model(input_ids=f_ids, attention_mask=f_msk, labels=lbls, use_cache=False)
            loss = outputs.loss / float(grad_accum)
            loss.backward()
            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

    clear_cuda_cache()
    res, _ = _eval_loaded_standalone(
        model,
        tok,
        eval_examples,
        f"{backbone_id} + Text-CoT LoRA",
        max_new_tokens=260,
        batch_size=8,
    )
    res["peak_vram_gb"] = check_vram_guard(vram_limit_gb, context="4b_text_cot")
    del model, opt
    clear_cuda_cache()
    return res


@torch.no_grad()
def _get_query_cond(model: Any, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
    emb = model.get_input_embeddings()(prompt_ids).float()
    mf = prompt_mask.float().unsqueeze(-1)
    return (emb * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)


@torch.no_grad()
def _teacher_discover_4b(
    model: Any,
    tok: Any,
    tasks: list[CommExample],
    num_candidates: int = 2,
    max_new_tokens: int = 320,
) -> tuple[list[tuple[CommExample, str, bool]], float]:
    model.set_adapter("teacher")
    model.eval()
    device = torch.device("cuda")
    verified: list[tuple[CommExample, str, bool]] = []
    self_solved = 0
    batch_size = 8

    for start in range(0, len(tasks), batch_size):
        batch = tasks[start : start + batch_size]
        found_trace: list[str | None] = [None] * len(batch)
        unsolved_indices = list(range(len(batch)))

        for k in range(num_candidates):
            if not unsolved_indices:
                break
            sub_ex = [batch[i] for i in unsolved_indices]
            prompts = [_format_chat(tok, _SYS_COT, ex.receiver_query) for ex in sub_ex]
            enc = _tok_prompts(tok, prompts, max_length=320, device=device)
            plen = enc["input_ids"].shape[1]
            _reset_stale_rope_deltas(model)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=(k > 0),
                temperature=0.7 if k > 0 else 1.0,
                top_p=0.9 if k > 0 else 1.0,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            still: list[int] = []
            for local_i, orig_i in enumerate(unsolved_indices):
                txt = tok.decode(gen[local_i][plen:], skip_special_tokens=True).strip()
                if match_answer(txt, batch[orig_i].answer):
                    found_trace[orig_i] = txt
                else:
                    still.append(orig_i)
            unsolved_indices = still

        for ex, tr in zip(batch, found_trace):
            if tr is not None:
                self_solved += 1
                verified.append((ex, tr, True))
            else:
                verified.append((ex, _readable_trace(ex), False))

    clear_cuda_cache()
    return verified, float(self_solved) / float(max(1, len(tasks)))


def train_and_eval_4b_ailang(
    backbone_id: str,
    train_examples: list[CommExample],
    eval_examples: list[CommExample],
    seed: int = 42,
    vram_limit_gb: float = 14.5,
) -> dict[str, Any]:
    """Train Split-Graph E2E Dual-LoRA Teacher <-> Student + AI-Lang Codec on 4-bit Qwen3.5-4B."""
    seed_everything(seed)
    clear_cuda_cache()

    model, tok = load_causal_lm(
        backbone_id, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=True
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    dim = get_text_hidden_size(model)
    embed_rms = get_embed_rms(model)
    lora_cfg = make_text_lora_config(model, r=16, alpha=32)
    model = get_peft_model(model, lora_cfg, adapter_name="teacher")
    model.add_adapter("student", lora_cfg)

    codec = AILangCodec(
        src_dim=dim,
        dst_dim=dim,
        num_packets=4,
        fsq_levels=(8, 8, 8, 5, 5),
        residual_dim=32,
        bottleneck_dim=256,
        mode="ailang",
        residual_dtype="int8",
        use_flow_head=True,
        target_embed_rms=embed_rms,
        speaker_embed_rms=embed_rms,
    ).to("cuda")

    t_lora_params = _adapter_params(model, "teacher")
    s_lora_params = _adapter_params(model, "student")
    codec_params = list(codec.parameters())
    opt_s = torch.optim.AdamW(
        [{"params": codec_params, "lr": 8.0e-4}, {"params": s_lora_params, "lr": 1.2e-4}],
        weight_decay=0.01,
    )
    opt_t_enc = torch.optim.AdamW(t_lora_params, lr=8.0e-5, weight_decay=0.01)

    device = torch.device("cuda")
    rng = random.Random(seed)
    shuffled_tr = list(train_examples)
    rng.shuffle(shuffled_tr)
    mid = len(shuffled_tr) // 2
    round_splits = [shuffled_tr[:mid], shuffled_tr[mid:]]

    batch_size = 4
    grad_accum = 2

    for r_idx, chunk in enumerate(round_splits, start=1):
        verified_pairs, solve_rate = _teacher_discover_4b(model, tok, chunk, num_candidates=2)
        print(f"  [4B Round {r_idx}] Teacher discovery self-solve rate = {solve_rate:.3f} on {len(chunk)} tasks")

        n_epochs = 3 if r_idx == 1 else 2
        n_batches = (len(verified_pairs) + batch_size - 1) // batch_size

        for ep in range(n_epochs):
            warmup = (r_idx == 1) and (ep == 0)
            perm = torch.randperm(len(verified_pairs)).tolist()
            opt_s.zero_grad(set_to_none=True)
            opt_t_enc.zero_grad(set_to_none=True)

            for b_idx, start in enumerate(range(0, len(verified_pairs), batch_size)):
                sub = [verified_pairs[i] for i in perm[start : start + batch_size]]

                tx_prompts = [
                    _format_chat(
                        tok,
                        _SYS_TX,
                        f"Final: {ex.answer}\nProblem: {ex.receiver_query}\nTrace: {tr[:500]}",
                    )
                    for ex, tr, _ in sub
                ]
                tx_enc = _tok_prompts(tok, tx_prompts, max_length=320, device=device)
                rx_prompts = [_format_chat(tok, _SYS_RX_EXEC, ex.receiver_query) for ex, _, _ in sub]
                rx_p_enc = _tok_prompts(tok, rx_prompts, max_length=224, device=device)
                ans_texts = [f"Answer: {ex.answer} | {ex.rationale[:120]}" for ex, _, _ in sub]
                ans_enc = _tok_prompts(tok, ans_texts, max_length=64, device=device)

                model.set_adapter("teacher")
                for p in t_lora_params:
                    p.requires_grad_(True)
                model.train()
                codec.train()
                t_slots = extract_speaker_slots(
                    model, tx_enc["input_ids"], tx_enc["attention_mask"], codec.speaker_slots
                )
                t_slots_leaf = t_slots.detach().requires_grad_(True)

                model.set_adapter("student")
                for p in s_lora_params:
                    p.requires_grad_(not warmup)
                model.train()
                c_teacher = codec.forward_from_slots(t_slots_leaf, target_dtype=torch.bfloat16)
                sem_vecs = _get_query_cond(model, ans_enc["input_ids"], ans_enc["attention_mask"])
                info_nce = codec.compute_infonce_loss(c_teacher.rx_bottleneck_h, sem_vecs)

                if warmup:
                    prefix_used = c_teacher.prefix_embeds
                    flow_term = t_slots_leaf.new_zeros(())
                    fsq_term = t_slots_leaf.new_zeros(())
                else:
                    s_slots = extract_speaker_slots(
                        model,
                        rx_p_enc["input_ids"],
                        rx_p_enc["attention_mask"],
                        codec.speaker_slots.detach(),
                    )
                    s_lat = codec._center_latents(codec.slot_proj(s_slots.float()))
                    s_fsq, _ = codec.fsq(codec.to_fsq(s_lat))
                    rx_cond = _get_query_cond(model, rx_p_enc["input_ids"], rx_p_enc["attention_mask"])
                    fsq_term = F.mse_loss(s_fsq.float(), c_teacher.fsq_codes.detach().float())
                    q_exp = rx_cond.float().unsqueeze(1).expand(-1, codec.num_packets, -1)
                    cond = torch.cat([q_exp, s_fsq.float()], dim=-1)
                    assert codec.flow_head is not None
                    flow_term = codec.flow_head.compute_loss(c_teacher.residual_clean.detach(), cond)
                    s_prefix_own = codec.decode_to_prefix(
                        s_fsq, codec.to_residual(s_lat), target_dtype=torch.bfloat16
                    )
                    prefix_used = 0.5 * c_teacher.prefix_embeds + 0.5 * s_prefix_own

                pre_a, post_a = _split_in_turn_prompts(
                    tok, _SYS_RX_EXEC, [ex.receiver_query for ex, _, _ in sub]
                )
                tgt_exec = [
                    _clamp_trace_for_sft(tok, tr, ex.answer, max_body_tokens=240)
                    for ex, tr, _ in sub
                ]
                ce_exec, _ = forward_in_turn_ailang(
                    model, tok, pre_a, post_a, tgt_exec, prefix_used
                )
                assert ce_exec is not None

                loss = (
                    ce_exec
                    + 0.6 * c_teacher.sigreg_loss
                    + 0.5 * info_nce
                    + 0.2 * c_teacher.slot_orth_loss
                    + 0.5 * flow_term
                    + 0.5 * fsq_term
                ) / float(grad_accum)
                loss.backward()
                t_grad = t_slots_leaf.grad.clone()

                model.set_adapter("teacher")
                for p in t_lora_params:
                    p.requires_grad_(True)
                t_slots.backward(t_grad)

                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_batches:
                    torch.nn.utils.clip_grad_norm_(codec_params, 1.0)
                    if not warmup:
                        torch.nn.utils.clip_grad_norm_(s_lora_params, 1.0)
                    torch.nn.utils.clip_grad_norm_(t_lora_params, 1.0)
                    opt_s.step()
                    opt_t_enc.step()
                    opt_s.zero_grad(set_to_none=True)
                    opt_t_enc.zero_grad(set_to_none=True)

            for p in s_lora_params:
                p.requires_grad_(True)

        clear_cuda_cache()

        # Student Flow Blind-Spot Feedback -> Teacher STaR/ReST Co-Evolution (1 epoch)
        model.set_adapter("student")
        model.eval()
        codec.eval()
        hard_pairs: list[tuple[CommExample, str]] = []
        with torch.no_grad():
            for start in range(0, min(len(verified_pairs), 48), 8):
                sub = verified_pairs[start : start + 8]
                rx_prompts = [_format_chat(tok, _SYS_RX_EXEC, ex.receiver_query) for ex, _, _ in sub]
                rx_p_enc = _tok_prompts(tok, rx_prompts, max_length=224, device=device)
                s_slots = extract_speaker_slots(
                    model, rx_p_enc["input_ids"], rx_p_enc["attention_mask"], codec.speaker_slots
                )
                rx_cond = _get_query_cond(model, rx_p_enc["input_ids"], rx_p_enc["attention_mask"])
                pkt, _, _, _ = codec.encode_from_slots(s_slots)
                s_prefix, _ = codec.sample_student_prefix(
                    pkt.fsq_indices, rx_cond, steps=4, target_dtype=torch.bfloat16
                )
                fsq_codes = codec.fsq.indices_to_codes(pkt.fsq_indices, dtype=torch.float32)
                q_exp = rx_cond.float().unsqueeze(1).expand(-1, codec.num_packets, -1)
                cond = torch.cat([q_exp, fsq_codes], dim=-1)
                assert codec.flow_head is not None
                unc = codec.flow_head.epistemic_uncertainty(cond, num_samples=4, steps=4)
                pre_a, post_a = _split_in_turn_prompts(
                    tok, _SYS_RX_EXEC, [ex.receiver_query for ex, _, _ in sub]
                )
                preds = generate_in_turn_ailang(
                    model, tok, pre_a, post_a, s_prefix, max_new_tokens=220
                )
                med_unc = float(unc.median().item())
                for (ex, tr, _), pred, u_val in zip(sub, preds, unc.tolist()):
                    if (not match_answer(pred, ex.answer)) or u_val >= med_unc:
                        hard_pairs.append((ex, tr))

        solved_replay = [(ex, tr) for ex, tr, ok in verified_pairs if ok]
        t_sft_set = solved_replay + hard_pairs[: max(12, len(solved_replay))]
        if t_sft_set:
            model.set_adapter("teacher")
            for p in t_lora_params:
                p.requires_grad_(True)
            model.train()
            opt_t = torch.optim.AdamW(t_lora_params, lr=8.0e-5, weight_decay=0.01)
            n_t = (len(t_sft_set) + batch_size - 1) // batch_size
            opt_t.zero_grad(set_to_none=True)
            for b_idx, start in enumerate(range(0, len(t_sft_set), batch_size)):
                sub = t_sft_set[start : start + batch_size]
                f_ids, f_msk, lbls = _pack_sft_batch(sub, tok, device)
                _reset_stale_rope_deltas(model)
                outputs = model(input_ids=f_ids, attention_mask=f_msk, labels=lbls, use_cache=False)
                (outputs.loss / float(grad_accum)).backward()
                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_t:
                    torch.nn.utils.clip_grad_norm_(t_lora_params, 1.0)
                    opt_t.step()
                    opt_t.zero_grad(set_to_none=True)

        clear_cuda_cache()
        print(
            f"  [4B Mutual Round {r_idx}] complete | "
            f"VRAM={check_vram_guard(vram_limit_gb, f'4b_r{r_idx}'):.2f}GB"
        )

    # Evaluation
    codec.eval()
    model.set_adapter("teacher")
    t_res, t_preds = _eval_loaded_standalone(
        model, tok, eval_examples, f"{backbone_id} Co-Evolved Teacher", max_new_tokens=320, batch_size=8
    )

    # Standalone Student (Self-Flow Z_S) + Causal Audit
    model.set_adapter("student")
    model.eval()
    latencies: list[float] = []
    student_tokens: list[float] = []
    all_idx: list[torch.Tensor] = []
    all_res: list[torch.Tensor] = []
    split_scores: dict[str, int] = {"vr_ok": 0, "vr_tot": 0, "gsm_ok": 0, "gsm_tot": 0}

    @torch.no_grad()
    def _eval_4b(intervention: str) -> float:
        correct = 0
        for start in range(0, len(eval_examples), 8):
            batch = eval_examples[start : start + 8]
            prompts = [_format_chat(tok, _SYS_RX_EXEC, ex.receiver_query) for ex in batch]
            enc = _tok_prompts(tok, prompts, max_length=256, device=device)
            t0 = time.perf_counter()
            s_slots = extract_speaker_slots(
                model, enc["input_ids"], enc["attention_mask"], codec.speaker_slots
            )
            rx_cond = _get_query_cond(model, enc["input_ids"], enc["attention_mask"])
            pkt, _, _, _ = codec.encode_from_slots(s_slots)
            prefix, res_pred = codec.sample_student_prefix(
                pkt.fsq_indices, rx_cond, steps=4, solver="heun", target_dtype=torch.bfloat16
            )
            prefix_int = apply_prefix_intervention(prefix, intervention)
            pre_a, post_a = _split_in_turn_prompts(
                tok, _SYS_RX_EXEC, [ex.receiver_query for ex in batch]
            )
            preds = generate_in_turn_ailang(
                model, tok, pre_a, post_a, prefix_int, max_new_tokens=260
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

            if intervention == "clean":
                latencies.append(dt_ms)
                all_idx.append(pkt.fsq_indices.detach().cpu())
                all_res.append(res_pred.detach().cpu())
                for pred in preds:
                    student_tokens.append(float(text_bits(pred, tok)["token_count"]))

            for ex, pred in zip(batch, preds):
                ok = int(match_answer(pred, ex.answer))
                correct += ok
                if intervention == "clean":
                    if ex.task_type == "gsm8k":
                        split_scores["gsm_ok"] += ok
                        split_scores["gsm_tot"] += 1
                    else:
                        split_scores["vr_ok"] += ok
                        split_scores["vr_tot"] += 1
        return float(correct) / float(max(1, len(eval_examples)))

    audit = run_causal_audit(_eval_4b)

    # Leak-Proof Teacher-Guided AI-Lang Student (Teacher Z_T from live t_preds)
    guided_ok = 0
    guided_lat: list[float] = []
    with torch.no_grad():
        for start in range(0, len(eval_examples), 8):
            batch = eval_examples[start : start + 8]
            b_tr = t_preds[start : start + 8]
            tx_prompts = [
                _format_chat(
                    tok,
                    _SYS_TX,
                    f"Final: {extract_final_answer(tr)}\nProblem: {ex.receiver_query}\nTrace: {tr[:500]}",
                )
                for ex, tr in zip(batch, b_tr)
            ]
            tx_enc = _tok_prompts(tok, tx_prompts, max_length=320, device=device)
            t0 = time.perf_counter()
            model.set_adapter("teacher")
            t_slots = extract_speaker_slots(
                model, tx_enc["input_ids"], tx_enc["attention_mask"], codec.speaker_slots
            )
            c_t = codec.forward_from_slots(t_slots, target_dtype=torch.bfloat16)
            model.set_adapter("student")
            pre_a, post_a = _split_in_turn_prompts(
                tok, _SYS_RX_EXEC, [ex.receiver_query for ex in batch]
            )
            preds = generate_in_turn_ailang(
                model, tok, pre_a, post_a, c_t.prefix_embeds, max_new_tokens=260
            )
            torch.cuda.synchronize()
            guided_lat.append((time.perf_counter() - t0) * 1000.0 / float(len(batch)))
            for ex, pred in zip(batch, preds):
                guided_ok += int(match_answer(pred, ex.answer))

    peak_vram = check_vram_guard(vram_limit_gb, context="4b_ailang_eval")
    info = evaluate_protocol_metrics(
        fsq_indices=torch.cat(all_idx, dim=0),
        codebook_size=codec.fsq.codebook_size,
        residual_vectors=torch.cat(all_res, dim=0),
        accuracy=audit.clean_acc,
        bits_per_transmission=float(codec.num_packets) * float(codec.fsq.bits_per_code)
        + float(codec.num_packets * codec.residual_dim * 8)
        + float(codec.num_packets * 16),
    )

    out = {
        "model": f"{backbone_id} + AI-Lang (Dual-LoRA + Flow)",
        "overall_accuracy": audit.clean_acc,
        "verifiable_reasoning_acc": float(split_scores["vr_ok"]) / float(max(1, split_scores["vr_tot"])),
        "gsm8k_acc": float(split_scores["gsm_ok"]) / float(max(1, split_scores["gsm_tot"])),
        "avg_tokens": sum(student_tokens) / max(1, len(student_tokens)),
        "guided_accuracy": float(guided_ok) / float(max(1, len(eval_examples))),
        "guided_latency_ms": sum(guided_lat) / max(1, len(guided_lat)),
        "teacher_accuracy": t_res["overall_accuracy"],
        "teacher_vr_acc": t_res["verifiable_reasoning_acc"],
        "teacher_gsm8k_acc": t_res["gsm8k_acc"],
        "causal_audit": audit.to_dict(),
        "info_metrics": info,
        "avg_latency_ms": sum(latencies) / max(1, len(latencies)),
        "peak_vram_gb": peak_vram,
    }
    del model, codec
    clear_cuda_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: 4B Scale-Up vs Gemma 4 E4B")
    parser.add_argument("--train-samples", type=int, default=160)
    parser.add_argument("--eval-samples", type=int, default=60)
    parser.add_argument("--output", type=str, default="results/phase3_scale_4b.json")
    args = parser.parse_args()

    seed_everything(42)
    n_half_tr = args.train_samples // 2
    n_half_ev = args.eval_samples // 2

    tr_vr = build_verifiable_reasoning_dataset(n_half_tr, seed=42, split_tag="p3_tr")
    ev_vr = build_verifiable_reasoning_dataset(n_half_ev, seed=7777, split_tag="p3_ev")
    try:
        tr_gsm = load_gsm8k_subset("train", max_samples=args.train_samples - n_half_tr, seed=42)
        ev_gsm = load_gsm8k_subset("test", max_samples=args.eval_samples - n_half_ev, seed=7777)
    except Exception:
        tr_gsm = build_verifiable_reasoning_dataset(args.train_samples - n_half_tr, seed=43, split_tag="p3_tr2")
        ev_gsm = build_verifiable_reasoning_dataset(args.eval_samples - n_half_ev, seed=7778, split_tag="p3_ev2")

    train_ex = tr_vr + tr_gsm
    eval_ex = ev_vr + ev_gsm

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"eval_samples": len(eval_ex), "train_samples": len(train_ex)}

    def _flush() -> None:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"=== Phase 3: 4B Scale-Up vs Gemma 4 E4B (Train={len(train_ex)}, Eval={len(eval_ex)}) ===")
    gemma_res = eval_4b_standalone("google/gemma-4-E4B-it", eval_ex)
    payload["gemma_4_e4b"] = gemma_res
    _flush()
    print(
        f"[google/gemma-4-E4B-it] acc={gemma_res['overall_accuracy']:.3f} | "
        f"VR={gemma_res['verifiable_reasoning_acc']:.3f} | GSM8K={gemma_res['gsm8k_acc']:.3f} | "
        f"tok={gemma_res['avg_tokens']:.1f} | lat={gemma_res['avg_latency_ms']:.1f}ms | "
        f"VRAM={gemma_res['peak_vram_gb']:.2f}GB"
    )

    qwen4b_res = eval_4b_standalone("Qwen/Qwen3.5-4B", eval_ex)
    payload["qwen35_4b_base"] = qwen4b_res
    _flush()
    print(
        f"[Qwen/Qwen3.5-4B Base ] acc={qwen4b_res['overall_accuracy']:.3f} | "
        f"VR={qwen4b_res['verifiable_reasoning_acc']:.3f} | GSM8K={qwen4b_res['gsm8k_acc']:.3f} | "
        f"tok={qwen4b_res['avg_tokens']:.1f} | lat={qwen4b_res['avg_latency_ms']:.1f}ms | "
        f"VRAM={qwen4b_res['peak_vram_gb']:.2f}GB"
    )

    qwen4b_cot_res = train_and_eval_4b_text_cot("Qwen/Qwen3.5-4B", train_ex, eval_ex)
    payload["qwen35_4b_text_cot"] = qwen4b_cot_res
    _flush()
    print(
        f"[Qwen3.5-4B + TextCoT ] acc={qwen4b_cot_res['overall_accuracy']:.3f} | "
        f"VR={qwen4b_cot_res['verifiable_reasoning_acc']:.3f} | GSM8K={qwen4b_cot_res['gsm8k_acc']:.3f} | "
        f"tok={qwen4b_cot_res['avg_tokens']:.1f} | lat={qwen4b_cot_res['avg_latency_ms']:.1f}ms | "
        f"VRAM={qwen4b_cot_res['peak_vram_gb']:.2f}GB"
    )

    ailang4b_res = train_and_eval_4b_ailang("Qwen/Qwen3.5-4B", train_ex, eval_ex)
    payload["qwen35_4b_ailang"] = ailang4b_res
    _flush()
    print(
        f"[Qwen3.5-4B + AI-Lang ] acc={ailang4b_res['overall_accuracy']:.3f} | "
        f"VR={ailang4b_res['verifiable_reasoning_acc']:.3f} | GSM8K={ailang4b_res['gsm8k_acc']:.3f} | "
        f"Guided={ailang4b_res['guided_accuracy']:.3f} | Teacher={ailang4b_res['teacher_accuracy']:.3f} | "
        f"dZero={ailang4b_res['causal_audit']['delta_zero']:+.3f} | "
        f"lat={ailang4b_res['avg_latency_ms']:.1f}ms | VRAM={ailang4b_res['peak_vram_gb']:.2f}GB"
    )
    print(f"Saved Phase 3 results to {out_path}")


if __name__ == "__main__":
    main()
