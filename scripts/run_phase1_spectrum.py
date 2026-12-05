"""Phase 1 Experiment: 5-Tier Communication Spectrum, Rate-Distortion Pareto Frontier,
Manifold Geometry (SIGReg), Causal Faithfulness Audit, and Glass-Box Interpreter.

Architecture:
  End-to-End Speaker-Listener LoRA with M Speaker Summary Slots + Stratified AI-Lang Codec
  + Contiguous In-Turn Injection (zero padding holes for Gated DeltaNet & mRoPE).

Usage:
    python scripts/run_phase1_spectrum.py --mode quick --task scenario
    python scripts/run_phase1_spectrum.py --mode full --task both
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import prepare_model_for_kbit_training

from ai_lang.eval import (
    CommExample,
    apply_prefix_intervention,
    build_asymmetric_multihop_dataset,
    build_structured_scenario_dataset,
    evaluate_protocol_metrics,
    match_answer,
    run_causal_audit,
    token_f1_score,
)
from ai_lang.models import (
    apply_text_lora,
    extract_speaker_slots,
    forward_in_turn_ailang,
    generate_in_turn_ailang,
    get_embed_rms,
    get_text_hidden_size,
    load_causal_lm,
)
from ai_lang.protocol import AILangCodec, text_bits
from ai_lang.protocol.codec import CodecMode
from ai_lang.protocol.packet import ResidualDType
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything

_MARKER = "<<<AI_LANG_SLOTS>>>"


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
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def _split_in_turn_prompts(
    tok: Any,
    sys_msg: str,
    user_queries: list[str],
) -> tuple[list[str], list[str]]:
    pre_list, post_list = [], []
    for q in user_queries:
        full = _format_chat(tok, sys_msg, f"[AI-Lang Packet]: {_MARKER}\n{q}")
        pre, post = full.split(_MARKER, 1)
        pre_list.append(pre)
        post_list.append(post)
    return pre_list, post_list


@torch.no_grad()
def eval_nl_tier(
    sender_model: Any,
    sender_tok: Any,
    receiver_model: Any,
    receiver_tok: Any,
    examples: list[CommExample],
    tier_name: str,
    max_new_tokens_sender: int = 96,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate Baseline 0 (No-Comm), Tier 0 (Human NL), or Tier 1 (Shorthand)."""
    correct = 0
    total_utf8_bits = 0.0
    total_tok_bits = 0.0
    total_tokens = 0.0
    latencies_ms: list[float] = []
    sample_logs: list[dict[str, str]] = []

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        t0 = time.perf_counter()

        if tier_name == "no_comm":
            msgs = ["" for _ in batch]
        else:
            if tier_name == "nl_standard":
                sys_p = (
                    "You are a sender agent. Summarize all key state fields/values from the report "
                    "clearly in natural language so another agent can answer any question. Match the input language."
                )
            elif tier_name == "shorthand":
                sys_p = (
                    "Compress all key fields/values into ultra-short telegraphic shorthand "
                    "(max 10 words, e.g. 'CORE|REBOOT|HIGH|42'). No sentences."
                )
            else:
                raise ValueError(tier_name)

            s_prompts = [_format_chat(sender_tok, sys_p, ex.sender_input) for ex in batch]
            s_enc = sender_tok(
                s_prompts, return_tensors="pt", padding=True, truncation=True, max_length=256
            ).to("cuda")
            s_gen = sender_model.generate(
                **s_enc,
                max_new_tokens=max_new_tokens_sender,
                do_sample=False,
                pad_token_id=sender_tok.pad_token_id,
                eos_token_id=sender_tok.eos_token_id,
            )
            prompt_len = s_enc["input_ids"].shape[1]
            msgs = [
                sender_tok.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                for seq in s_gen
            ]

        rx_sys = (
            "Answer the question accurately using the partner message. "
            "Output ONLY the single answer word or number."
        )
        r_prompts = []
        for ex, msg in zip(batch, msgs):
            user_txt = f"Partner message: {msg}\n{ex.receiver_query}" if msg else ex.receiver_query
            r_prompts.append(_format_chat(receiver_tok, rx_sys, user_txt))

        r_enc = receiver_tok(
            r_prompts, return_tensors="pt", padding=True, truncation=True, max_length=256
        ).to("cuda")
        r_gen = receiver_model.generate(
            **r_enc,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=receiver_tok.pad_token_id,
            eos_token_id=receiver_tok.eos_token_id,
        )
        r_plen = r_enc["input_ids"].shape[1]
        preds = [
            receiver_tok.decode(seq[r_plen:], skip_special_tokens=True).strip()
            for seq in r_gen
        ]
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

        for ex, msg, pred in zip(batch, msgs, preds):
            latencies_ms.append(dt_ms)
            correct += int(match_answer(pred, ex.answer))
            tb = (
                text_bits(msg, sender_tok)
                if msg
                else {"utf8_bits": 0.0, "token_index_bits": 0.0, "token_count": 0.0}
            )
            total_utf8_bits += tb["utf8_bits"]
            total_tok_bits += tb["token_index_bits"]
            total_tokens += tb["token_count"]
            if len(sample_logs) < 3:
                sample_logs.append(
                    {"id": ex.example_id, "lang": ex.lang, "msg": msg[:160], "pred": pred[:40], "gold": ex.answer}
                )

    n = max(1, len(examples))
    acc = float(correct) / float(n)
    avg_utf8_bits = total_utf8_bits / float(n)
    return {
        "tier": tier_name,
        "accuracy": acc,
        "avg_utf8_bits": avg_utf8_bits,
        "avg_token_index_bits": total_tok_bits / float(n),
        "avg_tokens": total_tokens / float(n),
        "avg_latency_ms": sum(latencies_ms) / max(1, len(latencies_ms)),
        "bits_per_correct": avg_utf8_bits / max(acc, 1e-4) if avg_utf8_bits > 0 else 0.0,
        "samples": sample_logs,
    }


@torch.no_grad()
def _get_query_cond(model: Any, tok: Any, queries: list[str], device: torch.device) -> torch.Tensor:
    enc = tok(queries, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
    emb = model.get_input_embeddings()(enc["input_ids"]).float()
    mf = enc["attention_mask"].float().unsqueeze(-1)
    return (emb * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)


def train_and_eval_neural_tier(
    label: str,
    mode: CodecMode,
    num_packets: int,
    residual_dtype: ResidualDType,
    sender_base_id: str,
    receiver_base_id: str,
    train_examples: list[CommExample],
    eval_examples: list[CommExample],
    baseline_nl_bits: float,
    cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    seed: int,
    eval_interpreter: bool = False,
) -> dict[str, Any]:
    """End-to-End Speaker-Listener LoRA + Stratified AI-Lang Codec training and evaluation."""
    seed_everything(seed)
    clear_cuda_cache()

    load_4bit_tx = bool(cfg["models"].get("load_in_4bit_sender", False))
    tx_model, tx_tok = load_causal_lm(
        sender_base_id,
        dtype=torch.bfloat16,
        load_in_4bit=load_4bit_tx,
        gradient_checkpointing=True,
    )
    if load_4bit_tx:
        tx_model = prepare_model_for_kbit_training(tx_model, use_gradient_checkpointing=True)
    elif hasattr(tx_model, "enable_input_require_grads"):
        tx_model.enable_input_require_grads()
    src_dim = get_text_hidden_size(tx_model)
    tx_rms = get_embed_rms(tx_model)
    tx_model = apply_text_lora(tx_model, r=16, alpha=32)

    rx_model, rx_tok = load_causal_lm(receiver_base_id, dtype=torch.bfloat16)
    dst_dim = get_text_hidden_size(rx_model)
    rx_rms = get_embed_rms(rx_model)
    rx_model = apply_text_lora(rx_model, r=16, alpha=32)

    p_cfg = cfg["protocol"]
    codec = AILangCodec(
        src_dim=src_dim,
        dst_dim=dst_dim,
        num_packets=num_packets,
        fsq_levels=p_cfg["fsq_levels"],
        residual_dim=p_cfg["residual_dim"],
        bottleneck_dim=256,
        mode=mode,
        residual_dtype=residual_dtype,
        sigreg_slices=p_cfg["sigreg_slices"],
        sigreg_knots=p_cfg["sigreg_knots"],
        use_flow_head=(mode == "ailang"),
        target_embed_rms=rx_rms,
        speaker_embed_rms=tx_rms,
    ).to("cuda")

    codec_params = list(codec.parameters())
    tx_lora_params = [p for p in tx_model.parameters() if p.requires_grad]
    rx_lora_params = [p for p in rx_model.parameters() if p.requires_grad]
    lr_lora = float(train_cfg["lr_lora"])
    optimizer = torch.optim.AdamW(
        [
            {"params": codec_params, "lr": float(train_cfg["lr_codec"])},
            {"params": tx_lora_params, "lr": lr_lora},
            {"params": rx_lora_params, "lr": lr_lora},
        ],
        weight_decay=0.01,
    )

    epochs = int(train_cfg["epochs"])
    warmup_epochs = 1
    batch_size = int(train_cfg["batch_size"])
    grad_accum = int(train_cfg["grad_accum"])
    device = torch.device("cuda")

    n_train = len(train_examples)
    steps_per_ep = max(1, (n_train + batch_size - 1) // batch_size // grad_accum)
    stage_b_steps = max(1, steps_per_ep * max(1, epochs - warmup_epochs))
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None

    w_sigreg = 0.50 if mode == "ailang" else 0.0
    w_flow = 0.50 if mode == "ailang" else 0.0
    w_nce = 0.50
    w_orth = 0.20

    tx_sys = "Read the report carefully and compress all key states into the trailing AI-Lang slots."
    rx_sys = "Read the AI-Lang packet vectors and answer accurately. Output ONLY the answer."
    interp_sys = "Translate the AI-Lang packet vectors into a concise structured summary."

    tx_model.train()
    codec.train()

    for ep in range(epochs):
        is_warmup = ep < warmup_epochs
        for p in rx_lora_params:
            p.requires_grad_(not is_warmup)
        if is_warmup:
            rx_model.eval()
        else:
            rx_model.train()
            if scheduler is None:
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage_b_steps)

        g = torch.Generator().manual_seed(seed + ep)
        perm = torch.randperm(n_train, generator=g).tolist()
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        ep_nce = 0.0
        n_batches = 0
        last_uniq = 0

        for b_idx, start in enumerate(range(0, n_train, batch_size)):
            batch_ids = perm[start : start + batch_size]
            sub = [train_examples[i] for i in batch_ids]

            s_prompts = [_format_chat(tx_tok, tx_sys, ex.sender_input) for ex in sub]
            s_enc = tx_tok(
                s_prompts, return_tensors="pt", padding=True, truncation=True, max_length=176
            ).to(device)

            rx_cond = _get_query_cond(rx_model, rx_tok, [ex.receiver_query for ex in sub], device)
            sem_vecs = _get_query_cond(rx_model, rx_tok, [ex.rationale for ex in sub], device)

            # Single Speaker forward pass -> leaf proxy for sequential dual-backward
            slot_h = extract_speaker_slots(
                tx_model, s_enc["input_ids"], s_enc["attention_mask"], codec.speaker_slots
            )
            slot_h_det = slot_h.detach().requires_grad_(True)

            # Pass 1: Answer CE + InfoNCE + SIGReg + Flow + Slot Orthogonality
            c_out = codec.forward_from_slots(
                slot_h_det, receiver_query_cond=rx_cond, target_dtype=torch.bfloat16
            )
            info_nce = codec.compute_infonce_loss(c_out.rx_bottleneck_h, sem_vecs)
            pre_a, post_a = _split_in_turn_prompts(
                rx_tok, rx_sys, [ex.receiver_query for ex in sub]
            )
            tgt_a = [f"{ex.answer}{rx_tok.eos_token}" for ex in sub]
            ans_ce, _ = forward_in_turn_ailang(
                rx_model, rx_tok, pre_a, post_a, tgt_a, c_out.prefix_embeds
            )
            assert ans_ce is not None
            loss1 = (
                ans_ce
                + w_nce * info_nce
                + w_sigreg * c_out.sigreg_loss
                + w_flow * c_out.flow_loss
                + w_orth * c_out.slot_orth_loss
            )
            (loss1 / float(grad_accum)).backward()

            # Pass 2: Dense Glass-Box Interpreter Supervision (weight 1.0 over all 4 fields)
            c_out_i = codec.forward_from_slots(
                slot_h_det, receiver_query_cond=None, target_dtype=torch.bfloat16
            )
            pre_i, post_i = _split_in_turn_prompts(
                rx_tok, interp_sys, ["Decode AI-Lang state:" for _ in sub]
            )
            tgt_i = [f"{ex.rationale}{rx_tok.eos_token}" for ex in sub]
            interp_ce, _ = forward_in_turn_ailang(
                rx_model, rx_tok, pre_i, post_i, tgt_i, c_out_i.prefix_embeds
            )
            assert interp_ce is not None
            loss2 = 1.0 * interp_ce
            (loss2 / float(grad_accum)).backward()

            # Propagate combined gradient into Speaker LoRA + speaker_slots once
            assert slot_h_det.grad is not None
            slot_h.backward(slot_h_det.grad)

            ep_loss += float(loss1.item() + loss2.item())
            ep_nce += float(info_nce.item())
            n_batches += 1
            last_uniq = int(c_out.packet.fsq_indices.unique().numel())

            if (b_idx + 1) % grad_accum == 0 or (start + batch_size) >= n_train:
                torch.nn.utils.clip_grad_norm_(codec_params, 1.0)
                torch.nn.utils.clip_grad_norm_(tx_lora_params, 1.0)
                if not is_warmup:
                    torch.nn.utils.clip_grad_norm_(rx_lora_params, 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        stage_tag = "Warmup-FrozenRx" if is_warmup else "Joint"
        print(
            f"    epoch {ep + 1}/{epochs} [{stage_tag}] | loss={ep_loss / max(1, n_batches):.4f} "
            f"| nce={ep_nce / max(1, n_batches):.4f} | batch_uniq_codes={last_uniq}"
        )

    for p in rx_lora_params:
        p.requires_grad_(True)

    peak_vram = check_vram_guard(float(cfg["vram_limit_gb"]), context=label)

    # Evaluation + Causal Audit + Info Metrics
    tx_model.eval()
    rx_model.eval()
    codec.eval()
    eval_bs = 16

    all_fsq_idx: list[torch.Tensor] = []
    all_residuals: list[torch.Tensor] = []
    all_meanings: list[torch.Tensor] = []
    eval_latencies_ms: list[float] = []
    sample_bits = 0.0

    @torch.no_grad()
    def _eval_with_intervention(intervention: str, use_flow_recon: bool = False) -> float:
        nonlocal sample_bits
        correct = 0
        field_stats = {"sector": [0, 0], "action": [0, 0], "priority": [0, 0], "metric": [0, 0]}
        lang_stats = {"en": [0, 0], "ko": [0, 0]}
        for start in range(0, len(eval_examples), eval_bs):
            sub = eval_examples[start : start + eval_bs]
            s_prompts = [_format_chat(tx_tok, tx_sys, ex.sender_input) for ex in sub]
            s_enc = tx_tok(
                s_prompts, return_tensors="pt", padding=True, truncation=True, max_length=176
            ).to(device)
            rx_cond = _get_query_cond(rx_model, rx_tok, [ex.receiver_query for ex in sub], device)

            t0 = time.perf_counter()
            slot_h = extract_speaker_slots(
                tx_model, s_enc["input_ids"], s_enc["attention_mask"], codec.speaker_slots
            )
            if use_flow_recon and mode == "ailang":
                pkt, _, _, _ = codec.encode_from_slots(slot_h)
                prefix, res_pred = codec.sample_student_prefix(
                    pkt.fsq_indices,
                    rx_cond,
                    steps=int(p_cfg["flow_steps"]),
                    solver=str(p_cfg["flow_solver"]),
                    target_dtype=torch.bfloat16,
                )
                cur_bits = float(pkt.num_packets) * float(codec.fsq.bits_per_code)
                cur_res = res_pred
            else:
                c_out = codec.forward_from_slots(
                    slot_h, receiver_query_cond=rx_cond, target_dtype=torch.bfloat16
                )
                prefix = c_out.prefix_embeds
                pkt = c_out.packet
                cur_bits = pkt.num_bits()
                cur_res = c_out.residual_tx

            prefix_int = apply_prefix_intervention(prefix, intervention)
            pre_a, post_a = _split_in_turn_prompts(
                rx_tok, rx_sys, [ex.receiver_query for ex in sub]
            )
            preds = generate_in_turn_ailang(
                rx_model, rx_tok, pre_a, post_a, prefix_int, max_new_tokens=16
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(sub))

            if intervention == "clean" and not use_flow_recon:
                sample_bits = cur_bits
                eval_latencies_ms.append(dt_ms)
                all_fsq_idx.append(pkt.fsq_indices.detach().cpu())
                if cur_res is not None and pkt.residual_dtype != "none":
                    all_residuals.append(cur_res.detach().cpu())
                all_meanings.append(slot_h.mean(dim=1).detach().cpu())

            for ex, pred in zip(sub, preds):
                ok = int(match_answer(pred, ex.answer))
                correct += ok
                if intervention == "clean" and not use_flow_recon:
                    if ex.lang in lang_stats:
                        lang_stats[ex.lang][0] += ok
                        lang_stats[ex.lang][1] += 1
                    q_low = ex.receiver_query.lower()
                    for fk in ("sector", "action", "priority", "metric"):
                        if fk in q_low:
                            field_stats[fk][0] += ok
                            field_stats[fk][1] += 1
                            break

        if intervention == "clean" and not use_flow_recon:
            _eval_with_intervention.last_breakdown = {  # type: ignore[attr-defined]
                "lang_acc": {
                    k: float(v[0]) / float(max(1, v[1])) for k, v in lang_stats.items() if v[1] > 0
                },
                "field_acc": {
                    k: float(v[0]) / float(max(1, v[1])) for k, v in field_stats.items() if v[1] > 0
                },
            }
        return float(correct) / float(max(1, len(eval_examples)))

    audit = run_causal_audit(lambda m: _eval_with_intervention(m, use_flow_recon=False))
    breakdown = getattr(_eval_with_intervention, "last_breakdown", {})

    flow_recon_acc = None
    flow_recon_bits = None
    if mode == "ailang" and residual_dtype != "none":
        flow_recon_acc = _eval_with_intervention("clean", use_flow_recon=True)
        flow_recon_bits = float(num_packets) * float(codec.fsq.bits_per_code)

    fsq_cat = torch.cat(all_fsq_idx, dim=0)
    res_cat = torch.cat(all_residuals, dim=0) if all_residuals else None
    mean_cat = torch.cat(all_meanings, dim=0) if all_meanings else None

    info_metrics = evaluate_protocol_metrics(
        fsq_indices=fsq_cat,
        codebook_size=codec.fsq.codebook_size,
        residual_vectors=res_cat,
        meaning_vectors=mean_cat,
        accuracy=audit.clean_acc,
        bits_per_transmission=sample_bits,
        baseline_nl_bits=baseline_nl_bits,
    )

    interp_metrics: dict[str, Any] | None = None
    if eval_interpreter:
        interp_metrics = _eval_interpreter_zero_query(
            tx_model=tx_model,
            tx_tok=tx_tok,
            rx_model=rx_model,
            rx_tok=rx_tok,
            codec=codec,
            eval_examples=eval_examples,
            tx_sys=tx_sys,
            interp_sys=interp_sys,
            device=device,
        )

    result = {
        "label": label,
        "mode": mode,
        "num_packets": num_packets,
        "residual_dtype": residual_dtype,
        "accuracy": audit.clean_acc,
        "breakdown": breakdown,
        "causal_audit": audit.to_dict(),
        "info_metrics": info_metrics,
        "avg_latency_ms": sum(eval_latencies_ms) / max(1, len(eval_latencies_ms)),
        "peak_vram_gb": peak_vram,
        "flow_recon_accuracy": flow_recon_acc,
        "flow_recon_bits": flow_recon_bits,
        "interpreter": interp_metrics,
    }

    del tx_model, rx_model, codec, optimizer
    clear_cuda_cache()
    return result


@torch.no_grad()
def _eval_interpreter_zero_query(
    tx_model: Any,
    tx_tok: Any,
    rx_model: Any,
    rx_tok: Any,
    codec: AILangCodec,
    eval_examples: list[CommExample],
    tx_sys: str,
    interp_sys: str,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate Glass-Box Interpreter ('해석기') decoding AI-Lang packets with ZERO query text."""
    f1_scores: list[float] = []
    ans_in_rationale = 0
    examples_preview: list[dict[str, str]] = []
    n_ev = min(len(eval_examples), 80)

    for start in range(0, n_ev, 8):
        sub = eval_examples[start : min(n_ev, start + 8)]
        s_prompts = [_format_chat(tx_tok, tx_sys, ex.sender_input) for ex in sub]
        s_enc = tx_tok(
            s_prompts, return_tensors="pt", padding=True, truncation=True, max_length=224
        ).to(device)
        slot_h = extract_speaker_slots(
            tx_model, s_enc["input_ids"], s_enc["attention_mask"], codec.speaker_slots
        )
        c_out = codec.forward_from_slots(slot_h, receiver_query_cond=None, target_dtype=torch.bfloat16)
        pre_i, post_i = _split_in_turn_prompts(
            rx_tok, interp_sys, ["Decode AI-Lang state:" for _ in sub]
        )
        decoded = generate_in_turn_ailang(
            rx_model, rx_tok, pre_i, post_i, c_out.prefix_embeds, max_new_tokens=48
        )
        for ex, dec in zip(sub, decoded):
            f1_scores.append(token_f1_score(dec, ex.rationale))
            if ex.answer.lower() in dec.lower():
                ans_in_rationale += 1
            if len(examples_preview) < 4:
                examples_preview.append(
                    {"lang": ex.lang, "gold_rationale": ex.rationale, "decoded": dec.strip()}
                )

    return {
        "token_f1": sum(f1_scores) / max(1, len(f1_scores)),
        "answer_recovery_rate": float(ans_in_rationale) / float(max(1, n_ev)),
        "examples": examples_preview,
    }


def _save_checkpoint(out_path: Path, payload: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def run_benchmark_suite(
    task_name: str,
    train_ex: list[CommExample],
    eval_ex: list[CommExample],
    cfg: dict[str, Any],
    t_cfg: dict[str, Any],
    mode_arg: str,
    run_cross_arch: bool = False,
    ckpt_path: Path | None = None,
    ckpt_payload: dict[str, Any] | None = None,
    ckpt_key: str | None = None,
) -> dict[str, Any]:
    """Run baseline + neural spectrum for one benchmark task."""
    seed = int(cfg["seed"])
    sender_id = cfg["models"]["sender"]
    receiver_id = cfg["models"]["receiver"]
    cross_sender_id = cfg["models"]["cross_sender_alt"]

    print(f"\n=== Task [{task_name}] ({mode_arg}) | Sender={sender_id} -> Receiver={receiver_id} ===")
    print(f"Train={len(train_ex)} | Eval={len(eval_ex)} (50% EN / 50% KO)")

    sender_model, sender_tok = load_causal_lm(
        sender_id,
        dtype=torch.bfloat16,
        load_in_4bit=bool(cfg["models"].get("load_in_4bit_sender", False)),
    )
    receiver_model, receiver_tok = load_causal_lm(receiver_id, dtype=torch.bfloat16)
    sender_model.eval()
    receiver_model.eval()
    check_vram_guard(float(cfg["vram_limit_gb"]), context="dual_baseline")

    nl_subset = eval_ex[: min(len(eval_ex), 120)]
    res_nocomm = eval_nl_tier(sender_model, sender_tok, receiver_model, receiver_tok, nl_subset, "no_comm")
    res_nl = eval_nl_tier(sender_model, sender_tok, receiver_model, receiver_tok, nl_subset, "nl_standard")
    res_short = eval_nl_tier(
        sender_model, sender_tok, receiver_model, receiver_tok, nl_subset, "shorthand", max_new_tokens_sender=20
    )
    en_nl = eval_nl_tier(
        sender_model, sender_tok, receiver_model, receiver_tok, [e for e in nl_subset if e.lang == "en"], "nl_standard"
    )
    ko_nl = eval_nl_tier(
        sender_model, sender_tok, receiver_model, receiver_tok, [e for e in nl_subset if e.lang == "ko"], "nl_standard"
    )

    print(f"[Baseline 0] no_comm acc={res_nocomm['accuracy']:.3f}")
    print(f"[Tier 0 NL ] acc={res_nl['accuracy']:.3f} | EN={en_nl['accuracy']:.3f} KO={ko_nl['accuracy']:.3f} | utf8_bits={res_nl['avg_utf8_bits']:.1f} | lat={res_nl['avg_latency_ms']:.1f}ms")
    print(f"[Tier 1 Sh ] acc={res_short['accuracy']:.3f} | utf8_bits={res_short['avg_utf8_bits']:.1f} | lat={res_short['avg_latency_ms']:.1f}ms")

    del sender_model, receiver_model
    clear_cuda_cache()

    baseline_nl_bits = max(1.0, float(res_nl["avg_utf8_bits"]))

    if task_name == "asymmetric_multihop":
        runs_spec: list[tuple[str, CodecMode, int, ResidualDType, bool]] = [
            ("tier3_fsq_only_m4", "fsq_only", 4, "none", False),
            ("tier4_ailang_m4_int8", "ailang", 4, "int8", False),
            ("tier4_ailang_m8_int8", "ailang", 8, "int8", False),
        ]
    elif mode_arg == "quick":
        runs_spec = [
            ("tier2_raw_mse_m4", "raw_mse", 4, "bf16", False),
            ("tier3_fsq_only_m4", "fsq_only", 4, "none", False),
            ("tier4_ailang_m4_int8", "ailang", 4, "int8", True),
        ]
    else:
        runs_spec = [
            ("tier2_raw_mse_m4", "raw_mse", 4, "bf16", False),
            ("tier3_fsq_only_m2", "fsq_only", 2, "none", False),
            ("tier3_fsq_only_m4", "fsq_only", 4, "none", False),
            ("tier4_ailang_m4_int4", "ailang", 4, "int4", False),
            ("tier4_ailang_m4_int8", "ailang", 4, "int8", True),
            ("tier4_ailang_m8_int8", "ailang", 8, "int8", False),
        ]

    neural_results: list[dict[str, Any]] = []
    out: dict[str, Any] = {
        "task": task_name,
        "train_samples": len(train_ex),
        "eval_samples": len(eval_ex),
        "baselines": {
            "no_comm": res_nocomm,
            "nl_standard": res_nl,
            "nl_en": en_nl,
            "nl_ko": ko_nl,
            "shorthand": res_short,
        },
        "neural_tiers": neural_results,
    }

    def _flush_ckpt() -> None:
        if ckpt_path is None or ckpt_payload is None:
            return
        if ckpt_key is None:
            ckpt_payload.update(out)
        else:
            ckpt_payload[ckpt_key] = out
        _save_checkpoint(ckpt_path, ckpt_payload)

    _flush_ckpt()

    for label, mode, m_pkt, r_dtype, do_interp in runs_spec:
        print(f"\n--- Running {label} (mode={mode}, M={m_pkt}, dtype={r_dtype}) ---")
        suite_t_cfg = dict(t_cfg)
        if task_name == "asymmetric_multihop":
            suite_t_cfg["epochs"] = min(7, int(t_cfg["epochs"]))
        r = train_and_eval_neural_tier(
            label=label,
            mode=mode,
            num_packets=m_pkt,
            residual_dtype=r_dtype,
            sender_base_id=sender_id,
            receiver_base_id=receiver_id,
            train_examples=train_ex,
            eval_examples=eval_ex,
            baseline_nl_bits=baseline_nl_bits,
            cfg=cfg,
            train_cfg=suite_t_cfg,
            seed=seed,
            eval_interpreter=do_interp,
        )
        print(
            f"  acc={r['accuracy']:.3f} | bits={r['info_metrics']['bits_per_transmission']:.1f} "
            f"| dZero={r['causal_audit']['delta_zero']:+.3f} "
            f"| eRank={r['info_metrics']['effective_rank']:.1f} "
            f"| TopSim={r['info_metrics']['topographic_similarity']:.3f} "
            f"| breakdown={r.get('breakdown', {})} "
            f"| VRAM={r['peak_vram_gb']:.2f}GB"
        )
        if r.get("interpreter") is not None:
            print(
                f"  [Glass-Box Interpreter] F1={r['interpreter']['token_f1']:.3f} | "
                f"AnsRecovery={r['interpreter']['answer_recovery_rate']:.3f}"
            )
        neural_results.append(r)
        _flush_ckpt()

    cross_res = None
    if run_cross_arch:
        print(f"\n--- Cross-Architecture Bridge: {cross_sender_id} -> {receiver_id} ---")
        cross_cfg = dict(cfg)
        cross_cfg["models"] = dict(cfg["models"])
        cross_cfg["models"]["load_in_4bit_sender"] = False  # MiniCPM5-1B fits cleanly in BF16
        cross_t_cfg = dict(t_cfg)
        cross_t_cfg["epochs"] = min(8, int(t_cfg["epochs"]))
        cross_res = train_and_eval_neural_tier(
            label="cross_arch_minicpm5_to_qwen35",
            mode="ailang",
            num_packets=4,
            residual_dtype="int8",
            sender_base_id=cross_sender_id,
            receiver_base_id=receiver_id,
            train_examples=train_ex,
            eval_examples=eval_ex,
            baseline_nl_bits=baseline_nl_bits,
            cfg=cross_cfg,
            train_cfg=cross_t_cfg,
            seed=seed,
            eval_interpreter=False,
        )
        print(
            f"  cross_acc={cross_res['accuracy']:.3f} | dZero={cross_res['causal_audit']['delta_zero']:+.3f} "
            f"| eRank={cross_res['info_metrics']['effective_rank']:.1f} | breakdown={cross_res.get('breakdown', {})}"
        )
        out["cross_architecture"] = cross_res
        _flush_ckpt()

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: AI-Lang 5-Tier Spectrum Benchmark")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--task", choices=["scenario", "multihop", "both"], default="scenario")
    parser.add_argument("--config", type=str, default="configs/exp1_spectrum.yaml")
    parser.add_argument("--output", type=str, default="results/phase1_spectrum.json")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    t_cfg = cfg["training"][args.mode]
    seed = int(cfg["seed"])
    seed_everything(seed)

    payload: dict[str, Any] = {
        "mode": args.mode,
        "sender_model": cfg["models"]["sender"],
        "receiver_model": cfg["models"]["receiver"],
        "cross_sender_model": cfg["models"]["cross_sender_alt"],
    }

    out_path = Path(args.output)
    if args.task in ("scenario", "both"):
        tr_sc = build_structured_scenario_dataset(int(t_cfg["train_samples"]), seed=seed, bilingual=True, split_tag="train")
        ev_sc = build_structured_scenario_dataset(int(t_cfg["eval_samples"]), seed=seed + 9999, bilingual=True, split_tag="eval")
        sc_res = run_benchmark_suite(
            "structured_scenario",
            tr_sc,
            ev_sc,
            cfg,
            t_cfg,
            args.mode,
            run_cross_arch=(args.mode == "full"),
            ckpt_path=out_path,
            ckpt_payload=payload,
            ckpt_key=None,
        )
        payload.update(sc_res)

    if args.task in ("multihop", "both"):
        n_tr_mh = min(600, int(t_cfg["train_samples"]))
        n_ev_mh = min(120, int(t_cfg["eval_samples"]))
        tr_mh = build_asymmetric_multihop_dataset(n_tr_mh, seed=seed + 100, bilingual=True, split_tag="mh_tr")
        ev_mh = build_asymmetric_multihop_dataset(n_ev_mh, seed=seed + 10100, bilingual=True, split_tag="mh_ev")
        mh_res = run_benchmark_suite(
            "asymmetric_multihop",
            tr_mh,
            ev_mh,
            cfg,
            t_cfg,
            args.mode,
            run_cross_arch=False,
            ckpt_path=out_path,
            ckpt_payload=payload,
            ckpt_key="multihop_shannon_boundary",
        )
        payload["multihop_shannon_boundary"] = mh_res

    _save_checkpoint(out_path, payload)
    print(f"\nSaved Phase 1 results to {out_path}")


if __name__ == "__main__":
    main()
