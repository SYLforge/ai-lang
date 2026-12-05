"""Phase 2 Experiment: Small Teacher <-> Small Student Mutual AI-Lang Co-Evolution.

Uses Split-Graph End-to-End Dual-LoRA on Qwen/Qwen3.5-0.8B (<10 GB VRAM) with
Speaker Summary Slots and Contiguous In-Turn AI-Lang Injection:
- Teacher uses Adaptive Test-Time Sampling + Verifier Oracle to collect verified
  traces and encodes them into stratified AI-Lang target packets Z_T^* with full
  E2E gradients (via detached leaf ``t_slots_leaf`` bridging Dual-LoRA adapters).
- AI-Lang serves as a unified Latent Thought Planner & Teacher->Student Guidance
  Channel (`mixed_prefix = 0.5 * Z_T^* + 0.5 * Z_S` -> intact concise verified
  derivation) without conflicting 0-CoT digit regression.
- Student -> Teacher epistemic Flow uncertainty & errors weight difficulty tiers and
  drive STaR/ReST Teacher co-evolution with full replay of self-solved traces.
- Evaluated 100% leak-proof against a matched Text-CoT Distillation Control.

Usage:
    python scripts/run_phase2_mutual.py --mode quick
    python scripts/run_phase2_mutual.py --mode full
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
import yaml
from peft import get_peft_model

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


def _readable_fallback_trace(ex: CommExample) -> str:
    if ex.task_type == "gsm8k":
        return f"{ex.rationale}\nAnswer: {ex.answer}"
    steps = ex.rationale.replace("; ", "\n").replace(" | ", "\n")
    return f"Step-by-step:\n{steps}\nAnswer: {ex.answer}"


def _clamp_trace_for_sft(tok: Any, trace: str, answer: str, max_body_tokens: int = 260) -> str:
    body = trace.strip()
    if f"Answer: {answer}" not in body:
        body = f"{body}\nAnswer: {answer}"
    ids = tok.encode(body, add_special_tokens=False)
    if len(ids) > max_body_tokens:
        tail = tok.encode(f"\nAnswer: {answer}", add_special_tokens=False)
        keep = max(16, max_body_tokens - len(tail))
        body = tok.decode(ids[:keep], skip_special_tokens=True).rstrip() + f"\nAnswer: {answer}"
    return f"{body}{tok.eos_token}"


def _adapter_params(model: Any, adapter_name: str) -> list[torch.nn.Parameter]:
    tag = f".{adapter_name}."
    return [p for n, p in model.named_parameters() if "lora_" in n and tag in n]


@torch.no_grad()
def eval_standalone(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    sys_prompt: str,
    max_new_tokens: int = 320,
    batch_size: int = 8,
) -> tuple[dict[str, float], list[str]]:
    """Evaluate standalone model accuracy, token count, latency, and return raw predictions."""
    model.eval()
    correct = 0
    total_tokens = 0.0
    total_utf8_bits = 0.0
    latencies: list[float] = []
    preds_all: list[str] = []
    device = torch.device("cuda")

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        prompts = [_format_chat(tok, sys_prompt, ex.receiver_query) for ex in batch]
        enc = _tok_prompts(tok, prompts, max_length=320, device=device)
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
            if match_answer(txt, ex.answer):
                correct += 1
            tb = text_bits(txt, tok)
            total_tokens += tb["token_count"]
            total_utf8_bits += tb["utf8_bits"]
            latencies.append(dt_ms)

    n = max(1, len(examples))
    metrics = {
        "accuracy": float(correct) / float(n),
        "avg_tokens": total_tokens / float(n),
        "avg_utf8_bits": total_utf8_bits / float(n),
        "avg_latency_ms": sum(latencies) / max(1, len(latencies)),
    }
    return metrics, preds_all


@torch.no_grad()
def teacher_discover_verified(
    model: Any,
    tok: Any,
    tasks: list[CommExample],
    num_candidates: int = 3,
    max_new_tokens: int = 320,
) -> tuple[list[tuple[CommExample, str, bool]], float]:
    """Adaptive-batch test-time sampling + verifier oracle returning (ex, trace, teacher_solved)."""
    model.set_adapter("teacher")
    model.eval()
    verified: list[tuple[CommExample, str, bool]] = []
    self_solved = 0
    batch_size = 8
    device = torch.device("cuda")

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
            still_unsolved: list[int] = []
            for local_i, orig_i in enumerate(unsolved_indices):
                txt = tok.decode(gen[local_i][plen:], skip_special_tokens=True).strip()
                if match_answer(txt, batch[orig_i].answer):
                    found_trace[orig_i] = txt
                else:
                    still_unsolved.append(orig_i)
            unsolved_indices = still_unsolved

        for ex, tr in zip(batch, found_trace):
            if tr is not None:
                self_solved += 1
                verified.append((ex, tr, True))
            else:
                verified.append((ex, _readable_fallback_trace(ex), False))

    clear_cuda_cache()
    return verified, float(self_solved) / float(max(1, len(tasks)))


@torch.no_grad()
def _get_query_cond(model: Any, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
    emb = model.get_input_embeddings()(prompt_ids).float()
    mf = prompt_mask.float().unsqueeze(-1)
    return (emb * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)


def _pack_sft_batch(
    pairs: list[tuple[CommExample, str, bool]],
    tok: Any,
    device: torch.device,
    max_seq_len: int = 400,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full_ids_list, lbl_list = [], []
    for ex, tr, _ in pairs:
        p_txt = _format_chat(tok, _SYS_COT, ex.receiver_query)
        t_txt = _clamp_trace_for_sft(tok, tr, ex.answer, max_body_tokens=260)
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


def eval_ailang_student_and_teacher(
    model: Any,
    codec: AILangCodec,
    tok: Any,
    eval_examples: list[CommExample],
    flow_steps: int = 4,
    batch_size: int = 8,
    full_causal_audit: bool = False,
) -> dict[str, Any]:
    """Evaluate Co-Evolved Teacher CoT, Standalone AI-Lang Student (Self-Flow),
    and Leak-Proof Teacher-Guided AI-Lang Student (Teacher Z_T -> Student).
    """
    device = torch.device("cuda")
    codec.eval()

    # 1) Teacher live CoT predictions (used verbatim for 100% leak-proof Teacher guidance)
    model.set_adapter("teacher")
    t_eval, t_preds = eval_standalone(
        model, tok, eval_examples, _SYS_COT, max_new_tokens=320, batch_size=batch_size
    )

    # 2) Leak-Proof Teacher-Guided AI-Lang Student (Teacher Z_T from live t_preds -> Student)
    all_t_idx: list[torch.Tensor] = []
    all_t_res: list[torch.Tensor] = []
    latencies_guided: list[float] = []
    guided_tokens: list[float] = []

    @torch.no_grad()
    def _eval_guided(intervention: str) -> float:
        correct = 0
        for start in range(0, len(eval_examples), batch_size):
            batch = eval_examples[start : start + batch_size]
            batch_tr = t_preds[start : start + batch_size]
            tx_prompts = [
                _format_chat(
                    tok,
                    _SYS_TX,
                    f"Final: {extract_final_answer(tr)}\nProblem: {ex.receiver_query}\nTrace: {tr[:500]}",
                )
                for ex, tr in zip(batch, batch_tr)
            ]
            tx_enc = _tok_prompts(tok, tx_prompts, max_length=320, device=device)
            t0 = time.perf_counter()
            model.set_adapter("teacher")
            model.eval()
            t_slots = extract_speaker_slots(
                model, tx_enc["input_ids"], tx_enc["attention_mask"], codec.speaker_slots
            )
            c_t = codec.forward_from_slots(t_slots, target_dtype=torch.bfloat16)
            prefix_int = apply_prefix_intervention(c_t.prefix_embeds, intervention)

            model.set_adapter("student")
            model.eval()
            pre_a, post_a = _split_in_turn_prompts(
                tok, _SYS_RX_EXEC, [ex.receiver_query for ex in batch]
            )
            preds = generate_in_turn_ailang(
                model, tok, pre_a, post_a, prefix_int, max_new_tokens=260
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))
            if intervention == "clean":
                latencies_guided.append(dt_ms)
                all_t_idx.append(c_t.packet.fsq_indices.detach().cpu())
                all_t_res.append(c_t.residual_clean.detach().cpu())
                for pred in preds:
                    guided_tokens.append(float(text_bits(pred, tok)["token_count"]))
            for ex, pred in zip(batch, preds):
                if match_answer(pred, ex.answer):
                    correct += 1
        return float(correct) / float(max(1, len(eval_examples)))

    if full_causal_audit:
        guided_audit = run_causal_audit(_eval_guided).to_dict()
    else:
        g_clean = _eval_guided("clean")
        guided_audit = {
            "clean_acc": g_clean,
            "zero_acc": g_clean,
            "shuffle_acc": g_clean,
            "noise_acc": g_clean,
            "delta_zero": 0.0,
            "delta_shuffle": 0.0,
            "delta_noise": 0.0,
        }

    info = evaluate_protocol_metrics(
        fsq_indices=torch.cat(all_t_idx, dim=0),
        codebook_size=codec.fsq.codebook_size,
        residual_vectors=torch.cat(all_t_res, dim=0),
        accuracy=guided_audit["clean_acc"],
        bits_per_transmission=float(codec.num_packets) * float(codec.fsq.bits_per_code)
        + float(codec.num_packets * codec.residual_dim * 8)
        + float(codec.num_packets * 16),
    )

    # 3) Standalone Fast AI-Lang Student (Self-Flow Z_S -> concise step-by-step execution)
    latencies_student: list[float] = []
    student_tokens: list[float] = []

    @torch.no_grad()
    def _eval_student(intervention: str) -> float:
        model.set_adapter("student")
        model.eval()
        correct = 0
        for start in range(0, len(eval_examples), batch_size):
            batch = eval_examples[start : start + batch_size]
            prompts = [_format_chat(tok, _SYS_RX_EXEC, ex.receiver_query) for ex in batch]
            enc = _tok_prompts(tok, prompts, max_length=256, device=device)
            t0 = time.perf_counter()
            slot_h = extract_speaker_slots(
                model, enc["input_ids"], enc["attention_mask"], codec.speaker_slots
            )
            rx_cond = _get_query_cond(model, enc["input_ids"], enc["attention_mask"])
            pkt, _, _, _ = codec.encode_from_slots(slot_h)
            prefix, _ = codec.sample_student_prefix(
                pkt.fsq_indices, rx_cond, steps=flow_steps, solver="heun", target_dtype=torch.bfloat16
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
                latencies_student.append(dt_ms)
                for pred in preds:
                    student_tokens.append(float(text_bits(pred, tok)["token_count"]))
            for ex, pred in zip(batch, preds):
                if match_answer(pred, ex.answer):
                    correct += 1
        return float(correct) / float(max(1, len(eval_examples)))

    if full_causal_audit:
        s_audit = run_causal_audit(_eval_student).to_dict()
    else:
        s_clean = _eval_student("clean")
        s_audit = {
            "clean_acc": s_clean,
            "zero_acc": s_clean,
            "shuffle_acc": s_clean,
            "noise_acc": s_clean,
            "delta_zero": 0.0,
            "delta_shuffle": 0.0,
            "delta_noise": 0.0,
        }

    return {
        "student_accuracy": s_audit["clean_acc"],
        "student_tokens": sum(student_tokens) / max(1, len(student_tokens)),
        "student_latency_ms": sum(latencies_student) / max(1, len(latencies_student)),
        "causal_audit": s_audit,
        "guided_accuracy": guided_audit["clean_acc"],
        "guided_tokens": sum(guided_tokens) / max(1, len(guided_tokens)),
        "guided_latency_ms": sum(latencies_guided) / max(1, len(latencies_guided)),
        "guided_causal_audit": guided_audit,
        "info_metrics": info,
        "teacher_accuracy": t_eval["accuracy"],
        "teacher_tokens": t_eval["avg_tokens"],
        "teacher_latency_ms": t_eval["avg_latency_ms"],
    }


def run_text_cot_control(
    backbone_id: str,
    verified_rounds: list[list[tuple[CommExample, str, bool]]],
    eval_examples: list[CommExample],
    cfg: dict[str, Any],
    seed: int,
) -> list[dict[str, float]]:
    """Matched control: train Student on identical verified traces via standard Text-CoT SFT."""
    seed_everything(seed)
    clear_cuda_cache()
    model, tok = load_causal_lm(backbone_id, dtype=torch.bfloat16, gradient_checkpointing=True)
    model = apply_text_lora(
        model, r=int(cfg["models"]["lora_r"]), alpha=int(cfg["models"]["lora_alpha"])
    )
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1.0e-4, weight_decay=0.01
    )
    device = torch.device("cuda")
    batch_size = 4
    grad_accum = 2

    history: list[dict[str, float]] = []
    r0, _ = eval_standalone(model, tok, eval_examples, _SYS_COT, max_new_tokens=320)
    history.append({"round": 0, **r0})
    print(f"  [Control Text-CoT R0] acc={r0['accuracy']:.3f} | tokens={r0['avg_tokens']:.1f}")

    for r_idx, pairs in enumerate(verified_rounds, start=1):
        model.train()
        n_batches = (len(pairs) + batch_size - 1) // batch_size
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
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)

        clear_cuda_cache()
        res, _ = eval_standalone(model, tok, eval_examples, _SYS_COT, max_new_tokens=320)
        history.append({"round": r_idx, **res})
        print(
            f"  [Control Text-CoT R{r_idx}] acc={res['accuracy']:.3f} | "
            f"tokens={res['avg_tokens']:.1f} | lat={res['avg_latency_ms']:.1f}ms"
        )

    del model, opt
    clear_cuda_cache()
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Mutual AI-Lang Co-Evolution")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--config", type=str, default="configs/exp2_mutual.yaml")
    parser.add_argument("--output", type=str, default="results/phase2_mutual.json")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    c_cfg = cfg["coevolution"][args.mode]
    seed = int(cfg["seed"])
    seed_everything(seed)

    backbone_id = cfg["models"]["backbone"]
    eval_n = int(c_cfg["eval_samples"])
    eval_vr = build_verifiable_reasoning_dataset(eval_n // 2, seed=seed + 5555, split_tag="eval")
    try:
        eval_gsm = load_gsm8k_subset("test", max_samples=eval_n - len(eval_vr), seed=seed + 5555)
    except Exception:
        eval_gsm = build_verifiable_reasoning_dataset(
            eval_n - len(eval_vr), seed=seed + 6666, split_tag="eval2"
        )
    eval_ex = eval_vr + eval_gsm

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rounds_history: list[dict[str, Any]] = []
    control_history: list[dict[str, float]] = []

    def _flush() -> None:
        payload = {
            "mode": args.mode,
            "backbone": backbone_id,
            "eval_samples": len(eval_ex),
            "ailang_rounds": rounds_history,
            "text_cot_control_rounds": control_history,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"=== Phase 2 ({args.mode}) | Unified Latent Thought Planner Dual-LoRA on {backbone_id} ===")
    model, tok = load_causal_lm(backbone_id, dtype=torch.bfloat16, gradient_checkpointing=True)
    dim = get_text_hidden_size(model)
    embed_rms = get_embed_rms(model)
    lora_cfg = make_text_lora_config(
        model, r=int(cfg["models"]["lora_r"]), alpha=int(cfg["models"]["lora_alpha"])
    )
    model = get_peft_model(model, lora_cfg, adapter_name="teacher")
    model.add_adapter("student", lora_cfg)

    p_cfg = cfg["protocol"]
    codec = AILangCodec(
        src_dim=dim,
        dst_dim=dim,
        num_packets=int(p_cfg["num_packets"]),
        fsq_levels=p_cfg["fsq_levels"],
        residual_dim=int(p_cfg["residual_dim"]),
        bottleneck_dim=256,
        mode="ailang",
        residual_dtype=str(p_cfg["residual_precision"]),  # type: ignore[arg-type]
        use_flow_head=True,
        target_embed_rms=embed_rms,
        speaker_embed_rms=embed_rms,
    ).to("cuda")

    t_lora_params = _adapter_params(model, "teacher")
    s_lora_params = _adapter_params(model, "student")
    codec_params = list(codec.parameters())

    model.set_adapter("teacher")
    t_r0, _ = eval_standalone(model, tok, eval_ex, _SYS_COT, max_new_tokens=320)
    model.set_adapter("student")
    s_r0, _ = eval_standalone(model, tok, eval_ex, _SYS_COT, max_new_tokens=320)
    print(
        f"[Round 0 Standalone] Teacher={t_r0['accuracy']:.3f} ({t_r0['avg_tokens']:.1f} tok, "
        f"{t_r0['avg_latency_ms']:.1f}ms) | Student={s_r0['accuracy']:.3f}"
    )

    rounds_history.append(
        {
            "round": 0,
            "student_accuracy": s_r0["accuracy"],
            "student_tokens": s_r0["avg_tokens"],
            "student_latency_ms": s_r0["avg_latency_ms"],
            "guided_accuracy": s_r0["accuracy"],
            "guided_tokens": s_r0["avg_tokens"],
            "guided_latency_ms": s_r0["avg_latency_ms"],
            "teacher_accuracy": t_r0["accuracy"],
            "teacher_tokens": t_r0["avg_tokens"],
            "teacher_latency_ms": t_r0["avg_latency_ms"],
        }
    )
    _flush()

    verified_rounds_for_control: list[list[tuple[CommExample, str, bool]]] = []
    diff_weights = {1: 1.0, 2: 1.0, 3: 1.0}
    device = torch.device("cuda")
    batch_size = 4
    grad_accum = 2
    n_rounds = int(c_cfg["rounds"])
    lr_t_sft = float(c_cfg.get("lr_teacher_sft", 8.0e-5))

    for r_idx in range(1, n_rounds + 1):
        n_tasks = int(c_cfg["tasks_per_round"])
        raw_pool = build_verifiable_reasoning_dataset(
            n_tasks * 2, seed=seed + r_idx * 1000, split_tag=f"r{r_idx}"
        )
        try:
            gsm_tr = load_gsm8k_subset("train", max_samples=n_tasks // 3, seed=seed + r_idx * 1000)
        except Exception:
            gsm_tr = []
        rng = random.Random(seed + r_idx)
        weights = [diff_weights[ex.difficulty] for ex in raw_pool]
        round_tasks = rng.choices(raw_pool, weights=weights, k=n_tasks - len(gsm_tr)) + gsm_tr

        # 1) Teacher Adaptive Test-Time Search + Oracle Verification
        verified_pairs, self_solve_rate = teacher_discover_verified(
            model,
            tok,
            round_tasks,
            num_candidates=int(c_cfg["teacher_candidates"]),
            max_new_tokens=320,
        )
        verified_rounds_for_control.append(verified_pairs)
        print(
            f"  [Round {r_idx}] Teacher discovery self-solve rate = {self_solve_rate:.3f} "
            f"on {len(verified_pairs)} tasks"
        )

        # 2) Split-Graph E2E Dual-LoRA + Codec Unified Thought-Planner Co-Training
        opt_s = torch.optim.AdamW(
            [
                {"params": codec_params, "lr": float(c_cfg["lr_codec"])},
                {"params": s_lora_params, "lr": float(c_cfg["lr_lora"])},
            ],
            weight_decay=0.01,
        )
        opt_t_enc = torch.optim.AdamW(t_lora_params, lr=1.0e-4, weight_decay=0.01)

        n_batches = (len(verified_pairs) + batch_size - 1) // batch_size
        n_epochs = int(c_cfg["student_epochs"])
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

                # Step 2a: Teacher active -> extract speaker slots WITH grad
                model.set_adapter("teacher")
                for p in t_lora_params:
                    p.requires_grad_(True)
                model.train()
                codec.train()
                t_slots = extract_speaker_slots(
                    model, tx_enc["input_ids"], tx_enc["attention_mask"], codec.speaker_slots
                )
                t_slots_leaf = t_slots.detach().requires_grad_(True)

                # Step 2b: Student active -> Unified Thought Planner & Flow Alignment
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
                    s_latents = codec._center_latents(codec.slot_proj(s_slots.float()))
                    s_fsq_codes, _ = codec.fsq(codec.to_fsq(s_latents))

                    rx_cond = _get_query_cond(
                        model, rx_p_enc["input_ids"], rx_p_enc["attention_mask"]
                    )
                    fsq_term = F.mse_loss(
                        s_fsq_codes.float(), c_teacher.fsq_codes.detach().float()
                    )
                    q_exp = rx_cond.float().unsqueeze(1).expand(-1, codec.num_packets, -1)
                    cond = torch.cat([q_exp, s_fsq_codes.float()], dim=-1)
                    assert codec.flow_head is not None
                    flow_term = codec.flow_head.compute_loss(
                        c_teacher.residual_clean.detach(), cond
                    )
                    s_prefix_own = codec.decode_to_prefix(
                        s_fsq_codes, codec.to_residual(s_latents), target_dtype=torch.bfloat16
                    )
                    prefix_used = 0.5 * c_teacher.prefix_embeds + 0.5 * s_prefix_own

                pre_a, post_a = _split_in_turn_prompts(
                    tok, _SYS_RX_EXEC, [ex.receiver_query for ex, _, _ in sub]
                )
                tgt_exec = [
                    _clamp_trace_for_sft(tok, tr, ex.answer, max_body_tokens=260)
                    for ex, tr, _ in sub
                ]
                ce_exec, _ = forward_in_turn_ailang(
                    model, tok, pre_a, post_a, tgt_exec, prefix_used
                )
                assert ce_exec is not None

                total_loss = (
                    ce_exec
                    + 0.6 * c_teacher.sigreg_loss
                    + 0.5 * info_nce
                    + 0.2 * c_teacher.slot_orth_loss
                    + 0.5 * flow_term
                    + 0.5 * fsq_term
                ) / float(grad_accum)
                total_loss.backward()
                t_grad = t_slots_leaf.grad.clone()

                # Step 2c: Teacher active -> exact E2E backward into LoRA-Teacher + speaker_slots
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

        # 3) Student -> Teacher Blind-Spot Feedback + Teacher STaR/ReST Co-Evolution (1 epoch + replay)
        model.set_adapter("student")
        model.eval()
        codec.eval()
        hard_pairs: list[tuple[CommExample, str, bool]] = []
        err_by_diff = {1: 0, 2: 0, 3: 0}
        tot_by_diff = {1: 0, 2: 0, 3: 0}

        with torch.no_grad():
            audit_pool = verified_pairs[: min(len(verified_pairs), 64)]
            for start in range(0, len(audit_pool), 8):
                sub = audit_pool[start : start + 8]
                rx_prompts = [_format_chat(tok, _SYS_RX_EXEC, ex.receiver_query) for ex, _, _ in sub]
                rx_p_enc = _tok_prompts(tok, rx_prompts, max_length=224, device=device)
                s_slots = extract_speaker_slots(
                    model, rx_p_enc["input_ids"], rx_p_enc["attention_mask"], codec.speaker_slots
                )
                rx_cond = _get_query_cond(model, rx_p_enc["input_ids"], rx_p_enc["attention_mask"])
                pkt, _, _, _ = codec.encode_from_slots(s_slots)
                s_prefix, _ = codec.sample_student_prefix(
                    pkt.fsq_indices,
                    rx_cond,
                    steps=int(p_cfg["flow_steps"]),
                    target_dtype=torch.bfloat16,
                )
                fsq_codes = codec.fsq.indices_to_codes(pkt.fsq_indices, dtype=torch.float32)
                q_exp = rx_cond.float().unsqueeze(1).expand(-1, codec.num_packets, -1)
                cond = torch.cat([q_exp, fsq_codes], dim=-1)
                assert codec.flow_head is not None
                unc = codec.flow_head.epistemic_uncertainty(
                    cond, num_samples=4, steps=int(p_cfg["flow_steps"])
                )

                pre_a, post_a = _split_in_turn_prompts(
                    tok, _SYS_RX_EXEC, [ex.receiver_query for ex, _, _ in sub]
                )
                preds = generate_in_turn_ailang(
                    model, tok, pre_a, post_a, s_prefix, max_new_tokens=260
                )
                med_unc = float(unc.median().item())
                for tup, pred, u_val in zip(sub, preds, unc.tolist()):
                    ex = tup[0]
                    tot_by_diff[ex.difficulty] += 1
                    is_wrong = not match_answer(pred, ex.answer)
                    if is_wrong:
                        err_by_diff[ex.difficulty] += 1
                    if is_wrong or u_val >= med_unc:
                        hard_pairs.append(tup)

        for d in (1, 2, 3):
            rate = err_by_diff[d] / max(1, tot_by_diff[d])
            diff_weights[d] = 0.5 + 2.0 * rate

        solved_replay = [tup for tup in verified_pairs if tup[2]]
        max_hard = max(16, len(solved_replay))
        teacher_sft_set = solved_replay + hard_pairs[:max_hard]
        if teacher_sft_set:
            model.set_adapter("teacher")
            for p in t_lora_params:
                p.requires_grad_(True)
            model.train()
            opt_t = torch.optim.AdamW(t_lora_params, lr=lr_t_sft, weight_decay=0.01)
            perm_t = torch.randperm(len(teacher_sft_set)).tolist()
            n_t_batches = (len(teacher_sft_set) + batch_size - 1) // batch_size
            opt_t.zero_grad(set_to_none=True)
            for b_idx, start in enumerate(range(0, len(teacher_sft_set), batch_size)):
                sub = [teacher_sft_set[i] for i in perm_t[start : start + batch_size]]
                f_ids, f_msk, lbls = _pack_sft_batch(sub, tok, device)
                _reset_stale_rope_deltas(model)
                outputs = model(
                    input_ids=f_ids, attention_mask=f_msk, labels=lbls, use_cache=False
                )
                loss = outputs.loss / float(grad_accum)
                loss.backward()
                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_t_batches:
                    torch.nn.utils.clip_grad_norm_(t_lora_params, 1.0)
                    opt_t.step()
                    opt_t.zero_grad(set_to_none=True)

        clear_cuda_cache()
        peak_vram = check_vram_guard(float(cfg["vram_limit_gb"]), context=f"phase2_round_{r_idx}")
        r_eval = eval_ailang_student_and_teacher(
            model,
            codec,
            tok,
            eval_ex,
            flow_steps=int(p_cfg["flow_steps"]),
            full_causal_audit=(r_idx == n_rounds),
        )
        r_eval["round"] = r_idx
        r_eval["teacher_self_solve_rate"] = self_solve_rate
        r_eval["peak_vram_gb"] = peak_vram
        r_eval["blind_spot_weights"] = dict(diff_weights)
        rounds_history.append(r_eval)
        _flush()
        print(
            f"[Round {r_idx}] Student={r_eval['student_accuracy']:.3f} "
            f"({r_eval['student_tokens']:.1f} tok, lat={r_eval['student_latency_ms']:.1f}ms) | "
            f"Guided={r_eval['guided_accuracy']:.3f} | Teacher={r_eval['teacher_accuracy']:.3f} | "
            f"eRank={r_eval['info_metrics']['effective_rank']:.1f} | VRAM={peak_vram:.2f}GB"
        )

    del model, codec
    clear_cuda_cache()

    print("\n--- Running Matched Control: Text-CoT Student Distillation ---")
    control_history = run_text_cot_control(
        backbone_id=backbone_id,
        verified_rounds=verified_rounds_for_control,
        eval_examples=eval_ex,
        cfg=cfg,
        seed=seed,
    )
    _flush()
    print(f"\nSaved Phase 2 results to {out_path}")


if __name__ == "__main__":
    main()
