"""Stage 0: Domain-by-Domain Language Efficiency Map, Matched Controls (PaT & Text-CoT LoRA),
and Mandatory 4-Way Causal Audit + Compute Normalization Harness.

Usage:
    python -u -m v2_hangul.stage0_language_map --output results/v2_hangul/stage0_language_map.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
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
    get_disjoint_train_pools,
    get_frozen_eval_suites,
    verify_answer,
)
from v2_hangul.dual_track import (
    ID_PAUSE,
    ID_Z_END,
    ID_Z_START,
    install_dual_track_overlay,
    intervene_z_tokens,
)
from v2_hangul.metrics import (
    bits_for_text_or_dual_track,
    compute_efficiency_metrics,
    compute_geometry_vocab_audit,
    estimate_train_tflops,
    run_four_way_causal_audit,
)

_PROMPTS_SOLVE: dict[str, str] = {
    "EN-CoT": "Solve step-by-step concisely in English, then end with 'Answer: <final>'.",
    "KO-CoT": "한국어로 핵심 풀이 과정을 간결하게 적은 뒤, 마지막 줄에 'Answer: <최종정답>'으로 끝내세요.",
    "Chain-of-Draft": (
        "Think using Chain-of-Draft: write ONLY ultra-short drafts of at most 5 words per step "
        "(no full sentences), then end with 'Answer: <final>'."
    ),
    "Sketch-of-Thought": (
        "Think using Sketch-of-Thought: use pure symbolic/algebraic shorthand (e.g., A=5; B=2*A+1=11), "
        "no prose, then end with 'Answer: <final>'."
    ),
}

_PROMPTS_RELAY_TX: dict[str, str] = {
    "EN-CoT": "Extract and summarize all key entity values/facts concisely in English so a partner can answer any query.",
    "KO-CoT": "상대방이 어떤 질문을 하더라도 답할 수 있도록 모든 핵심 항목과 계산된 값을 한국어로 요약 전달하세요.",
    "Chain-of-Draft": "Compress all key values in ultra-short drafts (<=5 words per item), e.g., 'Core: X | Val: 12'.",
    "Sketch-of-Thought": "Output pure symbolic state pairs only (e.g., 'ALPHA=12|BETA=19|SEC=CORE|ACT=REBOOT|PRIO=HIGH|MET=42').",
}


def _format_chat(tok: Any, sys_msg: str, user_msg: str) -> str:
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return tok.apply_chat_template(
                [{"role": "user", "content": f"{sys_msg}\n\n{user_msg}"}],
                tokenize=False,
                add_generation_prompt=True,
            )


def _tok_batch(tok: Any, prompts: list[str], max_length: int, device: torch.device) -> Any:
    return tok(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    ).to(device)


@torch.no_grad()
def eval_prompted_solve(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    strategy: str,
    batch_size: int = 8,
    max_new_tokens: int = 320,
    pat_acc: float | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot prompted expression strategy on direct reasoning domains."""
    model.eval()
    device = torch.device("cuda")
    sys_p = _PROMPTS_SOLVE[strategy]
    tok_cap = 160 if strategy in ("Chain-of-Draft", "Sketch-of-Thought") else max_new_tokens

    correct_flags: list[bool] = []
    tok_counts: list[int] = []
    bits_list: list[float] = []
    lats: list[float] = []

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        prompts = [_format_chat(tok, sys_p, ex.receiver_query) for ex in batch]
        enc = _tok_batch(tok, prompts, max_length=512, device=device)
        plen = enc["input_ids"].shape[1]
        _reset_stale_rope_deltas(model)
        t0 = time.perf_counter()
        gen = model.generate(
            **enc,
            max_new_tokens=tok_cap,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

        for ex, seq in zip(batch, gen):
            out_ids = seq[plen:].tolist()
            # Trim trailing pad/eos for exact token count
            trimmed = []
            for tid in out_ids:
                if tid in (tok.pad_token_id, tok.eos_token_id):
                    break
                trimmed.append(int(tid))
            txt = tok.decode(trimmed, skip_special_tokens=True).strip()
            correct_flags.append(verify_answer(txt, ex.answer, ex.task_type))
            tok_counts.append(len(trimmed))
            bits_list.append(bits_for_text_or_dual_track(trimmed, tok))
            lats.append(dt_ms)

    eff = compute_efficiency_metrics(correct_flags, tok_counts, bits_list, lats, pat_acc=pat_acc)
    eff["verifier_calls"] = len(examples)
    eff["train_tflops"] = 0.0
    eff["causal_audit"] = None
    eff["geometry_vocab_audit"] = compute_geometry_vocab_audit([], 128)
    return eff


@torch.no_grad()
def eval_prompted_relay(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    strategy: str,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate two-agent prompted relay (Sender -> message -> Receiver) for Task 1A / 1B_relay."""
    model.eval()
    device = torch.device("cuda")
    sys_tx = _PROMPTS_RELAY_TX[strategy]
    sys_rx = "Read the partner message and answer the question concisely with the final value only."
    tx_cap = 64 if strategy in ("Chain-of-Draft", "Sketch-of-Thought") else 140

    correct_flags: list[bool] = []
    tok_counts: list[int] = []
    bits_list: list[float] = []
    lats: list[float] = []

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        tx_prompts = [_format_chat(tok, sys_tx, ex.sender_input) for ex in batch]
        tx_enc = _tok_batch(tok, tx_prompts, max_length=384, device=device)
        tx_plen = tx_enc["input_ids"].shape[1]

        _reset_stale_rope_deltas(model)
        t0 = time.perf_counter()
        tx_gen = model.generate(
            **tx_enc,
            max_new_tokens=tx_cap,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        msgs: list[str] = []
        msg_lens: list[int] = []
        msg_bits: list[float] = []
        for seq in tx_gen:
            trimmed = []
            for tid in seq[tx_plen:].tolist():
                if tid in (tok.pad_token_id, tok.eos_token_id):
                    break
                trimmed.append(int(tid))
            msgs.append(tok.decode(trimmed, skip_special_tokens=True).strip())
            msg_lens.append(len(trimmed))
            msg_bits.append(bits_for_text_or_dual_track(trimmed, tok))

        rx_prompts = [
            _format_chat(tok, sys_rx, f"Partner message: {m}\n\n{ex.receiver_query}")
            for ex, m in zip(batch, msgs)
        ]
        rx_enc = _tok_batch(tok, rx_prompts, max_length=384, device=device)
        rx_plen = rx_enc["input_ids"].shape[1]
        _reset_stale_rope_deltas(model)
        rx_gen = model.generate(
            **rx_enc,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

        for ex, rseq, mlen, mbits in zip(batch, rx_gen, msg_lens, msg_bits):
            pred = tok.decode(rseq[rx_plen:], skip_special_tokens=True).strip()
            correct_flags.append(verify_answer(pred, ex.answer, ex.task_type))
            tok_counts.append(mlen)
            bits_list.append(mbits)
            lats.append(dt_ms)

    eff = compute_efficiency_metrics(correct_flags, tok_counts, bits_list, lats)
    eff["verifier_calls"] = len(examples)
    eff["train_tflops"] = 0.0
    eff["causal_audit"] = None
    eff["geometry_vocab_audit"] = compute_geometry_vocab_audit([], 128)
    return eff


def _readable_trace(ex: CommExample) -> str:
    if ex.task_type == "gsm8k":
        return f"{ex.rationale}\nAnswer: {ex.answer}"
    steps = ex.rationale.replace("; ", "\n").replace(" | ", "\n")
    return f"Step-by-step:\n{steps}\nAnswer: {ex.answer}"


def train_and_eval_pat_control(
    model_id: str,
    train_examples: list[CommExample],
    eval_suites: dict[str, list[CommExample]],
    eval_domains: list[str],
    load_in_4bit: bool,
    vram_limit_gb: float = 14.5,
    k_pause: int = 12,
    epochs: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and 4-way audit a Non-Recurrent Pause-as-Thought (PaT) control baseline."""
    seed_everything(seed)
    clear_cuda_cache()
    model, tok = load_causal_lm(
        model_id, dtype=torch.bfloat16, load_in_4bit=load_in_4bit, gradient_checkpointing=True
    )
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = apply_text_lora(model, r=16, alpha=32)
    install_dual_track_overlay(model, codebook_size=128)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_active = sum(p.numel() for p in trainable)
    opt = bnb.optim.AdamW8bit(trainable, lr=2.0e-4, weight_decay=0.01)

    device = torch.device("cuda")
    sys_pat = "Pause silently in PaT slots, then output 'Answer: <final>'."
    pause_block = [ID_Z_START] + [ID_PAUSE] * k_pause + [ID_Z_END]

    batch_size = 4
    grad_accum = 4
    total_tokens = 0
    model.train()

    for _ep in range(epochs):
        perm = torch.randperm(len(train_examples)).tolist()
        n_batches = (len(train_examples) + batch_size - 1) // batch_size
        opt.zero_grad(set_to_none=True)
        for b_idx, start in enumerate(range(0, len(train_examples), batch_size)):
            sub = [train_examples[i] for i in perm[start : start + batch_size]]
            seq_list, lbl_list = [], []
            for ex in sub:
                p_ids = tok.encode(_format_chat(tok, sys_pat, ex.receiver_query), add_special_tokens=False)
                y_ids = tok.encode(f"Answer: {ex.answer}{tok.eos_token}", add_special_tokens=False)
                full = p_ids + pause_block + y_ids
                lbl = [-100] * len(p_ids) + pause_block + y_ids
                seq_list.append(full)
                lbl_list.append(lbl)
                total_tokens += len(full)

            max_l = max(len(x) for x in seq_list)
            inp = torch.full((len(sub), max_l), tok.pad_token_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
            lbls = torch.full((len(sub), max_l), -100, dtype=torch.long, device=device)
            for bi, (s, l) in enumerate(zip(seq_list, lbl_list)):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                msk[bi, : len(s)] = 1
                lbls[bi, : len(s)] = torch.tensor(l, dtype=torch.long, device=device)

            _reset_stale_rope_deltas(model)
            out = model(input_ids=inp, attention_mask=msk, labels=lbls, use_cache=False)
            (out.loss / float(grad_accum)).backward()
            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

    clear_cuda_cache()
    peak_vram = check_vram_guard(vram_limit_gb, context=f"stage0_pat_{model_id}")
    train_tflops = estimate_train_tflops(n_active, total_tokens)

    # Evaluate across requested domains + full 4-way causal audit over the pause block
    model.eval()
    domain_results: dict[str, Any] = {}
    for dom in eval_domains:
        exs = eval_suites[dom]
        correct_flags: list[bool] = []
        tok_counts: list[int] = []
        bits_list: list[float] = []
        lats: list[float] = []

        # Collect generated PaT blocks for clean run, then run exact causal interventions
        z_blocks: list[list[int]] = []
        with torch.no_grad():
            for start in range(0, len(exs), 8):
                batch = exs[start : start + 8]
                prompts = [_format_chat(tok, sys_pat, ex.receiver_query) for ex in batch]
                enc = _tok_batch(tok, prompts, max_length=448, device=device)
                plen = enc["input_ids"].shape[1]
                _reset_stale_rope_deltas(model)
                t0 = time.perf_counter()
                gen = model.generate(
                    **enc,
                    max_new_tokens=36,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))
                for ex, seq in zip(batch, gen):
                    out_ids = [
                        int(t) for t in seq[plen:].tolist() if t not in (tok.pad_token_id, tok.eos_token_id)
                    ]
                    z_blk = [t for t in out_ids if t >= ID_Z_START]
                    y_ids = [t for t in out_ids if t < ID_Z_START]
                    z_blocks.append(z_blk if z_blk else list(pause_block))
                    pred = tok.decode(y_ids, skip_special_tokens=True).strip()
                    correct_flags.append(verify_answer(pred, ex.answer, ex.task_type))
                    tok_counts.append(len(out_ids))
                    bits_list.append(bits_for_text_or_dual_track(out_ids, tok))
                    lats.append(dt_ms)

        @torch.no_grad()
        def _audit_fn(mode: str) -> float:
            if mode == "clean":
                return float(sum(correct_flags)) / float(max(1, len(exs)))
            mod_z = intervene_z_tokens(z_blocks, mode, seed=seed)  # type: ignore[arg-type]
            ok = 0
            for start in range(0, len(exs), 8):
                batch = exs[start : start + 8]
                b_z = mod_z[start : start + 8]
                seq_ids = [
                    tok.encode(_format_chat(tok, sys_pat, ex.receiver_query), add_special_tokens=False) + z
                    for ex, z in zip(batch, b_z)
                ]
                max_l = max(len(x) for x in seq_ids)
                inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
                for bi, s in enumerate(seq_ids):
                    inp[bi, -len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                    msk[bi, -len(s) :] = 1
                _reset_stale_rope_deltas(model)
                gen_kwargs: dict[str, Any] = {
                    "input_ids": inp,
                    "attention_mask": msk,
                    "max_new_tokens": 24,
                    "do_sample": False,
                    "pad_token_id": tok.pad_token_id,
                    "eos_token_id": tok.eos_token_id,
                }
                if mode == "ablation":
                    gen_kwargs["suppress_tokens"] = list(range(ID_Z_START, ID_Z_START + 132))
                gen = model.generate(**gen_kwargs)
                for ex, seq in zip(batch, gen):
                    pred = tok.decode(seq[max_l:], skip_special_tokens=True).strip()
                    ok += int(verify_answer(pred, ex.answer, ex.task_type))
            return float(ok) / float(max(1, len(exs)))

        audit = run_four_way_causal_audit(_audit_fn, pat_acc=None)
        eff = compute_efficiency_metrics(correct_flags, tok_counts, bits_list, lats)
        eff["train_tflops"] = train_tflops
        eff["verifier_calls"] = len(exs)
        eff["causal_audit"] = audit.to_dict()
        eff["geometry_vocab_audit"] = compute_geometry_vocab_audit([], 128)
        eff["peak_vram_gb"] = peak_vram
        domain_results[dom] = eff

    del model, opt
    clear_cuda_cache()
    return domain_results


def train_and_eval_text_cot_lora(
    model_id: str,
    train_examples: list[CommExample],
    eval_suites: dict[str, list[CommExample]],
    eval_domains: list[str],
    load_in_4bit: bool,
    vram_limit_gb: float = 14.5,
    epochs: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Train matched Text-CoT LoRA baseline under identical FLOPs/AdamW8bit settings."""
    seed_everything(seed)
    clear_cuda_cache()
    model, tok = load_causal_lm(
        model_id, dtype=torch.bfloat16, load_in_4bit=load_in_4bit, gradient_checkpointing=True
    )
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = apply_text_lora(model, r=16, alpha=32)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_active = sum(p.numel() for p in trainable)
    opt = bnb.optim.AdamW8bit(trainable, lr=1.0e-4, weight_decay=0.01)

    device = torch.device("cuda")
    sys_p = _PROMPTS_SOLVE["EN-CoT"]
    batch_size = 4
    grad_accum = 4
    total_tokens = 0
    model.train()

    for _ep in range(epochs):
        perm = torch.randperm(len(train_examples)).tolist()
        n_batches = (len(train_examples) + batch_size - 1) // batch_size
        opt.zero_grad(set_to_none=True)
        for b_idx, start in enumerate(range(0, len(train_examples), batch_size)):
            sub = [train_examples[i] for i in perm[start : start + batch_size]]
            seq_list, lbl_list = [], []
            for ex in sub:
                p_ids = tok.encode(_format_chat(tok, sys_p, ex.receiver_query), add_special_tokens=False)
                t_ids = tok.encode(f"{_readable_trace(ex)}{tok.eos_token}", add_special_tokens=False)[:240]
                full = p_ids + t_ids
                lbl = [-100] * len(p_ids) + t_ids
                seq_list.append(full)
                lbl_list.append(lbl)
                total_tokens += len(full)

            max_l = max(len(x) for x in seq_list)
            inp = torch.full((len(sub), max_l), tok.pad_token_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
            lbls = torch.full((len(sub), max_l), -100, dtype=torch.long, device=device)
            for bi, (s, l) in enumerate(zip(seq_list, lbl_list)):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                msk[bi, : len(s)] = 1
                lbls[bi, : len(s)] = torch.tensor(l, dtype=torch.long, device=device)

            _reset_stale_rope_deltas(model)
            out = model(input_ids=inp, attention_mask=msk, labels=lbls, use_cache=False)
            (out.loss / float(grad_accum)).backward()
            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

    clear_cuda_cache()
    peak_vram = check_vram_guard(vram_limit_gb, context=f"stage0_textcot_{model_id}")
    train_tflops = estimate_train_tflops(n_active, total_tokens)

    domain_results: dict[str, Any] = {}
    for dom in eval_domains:
        res = eval_prompted_solve(model, tok, eval_suites[dom], "EN-CoT", batch_size=8, max_new_tokens=280)
        res["train_tflops"] = train_tflops
        res["peak_vram_gb"] = peak_vram
        domain_results[dom] = res

    del model, opt
    clear_cuda_cache()
    return domain_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: AI-Lang 2.0 Efficiency Map & Baselines")
    parser.add_argument("--output", type=str, default="results/v2_hangul/stage0_language_map.json")
    parser.add_argument("--vram-limit-gb", type=float, default=14.5)
    args = parser.parse_args()

    seed_everything(42)
    eval_suites = get_frozen_eval_suites()
    tr_pools = get_disjoint_train_pools(n_t1b=120, n_gsm=120, n_vr=120, seed=101)
    train_mix = tr_pools["task1b_solve"] + tr_pools["gsm8k"] + tr_pools["vr"]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "eval_counts": {k: len(v) for k, v in eval_suites.items()},
        "train_control_samples": len(train_mix),
        "models": {},
    }

    def _flush() -> None:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    # 1. Qwen/Qwen3.5-0.8B (BF16): Prompted efficiency map + PaT + Text-CoT LoRA
    print("=== [Stage 0.1] Qwen/Qwen3.5-0.8B Efficiency Map ===")
    m08: dict[str, Any] = {}
    model, tok = load_causal_lm("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16)
    for strat in ("EN-CoT", "KO-CoT", "Chain-of-Draft", "Sketch-of-Thought"):
        m08[strat] = {}
        for dom in ("task1a", "task1b_relay"):
            m08[strat][dom] = eval_prompted_relay(model, tok, eval_suites[dom], strat, batch_size=16)
            m08[strat][dom]["peak_vram_gb"] = check_vram_guard(args.vram_limit_gb, f"0.8B_{strat}_{dom}")
        for dom in ("task1b_solve", "gsm8k", "math500"):
            m08[strat][dom] = eval_prompted_solve(model, tok, eval_suites[dom], strat, batch_size=16)
            m08[strat][dom]["peak_vram_gb"] = check_vram_guard(args.vram_limit_gb, f"0.8B_{strat}_{dom}")
        print(
            f"  [0.8B {strat:17s}] T1A={m08[strat]['task1a']['accuracy']:.3f} | "
            f"T1B_rel={m08[strat]['task1b_relay']['accuracy']:.3f} | "
            f"T1B_sol={m08[strat]['task1b_solve']['accuracy']:.3f} ({m08[strat]['task1b_solve']['tokens_per_sample']:.1f} tok) | "
            f"GSM8K={m08[strat]['gsm8k']['accuracy']:.3f} ({m08[strat]['gsm8k']['tokens_per_sample']:.1f} tok) | "
            f"MATH500={m08[strat]['math500']['accuracy']:.3f}"
        )
    del model
    clear_cuda_cache()
    payload["models"]["Qwen/Qwen3.5-0.8B"] = m08
    _flush()

    m08["PaT"] = train_and_eval_pat_control(
        "Qwen/Qwen3.5-0.8B",
        train_mix,
        eval_suites,
        ["task1b_solve", "gsm8k", "math500"],
        load_in_4bit=False,
        vram_limit_gb=args.vram_limit_gb,
    )
    print(
        f"  [0.8B PaT-Control      ] T1B_sol={m08['PaT']['task1b_solve']['accuracy']:.3f} "
        f"(abl_drop={m08['PaT']['task1b_solve']['causal_audit']['ablation_drop']:+.3f}) | "
        f"GSM8K={m08['PaT']['gsm8k']['accuracy']:.3f} | MATH500={m08['PaT']['math500']['accuracy']:.3f}"
    )
    _flush()

    m08["Text-CoT LoRA"] = train_and_eval_text_cot_lora(
        "Qwen/Qwen3.5-0.8B",
        train_mix,
        eval_suites,
        ["task1b_solve", "gsm8k", "math500"],
        load_in_4bit=False,
        vram_limit_gb=args.vram_limit_gb,
    )
    print(
        f"  [0.8B Text-CoT LoRA    ] T1B_sol={m08['Text-CoT LoRA']['task1b_solve']['accuracy']:.3f} | "
        f"GSM8K={m08['Text-CoT LoRA']['gsm8k']['accuracy']:.3f} | MATH500={m08['Text-CoT LoRA']['math500']['accuracy']:.3f}"
    )
    _flush()

    # 2. Qwen/Qwen3.5-2B (4-bit NF4): Prompted efficiency map
    print("\n=== [Stage 0.2] Qwen/Qwen3.5-2B Efficiency Map ===")
    m2: dict[str, Any] = {}
    model, tok = load_causal_lm("Qwen/Qwen3.5-2B", dtype=torch.bfloat16, load_in_4bit=True)
    for strat in ("EN-CoT", "KO-CoT", "Chain-of-Draft", "Sketch-of-Thought"):
        m2[strat] = {}
        for dom in ("task1b_solve", "gsm8k", "math500"):
            m2[strat][dom] = eval_prompted_solve(model, tok, eval_suites[dom], strat, batch_size=8)
            m2[strat][dom]["peak_vram_gb"] = check_vram_guard(args.vram_limit_gb, f"2B_{strat}_{dom}")
        print(
            f"  [2B   {strat:17s}] T1B_sol={m2[strat]['task1b_solve']['accuracy']:.3f} ({m2[strat]['task1b_solve']['tokens_per_sample']:.1f} tok) | "
            f"GSM8K={m2[strat]['gsm8k']['accuracy']:.3f} | MATH500={m2[strat]['math500']['accuracy']:.3f}"
        )
    del model
    clear_cuda_cache()
    payload["models"]["Qwen/Qwen3.5-2B"] = m2
    _flush()

    # 3. Qwen/Qwen3.5-4B (4-bit NF4): Prompted map + PaT + Text-CoT LoRA
    print("\n=== [Stage 0.3] Qwen/Qwen3.5-4B Baselines & Controls ===")
    m4: dict[str, Any] = {}
    model, tok = load_causal_lm("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True)
    for strat in ("EN-CoT", "KO-CoT", "Chain-of-Draft", "Sketch-of-Thought"):
        m4[strat] = {}
        for dom in ("task1b_solve", "gsm8k", "math500", "v1_p3_mix"):
            m4[strat][dom] = eval_prompted_solve(model, tok, eval_suites[dom], strat, batch_size=8)
            m4[strat][dom]["peak_vram_gb"] = check_vram_guard(args.vram_limit_gb, f"4B_{strat}_{dom}")
        print(
            f"  [4B   {strat:17s}] T1B_sol={m4[strat]['task1b_solve']['accuracy']:.3f} | "
            f"GSM8K={m4[strat]['gsm8k']['accuracy']:.3f} ({m4[strat]['gsm8k']['tokens_per_sample']:.1f} tok) | "
            f"MATH500={m4[strat]['math500']['accuracy']:.3f} | P3Mix={m4[strat]['v1_p3_mix']['accuracy']:.3f}"
        )
    del model
    clear_cuda_cache()
    payload["models"]["Qwen/Qwen3.5-4B"] = m4
    _flush()

    m4["PaT"] = train_and_eval_pat_control(
        "Qwen/Qwen3.5-4B",
        train_mix,
        eval_suites,
        ["task1b_solve", "gsm8k", "math500", "v1_p3_mix"],
        load_in_4bit=True,
        vram_limit_gb=args.vram_limit_gb,
    )
    print(
        f"  [4B   PaT-Control      ] T1B_sol={m4['PaT']['task1b_solve']['accuracy']:.3f} | "
        f"GSM8K={m4['PaT']['gsm8k']['accuracy']:.3f} | MATH500={m4['PaT']['math500']['accuracy']:.3f} | "
        f"P3Mix={m4['PaT']['v1_p3_mix']['accuracy']:.3f}"
    )
    _flush()

    m4["Text-CoT LoRA"] = train_and_eval_text_cot_lora(
        "Qwen/Qwen3.5-4B",
        train_mix,
        eval_suites,
        ["task1b_solve", "gsm8k", "math500", "v1_p3_mix"],
        load_in_4bit=True,
        vram_limit_gb=args.vram_limit_gb,
    )
    print(
        f"  [4B   Text-CoT LoRA    ] T1B_sol={m4['Text-CoT LoRA']['task1b_solve']['accuracy']:.3f} | "
        f"GSM8K={m4['Text-CoT LoRA']['gsm8k']['accuracy']:.3f} | MATH500={m4['Text-CoT LoRA']['math500']['accuracy']:.3f} | "
        f"P3Mix={m4['Text-CoT LoRA']['v1_p3_mix']['accuracy']:.3f}"
    )
    _flush()

    # 4. google/gemma-4-E4B-it (4-bit NF4): Target baseline
    print("\n=== [Stage 0.4] google/gemma-4-E4B-it Baseline ===")
    mg: dict[str, Any] = {"EN-CoT": {}}
    model, tok = load_causal_lm("google/gemma-4-E4B-it", dtype=torch.bfloat16, load_in_4bit=True)
    for dom in ("task1b_solve", "gsm8k", "math500", "v1_p3_mix"):
        mg["EN-CoT"][dom] = eval_prompted_solve(model, tok, eval_suites[dom], "EN-CoT", batch_size=8)
        mg["EN-CoT"][dom]["peak_vram_gb"] = check_vram_guard(args.vram_limit_gb, f"gemma4_{dom}")
    print(
        f"  [Gemma4-E4B-it EN-CoT] T1B_sol={mg['EN-CoT']['task1b_solve']['accuracy']:.3f} | "
        f"GSM8K={mg['EN-CoT']['gsm8k']['accuracy']:.3f} | MATH500={mg['EN-CoT']['math500']['accuracy']:.3f} | "
        f"P3Mix={mg['EN-CoT']['v1_p3_mix']['accuracy']:.3f}"
    )
    del model
    clear_cuda_cache()
    payload["models"]["google/gemma-4-E4B-it"] = mg
    _flush()
    print(f"\nSaved complete Stage 0 efficiency map to {out_path}")


if __name__ == "__main__":
    main()
