"""Build Teacher-Guided Ultra-Compact Symbolic SFT Cache on Disjoint Training Splits.

Compresses gold worked solutions for GSM8K train (1,200) and zero-contamination
MATH train (up to 920) using Qwen/Qwen3.5-4B, verifies every compressed output
with deterministic exact-match answer checks, and stores clean multi-line steps
in ``v2_hangul/cache/s25_teacher_compressed_v2.json``.

NEVER touches evaluation benchmarks (gsm8k test or MATH-500 test).

Usage:
    python -u -m v2_hangul.stage2_5_compress_train --output v2_hangul/cache/s25_teacher_compressed_v2.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import clear_cuda_cache, seed_everything
from v2_hangul.data import (
    CommExample,
    extract_cot_steps_and_pivots,
    load_gsm8k_subset,
    load_math_train_deduped,
    parse_compressed_steps,
    verify_answer,
)

_SYS_GSM_COMPRESS = (
    "Compress the worked arithmetic solution into 2 to 5 ultra-compact symbolic steps, "
    "one per line as 'short_label: compact equation = value'. "
    "Use concise 1-2 word semantic labels (never use vague pronouns like 'He', 'She', 'One', or 'number'), "
    "keep clean spaces around words and operators, <= 8 words per line, "
    "and end with 'Answer: <exact final answer>'."
)

_SYS_MATH_COMPRESS = (
    "Compress the worked math solution into 3 to 6 concise symbolic steps, "
    "one per line as 'short_label: key equation or deduction'. "
    "Preserve exact variable names, LaTeX fractions/roots/exponents, and clean spacing; "
    "drop filler prose and end with 'Answer: <exact final answer>'."
)


def _format_compress_prompt(tok: Any, sys_msg: str, ex: CommExample) -> str:
    user_msg = (
        f"Problem:\n{ex.receiver_query}\n\n"
        f"Worked Solution:\n{ex.rationale}\n\n"
        f"Exact Final Answer: {ex.answer}\n\n"
        "Output ONLY the compact steps and final Answer:"
    )
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def _compress_pool(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    sys_msg: str,
    max_new_tokens: int,
    batch_size: int = 16,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    model.eval()
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    results: dict[str, dict[str, Any]] = {}
    verified_cnt = 0
    tok_lens: list[int] = []
    t0 = time.perf_counter()

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        prompts = [_format_compress_prompt(tok, sys_msg, ex) for ex in batch]
        enc = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=832,
            add_special_tokens=False,
        ).to(device)
        plen = enc["input_ids"].shape[1]
        _reset_stale_rope_deltas(model)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=tok.eos_token_id,
        )
        for ex, seq in zip(batch, gen):
            trimmed = [
                int(t) for t in seq[plen:].tolist() if t not in (pad_id, tok.eos_token_id)
            ]
            out_txt = tok.decode(trimmed, skip_special_tokens=True).strip()
            ok = verify_answer(out_txt, ex.answer, ex.task_type)
            parsed = parse_compressed_steps(out_txt, fallback_ex=None, max_steps=7)
            verified_cnt += int(ok)
            tok_lens.append(len(trimmed))
            results[ex.example_id] = {
                "verified": bool(ok),
                "tok_len": len(trimmed),
                "raw_text": out_txt,
                "steps": [
                    {"concept_text": s.concept_text, "exact_pivot": s.exact_pivot}
                    for s in parsed
                ],
            }
        done = start + len(batch)
        if done % 160 == 0 or done == len(examples):
            print(
                f"  [{examples[0].task_type}] {done}/{len(examples)} | "
                f"verified={verified_cnt}/{done} ({verified_cnt/done:.3f}) | "
                f"avg_tok={sum(tok_lens)/len(tok_lens):.1f} | elapsed={time.perf_counter()-t0:.1f}s"
            )

    stats = {
        "total": float(len(examples)),
        "verified_count": float(verified_cnt),
        "verified_rate": float(verified_cnt) / float(max(1, len(examples))),
        "avg_tokens": float(sum(tok_lens)) / float(max(1, len(tok_lens))),
        "elapsed_s": time.perf_counter() - t0,
    }
    return results, stats


def build_or_load_compressed_cache(
    cache_path: Path,
    gsm_sft_count: int = 1200,
    math_pool_count: int = 920,
    math_max_sol_chars: int = 1400,
    seed: int = 101,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Load existing zero-contamination compression cache or generate it cleanly."""
    if cache_path.exists() and not rebuild:
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        audit = cached.get("contamination_audit", {})
        if (
            int(audit.get("final_overlap_count", -1)) == 0
            and int(audit.get("math500_total_checked", 0)) == 500
            and len(cached.get("gsm8k", {})) >= gsm_sft_count
        ):
            print(
                f"[Compress Cache] Reusing {cache_path} "
                f"(gsm={len(cached['gsm8k'])}, math={len(cached['math_train'])}, overlaps=0)"
            )
            return cached

    seed_everything(seed)
    clear_cuda_cache()

    gsm_train = load_gsm8k_subset("train", max_samples=gsm_sft_count, seed=seed)
    math_train, contam_audit = load_math_train_deduped(
        max_samples=math_pool_count, seed=seed, max_sol_chars=math_max_sol_chars
    )
    assert contam_audit["final_overlap_count"] == 0, "MATH-500 contamination detected in train cache!"

    print(
        f"=== Building Teacher-Guided Compression Cache ===\n"
        f"  GSM8K train={len(gsm_train)} | Deduped MATH train={len(math_train)} (MATH-500 overlaps=0)"
    )
    model, tok = load_causal_lm(
        "Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False
    )

    gsm_map, gsm_stats = _compress_pool(
        model, tok, gsm_train, _SYS_GSM_COMPRESS, max_new_tokens=105, batch_size=16
    )
    math_map, math_stats = _compress_pool(
        model, tok, math_train, _SYS_MATH_COMPRESS, max_new_tokens=180, batch_size=16
    )

    # Ensure every GSM8K item has clean fallback steps if verification failed or yielded 0 steps
    for ex in gsm_train:
        rec = gsm_map[ex.example_id]
        if not rec["verified"] or not rec["steps"]:
            fb = extract_cot_steps_and_pivots(ex, include_check_step=False)
            rec["fallback_steps"] = [
                {"concept_text": s.concept_text, "exact_pivot": s.exact_pivot} for s in fb
            ]

    del model
    clear_cuda_cache()

    payload = {
        "model": "Qwen/Qwen3.5-4B",
        "seed": seed,
        "contamination_audit": contam_audit,
        "gsm_stats": gsm_stats,
        "math_stats": math_stats,
        "gsm8k": gsm_map,
        "math_train": math_map,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved Teacher-Guided compression cache to {cache_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2.5 Teacher-Guided SFT Compression Cache")
    parser.add_argument(
        "--output", type=str, default="v2_hangul/cache/s25_teacher_compressed_v2.json"
    )
    parser.add_argument("--gsm-count", type=int, default=1200)
    parser.add_argument("--math-count", type=int, default=920)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    build_or_load_compressed_cache(
        cache_path=Path(args.output),
        gsm_sft_count=args.gsm_count,
        math_pool_count=args.math_count,
        rebuild=args.rebuild,
    )


if __name__ == "__main__":
    main()
