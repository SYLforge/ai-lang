"""Expand Zero-Contamination Teacher Compression Cache for AI-Lang 2.0 Stage 3.

Reuses verified entries from ``v2_hangul/cache/s25_teacher_compressed_v2.json`` by
canonical problem SHA-256, compresses only new uncached GSM8K (up to 2,100) and
deduped MATH-lighteval train problems (up to 1,650, max_sol_chars=1,500) using
Qwen/Qwen3.5-4B, verifies every output deterministically, and asserts 0/500 overlaps
with HuggingFaceH4/MATH-500.

Usage:
    python -u -m v2_hangul.stage3_expand_cache --output v2_hangul/cache/s3_teacher_compressed.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from ai_lang.models import load_causal_lm
from ai_lang.training import clear_cuda_cache, seed_everything
from v2_hangul.data import (
    CommExample,
    _problem_sha256,
    extract_cot_steps_and_pivots,
    load_gsm8k_subset,
    load_math_train_deduped,
)
from v2_hangul.stage2_5_compress_train import (
    _SYS_GSM_COMPRESS,
    _SYS_MATH_COMPRESS,
    _compress_pool,
)


def _example_problem_sha256(ex: CommExample) -> str:
    # Strip standard query wrapper lines to canonicalize strictly by underlying math problem
    txt = ex.receiver_query
    if "\nGive the final answer" in txt:
        txt = txt.split("\nGive the final answer", 1)[0]
    if txt.startswith("Problem: "):
        txt = txt[len("Problem: ") :]
    elif txt.startswith("Question: "):
        txt = txt[len("Question: ") :]
    return _problem_sha256(txt)


def build_or_load_s3_compressed_cache(
    cache_path: Path,
    base_s25_cache_path: Path = Path("v2_hangul/cache/s25_teacher_compressed_v2.json"),
    gsm_count: int = 2100,
    math_count: int = 1650,
    math_max_sol_chars: int = 1500,
    seed: int = 101,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Build or reuse expanded zero-contamination Teacher-Compressed cache for Stage 3."""
    if cache_path.exists() and not rebuild:
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        audit = cached.get("contamination_audit", {})
        if (
            int(audit.get("final_overlap_count", -1)) == 0
            and int(audit.get("math500_total_checked", 0)) == 500
            and len(cached.get("gsm8k", {})) >= gsm_count
            and len(cached.get("math_train", {})) >= min(math_count, 1400)
        ):
            print(
                f"[S3 Cache] Reusing {cache_path} "
                f"(gsm={len(cached['gsm8k'])}, math={len(cached['math_train'])}, overlaps=0)"
            )
            return cached

    seed_everything(seed)
    clear_cuda_cache()

    gsm_pool = load_gsm8k_subset("train", max_samples=gsm_count, seed=seed)
    math_pool, contam_audit = load_math_train_deduped(
        max_samples=math_count, seed=seed, max_sol_chars=math_max_sol_chars
    )
    assert contam_audit["final_overlap_count"] == 0, "MATH-500 contamination detected!"

    # Load prior Stage 2.5 cache entries by both example_id and problem sha256
    old_gsm: dict[str, dict[str, Any]] = {}
    old_math_by_id: dict[str, dict[str, Any]] = {}
    old_math_by_sha: dict[str, dict[str, Any]] = {}
    if base_s25_cache_path.exists():
        with open(base_s25_cache_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        old_gsm = prev.get("gsm8k", {})
        old_math_by_id = prev.get("math_train", {})
        # Match previous seed=101 max_sol_chars=1400 math pool ids to sha256 cleanly
        prev_math, _ = load_math_train_deduped(max_samples=920, seed=seed, max_sol_chars=1400)
        for ex in prev_math:
            if ex.example_id in old_math_by_id:
                old_math_by_sha[_example_problem_sha256(ex)] = old_math_by_id[ex.example_id]

    gsm_map: dict[str, dict[str, Any]] = {}
    gsm_todo: list[CommExample] = []
    for ex in gsm_pool:
        rec = old_gsm.get(ex.example_id)
        if rec and rec.get("steps"):
            rec_copy = dict(rec)
            rec_copy["sha256"] = _example_problem_sha256(ex)
            gsm_map[ex.example_id] = rec_copy
        else:
            gsm_todo.append(ex)

    math_map: dict[str, dict[str, Any]] = {}
    math_todo: list[CommExample] = []
    for ex in math_pool:
        sha = _example_problem_sha256(ex)
        rec = old_math_by_sha.get(sha)
        if rec and rec.get("steps"):
            rec_copy = dict(rec)
            rec_copy["sha256"] = sha
            math_map[ex.example_id] = rec_copy
        else:
            math_todo.append(ex)

    print(
        f"=== [Stage 3 Cache Expander] Total GSM={len(gsm_pool)} (reused={len(gsm_map)}, todo={len(gsm_todo)}) | "
        f"Total MATH={len(math_pool)} (reused={len(math_map)}, todo={len(math_todo)}, MATH-500 overlaps=0) ==="
    )

    if gsm_todo or math_todo:
        model, tok = load_causal_lm(
            "Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False
        )
        if gsm_todo:
            new_gsm, _ = _compress_pool(model, tok, gsm_todo, _SYS_GSM_COMPRESS, max_new_tokens=105, batch_size=16)
            for ex in gsm_todo:
                rec = new_gsm[ex.example_id]
                rec["sha256"] = _example_problem_sha256(ex)
                gsm_map[ex.example_id] = rec
        if math_todo:
            new_math, _ = _compress_pool(model, tok, math_todo, _SYS_MATH_COMPRESS, max_new_tokens=180, batch_size=16)
            for ex in math_todo:
                rec = new_math[ex.example_id]
                rec["sha256"] = _example_problem_sha256(ex)
                math_map[ex.example_id] = rec
        del model
        clear_cuda_cache()

    for ex in gsm_pool:
        rec = gsm_map[ex.example_id]
        if (not rec.get("verified") or not rec.get("steps")) and not rec.get("fallback_steps"):
            fb = extract_cot_steps_and_pivots(ex, include_check_step=False)
            rec["fallback_steps"] = [
                {"concept_text": s.concept_text, "exact_pivot": s.exact_pivot} for s in fb
            ]

    gsm_ver = sum(1 for r in gsm_map.values() if r.get("verified"))
    math_ver = sum(1 for r in math_map.values() if r.get("verified"))
    gsm_stats = {
        "total": float(len(gsm_map)),
        "verified_count": float(gsm_ver),
        "verified_rate": float(gsm_ver) / float(max(1, len(gsm_map))),
        "avg_tokens": float(sum(r.get("tok_len", 0) for r in gsm_map.values())) / float(max(1, len(gsm_map))),
    }
    math_stats = {
        "total": float(len(math_map)),
        "verified_count": float(math_ver),
        "verified_rate": float(math_ver) / float(max(1, len(math_map))),
        "avg_tokens": float(sum(r.get("tok_len", 0) for r in math_map.values())) / float(max(1, len(math_map))),
    }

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
    print(
        f"[S3 Cache] Saved {cache_path} | GSM={gsm_ver}/{len(gsm_map)} ({gsm_stats['verified_rate']:.3f}) | "
        f"MATH={math_ver}/{len(math_map)} ({math_stats['verified_rate']:.3f})"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand Stage 3 Zero-Contamination Teacher Compression Cache")
    parser.add_argument("--output", type=str, default="v2_hangul/cache/s3_teacher_compressed.json")
    parser.add_argument("--gsm-count", type=int, default=2100)
    parser.add_argument("--math-count", type=int, default=1650)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    build_or_load_s3_compressed_cache(
        cache_path=Path(args.output),
        gsm_count=args.gsm_count,
        math_count=args.math_count,
        rebuild=args.rebuild,
    )


if __name__ == "__main__":
    main()
