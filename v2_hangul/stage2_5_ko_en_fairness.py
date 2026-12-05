"""Stage 2.5 Item D: KO-CoT vs EN-CoT Token-Truncation Fairness Control (max_new_tokens=1024).

Re-evaluates Qwen/Qwen3.5-4B (4-bit NF4, greedy) on gsm8k (100), math500 (100), and
v1_p3_mix (60) with an uncapped 1,024-token generation budget to determine whether KO-CoT's
Stage 0 advantage over EN-CoT was an artifact of Stage 0's 320-token truncation limit or an
intrinsic information-density advantage.

Usage:
    python -u -m v2_hangul.stage2_5_ko_en_fairness --output results/v2_hangul/stage2_5_ko_en_fairness.json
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
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_hangul.data import CommExample, get_frozen_eval_suites, verify_answer
from v2_hangul.metrics import bits_for_text_or_dual_track, compute_efficiency_metrics
from v2_hangul.stage0_language_map import _PROMPTS_SOLVE, _format_chat, _tok_batch


@torch.no_grad()
def eval_uncapped_strategy(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    strategy: str,
    max_new_tokens: int = 1024,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate zero-shot EN-CoT / KO-CoT with 1,024-token ceiling and truncation telemetry."""
    model.eval()
    device = torch.device("cuda")
    sys_p = _PROMPTS_SOLVE[strategy]

    correct_flags: list[bool] = []
    tok_counts: list[int] = []
    bits_list: list[float] = []
    lats: list[float] = []
    truncated = 0

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        prompts = [_format_chat(tok, sys_p, ex.receiver_query) for ex in batch]
        enc = _tok_batch(tok, prompts, max_length=512, device=device)
        plen = enc["input_ids"].shape[1]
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

        for ex, seq in zip(batch, gen):
            trimmed = []
            for tid in seq[plen:].tolist():
                if tid in (tok.pad_token_id, tok.eos_token_id):
                    break
                trimmed.append(int(tid))
            if len(trimmed) >= max_new_tokens - 1:
                truncated += 1
            txt = tok.decode(trimmed, skip_special_tokens=True).strip()
            correct_flags.append(verify_answer(txt, ex.answer, ex.task_type))
            tok_counts.append(len(trimmed))
            bits_list.append(bits_for_text_or_dual_track(trimmed, tok))
            lats.append(dt_ms)

    eff = compute_efficiency_metrics(correct_flags, tok_counts, bits_list, lats)
    eff["max_new_tokens"] = max_new_tokens
    eff["truncation_count"] = truncated
    eff["truncation_rate"] = float(truncated) / float(max(1, len(examples)))
    eff["verifier_calls"] = len(examples)
    return eff


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.5 KO vs EN 1024-token Fairness Audit")
    parser.add_argument("--output", type=str, default="results/v2_hangul/stage2_5_ko_en_fairness.json")
    parser.add_argument("--stage0", type=str, default="results/v2_hangul/stage0_language_map.json")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--vram-limit-gb", type=float, default=14.5)
    args = parser.parse_args()

    seed_everything(42)
    clear_cuda_cache()
    eval_suites = get_frozen_eval_suites()

    stage0_4b: dict[str, Any] = {}
    if Path(args.stage0).exists():
        with open(args.stage0, "r", encoding="utf-8") as f:
            stage0_4b = json.load(f).get("models", {}).get("Qwen/Qwen3.5-4B", {})

    model, tok = load_causal_lm("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True)
    results: dict[str, Any] = {
        "model": "Qwen/Qwen3.5-4B",
        "max_new_tokens": args.max_new_tokens,
        "strategies": {},
        "fairness_deltas": {},
    }

    domains = ("gsm8k", "math500", "v1_p3_mix")
    for strat in ("EN-CoT", "KO-CoT"):
        results["strategies"][strat] = {}
        for dom in domains:
            res = eval_uncapped_strategy(
                model, tok, eval_suites[dom], strat, max_new_tokens=args.max_new_tokens, batch_size=8
            )
            s0 = stage0_4b.get(strat, {}).get(dom, {})
            if s0:
                res["stage0_320tok_acc"] = s0.get("accuracy")
                res["stage0_320tok_tokens"] = s0.get("tokens_per_sample")
                res["acc_gain_over_320tok"] = float(res["accuracy"]) - float(s0["accuracy"])
            res["peak_vram_gb"] = check_vram_guard(args.vram_limit_gb, f"fairness_{strat}_{dom}")
            results["strategies"][strat][dom] = res
            print(
                f"  [1024-tok | {strat:6s} | {dom:10s}] acc={res['accuracy']:.3f} "
                f"(s0={res.get('stage0_320tok_acc', 0.0):.3f}) | tok={res['tokens_per_sample']:.1f} | "
                f"trunc={res['truncation_rate']:.2f} | lat={res['wall_clock_ms']:.1f}ms | VRAM={res['peak_vram_gb']:.2f}GB"
            )

    for dom in domains:
        en_r = results["strategies"]["EN-CoT"][dom]
        ko_r = results["strategies"]["KO-CoT"][dom]
        results["fairness_deltas"][dom] = {
            "ko_minus_en_acc_1024": float(ko_r["accuracy"]) - float(en_r["accuracy"]),
            "en_over_ko_tok_ratio_1024": float(en_r["tokens_per_sample"]) / max(1e-6, float(ko_r["tokens_per_sample"])),
            "ko_speedup_over_en_1024": float(en_r["wall_clock_ms"]) / max(1e-6, float(ko_r["wall_clock_ms"])),
            "en_truncation_rate_1024": en_r["truncation_rate"],
            "ko_truncation_rate_1024": ko_r["truncation_rate"],
        }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved KO/EN 1024-tok fairness results to {out_path}")

    del model
    clear_cuda_cache()


if __name__ == "__main__":
    main()
