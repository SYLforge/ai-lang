"""Side-by-Side Live Comparison Demo: Base EN-CoT vs AI-Lang 2.0 (`Qwen/Qwen3.5-4B`).

Runs 5 curated prompts across arithmetic, rates, algebra, multi-hop graph reasoning,
and general multiple-choice QA (`mode='auto'` routing verification) on GPU, printing
a compact table and saving both execution logs and JSON telemetry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from v2_hangul.infer import AILangReasoner

_DEMO_PROMPTS: list[dict[str, str]] = [
    {
        "id": "gsm8k_arithmetic",
        "category": "Arithmetic Word Problem",
        "prompt": (
            "Problem: A bakery bakes 48 croissants in the morning and 36 in the afternoon. "
            "If they pack them into boxes of 6 croissants and sell each box for $5, how much money "
            "do they make when all boxes are sold?\n"
            "Give only the final numeric answer after 'Answer: '."
        ),
        "expected": "70",
    },
    {
        "id": "gsm8k_rate",
        "category": "Multi-Step Rate & Remainder",
        "prompt": (
            "Problem: Elena reads 25 pages per day for 4 days, then finishes the remaining half of her "
            "book in 5 equal days. How many pages per day did she read during the last 5 days?\n"
            "Give only the final numeric answer after 'Answer: '."
        ),
        "expected": "20",
    },
    {
        "id": "math_algebra",
        "category": "Symbolic Algebra",
        "prompt": (
            "Problem: If 3x + 7 = 28, what is the value of x^2 - 2x?\n"
            "Give the final answer in \\boxed{...} or after 'Answer: '."
        ),
        "expected": "35",
    },
    {
        "id": "task1b_graph",
        "category": "Multi-Hop Graph Trace",
        "prompt": (
            "Compute [Graph] Node_0 = 14 | Node_1 = Node_0 * 3 - 6 | Node_2 = Node_1 + Node_0. "
            "Find final Node_2 value. Answer with a single integer after 'Answer: '."
        ),
        "expected": "50",
    },
    {
        "id": "general_qa_auto",
        "category": "General QA (auto -> text)",
        "prompt": (
            "Question: Which layer of Earth's atmosphere contains the ozone layer that absorbs most solar UV radiation?\n"
            "A. Troposphere\nB. Stratosphere\nC. Mesosphere\nD. Thermosphere\n"
            "Answer with a single capital letter (A, B, C, or D) only."
        ),
        "expected": "B",
    },
]


def _extract_short_answer(text: str) -> str:
    s = " ".join(text.strip().split())
    if "Answer:" in s:
        s = s.split("Answer:")[-1].strip()
    return s[:64]


def run_demo(adapter_dir: Path, out_log: Path, out_json: Path) -> dict[str, Any]:
    reasoner = AILangReasoner.from_pretrained(adapter_dir=adapter_dir, load_in_4bit=True, device="cuda")

    # Single short warmup so CUDA JIT compilation does not skew the first prompt latency
    _ = reasoner.generate("What is 2 + 2? Give Answer: <num>.", mode="ai_lang", max_new_tokens=32)

    rows: list[dict[str, Any]] = []
    lines: list[str] = []
    header = (
        f"{'Prompt ID':18s} | {'Mode':7s} | {'Base Tok/ms':15s} | {'AI-Lang Tok/ms':16s} | "
        f"{'Speedup':7s} | {'Tok Red':7s} | {'Base Ans':12s} | {'AI-Lang Ans':14s}"
    )
    sep = "-" * len(header)
    lines.append("AI-Lang 2.0 Side-by-Side Live Comparison (Base Qwen3.5-4B EN-CoT vs AI-Lang 2.0 Stage 4)")
    lines.append(sep)
    lines.append(header)
    lines.append(sep)

    for item in _DEMO_PROMPTS:
        is_mc = item["id"] == "general_qa_auto"
        base_sys = (
            "You are a precise assistant. Answer with the single capital letter only."
            if is_mc
            else "Solve step by step carefully, then finish with 'Answer: <result>'."
        )
        base_res = reasoner.generate_base(item["prompt"], max_new_tokens=64 if is_mc else 384, system_prompt=base_sys)
        ai_res = reasoner.generate(item["prompt"], mode="auto")

        speedup = base_res.latency_ms / max(ai_res.latency_ms, 1e-6)
        tok_red = base_res.tokens / max(ai_res.tokens, 1)
        b_short = _extract_short_answer(base_res.answer)
        a_short = _extract_short_answer(ai_res.answer)

        lines.append(
            f"{item['id']:18s} | {ai_res.mode_used:7s} | "
            f"{base_res.tokens:3d}t / {base_res.latency_ms:6.1f}ms | "
            f"{ai_res.tokens:3d}t / {ai_res.latency_ms:6.1f}ms | "
            f"{speedup:6.2f}x | {tok_red:6.2f}x | {b_short:12s} | {a_short:14s}"
        )
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "expected": item["expected"],
                "base_tokens": base_res.tokens,
                "base_latency_ms": base_res.latency_ms,
                "base_answer": base_res.answer,
                "ai_lang_mode_used": ai_res.mode_used,
                "ai_lang_tier": ai_res.tier,
                "ai_lang_budget": ai_res.budget,
                "ai_lang_tokens": ai_res.tokens,
                "ai_lang_z_tokens": ai_res.z_tokens,
                "ai_lang_latency_ms": ai_res.latency_ms,
                "ai_lang_answer": ai_res.answer,
                "ai_lang_trace_pretty": ai_res.trace_pretty,
                "speedup": speedup,
                "token_reduction": tok_red,
                "peak_vram_gb": ai_res.vram_gb,
            }
        )

    lines.append(sep)
    lines.append("\nDetailed AI-Lang 2.0 Machine Reasoning Traces (<Op/Role/Macro> + <REG>):")
    for r in rows:
        lines.append(f"\n[{r['id']}] mode={r['ai_lang_mode_used']} tier={r['ai_lang_tier']} ({r['ai_lang_tokens']} tok, {r['ai_lang_latency_ms']:.1f}ms, expected={r['expected']}):")
        if r["ai_lang_trace_pretty"]:
            lines.append(f"  Trace : {r['ai_lang_trace_pretty']}")
        else:
            lines.append("  Trace : (none -- routed to OPLoRA Text Mode, 0 stray <Z> tokens)")
        lines.append(f"  Output: {r['ai_lang_answer']}")
    lines.append(f"\nPeak Inference VRAM: {max(r['peak_vram_gb'] for r in rows):.2f} GB")

    report_text = "\n".join(lines) + "\n"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text(report_text, encoding="utf-8")
    payload = {
        "adapter_dir": str(adapter_dir),
        "peak_vram_gb": max(r["peak_vram_gb"] for r in rows),
        "rows": rows,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(report_text)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Base EN-CoT vs AI-Lang 2.0 Comparison Demo")
    parser.add_argument("--adapter-dir", type=str, default="release/hf_adapter")
    parser.add_argument("--out-log", type=str, default="release/demo_compare_log.txt")
    parser.add_argument("--out-json", type=str, default="release/demo_compare_results.json")
    args = parser.parse_args()
    run_demo(Path(args.adapter_dir), Path(args.out_log), Path(args.out_json))


if __name__ == "__main__":
    main()
