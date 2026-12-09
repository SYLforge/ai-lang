"""Phase 3.1 Fair Standalone NL-CoT Baselines: Nanbeige4.2-3B & Ternary-Bonsai-27B (medium + xhigh ablation)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch

from v2_1_interagent.v2_1_1_gate_and_arb import build_disjoint_calibration_split
from v2_2_1_scaling.bonsai_client import LlamaServerManager, query_nvidia_smi_vram_gb, resolve_gguf_path
from v2_2_1_scaling.nanbeige_compat import format_nanbeige_chat, load_nanbeige_4bit
from v2_2_ecc_hsrm.data_and_audit import load_svamp_ood_eval
from v2_hangul.data import get_frozen_eval_suites, verify_answer

CACHE_DIR = Path("v2_2_1_scaling/cache")
OUT_DIR = Path("v2_2_1_scaling/results")
SMOKE_PATH = OUT_DIR / "phase2_coresident_smoke.json"


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_cache(path: Path, data: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_eval_suites() -> dict[str, list[Any]]:
    frozen = get_frozen_eval_suites()
    suites = {
        "gsm8k": frozen["gsm8k"],
        "math500": frozen["math500"],
        "v1_p3_mix": frozen["v1_p3_mix"],
        "task1b_solve": frozen["task1b_solve"],
        "svamp_ood": load_svamp_ood_eval(max_samples=100, seed=42),
    }
    return suites


def _summarize_domain(rows: list[dict[str, Any]], items: list[Any], task_type: str) -> dict[str, Any]:
    n = len(rows)
    acc = sum(int(r["correct"]) for r in rows) / max(n, 1)
    toks = sum(int(r["tokens"]) for r in rows) / max(n, 1)
    ms = sum(float(r["wall_ms"]) for r in rows) / max(n, 1)
    out: dict[str, Any] = {
        "n": n,
        "accuracy": acc,
        "avg_tokens": toks,
        "avg_wall_ms": ms,
    }
    if task_type == "math500":
        by_lvl: dict[int, list[dict[str, Any]]] = {}
        for r, ex in zip(rows, items):
            lvl = int(getattr(ex, "difficulty", 3))
            by_lvl.setdefault(lvl, []).append(r)
        out["by_level"] = {
            str(lvl): {
                "n": len(sub),
                "accuracy": sum(int(x["correct"]) for x in sub) / max(len(sub), 1),
                "avg_tokens": sum(int(x["tokens"]) for x in sub) / max(len(sub), 1),
                "avg_wall_ms": sum(float(x["wall_ms"]) for x in sub) / max(len(sub), 1),
            }
            for lvl, sub in sorted(by_lvl.items())
        }
    return out


def run_nanbeige_nl_baselines(suites: dict[str, list[Any]], batch_size: int = 8) -> tuple[dict[str, Any], float]:
    cache_path = CACHE_DIR / "nl_nanbeige.json"
    cache = _load_cache(cache_path)

    need_any = any(ex.example_id not in cache for items in suites.values() for ex in items)
    peak_vram = 0.0
    if need_any:
        model, tok, _ = load_nanbeige_4bit("Nanbeige/Nanbeige4.2-3B", device_map="cuda:0")
        peak_vram = max(peak_vram, query_nvidia_smi_vram_gb()["used_gb"])
        try:
            for dom, items in suites.items():
                todo = [ex for ex in items if ex.example_id not in cache]
                if not todo:
                    continue
                max_tok = 2048 if dom == "math500" else 1536
                print(f"[Nanbeige NL] {dom}: running {len(todo)}/{len(items)} (max_new={max_tok}, bs={batch_size})")
                for start in range(0, len(todo), batch_size):
                    chunk = todo[start : start + batch_size]
                    prompts = [
                        format_nanbeige_chat(
                            tok,
                            f"Solve the problem concisely step by step and give the final answer inside \\boxed{{...}}.\n\nProblem: {ex.receiver_query}",
                        )
                        for ex in chunk
                    ]
                    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        out = model.generate(
                            **enc,
                            max_new_tokens=max_tok,
                            do_sample=False,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                        )
                    batch_ms = (time.perf_counter() - t0) * 1000.0 / len(chunk)
                    in_len = int(enc["input_ids"].shape[1])
                    for j, ex in enumerate(chunk):
                        gen_ids = out[j, in_len:]
                        ntok = int((gen_ids != tok.eos_token_id).sum().item()) if tok.pad_token_id == tok.eos_token_id else int((gen_ids != tok.pad_token_id).sum().item())
                        txt = tok.decode(gen_ids, skip_special_tokens=True)
                        ok = bool(verify_answer(txt, ex.answer, ex.task_type))
                        cache[ex.example_id] = {
                            "domain": dom,
                            "correct": ok,
                            "tokens": max(1, ntok),
                            "wall_ms": batch_ms,
                            "output_tail": txt[-280:],
                        }
                    peak_vram = max(peak_vram, query_nvidia_smi_vram_gb()["used_gb"])
                    del enc, out
                    gc.collect()
                    torch.cuda.empty_cache()
                    _save_cache(cache_path, cache)
                    print(f"  [{dom} {min(start + batch_size, len(todo))}/{len(todo)}] vram={peak_vram:.2f}GB")
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    summary: dict[str, Any] = {}
    for dom, items in suites.items():
        rows = [cache[ex.example_id] for ex in items]
        summary[dom] = _summarize_domain(rows, items, dom)
    math_n = summary["gsm8k"]["n"] + summary["math500"]["n"] + summary["v1_p3_mix"]["n"]
    math_ok = (
        summary["gsm8k"]["accuracy"] * summary["gsm8k"]["n"]
        + summary["math500"]["accuracy"] * summary["math500"]["n"]
        + summary["v1_p3_mix"]["accuracy"] * summary["v1_p3_mix"]["n"]
    )
    summary["macro_math_3dom"] = math_ok / max(math_n, 1)
    return summary, peak_vram


def _select_bonsai_model() -> tuple[str, str, bool]:
    if SMOKE_PATH.exists():
        sm = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
        winner = (sm.get("bonsai_val50_comparison") or {}).get("winner", "")
        if winner == "Ternary-Bonsai-2-27B":
            return "prism-ml/Ternary-Bonsai-2-27B-gguf", "Ternary-Bonsai-2-27B-PTQ1_0.gguf", False
    return "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", True


def run_bonsai_nl_baselines(
    suites: dict[str, list[Any]],
    ctx_size: int = 8192,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    repo_id, gguf_file, use_mtp = _select_bonsai_model()
    gguf_path = resolve_gguf_path(repo_id, gguf_file)
    cache_path = CACHE_DIR / "nl_bonsai_medium.json"
    cache = _load_cache(cache_path)
    abl_cache_path = CACHE_DIR / "bonsai_medium_vs_xhigh_val40.json"
    abl_cache = _load_cache(abl_cache_path)

    val_suites, _ = build_disjoint_calibration_split(seed=20261)
    val40 = val_suites["gsm8k"][:20] + val_suites["math500"][:20]

    need_main = any(ex.example_id not in cache for items in suites.values() for ex in items)
    need_abl = any(f"{eff}:{ex.example_id}" not in abl_cache for eff in ("medium", "xhigh") for ex in val40)
    peak_vram = 0.0

    if need_main or need_abl:
        with LlamaServerManager(gguf_path, ctx_size=ctx_size, use_mtp=use_mtp, kv_cache_type="q8_0") as srv:
            peak_vram = max(peak_vram, query_nvidia_smi_vram_gb()["used_gb"])
            for dom, items in suites.items():
                todo = [ex for ex in items if ex.example_id not in cache]
                if not todo:
                    continue
                print(f"[Bonsai-27B medium NL] {dom}: {len(todo)}/{len(items)}")
                for i, ex in enumerate(todo):
                    resp = srv.chat(
                        [
                            {"role": "system", "content": "You are a helpful math assistant. End your final answer inside \\boxed{...}."},
                            {"role": "user", "content": ex.receiver_query},
                        ],
                        max_tokens=4096,
                        reasoning_effort="medium",
                        temperature=0.0,
                        timeout_s=240.0,
                    )
                    ans_text = resp.content or resp.text
                    ok = bool(verify_answer(ans_text, ex.answer, ex.task_type))
                    cache[ex.example_id] = {
                        "domain": dom,
                        "correct": ok,
                        "tokens": resp.completion_tokens,
                        "wall_ms": resp.wall_ms,
                        "tok_s": resp.decode_tok_s,
                        "finish_reason": resp.finish_reason,
                        "output_tail": ans_text[-280:],
                    }
                    if (i + 1) % 10 == 0 or (i + 1) == len(todo):
                        peak_vram = max(peak_vram, query_nvidia_smi_vram_gb()["used_gb"])
                        _save_cache(cache_path, cache)
                        print(f"  [{dom} {i+1}/{len(todo)}] tok/s={resp.decode_tok_s:.1f} vram={peak_vram:.2f}GB")

            # medium vs xhigh ablation on 40 Disjoint Val math items
            for eff in ("medium", "xhigh"):
                todo_a = [ex for ex in val40 if f"{eff}:{ex.example_id}" not in abl_cache]
                if not todo_a:
                    continue
                print(f"[Bonsai-27B Val40 {eff}] running {len(todo_a)}")
                for i, ex in enumerate(todo_a):
                    resp = srv.chat(
                        [
                            {"role": "system", "content": "You are a helpful math assistant. End your final answer inside \\boxed{...}."},
                            {"role": "user", "content": ex.receiver_query},
                        ],
                        max_tokens=4096,
                        reasoning_effort=eff,
                        temperature=0.0,
                        timeout_s=240.0,
                    )
                    ans_text = resp.content or resp.text
                    ok = bool(verify_answer(ans_text, ex.answer, ex.task_type))
                    abl_cache[f"{eff}:{ex.example_id}"] = {
                        "effort": eff,
                        "domain": ex.task_type,
                        "correct": ok,
                        "tokens": resp.completion_tokens,
                        "wall_ms": resp.wall_ms,
                        "tok_s": resp.decode_tok_s,
                        "finish_reason": resp.finish_reason,
                    }
                    if (i + 1) % 10 == 0 or (i + 1) == len(todo_a):
                        _save_cache(abl_cache_path, abl_cache)

    summary: dict[str, Any] = {"model_repo": repo_id, "gguf_file": gguf_file, "use_mtp": use_mtp}
    for dom, items in suites.items():
        rows = [cache[ex.example_id] for ex in items]
        summary[dom] = _summarize_domain(rows, items, dom)
    math_n = summary["gsm8k"]["n"] + summary["math500"]["n"] + summary["v1_p3_mix"]["n"]
    math_ok = (
        summary["gsm8k"]["accuracy"] * summary["gsm8k"]["n"]
        + summary["math500"]["accuracy"] * summary["math500"]["n"]
        + summary["v1_p3_mix"]["accuracy"] * summary["v1_p3_mix"]["n"]
    )
    summary["macro_math_3dom"] = math_ok / max(math_n, 1)

    abl_summary: dict[str, Any] = {}
    for eff in ("medium", "xhigh"):
        rows_e = [abl_cache[f"{eff}:{ex.example_id}"] for ex in val40]
        abl_summary[eff] = {
            "n": len(rows_e),
            "accuracy": sum(int(r["correct"]) for r in rows_e) / max(len(rows_e), 1),
            "avg_tokens": sum(int(r["tokens"]) for r in rows_e) / max(len(rows_e), 1),
            "avg_wall_ms": sum(float(r["wall_ms"]) for r in rows_e) / max(len(rows_e), 1),
            "length_truncations": sum(1 for r in rows_e if r.get("finish_reason") == "length"),
        }
    return summary, abl_summary, peak_vram


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--ctx-size", type=int, default=8192)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suites = _build_eval_suites()
    nb_summary, nb_vram = run_nanbeige_nl_baselines(suites, batch_size=args.batch_size)
    bonsai_summary, med_vs_xhigh, bonsai_vram = run_bonsai_nl_baselines(suites, ctx_size=args.ctx_size)

    report = {
        "nanbeige_solo_nl": nb_summary,
        "bonsai_solo_nl_medium": bonsai_summary,
        "bonsai_medium_vs_xhigh_val40": med_vs_xhigh,
        "peak_vram_nanbeige_gb": nb_vram,
        "peak_vram_bonsai_gb": bonsai_vram,
    }
    out_path = OUT_DIR / "phase3_nl_baselines.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 3.1 NL baselines -> {out_path}")
    print(json.dumps({
        "nanbeige_macro": nb_summary["macro_math_3dom"],
        "bonsai_macro": bonsai_summary["macro_math_3dom"],
        "med_vs_xhigh": med_vs_xhigh,
    }, indent=2))


if __name__ == "__main__":
    main()
