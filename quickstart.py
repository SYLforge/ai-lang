"""30-Second Quickstart & CLI (`ai-lang-demo`) for AI-Lang v2.4.0."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Any


DEFAULT_HF_MODEL_REPO = "sanz7/ai-lang-v2.4.0-qwen3.5-4b"
DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_PROMPT = "If 3x + 7 = 28, what is the value of x^2 - 2x?"
SYS_NL_BASELINE = (
    "Solve the problem step by step carefully, then finish with a single line formatted as: "
    "Answer: <exact value>"
)


def resolve_model_source(model_dir: str | None = None, repo_root: Path | None = None) -> tuple[str, bool]:
    """Resolve explicit `--model-dir`, local release weights, or default Hugging Face Hub repo."""
    if model_dir:
        candidate = Path(model_dir)
        return str(model_dir), candidate.exists()
    root = repo_root if repo_root is not None else Path(__file__).resolve().parent
    local_merged = root / "v2_4_0_release" / "merged_models" / "qwen_release_bf16"
    if (local_merged / "config.json").exists():
        return str(local_merged), True
    return DEFAULT_HF_MODEL_REPO, False


def resolve_hsrm_path(
    hsrm_path: str | None = None,
    model_source: str = DEFAULT_HF_MODEL_REPO,
    is_local_model: bool = False,
    repo_root: Path | None = None,
) -> str | None:
    """Resolve `hsrm_release.pt` locally or from the Hugging Face model repository."""
    if hsrm_path:
        p = Path(hsrm_path)
        return str(p) if p.exists() else None
    if is_local_model:
        in_model = Path(model_source) / "hsrm_release.pt"
        if in_model.exists():
            return str(in_model)
    root = repo_root if repo_root is not None else Path(__file__).resolve().parent
    local_ckpt = root / "v2_4_0_release" / "checkpoints" / "hsrm_release.pt"
    if local_ckpt.exists():
        return str(local_ckpt)
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(repo_id=model_source, filename="hsrm_release.pt")
        return str(downloaded)
    except Exception:
        return None


def compute_wire_bytes(text: str) -> int:
    """Return UTF-8 wire byte count of a stripped reasoning packet."""
    return len((text or "").strip().encode("utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for `quickstart.py` / `ai-lang-demo`."""
    parser = argparse.ArgumentParser(
        prog="ai-lang-demo",
        description="Run AI-Lang v2.4.0 declarative inference (`pure` or `+kernel`) and optional NL comparison.",
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Reasoning problem prompt to solve.")
    parser.add_argument(
        "--mode",
        choices=["pure", "kernel"],
        default="pure",
        help="Execution mode: language-only `pure` or coprocessor-assisted `kernel`.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Local model directory or Hugging Face repo ID (defaults to local release weights or HF Hub).",
    )
    parser.add_argument(
        "--base-model-dir",
        type=str,
        default=DEFAULT_BASE_MODEL,
        help="Base model directory or Hugging Face repo ID used when `--compare-nl` is enabled.",
    )
    parser.add_argument("--hsrm-path", type=str, default=None, help="Optional path to `hsrm_release.pt`.")
    parser.add_argument(
        "--compare-nl",
        action="store_true",
        help="Also run standard step-by-step NL decoding on the base model and print a comparison table.",
    )
    parser.add_argument(
        "--always-verify-kernel",
        action="store_true",
        help="Force deterministic AI-Kernel verification even when HSRM fast-path accepts the Pure trace.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max generation tokens per pass.")
    parser.add_argument("--vram-limit-gb", type=float, default=10.0, help="Hard peak inference VRAM guard in GB.")
    parser.add_argument("--json-out", type=str, default=None, help="Optional file path to save structured JSON output.")
    return parser


def _ensure_safe_cuda_env() -> None:
    """Reject `expandable_segments:True`, which corrupts WDDM CUDA inference."""
    alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments:True" in alloc_conf:
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)


def _generate_single_with_hsrm(
    model: Any,
    tok: Any,
    prompt: str,
    hsrm_path: str | None,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Generate a single Pure Declarative trace and score it with `0-ms HSRM` + SymPy."""
    import torch
    from transformers import LogitsProcessorList

    from ai_lang.models.backbone import _reset_stale_rope_deltas
    from v2_1_interagent.stageA_textmas import _format_qwen_chat
    from v2_2_ecc_hsrm.hsrm import (
        DEFAULT_HSRM_LAYERS,
        BatchedHSRMEnsemble,
        RichLogprobCollector,
        ZeroOverheadHSRMCollector,
        extract_scalar_features,
        load_hsrm_ensemble,
    )
    from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
    from v2_4_0_declarative.declarative_format import (
        SYS_DECL_SOLVE,
        check_declarative_sympy_consistency,
        parse_declarative_trace,
    )
    from v2_4_0_declarative.train_declarative_oplora import _find_ans_token_start
    from v2_4_0_final.tiered_inference import _pack_anchored_states

    model.eval()
    eos_set = get_qwen_eos_ids(tok)
    eos_list = sorted(eos_set)
    primary_eos = int(tok.eos_token_id if tok.eos_token_id is not None else eos_list[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)

    formatted = _format_qwen_chat(tok, SYS_DECL_SOLVE, prompt)
    enc = tok([formatted], return_tensors="pt", truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
    plen = int(enc["input_ids"].shape[1])

    with torch.no_grad():
        with ZeroOverheadHSRMCollector(model, batch_size=1, max_steps=max_new_tokens, layer_indices=DEFAULT_HSRM_LAYERS) as col:
            lp_col = RichLogprobCollector(batch_size=1, max_steps=max_new_tokens, device="cuda")
            _reset_stale_rope_deltas(model)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_list,
                logits_processor=LogitsProcessorList([lp_col]),
                use_cache=True,
            )
            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            seq: list[int] = []
            hit_eos = False
            last_eos = primary_eos
            for tid in out[0, plen:].tolist():
                t_int = int(tid)
                if t_int in eos_set or t_int == pad_id:
                    hit_eos = True
                    if t_int in eos_set:
                        last_eos = t_int
                    break
                seq.append(t_int)

            n_take_h = min(col._step, len(seq) + (1 if hit_eos else 0))
            h_cat = (
                col.buffer[0, :n_take_h].detach().cpu()
                if n_take_h > 0
                else torch.zeros((1, len(DEFAULT_HSRM_LAYERS), 2560), dtype=torch.float16)
            )
            lp_cat = (
                lp_col.stats[0, : len(seq)].detach().cpu()
                if len(seq) > 0
                else torch.zeros((1, 3), dtype=torch.float32)
            )

    txt = tok.decode(seq, skip_special_tokens=True).strip()
    tr = parse_declarative_trace(txt)
    sym = check_declarative_sympy_consistency(tr)

    hsrm_prob: float | None = None
    hsrm_ms: float | None = None
    if hsrm_path is not None:
        seq_with_eos = seq + ([last_eos] if hit_eos else [])
        ans_tok_idx = _find_ans_token_start(tok, seq)
        marker_tid = seq[ans_tok_idx] if (0 <= ans_tok_idx < len(seq)) else -1
        sample_st = _pack_anchored_states(h_cat, seq_with_eos, id_z_end=marker_tid, eos_ids=eos_set)
        sc_vec = extract_scalar_features(
            token_stats=lp_cat,
            gen_ids=seq,
            id_z_end=marker_tid,
            eos_ids=eos_set,
            z_tok_count=ans_tok_idx,
            ans_tok_count=max(1, len(seq) - ans_tok_idx),
            n_steps=len(tr.steps),
            sympy_ok=int(sym["checked_numeric_equalities"] - sym["sympy_fail"]),
            sympy_fail=int(sym["sympy_fail"]),
            answer_consistency=1.0 if tr.check_line else 0.5,
            has_z_end=tr.has_explicit_answer,
            has_empty_ans=(not bool(tr.answer)),
            sample_states=sample_st,
            n_hyp=0,
            det_parity_ok=(sym["sympy_fail"] == 0),
        )
        probes, _ = load_hsrm_ensemble(hsrm_path, device="cuda")
        ens = BatchedHSRMEnsemble.from_probes(probes).to("cuda")
        st_cuda = sample_st.unsqueeze(0).to("cuda")
        sc_cuda = torch.tensor([sc_vec], dtype=torch.float32, device="cuda")
        with torch.no_grad():
            torch.cuda.synchronize()
            ht0 = time.perf_counter()
            hsrm_prob = float(ens(st_cuda, sc_cuda).item())
            torch.cuda.synchronize()
            hsrm_ms = (time.perf_counter() - ht0) * 1000.0
        del ens, probes, st_cuda, sc_cuda

    return {
        "trace": txt,
        "answer": tr.answer,
        "has_explicit_answer": bool(tr.has_explicit_answer),
        "n_steps": len(tr.steps),
        "sympy_fail": int(sym["sympy_fail"]),
        "tokens": len(seq),
        "wire_bytes": compute_wire_bytes(txt),
        "latency_ms": float(latency_ms),
        "hsrm_prob": hsrm_prob,
        "hsrm_ms": hsrm_ms,
    }


def _run_kernel_verification(model: Any, tok: Any, prompt: str, max_new_tokens: int = 384) -> dict[str, Any]:
    """Generate and execute deterministic Python via AI-Kernel without reloading model."""
    import torch

    from ai_lang.models.backbone import _reset_stale_rope_deltas
    from v2_1_interagent.stageA_textmas import _format_qwen_chat
    from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
    from v2_4_0_tournament.ai_kernel import build_ai_kernel_prompt, execute_ai_kernel

    eos_set = get_qwen_eos_ids(tok)
    eos_list = sorted(eos_set)
    primary_eos = int(tok.eos_token_id if tok.eos_token_id is not None else eos_list[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)

    sys_k, user_k = build_ai_kernel_prompt(prompt)
    formatted = _format_qwen_chat(tok, sys_k, user_k)
    enc = tok([formatted], return_tensors="pt", truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
    plen = int(enc["input_ids"].shape[1])

    with torch.no_grad():
        _reset_stale_rope_deltas(model)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_list,
            use_cache=True,
        )
        torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t0) * 1000.0

    seq = [int(t) for t in out[0, plen:].tolist() if int(t) not in eos_set and int(t) != pad_id]
    raw_code = tok.decode(seq, skip_special_tokens=True).strip()
    k_res = execute_ai_kernel(raw_code, timeout_s=2.0)
    return {
        "executed": True,
        "ans": k_res.ans,
        "exec_ok": bool(k_res.exec_ok),
        "cert_ok": bool(k_res.cert_ok),
        "exec_ms": float(k_res.exec_ms),
        "gen_ms": float(gen_ms),
        "total_ms": float(gen_ms + k_res.exec_ms),
        "tokens": len(seq),
        "wire_line": k_res.wire_line,
        "wire_bytes": compute_wire_bytes(k_res.wire_line),
    }


def _run_nl_baseline(base_model_source: str, prompt: str, max_new_tokens: int, vram_limit_gb: float) -> dict[str, Any]:
    """Run standard step-by-step natural-language CoT on the unadapted base model."""
    import torch

    from ai_lang.models.backbone import _reset_stale_rope_deltas
    from ai_lang.training import check_vram_guard, clear_cuda_cache
    from v2_1_interagent.stageA_textmas import _format_qwen_chat
    from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
    from v2_4_0_declarative.declarative_format import parse_declarative_trace
    from v2_4_0_release.release_inference import load_qwen_bf16_text_only

    torch.cuda.reset_peak_memory_stats()
    model, tok = load_qwen_bf16_text_only(base_model_source)
    model.eval()
    eos_set = get_qwen_eos_ids(tok)
    eos_list = sorted(eos_set)
    primary_eos = int(tok.eos_token_id if tok.eos_token_id is not None else eos_list[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)

    formatted = _format_qwen_chat(tok, SYS_NL_BASELINE, prompt)
    enc = tok([formatted], return_tensors="pt", truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
    plen = int(enc["input_ids"].shape[1])

    with torch.no_grad():
        _reset_stale_rope_deltas(model)
        _ = model.generate(
            **enc,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_list,
            use_cache=True,
        )
        torch.cuda.synchronize()

        _reset_stale_rope_deltas(model)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_list,
            use_cache=True,
        )
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

    seq = [int(t) for t in out[0, plen:].tolist() if int(t) not in eos_set and int(t) != pad_id]
    txt = tok.decode(seq, skip_special_tokens=True).strip()
    tr = parse_declarative_trace(txt)
    peak_vram = float(check_vram_guard(vram_limit_gb, context="quickstart_nl"))

    del model, out, enc
    gc.collect()
    clear_cuda_cache()

    return {
        "model": base_model_source,
        "trace": txt,
        "answer": tr.answer,
        "tokens": len(seq),
        "wire_bytes": compute_wire_bytes(txt),
        "latency_ms": float(latency_ms),
        "peak_vram_gb": round(peak_vram, 4),
    }


def run_quickstart(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end AI-Lang v2.4.0 quickstart on GPU and return structured telemetry."""
    _ensure_safe_cuda_env()
    import torch

    from ai_lang.models.backbone import _reset_stale_rope_deltas
    from ai_lang.training import check_vram_guard, clear_cuda_cache
    from v2_1_interagent.stageA_textmas import _format_qwen_chat
    from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
    from v2_4_0_declarative.declarative_format import SYS_DECL_SOLVE
    from v2_4_0_release.release_inference import load_qwen_bf16_text_only
    from v2_4_0_release.voi_router import consensus_pick_3way_release

    model_source, is_local = resolve_model_source(args.model_dir)
    hsrm_path = resolve_hsrm_path(args.hsrm_path, model_source=model_source, is_local_model=is_local)

    torch.cuda.reset_peak_memory_stats()
    model, tok = load_qwen_bf16_text_only(model_source)

    # Single 1-token warmup eliminates first-launch CUDA kernel compilation jitter from reported latency
    eos_set = get_qwen_eos_ids(tok)
    eos_list = sorted(eos_set)
    primary_eos = int(tok.eos_token_id if tok.eos_token_id is not None else eos_list[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    warm_enc = tok(
        [_format_qwen_chat(tok, SYS_DECL_SOLVE, args.prompt)],
        return_tensors="pt",
        truncation=True,
        max_length=1024,
        add_special_tokens=False,
    ).to("cuda")
    with torch.no_grad():
        _reset_stale_rope_deltas(model)
        _ = model.generate(
            **warm_enc,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_list,
            use_cache=True,
        )
        torch.cuda.synchronize()
    del warm_enc

    pure_out = _generate_single_with_hsrm(
        model=model,
        tok=tok,
        prompt=args.prompt,
        hsrm_path=hsrm_path,
        max_new_tokens=args.max_new_tokens,
    )

    final_ans = pure_out["answer"]
    route_taken = "pure_fast_path"
    total_ms = pure_out["latency_ms"]
    wire_bytes = pure_out["wire_bytes"]
    kernel_info: dict[str, Any] = {"executed": False}

    if args.mode == "kernel":
        need_kernel = bool(
            args.always_verify_kernel
            or pure_out["sympy_fail"] > 0
            or (not pure_out["has_explicit_answer"])
            or (pure_out["hsrm_prob"] is not None and pure_out["hsrm_prob"] < 0.88)
        )
        if need_kernel:
            kernel_info = _run_kernel_verification(model=model, tok=tok, prompt=args.prompt, max_new_tokens=384)
            final_ans, consensus_tag = consensus_pick_3way_release(
                q_ans=pure_out["answer"],
                k_ans=kernel_info["ans"],
                k_exec_ok=kernel_info["exec_ok"],
                k_cert_ok=kernel_info["cert_ok"],
                g_ans="",
                q_valid_struct=bool(pure_out["has_explicit_answer"] and pure_out["sympy_fail"] == 0),
                parse_p_valid=1.0,
            )
            route_taken = f"kernel_verified ({consensus_tag})"
            total_ms += kernel_info["total_ms"]
            if kernel_info["wire_bytes"] > 0 and consensus_tag in ("consensus_qk", "kernel_cert_priority", "kernel_exec_final"):
                wire_bytes = min(wire_bytes, kernel_info["wire_bytes"])

    peak_vram = float(check_vram_guard(args.vram_limit_gb, context="quickstart_ailang"))

    del model
    gc.collect()
    clear_cuda_cache()

    nl_baseline: dict[str, Any] | None = None
    if args.compare_nl:
        nl_baseline = _run_nl_baseline(
            base_model_source=args.base_model_dir,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            vram_limit_gb=args.vram_limit_gb,
        )
        peak_vram = max(peak_vram, float(nl_baseline["peak_vram_gb"]))

    return {
        "version": "2.4.0",
        "prompt": args.prompt,
        "mode": args.mode,
        "model_source": model_source,
        "is_local_model": is_local,
        "route": route_taken,
        "final_answer": final_ans,
        "latency_ms": round(float(total_ms), 2),
        "tokens": int(pure_out["tokens"]),
        "wire_bytes": int(wire_bytes),
        "sympy_fail": int(pure_out["sympy_fail"]),
        "hsrm_prob": (round(float(pure_out["hsrm_prob"]), 4) if pure_out["hsrm_prob"] is not None else None),
        "hsrm_ms": (round(float(pure_out["hsrm_ms"]), 4) if pure_out["hsrm_ms"] is not None else None),
        "trace": pure_out["trace"],
        "kernel": kernel_info,
        "peak_vram_gb": round(float(peak_vram), 4),
        "nl_baseline": nl_baseline,
    }


def format_demo_output(result: dict[str, Any]) -> str:
    """Format quickstart telemetry into a concise terminal report."""
    lines = [
        f"=== AI-Lang v{result.get('version', '2.4.0')} Demo ({result['mode']}) ===",
        f"Model      : {result['model_source']} ({'local' if result.get('is_local_model') else 'HF Hub'})",
        f"Route      : {result['route']}",
        f"Latency    : {result['latency_ms']:.2f} ms | Tokens: {result['tokens']} | Wire: {result['wire_bytes']} B",
        (
            f"Checks     : SymPy fail={result['sympy_fail']}"
            + (
                f" | 0-ms HSRM p={result['hsrm_prob']:.4f} ({result['hsrm_ms']:.3f} ms)"
                if result.get("hsrm_prob") is not None
                else ""
            )
        ),
        f"Peak VRAM  : {result['peak_vram_gb']:.4f} GB (limit <= 10.0 GB)",
        f"Final Ans  : {result['final_answer']}",
        "",
        "--- Declarative Trace ---",
        result.get("trace", ""),
    ]

    kernel = result.get("kernel") or {}
    if kernel.get("executed"):
        lines.extend(
            [
                "",
                "--- AI-Kernel Coprocessor ---",
                (
                    f"Status     : exec_ok={kernel['exec_ok']} | cert_ok={kernel['cert_ok']} | "
                    f"ans={kernel['ans']} | exec={kernel['exec_ms']:.2f} ms | wire='{kernel['wire_line']}'"
                ),
            ]
        )

    nl = result.get("nl_baseline")
    if nl:
        speedup = nl["latency_ms"] / max(float(result["latency_ms"]), 1e-6)
        tok_cut = nl["tokens"] / max(int(result["tokens"]), 1)
        byte_cut = nl["wire_bytes"] / max(int(result["wire_bytes"]), 1)
        lines.extend(
            [
                "",
                "--- Side-by-Side vs Standard NL CoT ---",
                f"{'System':20s} | {'Tokens':8s} | {'Wire Bytes':10s} | {'Latency (ms)':12s} | {'Answer'}",
                "-" * 74,
                f"{'Standard NL CoT':20s} | {nl['tokens']:8d} | {nl['wire_bytes']:10d} | {nl['latency_ms']:12.2f} | {nl['answer']}",
                f"{('AI-Lang ' + result['mode']):20s} | {result['tokens']:8d} | {result['wire_bytes']:10d} | {result['latency_ms']:12.2f} | {result['final_answer']}",
                f"Efficiency : {speedup:.2f}x faster | {tok_cut:.2f}x fewer tokens | {byte_cut:.2f}x fewer wire bytes",
            ]
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `quickstart.py` and `ai-lang-demo`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = run_quickstart(args)
    print(format_demo_output(result))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
