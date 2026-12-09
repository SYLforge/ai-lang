"""Orthogonal Anchor-Suppressed Sculpting (Chisels 1-3), Active HSRM Error-Gradient Suppression, and PoE Intersection."""

from __future__ import annotations

import cmath
import collections
import contextlib
import decimal
import fractions
import functools
import io
import itertools
import math
import re
import signal
import time
from typing import Any, Sequence

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sympy.parsing.sympy_parser import parse_expr
from transformers import LogitsProcessor

from v2_1_interagent.v2_1_1_gate_and_arb import clean_answer_text
from v2_3_0_beta.anchors import (
    ANCHOR_DIM,
    ANCHOR_FAMILIES,
    WhitenedAnchorSpace,
    fwht_64_butterfly,
    orthogonal_distance,
)
from v2_hangul.data import _extract_balanced_boxed, verify_answer
from v2_hangul.stage3_sympy_prm import _TRANSFORMS, _latex_to_sympy_str


# Ultra-concise, strictly digit-free system instructions to avoid cutoffs across all chisels.
SYS_CHISEL2_ORTHO = (
    "You are an independent mathematical verification sculptor. "
    "Do NOT restate the problem, do NOT write prose paragraphs, markdown headings, or multi-line display math blocks. "
    "Write only brief compact inline equations deriving from first principles and conserved invariants, "
    "and ALWAYS end immediately with a final line formatted strictly as: Answer: <exact value>"
)

SYS_CHISEL2_NOSUPP = (
    "You are a mathematical problem verifier. "
    "Do NOT restate the problem, do NOT write prose paragraphs, markdown headings, or multi-line display math blocks. "
    "Verify or fix the prior steps with brief compact inline equations only, "
    "and ALWAYS end immediately with a final line formatted strictly as: Answer: <exact value>"
)

SYS_CHISEL3_ORTHO = (
    "Two reasoning traces diverged or remained incomplete. "
    "Do NOT restate the problem, write prose paragraphs, or output markdown headings. "
    "Use backward substitution and invariant conservation in brief inline equations only, "
    "and ALWAYS end immediately with a final line formatted strictly as: Answer: <exact value>"
)

SYS_CHISEL3_NOSUPP = (
    "Two prior reasoning attempts disagreed or were incomplete. "
    "Do NOT restate the problem, write prose paragraphs, or output markdown headings. "
    "Resolve the discrepancy using brief compact inline equations only, "
    "and ALWAYS end immediately with a final line formatted strictly as: Answer: <exact value>"
)

SYS_CHISEL3_PY_ORTHO = (
    "Write a concise self-contained Python program using sympy or math to solve the problem exactly. "
    "Avoid error-prone heuristics, verify domain constraints, assign the final value to ans, and print(ans). "
    "Output ONLY Python code with no prose or explanatory paragraphs."
)

SYS_CHISEL3_PY_NOSUPP = (
    "Write a concise Python program using sympy or math to solve the problem cleanly. "
    "Verify or fix prior candidates, assign the final value to ans, and print(ans). "
    "Output ONLY Python code with no prose."
)

_PROMPT_STATIC_CONSTANTS = (
    SYS_CHISEL2_ORTHO,
    SYS_CHISEL2_NOSUPP,
    SYS_CHISEL3_ORTHO,
    SYS_CHISEL3_NOSUPP,
    SYS_CHISEL3_PY_ORTHO,
    SYS_CHISEL3_PY_NOSUPP,
)

# Disallow any digits inside static prompt instructions & abstract templates.
_FORBIDDEN_PROMPT_DIGIT_RE = re.compile(r"\d")


def compute_hsrm_error_gradients(
    batched_hsrm: nn.Module,
    states: torch.Tensor,
    scalars: torch.Tensor,
    anchor_space: WhitenedAnchorSpace,
    batch_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Compute Active `0-ms HSRM` error gradient `g_err = d/dh log(1 - P_HSRM(h))` and project via `W_anchor`.

    `states`: `(N, 4, 3, 2560)` where slot `1` in dim=1 corresponds to `<Z_END>`.
    `scalars`: `(N, 24)`.
    """
    dev = next(batched_hsrm.parameters(), batched_hsrm.w1).device
    sp = WhitenedAnchorSpace.from_state_dict(anchor_space.to_state_dict()).to(dev)
    batched_hsrm.eval()

    n = int(states.shape[0])
    all_probs: list[torch.Tensor] = []
    all_g_err: list[torch.Tensor] = []
    all_g_anchor: list[torch.Tensor] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        st = states[start:end].detach().to(device=dev, dtype=torch.float32).requires_grad_(True)
        sc = scalars[start:end].detach().to(device=dev, dtype=torch.float32)
        with torch.enable_grad():
            probs = batched_hsrm(st, sc)
            log_err = torch.log(torch.clamp(1.0 - probs, min=1e-5))
            grad_st = torch.autograd.grad(log_err.sum(), st)[0]
            # Layer-mean error gradient at `<Z_END>` token position (dim=1, idx=1)
            g_err = grad_st[:, 1, :, :].mean(dim=1).detach()
            g_anchor = sp.project_gradient(g_err).detach()

        all_probs.append(probs.detach().cpu())
        all_g_err.append(g_err.cpu())
        all_g_anchor.append(g_anchor.cpu())

    return {
        "probs": torch.cat(all_probs, dim=0),
        "g_err": torch.cat(all_g_err, dim=0),
        "g_anchor": torch.cat(all_g_anchor, dim=0),
    }


def select_hsrm_guided_directive(
    r1: torch.Tensor | np.ndarray,
    g_anchor: torch.Tensor | np.ndarray,
    anchor_families: Sequence[str] | None = None,
    top_k_toxic: int = 2,
    top_k_keep: int = 2,
) -> dict[str, Any]:
    """Suppress ONLY toxic anchors aligned with HSRM error gradient (`r1 * g_anchor > 0`), preserving sound ones."""
    fams = tuple(anchor_families) if anchor_families is not None else ANCHOR_FAMILIES
    v_r = r1.detach().cpu().float().numpy() if isinstance(r1, torch.Tensor) else np.asarray(r1, dtype=np.float32)
    v_g = g_anchor.detach().cpu().float().numpy() if isinstance(g_anchor, torch.Tensor) else np.asarray(g_anchor, dtype=np.float32)
    v_r = v_r.reshape(-1)
    v_g = v_g.reshape(-1)
    if v_r.shape[0] != ANCHOR_DIM or v_g.shape[0] != ANCHOR_DIM:
        raise ValueError(f"Expected {ANCHOR_DIM}-D vectors, got {v_r.shape[0]} and {v_g.shape[0]}")

    tox = v_r * v_g  # positive => correlated with error direction

    pos_idxs = [int(i) for i in np.argsort(-tox, kind="mergesort") if float(tox[i]) > 0.0]
    if not pos_idxs:
        # Fallback to top positive g_anchor if all tox <= 0
        pos_idxs = [int(np.argmax(v_g))]
    suppress_ids = pos_idxs[: max(1, int(top_k_toxic))]
    suppress_set = set(suppress_ids)

    neg_idxs = [int(i) for i in np.argsort(tox, kind="mergesort") if float(tox[i]) < 0.0 and int(i) not in suppress_set]
    preserve_ids = neg_idxs[: max(1, int(top_k_keep))]

    # Orthogonal clean anchor: minimum |r1| among non-toxic anchors (tox <= 0)
    non_tox = [int(i) for i in np.argsort(np.abs(v_r), kind="mergesort") if int(i) not in suppress_set]
    ortho_candidates = [i for i in non_tox if float(tox[i]) <= 0.0] or non_tox
    ortho_id = int(ortho_candidates[0])

    # Diagnostic: how often naive blind Top-4 |r1| suppresses non-toxic / sound anchors (`tox <= 0`)
    blind_top4 = [int(i) for i in np.argsort(-np.abs(v_r), kind="mergesort")[:4]]
    blind_false_hits = sum(1 for i in blind_top4 if float(tox[i]) <= 0.0)

    return {
        "mode": "hsrm_guided",
        "suppress_ids": suppress_ids,
        "suppress_families": [fams[i].replace("_", " ") for i in suppress_ids],
        "preserve_ids": preserve_ids,
        "preserve_families": [fams[i].replace("_", " ") for i in preserve_ids],
        "ortho_id": ortho_id,
        "ortho_family": fams[ortho_id].replace("_", " "),
        "blind_top4_false_suppression_rate": float(blind_false_hits / 4.0),
    }


def benchmark_fused_hsrm_anchor_fwht(
    batched_hsrm: nn.Module,
    anchor_space: WhitenedAnchorSpace,
    sample_state: torch.Tensor,
    sample_scalar: torch.Tensor,
    n_iters: int = 2000,
) -> dict[str, Any]:
    """Capture single-sample (`B=1`) CUDA Graph fusing `0-ms HSRM + Pre-Fused W_anchor + FWHT Ternary`."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batched_hsrm = batched_hsrm.to(dev).eval()
    sp = WhitenedAnchorSpace.from_state_dict(anchor_space.to_state_dict()).to(dev)

    st_buf = sample_state[:1].detach().to(device=dev, dtype=torch.float32).contiguous()
    sc_buf = sample_scalar[:1].detach().to(device=dev, dtype=torch.float32).contiguous()
    h_buf = st_buf[:, 1, :, :].mean(dim=1).contiguous()  # [1, 2560]

    def _fused_step() -> tuple[torch.Tensor, torch.Tensor]:
        prob = batched_hsrm(st_buf, sc_buf)
        r = F.normalize(F.linear(h_buf, sp.W_anchor, sp.b), dim=-1)
        rem_hat = fwht_64_butterfly(r)
        rms = torch.sqrt((rem_hat * rem_hat).mean(dim=-1, keepdim=True) + 1e-12)
        thr = 0.45 * rms
        trits = torch.where(rem_hat > thr, 1, torch.where(rem_hat < -thr, -1, 0))
        return prob, trits

    with torch.inference_mode():
        if dev.type == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(10):
                    _ = _fused_step()
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                p_out, t_out = _fused_step()

            for _ in range(50):
                g.replay()
            torch.cuda.synchronize()
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(n_iters):
                g.replay()
            ev_e.record()
            torch.cuda.synchronize()
            fused_b1_ms = ev_s.elapsed_time(ev_e) / float(n_iters)
            _ = (p_out, t_out)
        else:
            t0 = time.perf_counter()
            for _ in range(n_iters):
                _ = _fused_step()
            fused_b1_ms = ((time.perf_counter() - t0) * 1000.0) / float(n_iters)

    # Also measure single-sample active HSRM error-gradient latency (run ONLY on flagged items)
    g_st = st_buf.clone().requires_grad_(True)
    for _ in range(20):
        probs = batched_hsrm(g_st, sc_buf)
        grad = torch.autograd.grad(torch.log(torch.clamp(1.0 - probs, min=1e-5)).sum(), g_st)[0]
        _ = sp.project_gradient(grad[:, 1, :, :].mean(dim=1))

    if dev.type == "cuda":
        torch.cuda.synchronize()
        ev_gs = torch.cuda.Event(enable_timing=True)
        ev_ge = torch.cuda.Event(enable_timing=True)
        ev_gs.record()
        for _ in range(200):
            probs = batched_hsrm(g_st, sc_buf)
            grad = torch.autograd.grad(torch.log(torch.clamp(1.0 - probs, min=1e-5)).sum(), g_st)[0]
            _ = sp.project_gradient(grad[:, 1, :, :].mean(dim=1))
        ev_ge.record()
        torch.cuda.synchronize()
        grad_b1_ms = ev_gs.elapsed_time(ev_ge) / 200.0
    else:
        t0 = time.perf_counter()
        for _ in range(200):
            probs = batched_hsrm(g_st, sc_buf)
            grad = torch.autograd.grad(torch.log(torch.clamp(1.0 - probs, min=1e-5)).sum(), g_st)[0]
            _ = sp.project_gradient(grad[:, 1, :, :].mean(dim=1))
        grad_b1_ms = ((time.perf_counter() - t0) * 1000.0) / 200.0

    fused_us = fused_b1_ms * 1000.0
    token_ms_ref = 20.0
    return {
        "fused_hsrm_anchor_fwht_b1_ms": round(fused_b1_ms, 5),
        "fused_hsrm_anchor_fwht_b1_us": round(fused_us, 2),
        "under_0_25ms": bool(fused_b1_ms < 0.25),
        "pct_of_single_token_20ms": round((fused_b1_ms / token_ms_ref) * 100.0, 3),
        "active_hsrm_grad_b1_ms": round(grad_b1_ms, 4),
        "n_graph_replays": int(n_iters),
    }


def build_chisel2_prompt(
    query: str,
    ortho: bool = True,
    structural_hint: str = "",
    anchor_directive: dict[str, Any] | None = None,
    anchored_draft_ans: str = "",
    anchored_reg_summary: str = "",
) -> tuple[str, str]:
    """Return `(sys_msg, user_msg)` for Chisel 2 with zero concrete numeric examples."""
    sys_msg = SYS_CHISEL2_ORTHO if ortho else SYS_CHISEL2_NOSUPP
    q_clean = (query or "").strip()
    if ortho:
        parts: list[str] = [f"Problem:\n{q_clean}"]
        if anchor_directive:
            toxic_fams = ", ".join(anchor_directive.get("suppress_families", [])) or "surface heuristic"
            preserve_fams = ", ".join(anchor_directive.get("preserve_families", []))
            ortho_f = str(anchor_directive.get("ortho_family", "invariant conservation")).strip()
            if preserve_fams:
                parts.append(
                    f"HSRM Guard: Avoid error-prone framing ({toxic_fams}); "
                    f"preserve sound ({preserve_fams}) structure using {ortho_f} in brief inline equations only."
                )
            else:
                parts.append(
                    f"HSRM Guard: Suppress framing ({toxic_fams}) and derive independently "
                    f"using {ortho_f} in brief inline equations only."
                )
        if structural_hint:
            parts.append(f"Focus: {structural_hint.strip()}")
        parts.append("Write compact inline equations only and end immediately with 'Answer: <exact value>'.")
        user_msg = "\n\n".join(parts)
    else:
        prior_lines: list[str] = []
        if anchored_reg_summary.strip():
            prior_lines.append(f"Prior Draft Steps: {anchored_reg_summary.strip()}")
        if anchored_draft_ans.strip():
            prior_lines.append(f"Prior Draft Answer: {anchored_draft_ans.strip()}")
        prior_blk = ("\n\n" + "\n".join(prior_lines)) if prior_lines else ""
        user_msg = (
            f"Problem:\n{q_clean}{prior_blk}\n\n"
            "Verify with compact inline equations only and end immediately with 'Answer: <exact value>'."
        )
    return sys_msg, user_msg


def build_chisel3_prompt(
    query: str,
    ans_a: str,
    ans_b: str,
    ortho: bool = True,
    flag_a: str = "",
    flag_b: str = "",
    joint_directive: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Return `(sys_msg, user_msg)` for Chisel 3 contrastive adjudication."""
    sys_msg = SYS_CHISEL3_ORTHO if ortho else SYS_CHISEL3_NOSUPP
    q_clean = (query or "").strip()
    ca = (ans_a or "").strip() or "incomplete"
    cb = (ans_b or "").strip() or "incomplete"
    fa = f" ({flag_a})" if flag_a else ""
    fb = f" ({flag_b})" if flag_b else ""
    if ortho:
        dir_txt = ""
        if joint_directive:
            toxic_fams = ", ".join(joint_directive.get("suppress_families", [])) or "surface heuristic"
            preserve_fams = ", ".join(joint_directive.get("preserve_families", []))
            ortho_f = str(joint_directive.get("ortho_family", "backward substitution")).strip()
            keep_seg = f"; preserve ({preserve_fams})" if preserve_fams else ""
            dir_txt = f"\nHSRM Guard: Reject toxic ({toxic_fams}){keep_seg}; resolve via {ortho_f}.\n"
        user_msg = (
            f"Problem:\n{q_clean}\n\n"
            f"Candidates:\n- Alpha: {ca}{fa}\n- Beta: {cb}{fb}{dir_txt}\n\n"
            "Test constraints via backward substitution using brief inline equations only "
            "and end immediately with 'Answer: <exact value>'."
        )
    else:
        user_msg = (
            f"Problem:\n{q_clean}\n\n"
            f"Prior Candidates:\n- Alpha: {ca}\n- Beta: {cb}\n\n"
            "Resolve using brief inline equations only and end immediately with 'Answer: <exact value>'."
        )
    return sys_msg, user_msg


_ALLOWED_PY_MODULES = {
    "math": math,
    "sympy": sp,
    "sp": sp,
    "fractions": fractions,
    "itertools": itertools,
    "cmath": cmath,
    "collections": collections,
    "functools": functools,
    "decimal": decimal,
}


def _safe_sandbox_import(name: str, *args: Any, **kwargs: Any) -> Any:
    del args, kwargs
    root = str(name).split(".")[0]
    if root in _ALLOWED_PY_MODULES:
        return _ALLOWED_PY_MODULES[root]
    raise ImportError(f"Blocked module import in Chisel 3 sandbox: {name}")


def safe_exec_sympy_code(code: str, timeout_s: int = 2) -> tuple[str, bool, str]:
    """Deterministically execute Chisel 3 Python/SymPy code in an isolated, time-bounded sandbox."""
    raw_code = (code or "").strip()
    if not raw_code:
        return "", False, "empty_code"
    # Strip markdown fences if present
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", raw_code, flags=re.S)
    clean_code = fenced[-1].strip() if fenced else raw_code.split("```")[0].strip()
    if not clean_code:
        return "", False, "empty_after_fence"

    buf = io.StringIO()
    base_builtins = __builtins__.__dict__ if hasattr(__builtins__, "__dict__") else __builtins__
    safe_builtins = dict(base_builtins)
    for bad in ("open", "exec", "eval", "compile", "input", "breakpoint", "__import__", "exit", "quit", "help"):
        safe_builtins.pop(bad, None)
    safe_builtins["__import__"] = _safe_sandbox_import
    safe_builtins["print"] = lambda *a, **k: print(*a, file=buf, **k)

    env: dict[str, Any] = {
        "math": math,
        "sp": sp,
        "sympy": sp,
        "Fraction": fractions.Fraction,
        "itertools": itertools,
        "Decimal": decimal.Decimal,
    }

    def _timeout_handler(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Sandbox exceeded {timeout_s}s timeout")

    prev_handler = signal.getsignal(signal.SIGALRM) if hasattr(signal, "SIGALRM") else None
    try:
        if hasattr(signal, "SIGALRM"):
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(max(1, int(timeout_s)))
        with contextlib.redirect_stdout(buf):
            exec(clean_code, {"__builtins__": safe_builtins, **env}, env)
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
        lines = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]
        raw_out = lines[-1] if lines else ""
        if not raw_out:
            for key in ("ans", "answer", "result", "res", "final_answer"):
                if key in env and env[key] is not None:
                    raw_out = str(env[key]).strip()
                    break
        if not raw_out:
            return "", False, "no_stdout"
        cleaned = clean_answer_text(raw_out)
        if not cleaned or cleaned.lower() in ("nan", "inf", "-inf", "none", "null"):
            return "", False, "invalid_output"
        return cleaned, True, "ok"
    except TimeoutError:
        return "", False, "err:TimeoutError"
    except Exception as exc:
        return "", False, f"err:{type(exc).__name__}"
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)


class StopCodeFenceProcessor(LogitsProcessor):
    """Stop batch sequence immediately once closing ``` fence appears after Python generation."""

    def __init__(self, tok: Any, prompt_len: int, eos_id: int) -> None:
        self.tok = tok
        self.prompt_len = int(prompt_len)
        self.eos_id = int(eos_id)
        self.done: set[int] = set()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len >= 8 and gen_len % 2 == 0:
            rows = input_ids[:, self.prompt_len :].detach().cpu().tolist()
            for bi, seq in enumerate(rows):
                if bi in self.done:
                    continue
                tail = self.tok.decode(seq[-8:], skip_special_tokens=True)
                if "```" in tail:
                    self.done.add(bi)
        if self.done:
            for bi in self.done:
                if bi < int(scores.shape[0]):
                    scores[bi].fill_(-1e4)
                    scores[bi, self.eos_id] = 20.0
        return scores


def build_chisel3_py_prompt(
    query: str,
    ortho: bool = True,
    joint_directive: dict[str, Any] | None = None,
    ans_a: str = "",
    ans_b: str = "",
) -> tuple[str, str]:
    """Return `(sys_msg, user_msg)` for Sandboxed Executable-SymPy Chisel 3 (zero concrete digits in template)."""
    sys_msg = SYS_CHISEL3_PY_ORTHO if ortho else SYS_CHISEL3_PY_NOSUPP
    q_clean = (query or "").strip()
    if ortho:
        guard = ""
        if joint_directive:
            toxic = ", ".join(joint_directive.get("suppress_families", [])) or "surface shortcut"
            keep = ", ".join(joint_directive.get("preserve_families", []))
            keep_part = f"; preserve {keep}" if keep else ""
            guard = f"\n# HSRM Guard: avoid {toxic}{keep_part}\n"
        user_msg = f"Problem:\n{q_clean}{guard}"
    else:
        ca = (ans_a or "").strip() or "incomplete"
        cb = (ans_b or "").strip() or "incomplete"
        user_msg = f"Problem:\n{q_clean}\n\n# Prior candidates: Alpha={ca}, Beta={cb}\n"
    return sys_msg, user_msg


def verify_zero_numeric_examples() -> dict[str, Any]:
    """Verify static system prompts and abstract prompt wrappers contain zero concrete digits."""
    violations: list[str] = []
    for idx, txt in enumerate(_PROMPT_STATIC_CONSTANTS):
        if _FORBIDDEN_PROMPT_DIGIT_RE.search(txt):
            violations.append(f"static_const_{idx}")

    abstract_q = "Find the unknown target quantity satisfying the linear conservation relation."
    dummy_dir = {
        "suppress_ids": [0, 1],
        "suppress_families": ["additive balance conservation", "net change over sequential events"],
        "preserve_ids": [2, 3],
        "preserve_families": ["inverse backtracking from terminal state", "weighted total cost decomposition"],
        "ortho_id": 4,
        "ortho_family": "unit rate scaling and division",
    }
    for ortho in (True, False):
        sys2, usr2 = build_chisel2_prompt(
            abstract_q,
            ortho=ortho,
            structural_hint="Check units and boundary symmetry.",
            anchor_directive=dummy_dir if ortho else None,
            anchored_draft_ans="" if ortho else "alpha_ans",
            anchored_reg_summary="" if ortho else "step_alpha_rel",
        )
        sys3, usr3 = build_chisel3_prompt(
            abstract_q,
            "alpha_val",
            "beta_val",
            ortho=ortho,
            joint_directive=dummy_dir if ortho else None,
        )
        sys3p, usr3p = build_chisel3_py_prompt(
            abstract_q,
            ortho=ortho,
            joint_directive=dummy_dir if ortho else None,
            ans_a="alpha_val",
            ans_b="beta_val",
        )
        for tag, txt in (("s2", sys2), ("u2", usr2), ("s3", sys3), ("u3", usr3), ("s3p", sys3p), ("u3p", usr3p)):
            if _FORBIDDEN_PROMPT_DIGIT_RE.search(txt):
                violations.append(f"{tag}_ortho_{ortho}")

    return {"clean": len(violations) == 0, "violations": violations}


def find_text_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the primary text Transformer block `ModuleList` for Qwen3.5 or Gemma-4."""
    best: nn.ModuleList | None = None
    best_len = 0
    for name, mod in model.named_modules():
        low = name.lower()
        if any(skip in low for skip in ("vision", "visual", "audio", "mm_projector", "patch", "embed")):
            continue
        if isinstance(mod, nn.ModuleList) and len(mod) >= 16 and len(mod) > best_len:
            best = mod
            best_len = len(mod)
    if best is None:
        raise RuntimeError("Could not locate text decoder ModuleList (>=16 layers) on model.")
    return best


def default_probe_layer_indices(num_layers: int) -> tuple[int, int, int]:
    """Select 3 depth-balanced layer indices (`(15, 23, 31)` for 32 layers; `(20, 31, 41)` for 42 layers)."""
    if num_layers == 32:
        return (15, 23, 31)
    if num_layers == 42:
        return (20, 31, 41)
    return (max(0, num_layers // 2 - 1), max(0, (3 * num_layers) // 4 - 1), num_layers - 1)


class LastHiddenCollector:
    """Zero-overhead hook collector capturing multi-layer averaged hidden vectors at sequence boundary."""

    def __init__(self, model: nn.Module, layer_indices: Sequence[int] | None = None) -> None:
        self.layers = find_text_decoder_layers(model)
        self.num_layers = len(self.layers)
        self.layer_indices = tuple(layer_indices) if layer_indices is not None else default_probe_layer_indices(self.num_layers)
        self._handles: list[Any] = []
        self._step_buf: dict[int, list[torch.Tensor]] = {idx: [] for idx in self.layer_indices}
        self._prefill_full: dict[int, torch.Tensor | None] = {idx: None for idx in self.layer_indices}
        self.enabled: bool = False
        self.capture_mode: str = "generate"

    def __enter__(self) -> "LastHiddenCollector":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()

    def attach(self) -> None:
        self.detach()
        for lidx in self.layer_indices:
            def _make_hook(layer_id: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    if not self.enabled:
                        return
                    hs = out[0] if isinstance(out, (tuple, list)) else out
                    if not isinstance(hs, torch.Tensor) or hs.ndim != 3:
                        return
                    if self.capture_mode == "prefill_seq":
                        self._prefill_full[layer_id] = hs.detach().to(dtype=torch.float16, device="cpu")
                    else:
                        self._step_buf[layer_id].append(hs[:, -1, :].detach().to(dtype=torch.float16, device="cpu"))
                return _hook
            self._handles.append(self.layers[lidx].register_forward_hook(_make_hook(lidx)))

    def detach(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        self.reset()

    def reset(self) -> None:
        for idx in self.layer_indices:
            self._step_buf[idx].clear()
            self._prefill_full[idx] = None

    def extract_prefill_positions(self, pos_indices: Sequence[int]) -> torch.Tensor:
        """For batched `forward` (`capture_mode='prefill_seq'`), return unit-norm `[B, D]` float32 tensor."""
        per_layer: list[torch.Tensor] = []
        for idx in self.layer_indices:
            full = self._prefill_full[idx]
            if full is None:
                raise RuntimeError(f"Missing prefill hidden capture at layer {idx}")
            b = int(full.shape[0])
            rows = torch.stack([full[i, int(pos_indices[i]), :].float() for i in range(b)], dim=0)
            per_layer.append(F.normalize(rows, dim=-1))
        merged = torch.stack(per_layer, dim=0).mean(dim=0)
        return F.normalize(merged, dim=-1)

    def extract_generate_boundary(self, step_indices: Sequence[int]) -> torch.Tensor:
        """For batched `generate()` (`capture_mode='generate'`), extract final active reasoning step per batch item."""
        per_layer: list[torch.Tensor] = []
        for idx in self.layer_indices:
            steps = self._step_buf[idx]
            if not steps:
                raise RuntimeError(f"No generate steps captured at layer {idx}")
            n_steps = len(steps)
            rows = []
            for bi, st in enumerate(step_indices):
                clamped = max(0, min(int(st), n_steps - 1))
                rows.append(steps[clamped][bi].float())
            per_layer.append(F.normalize(torch.stack(rows, dim=0), dim=-1))
        merged = torch.stack(per_layer, dim=0).mean(dim=0)
        return F.normalize(merged, dim=-1)


def extract_sculptor_answer(raw_txt: str, hit_token_limit: bool = False) -> dict[str, Any]:
    """Robust answer extractor that detects real cutoffs while rescuing completed trailing values."""
    txt = (raw_txt or "").strip()
    if not txt:
        return {"ans": "", "has_explicit_tag": False, "is_cutoff": bool(hit_token_limit), "source": "empty"}

    m_ans = re.findall(r"(?:Final Answer|Answer)\s*[:：]\s*([^\n]+)", txt, flags=re.IGNORECASE)
    if m_ans:
        raw_last = m_ans[-1].strip()
        inner_boxed = _extract_balanced_boxed(raw_last)
        val = clean_answer_text(inner_boxed if inner_boxed else raw_last)
        if val:
            return {"ans": val, "has_explicit_tag": True, "is_cutoff": False, "source": "answer_tag"}

    boxed = _extract_balanced_boxed(txt)
    if boxed:
        val = clean_answer_text(boxed)
        if val:
            return {"ans": val, "has_explicit_tag": True, "is_cutoff": False, "source": "boxed"}

    m_hash = re.findall(r"####\s*([^\n]+)", txt)
    if m_hash:
        val = clean_answer_text(m_hash[-1])
        if val:
            return {"ans": val, "has_explicit_tag": True, "is_cutoff": False, "source": "hash"}

    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        if "therefore" in ln.lower() or "so the answer is" in ln.lower() or "hence" in ln.lower() or "=" in ln:
            part = ln.split("=")[-1] if "=" in ln else re.split(r"\bis\b", ln, flags=re.IGNORECASE)[-1]
            part = part.rstrip(".").strip()
            if part and part.count("(") == part.count(")") and part.count("{") == part.count("}"):
                cand = clean_answer_text(part)
                if cand and len(cand) <= 48 and not re.search(r"[a-zA-Z]{10,}", cand):
                    return {
                        "ans": cand,
                        "has_explicit_tag": False,
                        "is_cutoff": bool(hit_token_limit),
                        "source": "rescued_equation",
                    }

    return {"ans": "", "has_explicit_tag": False, "is_cutoff": bool(hit_token_limit), "source": "unextracted"}


def _norm_basic_str(s: str) -> str:
    val = clean_answer_text(str(s or ""))
    val = val.replace("$", "").replace(",", "").strip()
    val = re.sub(r"(\d)\.0+$", r"\1", val)
    return val.lower()


def answers_equivalent(a1: str, a2: str) -> bool:
    """Gold-free mathematical/symbolic equivalence check between two candidate answers."""
    n1 = _norm_basic_str(a1)
    n2 = _norm_basic_str(a2)
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True
    try:
        if verify_answer(n1, n2, "math"):
            return True
    except Exception:
        pass
    try:
        s1 = _latex_to_sympy_str(n1)
        s2 = _latex_to_sympy_str(n2)
        if not s1 or not s2 or len(s1) > 64 or len(s2) > 64:
            return False
        e1 = parse_expr(s1, transformations=_TRANSFORMS)
        e2 = parse_expr(s2, transformations=_TRANSFORMS)
        return bool(sp.simplify(e1 - e2) == 0)
    except Exception:
        return False


def compute_generation_confidence(
    mean_top1_lp: float,
    mean_margin: float,
    has_explicit_tag: bool,
    is_cutoff: bool,
    det_parity_ok: bool,
) -> float:
    """Compute bounded confidence in `[0.02, 0.98]` from logprob stats, completion, and parity."""
    z = (
        1.10
        + 1.80 * float(mean_top1_lp)
        + 0.22 * float(min(mean_margin, 6.0))
        + (0.75 if has_explicit_tag else -0.45)
        - (0.95 if is_cutoff else 0.0)
        + (0.45 if det_parity_ok else -1.10)
    )
    prob = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, z))))
    return float(max(0.02, min(0.98, prob)))


def _safe_logit(p: float) -> float:
    pc = max(0.02, min(0.98, float(p)))
    return float(math.log(pc / (1.0 - pc)))


def _fit_platt_1d(raw_probs: Sequence[float], labels: Sequence[bool], l2: float = 0.05) -> tuple[float, float]:
    """Deterministic 1D Platt scaling `P = sigmoid(a * logit(p) + b)` fitted strictly on Disjoint Val."""
    if len(raw_probs) < 6 or sum(int(bool(y)) for y in labels) in (0, len(labels)):
        return 1.0, 0.0
    xs = torch.tensor([_safe_logit(p) for p in raw_probs], dtype=torch.float64)
    ys = torch.tensor([1.0 if y else 0.0 for y in labels], dtype=torch.float64)
    a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=40)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        logits = a * xs + b
        loss = F.binary_cross_entropy_with_logits(logits, ys) + l2 * ((a - 1.0) ** 2 + b ** 2)
        loss.backward()
        return loss

    opt.step(_closure)
    a_val = float(max(0.25, min(3.0, a.item())))
    b_val = float(max(-2.5, min(2.5, b.item())))
    return a_val, b_val


def _apply_platt(p: float, a: float, b: float) -> float:
    z = max(-8.0, min(8.0, float(a) * _safe_logit(p) + float(b)))
    return float(max(0.02, min(0.98, 1.0 / (1.0 + math.exp(-z)))))


def score_poe_intersection(
    candidates: Sequence[dict[str, Any]],
    weights: Sequence[float] = (1.0, 1.15, 1.25),
    lambda_poe: float = 1.25,
    parity_bonus: float = 0.70,
    cutoff_penalty: float = 0.85,
    exec_bonus: float = 0.45,
) -> dict[str, Any]:
    """Product-of-Experts (PoE) constraint intersection with orthogonal anchor diversity bonus."""
    valid = [c for c in candidates if str(c.get("ans", "")).strip()]
    if not valid:
        return {
            "chosen_ans": "",
            "winning_cluster": [],
            "poe_score": -999.0,
            "mean_d_perp": 0.0,
            "cluster_scores": [],
        }

    clusters: list[list[dict[str, Any]]] = []
    for item in valid:
        placed = False
        for cl in clusters:
            if answers_equivalent(item["ans"], cl[0]["ans"]):
                cl.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])

    scored_clusters: list[dict[str, Any]] = []
    for cl in clusters:
        base_score = 0.0
        for item in cl:
            ch_idx = max(1, min(3, int(item.get("chisel", 1)))) - 1
            w = float(weights[ch_idx])
            logit_c = _safe_logit(float(item.get("conf", 0.5)))
            p_term = float(parity_bonus) if bool(item.get("parity_ok", True)) else -float(parity_bonus)
            c_term = -float(cutoff_penalty) if bool(item.get("is_cutoff", False)) else 0.0
            e_term = float(exec_bonus) if bool(item.get("exec_ok", False)) else 0.0
            b_prior = float(item.get("prior_bias", 0.0))
            base_score += w * logit_c + p_term + c_term + e_term + b_prior

        d_perps: list[float] = []
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                ri = cl[i].get("r")
                rj = cl[j].get("r")
                if ri is not None and rj is not None:
                    d_perps.append(orthogonal_distance(ri, rj))
        mean_d_perp = float(sum(d_perps) / len(d_perps)) if d_perps else 0.0
        ortho_bonus = float(lambda_poe) * float(len(d_perps)) * mean_d_perp
        total_score = float(base_score + ortho_bonus)

        rep = max(
            cl,
            key=lambda x: (
                0 if bool(x.get("is_cutoff", False)) else 1,
                1 if bool(x.get("exec_ok", False)) else 0,
                float(x.get("conf", 0.0)),
            ),
        )
        scored_clusters.append(
            {
                "rep_ans": str(rep["ans"]),
                "chisels": [int(x.get("chisel", 0)) for x in cl],
                "base_score": float(base_score),
                "mean_d_perp": float(mean_d_perp),
                "ortho_bonus": float(ortho_bonus),
                "total_score": float(total_score),
            }
        )

    best = max(scored_clusters, key=lambda s: (s["total_score"], len(s["chisels"])))
    return {
        "chosen_ans": best["rep_ans"],
        "winning_cluster": best["chisels"],
        "poe_score": best["total_score"],
        "mean_d_perp": best["mean_d_perp"],
        "cluster_scores": scored_clusters,
    }


def is_fast_path_eligible(
    rec: dict[str, Any],
    tau_fast: float,
    require_clean_sympy: bool = True,
) -> bool:
    """Chisel 1 Fast-Path eligibility check requiring high HSRM + parity + clean SymPy."""
    if not str(rec.get("qwen_ans", "")).strip():
        return False
    if not bool(rec.get("det_parity_ok", True)):
        return False
    if require_clean_sympy and int(rec.get("sympy_fail", 0)) > 0:
        return False
    return float(rec.get("hsrm_prob", 0.0)) >= float(tau_fast)


def evaluate_beta_policy(
    records: Sequence[dict[str, Any]],
    tau_fast_map: dict[str, float],
    tau_c3: float,
    weights: Sequence[float] = (1.0, 1.15, 1.25),
    lambda_poe: float = 1.25,
    parity_bonus: float = 0.70,
    cutoff_penalty: float = 0.85,
    exec_bonus: float = 0.45,
    platt_params: dict[str, tuple[float, float]] | None = None,
    domain_priors: dict[str, tuple[float, float, float]] | None = None,
    use_ortho: bool = True,
    domain_baselines_ms: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Simulate/evaluate the full 3-Chisel selective policy over precomputed Chisel 1-3 records."""
    c2_key = "chisel2_ortho" if use_ortho else "chisel2_nosupp"
    c3_key = "chisel3_ortho" if use_ortho else "chisel3_nosupp"
    a2, b2 = platt_params.get("c2", (1.0, 0.0)) if platt_params else (1.0, 0.0)
    a3, b3 = platt_params.get("c3", (1.0, 0.0)) if platt_params else (1.0, 0.0)

    per_item: list[dict[str, Any]] = []
    by_dom: dict[str, list[dict[str, Any]]] = {}

    for rec in records:
        dom = str(rec["domain"])
        tau_f = float(tau_fast_map.get(dom, tau_fast_map.get("default", 0.76)))
        pb1, pb2, pb3 = domain_priors.get(dom, domain_priors.get("default", (0.0, 0.0, 0.0))) if domain_priors else (0.0, 0.0, 0.0)
        total_ms = float(rec.get("qwen_ms", 0.0))
        q_ans = str(rec.get("qwen_ans", ""))
        q_conf = float(rec.get("hsrm_prob", 0.0))
        q_par = bool(rec.get("det_parity_ok", True))

        if is_fast_path_eligible(rec, tau_fast=tau_f):
            final_ans = q_ans
            route = "fast_chisel1"
            poe_info = {"mean_d_perp": 0.0, "winning_cluster": [1]}
        else:
            c2 = rec.get(c2_key) or {}
            c2_ans = str(c2.get("ans", ""))
            c2_conf = _apply_platt(float(c2.get("conf", 0.0)), a2, b2) if c2_ans else 0.0
            c2_par = bool(c2.get("parity_ok", True))
            c2_cut = bool(c2.get("is_cutoff", False))
            total_ms += float(c2.get("ms", 0.0))

            agree_12 = bool(q_ans and c2_ans and answers_equivalent(q_ans, c2_ans))
            skip_c3 = agree_12 and (not c2_cut) and c2_par and (max(q_conf, c2_conf) >= float(tau_c3))
            if skip_c3:
                cands = [
                    {"chisel": 1, "ans": q_ans, "conf": q_conf, "r": rec.get("r1"), "parity_ok": q_par, "is_cutoff": False, "prior_bias": pb1},
                    {"chisel": 2, "ans": c2_ans, "conf": c2_conf, "r": c2.get("r"), "parity_ok": c2_par, "is_cutoff": c2_cut, "prior_bias": pb2},
                ]
                poe_info = score_poe_intersection(
                    cands,
                    weights=weights,
                    lambda_poe=lambda_poe,
                    parity_bonus=parity_bonus,
                    cutoff_penalty=cutoff_penalty,
                    exec_bonus=exec_bonus,
                )
                final_ans = str(poe_info["chosen_ans"]) or c2_ans
                route = "agree_c1_c2"
            else:
                c3 = rec.get(c3_key) or {}
                c3_ans = str(c3.get("ans", ""))
                c3_exec_ok = bool(c3.get("exec_ok", False))
                c3_conf = _apply_platt(float(c3.get("conf", 0.0)), a3, b3) if c3_ans else 0.0
                c3_par = bool(c3.get("parity_ok", True))
                c3_cut = bool(c3.get("is_cutoff", False))
                total_ms += float(c3.get("ms", 0.0))

                cands = [
                    {"chisel": 1, "ans": q_ans, "conf": q_conf, "r": rec.get("r1"), "parity_ok": q_par, "is_cutoff": False, "prior_bias": pb1},
                    {"chisel": 2, "ans": c2_ans, "conf": c2_conf, "r": c2.get("r"), "parity_ok": c2_par, "is_cutoff": c2_cut, "prior_bias": pb2},
                ]
                if c3_ans:
                    cands.append(
                        {
                            "chisel": 3,
                            "ans": c3_ans,
                            "conf": c3_conf,
                            "r": c3.get("r"),
                            "parity_ok": c3_par,
                            "is_cutoff": c3_cut,
                            "exec_ok": c3_exec_ok,
                            "prior_bias": pb3,
                        }
                    )
                poe_info = score_poe_intersection(
                    cands,
                    weights=weights,
                    lambda_poe=lambda_poe,
                    parity_bonus=parity_bonus,
                    cutoff_penalty=cutoff_penalty,
                    exec_bonus=exec_bonus,
                )
                final_ans = str(poe_info["chosen_ans"]) or c2_ans or c3_ans or q_ans
                route = "poe_3chisel"

        ok = bool(final_ans and verify_answer(final_ans, rec["gold"], rec["task_type"]))
        q_ok = bool(rec.get("qwen_correct", False))
        row = {
            "example_id": rec["example_id"],
            "domain": dom,
            "route": route,
            "final_ans": final_ans,
            "gold": rec["gold"],
            "correct": ok,
            "qwen_correct": q_ok,
            "broken": bool(q_ok and not ok),
            "fixed": bool((not q_ok) and ok),
            "e2e_ms": float(total_ms),
            "mean_d_perp": float(poe_info.get("mean_d_perp", 0.0)),
            "winning_cluster": list(poe_info.get("winning_cluster", [])),
        }
        per_item.append(row)
        by_dom.setdefault(dom, []).append(row)

    dom_summary: dict[str, Any] = {}
    for dom, rows in by_dom.items():
        n = len(rows)
        acc = sum(1 for r in rows if r["correct"]) / float(n)
        ms = sum(r["e2e_ms"] for r in rows) / float(n)
        fp_rate = sum(1 for r in rows if r["route"] == "fast_chisel1") / float(n)
        c3_rate = sum(1 for r in rows if r["route"] == "poe_3chisel") / float(n)
        broken = sum(1 for r in rows if r["broken"])
        fixed = sum(1 for r in rows if r["fixed"])
        sp_up = (float(domain_baselines_ms[dom]) / ms) if (domain_baselines_ms and dom in domain_baselines_ms and ms > 0) else 1.0
        dom_summary[dom] = {
            "n": n,
            "acc": acc,
            "e2e_ms": ms,
            "speedup": sp_up,
            "fast_path_rate": fp_rate,
            "c3_rate": c3_rate,
            "broken": broken,
            "fixed": fixed,
        }

    return {"per_item": per_item, "domains": dom_summary}


def calibrate_beta_on_val(
    val_records: Sequence[dict[str, Any]],
    val_baselines_ms: dict[str, float],
    min_3dom_speedup: float = 1.18,
    min_5dom_speedup: float = 2.10,
) -> dict[str, Any]:
    """Platt-calibrate Chisel 2/3, fit Empirical-Bayes domain priors & jointly optimize strictly on Disjoint Val."""
    c2_probs, c2_ys = [], []
    c3_probs, c3_ys = [], []
    for rec in val_records:
        c2 = rec.get("chisel2_ortho")
        if c2 and str(c2.get("ans", "")).strip():
            c2_probs.append(float(c2.get("conf", 0.5)))
            c2_ys.append(bool(verify_answer(c2["ans"], rec["gold"], rec["task_type"])))
        c3 = rec.get("chisel3_ortho")
        if c3 and str(c3.get("ans", "")).strip():
            c3_probs.append(float(c3.get("conf", 0.5)))
            c3_ys.append(bool(verify_answer(c3["ans"], rec["gold"], rec["task_type"])))

    a2, b2 = _fit_platt_1d(c2_probs, c2_ys)
    a3, b3 = _fit_platt_1d(c3_probs, c3_ys)
    platt_params = {"c2": (round(a2, 4), round(b2, 4)), "c3": (round(a3, 4), round(b3, 4))}

    precomp: list[dict[str, Any]] = []
    for rec in val_records:
        dom = str(rec["domain"])
        q_ans = str(rec.get("qwen_ans", ""))
        q_ok = bool(rec.get("qwen_correct", False))
        c2 = rec.get("chisel2_ortho") or {}
        c3 = rec.get("chisel3_ortho") or {}
        c2_ans = str(c2.get("ans", ""))
        c3_ans = str(c3.get("ans", ""))
        c2_ok = bool(c2_ans and verify_answer(c2_ans, rec["gold"], rec["task_type"]))
        c3_ok = bool(c3_ans and verify_answer(c3_ans, rec["gold"], rec["task_type"]))
        eq12 = bool(q_ans and c2_ans and answers_equivalent(q_ans, c2_ans))
        eq13 = bool(q_ans and c3_ans and answers_equivalent(q_ans, c3_ans))
        eq23 = bool(c2_ans and c3_ans and answers_equivalent(c2_ans, c3_ans))
        r1, r2, r3 = rec.get("r1"), c2.get("r"), c3.get("r")
        d12 = orthogonal_distance(r1, r2) if (r1 is not None and r2 is not None) else 0.0
        d13 = orthogonal_distance(r1, r3) if (r1 is not None and r3 is not None) else 0.0
        d23 = orthogonal_distance(r2, r3) if (r2 is not None and r3 is not None) else 0.0
        precomp.append(
            {
                "rec": rec,
                "dom": dom,
                "has_c3": bool(c3_ans),
                "q_ans": q_ans,
                "q_conf": float(rec.get("hsrm_prob", 0.0)),
                "q_par": bool(rec.get("det_parity_ok", True)),
                "q_ok": q_ok,
                "q_ms": float(rec.get("qwen_ms", 0.0)),
                "c2_ans": c2_ans,
                "c2_conf": _apply_platt(float(c2.get("conf", 0.0)), a2, b2) if c2_ans else 0.0,
                "c2_par": bool(c2.get("parity_ok", True)),
                "c2_cut": bool(c2.get("is_cutoff", False)),
                "c2_ms": float(c2.get("ms", 0.0)),
                "c2_ok": c2_ok,
                "c3_ans": c3_ans,
                "c3_conf": _apply_platt(float(c3.get("conf", 0.0)), a3, b3) if c3_ans else 0.0,
                "c3_par": bool(c3.get("parity_ok", True)),
                "c3_cut": bool(c3.get("is_cutoff", False)),
                "c3_exec": bool(c3.get("exec_ok", False)),
                "c3_ms": float(c3.get("ms", 0.0)),
                "c3_ok": c3_ok,
                "eq12": eq12,
                "eq13": eq13,
                "eq23": eq23,
                "d12": d12,
                "d13": d13,
                "d23": d23,
            }
        )

    # Fit Empirical-Bayes Domain Priors purely from Disjoint Val disagreement items
    def _laplace_logodds(k_hits: int, n_tot: int) -> float:
        if n_tot <= 0:
            return 0.0
        val = math.log((float(k_hits) + 1.0) / (float(n_tot - k_hits) + 1.0))
        return round(float(max(-1.2, min(1.2, val))), 4)

    domain_priors: dict[str, tuple[float, float, float]] = {}
    for dom in ("gsm8k", "math500", "vr"):
        dis = [p for p in precomp if p["dom"] == dom and p["has_c3"]]
        n_d = len(dis)
        if n_d == 0:
            domain_priors[dom] = (0.0, 0.0, 0.0)
        else:
            b1 = _laplace_logodds(sum(int(p["q_ok"]) for p in dis), n_d)
            b2_p = _laplace_logodds(sum(int(p["c2_ok"]) for p in dis), n_d)
            b3_p = _laplace_logodds(sum(int(p["c3_ok"]) for p in dis), n_d)
            domain_priors[dom] = (b1, b2_p, b3_p)
    domain_priors["v1_p3_mix"] = domain_priors.get("vr", (0.0, 0.0, 0.0))
    domain_priors["svamp_ood"] = domain_priors.get("gsm8k", (0.0, 0.0, 0.0))
    domain_priors["task1b_solve"] = (0.0, 0.0, 0.0)
    domain_priors["default"] = domain_priors.get("gsm8k", (0.0, 0.0, 0.0))

    math_val_doms = ("gsm8k", "math500", "vr")
    math_weights = {"gsm8k": 60, "math500": 60, "vr": 40}
    tau_grid_gsm = (0.76, 0.80, 0.84, 0.88)
    tau_grid_math = (0.68, 0.72, 0.76, 0.80)
    tau_grid_vr = (0.70, 0.74, 0.78)
    tau_t1b = 0.65

    def _eval_fast_dom(dom: str, tf: float, tau_c3: float, w2: float, w3: float, b_exec: float, lam: float) -> tuple[float, float, int]:
        items = [p for p in precomp if p["dom"] == dom]
        if not items:
            return 1.0, float(val_baselines_ms.get(dom, 1000.0)), 0
        pb1, pb2, pb3 = domain_priors.get(dom, domain_priors["default"])
        hits = 0
        tot_ms = 0.0
        broken = 0
        for p in items:
            rec = p["rec"]
            if is_fast_path_eligible(rec, tau_fast=tf):
                ok = p["q_ok"]
                ms = p["q_ms"]
            else:
                ms = p["q_ms"] + p["c2_ms"]
                skip_c3 = p["eq12"] and (not p["c2_cut"]) and p["c2_par"] and (max(p["q_conf"], p["c2_conf"]) >= tau_c3)
                if skip_c3:
                    ok = p["c2_ok"]
                else:
                    ms += p["c3_ms"]
                    s1 = (1.0 * _safe_logit(p["q_conf"]) + (0.70 if p["q_par"] else -0.70) + pb1) if p["q_ans"] else -1e6
                    s2 = (w2 * _safe_logit(p["c2_conf"]) + (0.70 if p["c2_par"] else -0.70) - (0.85 if p["c2_cut"] else 0.0) + pb2) if p["c2_ans"] else -1e6
                    s3 = (w3 * _safe_logit(p["c3_conf"]) + (0.70 if p["c3_par"] else -0.70) - (0.85 if p["c3_cut"] else 0.0) + (b_exec if p["c3_exec"] else 0.0) + pb3) if p["c3_ans"] else -1e6
                    cands_info = []
                    if p["q_ans"]:
                        cands_info.append((1, s1, p["q_ok"]))
                    if p["c2_ans"]:
                        cands_info.append((2, s2, p["c2_ok"]))
                    if p["c3_ans"]:
                        cands_info.append((3, s3, p["c3_ok"]))
                    if not cands_info:
                        ok = False
                    else:
                        cls: list[list[tuple[int, float, bool]]] = []
                        for ci in cands_info:
                            put = False
                            for cl in cls:
                                rep_i = cl[0][0]
                                pair = (min(ci[0], rep_i), max(ci[0], rep_i))
                                is_eq = p["eq12"] if pair == (1, 2) else (p["eq13"] if pair == (1, 3) else p["eq23"])
                                if is_eq:
                                    cl.append(ci)
                                    put = True
                                    break
                            if not put:
                                cls.append([ci])
                        best_sc = -1e9
                        ok = False
                        for cl in cls:
                            sc = sum(x[1] for x in cl)
                            if len(cl) >= 2:
                                dps = []
                                ids = sorted(x[0] for x in cl)
                                for a_i in range(len(ids)):
                                    for b_i in range(a_i + 1, len(ids)):
                                        pr = (ids[a_i], ids[b_i])
                                        dps.append(p["d12"] if pr == (1, 2) else (p["d13"] if pr == (1, 3) else p["d23"]))
                                sc += lam * sum(dps)
                            if sc > best_sc:
                                best_sc = sc
                                ok = cl[0][2]
            hits += int(ok)
            tot_ms += ms
            if p["q_ok"] and not ok:
                broken += 1
        n = len(items)
        return hits / float(n), tot_ms / float(n), broken

    best_obj = -1e9
    best_params: dict[str, Any] = {}
    _t1b_acc, t1b_ms, _ = _eval_fast_dom("task1b_solve", tau_t1b, 0.55, 1.05, 1.05, 0.35, 1.5)
    t1b_sp = float(val_baselines_ms.get("task1b_solve", 2278.64)) / max(1.0, t1b_ms)
    relay_sp_ref = 1073.866 / 687.306

    for tau_c3 in (0.55, 0.68, 0.78):
        for w2 in (1.05, 1.25):
            for w3 in (1.05, 1.25):
                for b_exec in (0.0, 0.35):
                    for lam in (0.75, 1.50, 2.50):
                        gsm_tbl = {tf: _eval_fast_dom("gsm8k", tf, tau_c3, w2, w3, b_exec, lam) for tf in tau_grid_gsm}
                        mth_tbl = {tf: _eval_fast_dom("math500", tf, tau_c3, w2, w3, b_exec, lam) for tf in tau_grid_math}
                        vr_tbl = {tf: _eval_fast_dom("vr", tf, tau_c3, w2, w3, b_exec, lam) for tf in tau_grid_vr}

                        for tg in tau_grid_gsm:
                            ag, mg, bg = gsm_tbl[tg]
                            sp_g = float(val_baselines_ms["gsm8k"]) / max(1.0, mg)
                            for tm in tau_grid_math:
                                am, mm, bm = mth_tbl[tm]
                                sp_m = float(val_baselines_ms["math500"]) / max(1.0, mm)
                                for tv in tau_grid_vr:
                                    av, mv, bv = vr_tbl[tv]
                                    sp_v = float(val_baselines_ms["vr"]) / max(1.0, mv)

                                    w_acc = (60.0 * ag + 60.0 * am + 40.0 * av) / 160.0
                                    sp_3 = (sp_g + sp_m + sp_v) / 3.0
                                    sp_5 = (sp_g + sp_m + sp_v + t1b_sp + relay_sp_ref) / 5.0
                                    tot_b = bg + bm + bv

                                    pen3 = 0.0 if sp_3 >= min_3dom_speedup else -0.80 * (min_3dom_speedup - sp_3)
                                    pen5 = 0.0 if sp_5 >= min_5dom_speedup else -0.60 * (min_5dom_speedup - sp_5)
                                    obj = w_acc - 0.002 * tot_b + 0.005 * min(sp_3, 2.2) + pen3 + pen5
                                    if obj > best_obj:
                                        best_obj = obj
                                        best_params = {
                                            "tg": tg,
                                            "tm": tm,
                                            "tv": tv,
                                            "tau_c3": tau_c3,
                                            "w2": w2,
                                            "w3": w3,
                                            "b_exec": b_exec,
                                            "lam": lam,
                                        }

    best_tau_map = {
        "gsm8k": float(best_params["tg"]),
        "math500": float(best_params["tm"]),
        "vr": float(best_params["tv"]),
        "task1b_solve": float(tau_t1b),
        "v1_p3_mix": float(best_params["tv"]),
        "svamp_ood": float(best_params["tg"]),
        "default": float(best_params["tg"]),
    }

    ev = evaluate_beta_policy(
        val_records,
        tau_fast_map=best_tau_map,
        tau_c3=best_params["tau_c3"],
        weights=(1.0, best_params["w2"], best_params["w3"]),
        lambda_poe=best_params["lam"],
        exec_bonus=best_params["b_exec"],
        platt_params=platt_params,
        domain_priors=domain_priors,
        use_ortho=True,
        domain_baselines_ms=val_baselines_ms,
    )
    ev_n = evaluate_beta_policy(
        val_records,
        tau_fast_map=best_tau_map,
        tau_c3=best_params["tau_c3"],
        weights=(1.0, best_params["w2"], best_params["w3"]),
        lambda_poe=best_params["lam"],
        exec_bonus=best_params["b_exec"],
        platt_params=platt_params,
        domain_priors=domain_priors,
        use_ortho=False,
        domain_baselines_ms=val_baselines_ms,
    )
    d_perp_ortho_vals = [float(r["mean_d_perp"]) for r in ev["per_item"] if r["route"] != "fast_chisel1" and r["mean_d_perp"] > 0]
    d_perp_nosupp_vals = [float(r["mean_d_perp"]) for r in ev_n["per_item"] if r["route"] != "fast_chisel1" and r["mean_d_perp"] > 0]
    mean_dp_o = sum(d_perp_ortho_vals) / float(len(d_perp_ortho_vals)) if d_perp_ortho_vals else 0.0
    mean_dp_n = sum(d_perp_nosupp_vals) / float(len(d_perp_nosupp_vals)) if d_perp_nosupp_vals else 0.0
    doms = ev["domains"]
    w_acc = sum(doms[d]["acc"] * math_weights[d] for d in math_val_doms if d in doms) / float(
        sum(math_weights[d] for d in math_val_doms if d in doms)
    )
    sp_3 = sum(doms[d]["speedup"] for d in math_val_doms if d in doms) / float(
        sum(1 for d in math_val_doms if d in doms)
    )
    total_broken = sum(doms[d]["broken"] for d in doms)

    return {
        "tau_fast_map": best_tau_map,
        "tau_c3": float(best_params["tau_c3"]),
        "weights": [1.0, float(best_params["w2"]), float(best_params["w3"])],
        "exec_bonus": float(best_params["b_exec"]),
        "lambda_poe": float(best_params["lam"]),
        "platt_params": platt_params,
        "domain_priors": {k: list(v) for k, v in domain_priors.items()},
        "val_math_weighted_acc": float(w_acc),
        "val_math_3dom_speedup": float(sp_3),
        "val_broken": int(total_broken),
        "val_mean_d_perp_ortho": float(mean_dp_o),
        "val_mean_d_perp_nosupp": float(mean_dp_n),
        "val_domains": doms,
    }
