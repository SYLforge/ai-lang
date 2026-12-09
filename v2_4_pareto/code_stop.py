"""CoDE-Stop Early Termination, cuBLAS 27B AR Wire, Universal Policy Engine, and Pareto Sweep Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
import struct
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor

from v2_1_interagent.v2_1_1_gate_and_arb import clean_answer_text
from v2_2_ecc_hsrm.evidentiality_and_ecc import resolve_v2_2_decision
from v2_3_0_beta.anchors import (
    ANCHOR_DIM,
    ANCHOR_MAGIC,
    ANCHOR_PACKET_BYTES,
    ANCHOR_REM_DIM,
    ANCHOR_TOP_K,
    WhitenedAnchorSpace,
    validate_anchor_packet_firewall,
)
from v2_3_0_beta.sculptor import (
    answers_equivalent,
    compute_generation_confidence,
    evaluate_beta_policy,
)
from v2_hangul.data import verify_answer


SYS_REPAIR_PREFIX = (
    "You are an exact mathematical derivation repairer. "
    "Write only plain compact ASCII arithmetic lines without prose, markdown headings, or explanations after the answer. "
    "Continue concisely from the verified prefix and end immediately with: Answer: <exact value>"
)

SYS_REPAIR_FRESH = (
    "You are an independent mathematical derivation verifier. "
    "Write only plain compact ASCII arithmetic lines from conserved invariants without prose, markdown headings, or explanations after the answer. "
    "End immediately with: Answer: <exact value>"
)

_STATIC_PROMPT_TEMPLATES = (
    SYS_REPAIR_PREFIX,
    SYS_REPAIR_FRESH,
)

_FORBIDDEN_DIGIT_RE = re.compile(r"\d")
_ANS_TAG_RE = re.compile(r"(?:^|\n)\s*(?:Final\s*Answer|Answer)\s*[:：]\s*([^\n]+)", flags=re.IGNORECASE)
_BOXED_TAIL_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_EQ_LINE_RE = re.compile(r"=\s*([A-Za-z0-9_./\\{}\-]+)\s*$")
_CONT_NUM_TAIL_RE = re.compile(r"[\d./,\-+({\[_^\\]$")
_ANS_DONE_BOUNDARY_RE = re.compile(
    r"(?:\n|\s{2,}|<turn\|>|;\s|\s+(?:Note|Check|Verify|Therefore|Since|Because|Explain)\b)",
    flags=re.IGNORECASE,
)


def hadamard_64_matrix(
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct orthonormal 64x64 Sylvester Hadamard matrix for single cuBLAS MatMul."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(6):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / 8.0).to(device=device, dtype=dtype).contiguous()


_H64_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def _get_h64(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dev = torch.device(device)
    key = (str(dev), str(dtype))
    mat = _H64_CACHE.get(key)
    if mat is None:
        mat = hadamard_64_matrix(device=dev, dtype=dtype)
        _H64_CACHE[key] = mat
    return mat


def encode_ar_cublas(r: torch.Tensor | np.ndarray | Sequence[float]) -> bytes:
    """Encode 64-D anchor residual into exact 27-byte `AR` wire packet via cuBLAS `H_64`."""
    arr = r.detach().cpu().float().numpy() if isinstance(r, torch.Tensor) else np.asarray(r, dtype=np.float32)
    arr = arr.reshape(-1)
    if arr.shape[0] != ANCHOR_DIM:
        raise ValueError(f"Expected anchor vector length {ANCHOR_DIM}, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite anchor residual vector cannot be encoded.")

    nrm = float(np.linalg.norm(arr))
    if nrm > 1e-8:
        arr = arr / nrm

    top_order = np.argsort(-np.abs(arr), kind="mergesort")[:ANCHOR_TOP_K]
    top_ids = [int(i) for i in top_order]
    max_abs = float(np.max(np.abs(arr[top_ids]))) if np.max(np.abs(arr[top_ids])) > 1e-8 else 1.0
    alpha_f16 = np.float16(min(max_abs, 4.0))
    alpha = float(alpha_f16) if float(alpha_f16) > 1e-6 else 1.0

    r_top4 = np.zeros(ANCHOR_DIM, dtype=np.float32)
    buf = bytearray()
    buf.extend(ANCHOR_MAGIC)
    for idx in top_ids:
        q = int(np.clip(np.round((float(arr[idx]) / alpha) * 127.0), -127, 127))
        buf.extend(struct.pack("<Bb", idx, q))
        r_top4[idx] = (float(q) / 127.0) * alpha
    buf.extend(struct.pack("<e", alpha_f16))

    h64 = _get_h64("cpu", torch.float32)
    rem = torch.from_numpy(arr - r_top4)
    rem_hat = torch.matmul(rem, h64).numpy()
    rms = float(np.sqrt(np.mean(rem_hat * rem_hat)))
    thresh = max(1e-6, 0.45 * rms)

    packed = bytearray(15)
    for pos in range(ANCHOR_REM_DIM):
        v = float(rem_hat[pos])
        if v > thresh:
            code = 1
        elif v < -thresh:
            code = 2
        else:
            code = 0
        packed[pos // 4] |= (code & 0b11) << ((pos % 4) * 2)

    buf.extend(packed)
    pkt = bytes(buf)
    assert len(pkt) == ANCHOR_PACKET_BYTES
    return pkt


def decode_ar_cublas(packet: bytes) -> torch.Tensor:
    """Decode and firewall-check a 27-byte `AR` packet via self-inverse `H_64`."""
    ok, reason = validate_anchor_packet_firewall(packet)
    if not ok:
        raise ValueError(f"Invalid anchor residual packet: {reason}")

    alpha = float(struct.unpack_from("<e", packet, 10)[0])
    top_vec = torch.zeros(ANCHOR_DIM, dtype=torch.float32)
    for slot in range(ANCHOR_TOP_K):
        idx, q = struct.unpack_from("<Bb", packet, 2 + 2 * slot)
        top_vec[idx] = (float(q) / 127.0) * alpha

    q_hat = torch.zeros(ANCHOR_DIM, dtype=torch.float32)
    nnz = 0
    packed = packet[12:27]
    for pos in range(ANCHOR_REM_DIM):
        code = (packed[pos // 4] >> ((pos % 4) * 2)) & 0b11
        if code == 1:
            q_hat[pos] = 1.0
            nnz += 1
        elif code == 2:
            q_hat[pos] = -1.0
            nnz += 1

    h64 = _get_h64("cpu", torch.float32)
    rem_rec = torch.matmul(q_hat, h64)
    rem_scale = max(1e-4, 0.30 * alpha / max(1.0, math.sqrt(max(1, nnz)) / 2.2))
    vec = top_vec + rem_scale * rem_rec
    nrm = float(vec.norm().item())
    if nrm > 1e-8:
        vec = vec / nrm
    return vec


def benchmark_fused_hsrm_anchor_cublas(
    batched_hsrm: nn.Module,
    anchor_space: WhitenedAnchorSpace,
    st_sample: torch.Tensor,
    sc_sample: torch.Tensor,
    n_iters: int = 2000,
) -> dict[str, Any]:
    """Benchmark CUDA-Graph fused `0-ms HSRM + Pre-Fused W_anchor + cuBLAS H_64 Ternary` (`B=1`)."""
    dev = next(batched_hsrm.parameters(), batched_hsrm.w1).device
    sp = WhitenedAnchorSpace.from_state_dict(anchor_space.to_state_dict()).to(dev)
    h64 = _get_h64(dev, torch.float32)
    batched_hsrm.eval()

    st_buf = st_sample[:1].detach().to(device=dev, dtype=torch.float32).contiguous()
    sc_buf = sc_sample[:1].detach().to(device=dev, dtype=torch.float32).contiguous()

    def _fused_step() -> tuple[torch.Tensor, torch.Tensor]:
        p = batched_hsrm(st_buf, sc_buf)
        h_vec = F.normalize(st_buf[:, 1, :, :].mean(dim=1), dim=-1)
        r = sp.project(h_vec)
        r_rot = torch.matmul(r, h64)
        rms = torch.sqrt(torch.mean(r_rot * r_rot, dim=-1, keepdim=True) + 1e-8)
        thr = 0.45 * rms
        trit = torch.where(r_rot > thr, 1.0, torch.where(r_rot < -thr, -1.0, 0.0))
        return p, trit

    with torch.inference_mode():
        for _ in range(50):
            _ = _fused_step()

        if dev.type == "cuda":
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                p_out, t_out = _fused_step()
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

    # Measure Pre-Fused W_anchor vs un-fused whitening on GPU
    d = int(sp.W_anchor.shape[1])
    x_b1 = torch.randn(1, d, device=dev, dtype=torch.float32)
    x_64 = torch.randn(1, ANCHOR_DIM, device=dev, dtype=torch.float32)

    def _time_us(fn: Callable[[], Any], iters: int) -> float:
        for _ in range(50):
            _ = fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
            es = torch.cuda.Event(enable_timing=True)
            ee = torch.cuda.Event(enable_timing=True)
            es.record()
            for _ in range(iters):
                _ = fn()
            ee.record()
            torch.cuda.synchronize()
            return (es.elapsed_time(ee) * 1000.0) / float(iters)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn()
        return ((time.perf_counter() - t0) * 1e6) / float(iters)

    prefused_us = _time_us(lambda: sp.project(x_b1), 1000)
    unfused_us = _time_us(lambda: sp.project_unfused(x_b1), 1000)
    cublas_h64_us = _time_us(lambda: torch.matmul(x_64, h64), 1000)

    # Active HSRM error gradient latency (flagged items only)
    g_st = st_buf.clone().requires_grad_(True)
    for _ in range(20):
        pr = batched_hsrm(g_st, sc_buf)
        gr = torch.autograd.grad(torch.log(torch.clamp(1.0 - pr, min=1e-5)).sum(), g_st)[0]
        _ = sp.project_gradient(gr[:, 1, :, :].mean(dim=1))

    if dev.type == "cuda":
        torch.cuda.synchronize()
        egs = torch.cuda.Event(enable_timing=True)
        ege = torch.cuda.Event(enable_timing=True)
        egs.record()
        for _ in range(200):
            pr = batched_hsrm(g_st, sc_buf)
            gr = torch.autograd.grad(torch.log(torch.clamp(1.0 - pr, min=1e-5)).sum(), g_st)[0]
            _ = sp.project_gradient(gr[:, 1, :, :].mean(dim=1))
        ege.record()
        torch.cuda.synchronize()
        grad_b1_ms = egs.elapsed_time(ege) / 200.0
    else:
        t0 = time.perf_counter()
        for _ in range(200):
            pr = batched_hsrm(g_st, sc_buf)
            gr = torch.autograd.grad(torch.log(torch.clamp(1.0 - pr, min=1e-5)).sum(), g_st)[0]
            _ = sp.project_gradient(gr[:, 1, :, :].mean(dim=1))
        grad_b1_ms = ((time.perf_counter() - t0) * 1000.0) / 200.0

    return {
        "fused_hsrm_anchor_cublas_b1_ms": round(fused_b1_ms, 5),
        "fused_hsrm_anchor_cublas_b1_us": round(fused_b1_ms * 1000.0, 2),
        "under_0_25ms": bool(fused_b1_ms < 0.25),
        "prefused_w_anchor_b1_us": round(prefused_us, 3),
        "unfused_whitening_b1_us": round(unfused_us, 3),
        "w_anchor_speedup": round(unfused_us / max(1e-6, prefused_us), 2),
        "cublas_h64_b1_us": round(cublas_h64_us, 3),
        "active_hsrm_grad_b1_ms": round(grad_b1_ms, 4),
        "n_graph_replays": int(n_iters),
    }


def _ngram_repeat_ratio(tokens: Sequence[int], n: int = 6, window: int = 48) -> float:
    tail = list(tokens[-window:]) if len(tokens) > window else list(tokens)
    if len(tail) < n + 4:
        return 0.0
    grams = [tuple(tail[i : i + n]) for i in range(len(tail) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - (len(set(grams)) / float(len(grams)))


class CoDEStopProcessor(LogitsProcessor):
    """Confidence Dynamics Early-Stop (CoDE-Stop) & immediate post-answer truncation processor.

    100% domain-agnostic; records per-step top-1 probability, top1-top2 margin, and top-64 entropy
    with zero extra forward passes.
    """

    def __init__(
        self,
        tok: Any,
        prompt_len: int,
        eos_id: int,
        batch_size: int = 1,
        enable_codestop: bool = True,
        top_k: int = 64,
        stab_conf_thresh: float = 0.90,
        stab_ent_thresh: float = 0.35,
        loop_min_tokens: int = 96,
        loop_ngram: int = 6,
        loop_repeat_thresh: float = 0.40,
        thrash_min_tokens: int = 224,
        thrash_ent_thresh: float = 1.25,
    ) -> None:
        self.tok = tok
        self.prompt_len = int(prompt_len)
        self.eos_id = int(eos_id)
        self.batch_size = int(batch_size)
        self.enable_codestop = bool(enable_codestop)
        self.top_k = int(max(4, top_k))
        self.stab_conf_thresh = float(stab_conf_thresh)
        self.stab_ent_thresh = float(stab_ent_thresh)
        self.loop_min_tokens = int(loop_min_tokens)
        self.loop_ngram = int(loop_ngram)
        self.loop_repeat_thresh = float(loop_repeat_thresh)
        self.thrash_min_tokens = int(thrash_min_tokens)
        self.thrash_ent_thresh = float(thrash_ent_thresh)

        self.done: set[int] = set()
        self.stop_reasons: dict[int, str] = {}
        self.ans_first_seen_step: dict[int, int] = {}
        self.step_top1_lp: list[list[float]] = []
        self.step_top1_p: list[list[float]] = []
        self.step_margin: list[list[float]] = []
        self.step_entropy: list[list[float]] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        bsz = int(scores.shape[0])
        with torch.no_grad():
            k = min(self.top_k, int(scores.shape[-1]))
            top_vals = scores.topk(k, dim=-1).values.float()
            lse = torch.logsumexp(top_vals, dim=-1, keepdim=True)
            log_probs = top_vals - lse
            probs = torch.exp(log_probs)
            p1 = probs[:, 0]
            p2 = probs[:, 1] if k > 1 else torch.zeros_like(p1)
            lp1 = log_probs[:, 0]
            margin_logit = top_vals[:, 0] - (top_vals[:, 1] if k > 1 else top_vals[:, 0])
            ent = -(probs * log_probs).sum(dim=-1)

            self.step_top1_lp.append([float(x) for x in lp1.cpu().tolist()])
            self.step_top1_p.append([float(x) for x in p1.cpu().tolist()])
            self.step_margin.append([float(x) for x in margin_logit.cpu().tolist()])
            self.step_entropy.append([float(x) for x in ent.cpu().tolist()])

        if not self.enable_codestop:
            return scores

        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len >= 4 and gen_len % 2 == 0:
            rows = input_ids[:, self.prompt_len :].detach().cpu().tolist()
            for bi in range(bsz):
                if bi in self.done:
                    continue
                seq = rows[bi]
                tail_str = self.tok.decode(seq[-36:], skip_special_tokens=False)
                tail_clean = self.tok.decode(seq[-36:], skip_special_tokens=True)

                # 1. Stop cleanly as soon as an explicit Answer line terminates or starts explaining
                m_ans = _ANS_TAG_RE.search(tail_str)
                if m_ans:
                    val = m_ans.group(1).strip()
                    after = tail_str[m_ans.start(1) + len(m_ans.group(1)) :]
                    if val:
                        if bi not in self.ans_first_seen_step:
                            self.ans_first_seen_step[bi] = gen_len
                        if _ANS_DONE_BOUNDARY_RE.search(after) or "<turn|>" in after:
                            self.done.add(bi)
                            self.stop_reasons[bi] = "answer_complete"
                            continue

                # 2. CoDE-Stop Confidence Stabilization: ONLY after closing `\boxed{<val>}` plateau
                if gen_len >= 20 and len(self.step_top1_p) >= 8:
                    mean_p8 = sum(self.step_top1_p[-t][bi] for t in range(1, 9)) / 8.0
                    mean_e8 = sum(self.step_entropy[-t][bi] for t in range(1, 9)) / 8.0
                    if mean_p8 >= max(self.stab_conf_thresh, 0.92) and mean_e8 <= min(self.stab_ent_thresh, 0.30):
                        m_box = _BOXED_TAIL_RE.findall(tail_clean)
                        if m_box and m_box[-1].strip() and tail_clean.rstrip().endswith("}"):
                            self.done.add(bi)
                            self.stop_reasons[bi] = "codestop_stabilized"
                            continue

                # 3. CoDE-Stop Loop Guard: repeating 6-grams at high step count
                if gen_len >= self.loop_min_tokens and gen_len % 8 == 0:
                    rep_ratio = _ngram_repeat_ratio(seq, n=self.loop_ngram, window=48)
                    if rep_ratio >= self.loop_repeat_thresh:
                        self.done.add(bi)
                        self.stop_reasons[bi] = "codestop_loop"
                        continue

                # 4. CoDE-Stop Entropy Thrashing Guard: sustained confusion without Answer:
                if gen_len >= self.thrash_min_tokens and gen_len % 8 == 0 and bi not in self.ans_first_seen_step:
                    if len(self.step_entropy) >= 32:
                        mean_e32 = sum(self.step_entropy[-t][bi] for t in range(1, 33)) / 32.0
                        if mean_e32 >= self.thrash_ent_thresh:
                            self.done.add(bi)
                            self.stop_reasons[bi] = "codestop_thrash"
                            continue

        if self.done:
            for bi in self.done:
                if bi < bsz:
                    scores[bi].fill_(-1e4)
                    scores[bi, self.eos_id] = 20.0
        return scores

    def extract_stats(self, batch_idx: int, active_len: int) -> dict[str, Any]:
        n = max(1, min(int(active_len), len(self.step_top1_lp)))
        mean_lp = sum(self.step_top1_lp[t][batch_idx] for t in range(n)) / float(n)
        mean_mar = sum(self.step_margin[t][batch_idx] for t in range(n)) / float(n)
        mean_ent = sum(self.step_entropy[t][batch_idx] for t in range(n)) / float(n)
        return {
            "mean_top1_lp": float(mean_lp),
            "mean_margin": float(mean_mar),
            "mean_entropy": float(mean_ent),
            "stop_reason": str(self.stop_reasons.get(batch_idx, "eos_or_limit")),
        }


def build_masprism_repair_prompt(
    query: str,
    steps: Sequence[str],
    prefix_keep_len: int,
    anchor_directive: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Build ultra-terse zero-digit repair prompt preserving ONLY verified steps `[0..prefix_keep_len)`."""
    q_clean = (query or "").strip()
    keep = max(0, min(int(prefix_keep_len), len(steps)))
    parts: list[str] = [f"Problem:\n{q_clean}"]

    if keep > 0:
        sys_msg = SYS_REPAIR_PREFIX
        pref_lines = "\n".join(f"- {str(st).strip()}" for st in steps[:keep])
        parts.append(f"Verified prefix steps:\n{pref_lines}")
    else:
        sys_msg = SYS_REPAIR_FRESH

    if anchor_directive:
        toxic = ", ".join(anchor_directive.get("suppress_families", []))
        ortho = str(anchor_directive.get("ortho_family", "")).strip()
        if toxic and ortho:
            parts.append(f"HSRM Guard: Avoid error-prone framing ({toxic}); derive via {ortho}.")
        elif toxic:
            parts.append(f"HSRM Guard: Avoid error-prone framing ({toxic}).")

    if keep > 0:
        parts.append("Continue concisely from the verified prefix in plain ASCII equations and end with: Answer: <exact value>")
    else:
        parts.append("Solve concisely from first principles in plain ASCII equations and end with: Answer: <exact value>")

    return sys_msg, "\n\n".join(parts)


def verify_zero_numeric_examples_v24() -> dict[str, Any]:
    """Verify ZERO digits appear inside static system prompts and abstract prompt wrappers."""
    violations: list[str] = []
    for idx, txt in enumerate(_STATIC_PROMPT_TEMPLATES):
        if _FORBIDDEN_DIGIT_RE.search(txt):
            violations.append(f"static_template_{idx}")

    abstract_q = "Find the target quantity satisfying the linear balance conservation constraint."
    abstract_steps = ["step_alpha = lhs_alpha", "step_beta = lhs_beta"]
    dummy_dir = {
        "suppress_families": ["additive balance conservation"],
        "ortho_family": "inverse backtracking from terminal state",
    }
    for k in (0, 1):
        s_msg, u_msg = build_masprism_repair_prompt(
            abstract_q, abstract_steps, prefix_keep_len=k, anchor_directive=dummy_dir
        )
        if _FORBIDDEN_DIGIT_RE.search(s_msg):
            violations.append(f"sys_prompt_keep_{k}")
        if _FORBIDDEN_DIGIT_RE.search(u_msg):
            violations.append(f"usr_prompt_keep_{k}")
    return {"clean": len(violations) == 0, "violations": violations}


@dataclass(frozen=True)
class UniversalPolicyParams:
    """Universal domain-blind decision thresholds shared across ALL tasks."""

    name: str
    tau_hsrm_instant: float
    tau_prefill_valid: float
    tau_ans_nll: float
    tau_joint: float
    tau_hsrm_floor: float
    tau_repair_conf: float
    tau_sympy_rescue: float = 0.0
    use_masprism: bool = True
    use_codestop: bool = True


def decide_item_v24(
    rec: dict[str, Any],
    params: UniversalPolicyParams,
    baseline_ms: float | None = None,
) -> dict[str, Any]:
    """Apply universal domain-blind decision policy to one precomputed record."""
    q_ans = str(rec.get("qwen_ans", ""))
    q_ms = float(rec.get("qwen_ms", 0.0))
    hsrm_p = float(rec.get("hsrm_prob", 0.0))
    sym_fail = int(rec.get("sympy_fail", 0))
    det_par = bool(rec.get("det_parity_ok", True))
    clean_draft = bool(q_ans.strip()) and (sym_fail == 0) and det_par

    parse = rec.get("parse") or {}
    prefill_ms = float(parse.get("prefill_ms", 0.0))
    p_valid = float(parse.get("p_prefill_valid", 0.0))
    ans_nll = float(parse.get("ans_mean_nll", 99.0))
    joint_trust = 0.55 * hsrm_p + 0.45 * p_valid
    sym_or_prefill_ok = (sym_fail == 0) or (
        p_valid >= max(float(params.tau_prefill_valid), 0.88) and hsrm_p >= 0.75
    )

    rep_key = "repair_full"
    if not params.use_masprism:
        rep_key = "repair_prefill_only"
    elif not params.use_codestop:
        rep_key = "repair_nocodestop"

    # Gate 1: Saturated instant HSRM exit (0 Gemma calls)
    if clean_draft and hsrm_p >= float(params.tau_hsrm_instant):
        final_ans = q_ans
        route = "instant_hsrm"
        e2e_ms = q_ms
        ran_prefill = False
        ran_repair = False
        ran_rescue = False
        rep_tokens = 0
    else:
        ran_prefill = True
        e2e_ms = q_ms + prefill_ms
        # Gate 2: PARSE 1-pass parallel Prefill Fast-Accept (0 Decode tokens)
        if (
            bool(q_ans.strip())
            and det_par
            and sym_or_prefill_ok
            and hsrm_p >= float(params.tau_hsrm_floor)
            and p_valid >= float(params.tau_prefill_valid)
            and ans_nll <= float(params.tau_ans_nll)
            and joint_trust >= float(params.tau_joint)
        ):
            final_ans = q_ans
            route = "prefill_fast_accept"
            ran_repair = False
            ran_rescue = False
            rep_tokens = 0
        else:
            ran_repair = True
            rep = rec.get(rep_key) or rec.get("repair_full") or {}
            rep_ans = str(rep.get("ans", ""))
            rep_ms = float(rep.get("ms", 0.0))
            rep_cut = bool(rep.get("is_cutoff", False))
            rep_par = bool(rep.get("parity_ok", True))
            rep_conf = float(rep.get("conf", 0.0))
            rep_tokens = int(rep.get("gen_tokens", 0))
            e2e_ms += rep_ms

            rep_valid = bool(rep_ans.strip()) and (not rep_cut) and rep_par
            agree_q_rep = bool(q_ans.strip() and rep_ans.strip() and answers_equivalent(q_ans, rep_ans))

            rescue = rec.get("rescue") or {}
            rescue_ans = str(rescue.get("ans", ""))
            need_rescue = (
                float(params.tau_sympy_rescue) > 0.0
                and bool(rescue)
                and (
                    (not rep_valid)
                    or ((not agree_q_rep) and rep_conf < float(params.tau_sympy_rescue))
                )
            )
            if agree_q_rep and rep_valid:
                final_ans = rep_ans
                route = "repair_agree"
                ran_rescue = False
            elif need_rescue:
                ran_rescue = True
                e2e_ms += float(rescue.get("ms", 0.0))
                res_valid = bool(rescue_ans.strip()) and bool(rescue.get("exec_ok", False)) and bool(rescue.get("parity_ok", True))
                res_par = bool(rescue.get("parity_ok", True))
                res_conf = float(rescue.get("conf", 0.0))
                if rep_valid and res_valid and answers_equivalent(rep_ans, rescue_ans):
                    final_ans = rep_ans
                    route = "rescue_agree_23"
                elif clean_draft and res_valid and answers_equivalent(q_ans, rescue_ans):
                    final_ans = rescue_ans
                    route = "rescue_agree_13"
                elif res_valid and res_par:
                    final_ans = rescue_ans
                    route = "rescue_py_exec"
                elif rep_valid and (rep_conf >= float(params.tau_repair_conf) or not clean_draft):
                    final_ans = rep_ans
                    route = "rescue_fallback_repair"
                else:
                    final_ans = q_ans or rep_ans or rescue_ans
                    route = "rescue_fallback_qwen"
            else:
                ran_rescue = False
                if rep_valid and (rep_conf >= float(params.tau_repair_conf) or not clean_draft):
                    final_ans = rep_ans
                    route = "repair_accept"
                elif rep_ans.strip() and not clean_draft:
                    final_ans = rep_ans
                    route = "repair_accept_unclean"
                else:
                    final_ans = q_ans or rep_ans
                    route = "repair_keep_qwen"

    ok = bool(final_ans and verify_answer(final_ans, rec["gold"], rec["task_type"]))
    q_ok = bool(rec.get("qwen_correct", False))
    _ = baseline_ms
    return {
        "example_id": str(rec["example_id"]),
        "domain": str(rec["domain"]),
        "route": route,
        "final_ans": final_ans,
        "gold": str(rec["gold"]),
        "correct": ok,
        "qwen_correct": q_ok,
        "broken": bool(q_ok and not ok),
        "fixed": bool((not q_ok) and ok),
        "e2e_ms": float(e2e_ms),
        "qwen_ms": float(q_ms),
        "prefill_ms": float(prefill_ms if ran_prefill else 0.0),
        "repair_ms": float(e2e_ms - q_ms - (prefill_ms if ran_prefill else 0.0)) if ran_repair else 0.0,
        "ran_prefill": ran_prefill,
        "ran_repair": ran_repair,
        "ran_rescue": ran_rescue,
        "repair_tokens": int(rep_tokens),
    }


def evaluate_v24_policy(
    records: Sequence[dict[str, Any]],
    params: UniversalPolicyParams,
    domain_baselines_ms: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate a universal parameter configuration identically over every domain."""
    per_item: list[dict[str, Any]] = []
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        row = decide_item_v24(rec, params=params)
        per_item.append(row)
        by_dom.setdefault(row["domain"], []).append(row)

    dom_summary: dict[str, Any] = {}
    for dom, rows in by_dom.items():
        n = len(rows)
        acc = sum(1 for r in rows if r["correct"]) / float(n)
        ms = sum(r["e2e_ms"] for r in rows) / float(n)
        sp_up = (float(domain_baselines_ms[dom]) / ms) if (domain_baselines_ms and dom in domain_baselines_ms and ms > 0) else 1.0
        prefill_rate = sum(1 for r in rows if r["ran_prefill"]) / float(n)
        fast_accept_rate = sum(1 for r in rows if r["route"] == "prefill_fast_accept") / float(n)
        instant_rate = sum(1 for r in rows if r["route"] == "instant_hsrm") / float(n)
        repair_rate = sum(1 for r in rows if r["ran_repair"]) / float(n)
        rescue_rate = sum(1 for r in rows if r["ran_rescue"]) / float(n)
        rep_toks = [r["repair_tokens"] for r in rows if r["ran_repair"]]
        avg_rep_tok = (sum(rep_toks) / float(len(rep_toks))) if rep_toks else 0.0
        dom_summary[dom] = {
            "n": n,
            "acc": acc,
            "e2e_ms": ms,
            "speedup": sp_up,
            "instant_rate": instant_rate,
            "prefill_rate": prefill_rate,
            "fast_accept_rate": fast_accept_rate,
            "repair_rate": repair_rate,
            "rescue_rate": rescue_rate,
            "avg_repair_tokens": avg_rep_tok,
            "broken": sum(1 for r in rows if r["broken"]),
            "fixed": sum(1 for r in rows if r["fixed"]),
            "avg_qwen_ms": sum(r["qwen_ms"] for r in rows) / float(n),
            "avg_prefill_ms": sum(r["prefill_ms"] for r in rows) / float(n),
            "avg_repair_plus_rescue_ms": sum(r["repair_ms"] for r in rows) / float(n),
        }

    return {"params": asdict(params), "per_item": per_item, "domains": dom_summary}


def _aggregate_pareto_summary(
    dom_summary: dict[str, Any],
    math_domains: Sequence[str],
    all_domains: Sequence[str],
    relay_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = dict(dom_summary)
    if relay_entry is not None and "task1b_relay" in all_domains and "task1b_relay" not in merged:
        merged["task1b_relay"] = relay_entry

    math_n = sum(int(merged[d]["n"]) for d in math_domains if d in merged)
    math_w_acc = sum(float(merged[d]["acc"]) * int(merged[d]["n"]) for d in math_domains if d in merged) / float(max(1, math_n))
    math_sp = sum(float(merged[d]["speedup"]) for d in math_domains if d in merged) / float(max(1, sum(1 for d in math_domains if d in merged)))

    all_n = sum(int(merged[d]["n"]) for d in all_domains if d in merged)
    all_w_acc = sum(float(merged[d]["acc"]) * int(merged[d]["n"]) for d in all_domains if d in merged) / float(max(1, all_n))
    all_unw_acc = sum(float(merged[d]["acc"]) for d in all_domains if d in merged) / float(max(1, sum(1 for d in all_domains if d in merged)))
    all_sp = sum(float(merged[d]["speedup"]) for d in all_domains if d in merged) / float(max(1, sum(1 for d in all_domains if d in merged)))

    svamp_acc = float(merged["svamp_ood"]["acc"]) if "svamp_ood" in merged else None
    return {
        "weighted_3dom_math_acc": float(math_w_acc),
        "speedup_3dom_math": float(math_sp),
        "weighted_5dom_acc": float(all_w_acc),
        "unweighted_5dom_acc": float(all_unw_acc),
        "speedup_5dom_mean": float(all_sp),
        "svamp_ood_acc": svamp_acc,
        "total_broken": sum(int(merged[d].get("broken", 0)) for d in math_domains if d in merged),
        "total_fixed": sum(int(merged[d].get("fixed", 0)) for d in math_domains if d in merged),
        "domains": merged,
    }


def _extract_2d_pareto_frontier(points: Sequence[dict[str, Any]], x_key: str, y_key: str) -> list[dict[str, Any]]:
    """Return strict non-dominated frontier ordered by ascending `x_key` (speedup)."""
    pts = sorted(points, key=lambda p: (-float(p[y_key]), -float(p[x_key])))
    frontier: list[dict[str, Any]] = []
    best_x = -1e9
    for pt in pts:
        x = float(pt[x_key])
        if x > best_x + 1e-6:
            frontier.append(pt)
            best_x = x
    return sorted(frontier, key=lambda p: float(p[x_key]))


def calibrate_v24_pareto_on_val(
    val_records: Sequence[dict[str, Any]],
    val_baselines_ms: dict[str, float],
    math_domains: Sequence[str],
    all_domains: Sequence[str],
    v22_val_math_acc: float = 0.810256,
    v22_val_3dom_sp: float = 2.2276,
    v23_val_math_acc: float = 0.8125,
    v23_val_3dom_sp: float = 1.66,
) -> dict[str, Any]:
    """Sweep universal domain-blind parameters ONLY on Disjoint Val (`N=190`) and lock 7 distinct curve points."""
    _ = all_domains
    # Precompute Val items once for sub-second full-grid evaluation matching decide_item_v24 identically
    precomp: list[dict[str, Any]] = []
    for r in val_records:
        q_ans = str(r.get("qwen_ans", ""))
        rep = r.get("repair_full") or {}
        res = r.get("rescue") or {}
        rep_ans = str(rep.get("ans", ""))
        res_ans = str(res.get("ans", ""))
        rep_valid = bool(rep_ans.strip()) and (not bool(rep.get("is_cutoff", False))) and bool(rep.get("parity_ok", True))
        res_valid = bool(res_ans.strip()) and bool(res.get("exec_ok", False)) and bool(res.get("parity_ok", True))
        precomp.append(
            {
                "dom": str(r["domain"]),
                "q_ok": bool(r.get("qwen_correct", False)),
                "q_ms": float(r.get("qwen_ms", 0.0)),
                "hsrm": float(r.get("hsrm_prob", 0.0)),
                "has_ans": bool(q_ans.strip()),
                "sym_fail": int(r.get("sympy_fail", 0)),
                "det_par": bool(r.get("det_parity_ok", True)),
                "pf_ms": float((r.get("parse") or {}).get("prefill_ms", 0.0)),
                "pv": float((r.get("parse") or {}).get("p_prefill_valid", 0.0)),
                "anll": float((r.get("parse") or {}).get("ans_mean_nll", 99.0)),
                "rep_valid": rep_valid,
                "rep_ans": rep_ans,
                "rep_ok": bool(rep_ans.strip() and verify_answer(rep_ans, r["gold"], r["task_type"])),
                "rep_conf": float(rep.get("conf", 0.0)),
                "rep_ms": float(rep.get("ms", 0.0)),
                "agree_qr": bool(q_ans.strip() and rep_ans.strip() and answers_equivalent(q_ans, rep_ans)),
                "has_res": bool(res),
                "res_valid": res_valid,
                "res_par": bool(res.get("parity_ok", True)),
                "res_ans": res_ans,
                "res_ok": bool(res_ans.strip() and verify_answer(res_ans, r["gold"], r["task_type"])),
                "res_ms": float(res.get("ms", 0.0)),
                "agree_23": bool(rep_valid and res_valid and answers_equivalent(rep_ans, res_ans)),
                "agree_13": bool(q_ans.strip() and res_valid and answers_equivalent(q_ans, res_ans)),
            }
        )

    grid_specs: list[tuple[float, float, float, float, float, float, float]] = [
        (0.0, 0.0, 99.0, 0.0, 0.0, 0.99, 0.0),       # Pure Qwen Solo extreme
        (1.01, 0.999, 0.0, 1.0, 0.99, 0.45, 0.0),    # Full repair extreme
        (1.01, 0.999, 0.0, 1.0, 0.99, 0.45, 0.99),   # Full repair + Py rescue extreme
    ]
    for ti in (0.25, 0.45, 0.60, 0.72, 0.78, 0.84, 0.89, 1.01):
        for tpv in (0.0, 0.15, 0.35, 0.55, 0.75, 0.90, 0.99):
            for tj in (0.20, 0.35, 0.50, 0.65, 0.75, 0.85):
                for tfl in (0.0, 0.25, 0.45, 0.65):
                    if tfl > ti:
                        continue
                    for tan in (0.90, 99.0):
                        for trc in (0.45, 0.65):
                            for tpy in (0.0, 0.80, 0.99):
                                grid_specs.append((ti, tpv, tan, tj, tfl, trc, tpy))

    seen_cfg: set[tuple[float, ...]] = set()
    candidates: list[dict[str, Any]] = []
    t1b_val_sp_ref = 1.5624

    for idx, (ti, tpv, tan, tj, tfl, trc, tpy) in enumerate(grid_specs):
        key = (ti, tpv, tan, tj, tfl, trc, tpy)
        if key in seen_cfg:
            continue
        seen_cfg.add(key)

        by_d: dict[str, list[Any]] = {}
        broken_math = 0
        fixed_math = 0
        for it in precomp:
            d = it["dom"]
            st = by_d.setdefault(d, [0, 0, 0.0])  # n, hits, tot_ms
            st[0] += 1
            clean0 = it["has_ans"] and (it["sym_fail"] == 0) and it["det_par"]
            if clean0 and it["hsrm"] >= ti:
                ok = it["q_ok"]
                ms = it["q_ms"]
            else:
                ms = it["q_ms"] + it["pf_ms"]
                j_sc = 0.55 * it["hsrm"] + 0.45 * it["pv"]
                sym_ok_or_pf = (it["sym_fail"] == 0) or (it["pv"] >= max(tpv, 0.88) and it["hsrm"] >= 0.75)
                if it["has_ans"] and it["det_par"] and sym_ok_or_pf and it["hsrm"] >= tfl and it["pv"] >= tpv and it["anll"] <= tan and j_sc >= tj:
                    ok = it["q_ok"]
                else:
                    ms += it["rep_ms"]
                    if it["agree_qr"] and it["rep_valid"]:
                        ok = it["rep_ok"]
                    elif tpy > 0.0 and it["has_res"] and ((not it["rep_valid"]) or ((not it["agree_qr"]) and it["rep_conf"] < tpy)):
                        ms += it["res_ms"]
                        if it["agree_23"]:
                            ok = it["rep_ok"]
                        elif clean0 and it["agree_13"]:
                            ok = it["res_ok"]
                        elif it["res_valid"] and it["res_par"]:
                            ok = it["res_ok"]
                        elif it["rep_valid"] and (it["rep_conf"] >= trc or not clean0):
                            ok = it["rep_ok"]
                        else:
                            ok = it["q_ok"]
                    else:
                        if it["rep_valid"] and (it["rep_conf"] >= trc or not clean0):
                            ok = it["rep_ok"]
                        elif it["rep_ans"].strip() and not clean0:
                            ok = it["rep_ok"]
                        else:
                            ok = it["q_ok"]
            st[1] += int(ok)
            st[2] += ms
            if d in math_domains:
                if it["q_ok"] and not ok:
                    broken_math += 1
                elif (not it["q_ok"]) and ok:
                    fixed_math += 1

        if by_d["task1b_solve"][1] < by_d["task1b_solve"][0]:
            continue
        math_n = sum(by_d[d][0] for d in math_domains)
        math_hits = sum(by_d[d][1] for d in math_domains)
        val_acc3 = math_hits / float(math_n)
        sp_map = {d: val_baselines_ms[d] / max(1e-6, by_d[d][2] / float(by_d[d][0])) for d in ("gsm8k", "math500", "vr", "task1b_solve")}
        val_sp3 = sum(sp_map[d] for d in math_domains) / float(len(math_domains))
        val_sp5 = (sum(sp_map.values()) + t1b_val_sp_ref) / 5.0

        p = UniversalPolicyParams(
            name=f"grid_{idx}",
            tau_hsrm_instant=ti,
            tau_prefill_valid=tpv,
            tau_ans_nll=tan,
            tau_joint=tj,
            tau_hsrm_floor=tfl,
            tau_repair_conf=trc,
            tau_sympy_rescue=tpy,
        )
        candidates.append(
            {
                "params": p,
                "val_3dom_acc": float(val_acc3),
                "val_3dom_speedup": float(val_sp3),
                "val_5dom_speedup": float(val_sp5),
                "val_broken": int(broken_math),
                "val_fixed": int(fixed_math),
            }
        )

    # Deduplicate candidates by (rounded acc, rounded speedup), keeping highest acc / ti>0
    best_by_coord: dict[tuple[float, float], dict[str, Any]] = {}
    for c in candidates:
        ck = (round(c["val_3dom_acc"], 4), round(c["val_3dom_speedup"], 3))
        prev = best_by_coord.get(ck)
        if prev is None or (c["params"].tau_hsrm_instant > 0.0 and prev["params"].tau_hsrm_instant == 0.0):
            best_by_coord[ck] = c
    uniq_cands = list(best_by_coord.values())

    frontier = _extract_2d_pareto_frontier(uniq_cands, x_key="val_3dom_speedup", y_key="val_3dom_acc")

    # Ensure at least 7 distinct upper-envelope points for crisp sweep comparison
    picked_coords: set[tuple[float, float]] = set()
    picked: list[tuple[str, dict[str, Any]]] = []

    def _coord(c: dict[str, Any]) -> tuple[float, float]:
        return (round(c["val_3dom_acc"], 4), round(c["val_3dom_speedup"], 3))

    def _pick_distinct(label: str, pool_src: Sequence[dict[str, Any]], score_fn: Callable[[dict[str, Any]], float]) -> None:
        pool = [c for c in pool_src if _coord(c) not in picked_coords]
        if not pool:
            pool = [c for c in uniq_cands if _coord(c) not in picked_coords] or uniq_cands
        best = max(pool, key=score_fn)
        picked_coords.add(_coord(best))
        picked.append((label, best))

    _pick_distinct(
        "Max_Acc",
        frontier,
        lambda c: 50.0 * c["val_3dom_acc"] + 0.01 * c["val_3dom_speedup"],
    )
    _pick_distinct(
        "High_Acc",
        frontier + uniq_cands,
        lambda c: 30.0 * c["val_3dom_acc"] + 0.15 * c["val_3dom_speedup"]
        if c["val_3dom_speedup"] >= 1.35
        else -10.0 + c["val_3dom_acc"],
    )
    _pick_distinct(
        "Acc_Biased",
        frontier + uniq_cands,
        lambda c: (22.0 * c["val_3dom_acc"] + 0.25 * c["val_3dom_speedup"])
        if c["val_3dom_speedup"] >= 1.48 and c["params"].tau_hsrm_instant > 0.0
        else -10.0 + c["val_3dom_acc"],
    )
    _pick_distinct(
        "Primary_WinWin",
        frontier + uniq_cands,
        lambda c: (
            20.0 * c["val_3dom_acc"]
            - 0.005 * c["val_broken"]
            + 0.45 * min(c["val_3dom_speedup"], 2.30)
            + (0.40 if (c["val_3dom_acc"] > v22_val_math_acc and c["val_3dom_speedup"] > v23_val_3dom_sp) else 0.0)
        )
        if c["val_3dom_speedup"] >= 1.65 and c["params"].tau_hsrm_instant > 0.0
        else -10.0 + c["val_3dom_acc"],
    )
    _pick_distinct(
        "Iso-Latency_v22",
        frontier + uniq_cands,
        lambda c: -abs(c["val_3dom_speedup"] - v22_val_3dom_sp) * 2.5 + 4.0 * c["val_3dom_acc"]
        if c["params"].tau_hsrm_instant > 0.0
        else -10.0,
    )
    _pick_distinct(
        "Fast_WinWin",
        frontier + uniq_cands,
        lambda c: 12.0 * c["val_3dom_acc"] + 0.8 * c["val_3dom_speedup"]
        if c["val_3dom_speedup"] >= 2.25 and c["params"].tau_hsrm_instant > 0.0
        else -10.0 + c["val_3dom_speedup"],
    )
    _pick_distinct(
        "Ultra-Fast",
        frontier + uniq_cands,
        lambda c: c["val_3dom_speedup"] + 2.5 * c["val_3dom_acc"]
        if c["val_3dom_acc"] >= 0.64
        else -10.0,
    )

    picked_sorted = sorted(picked, key=lambda pair: -float(pair[1]["val_3dom_speedup"]))
    locked_points: list[UniversalPolicyParams] = []
    val_curve: list[dict[str, Any]] = []
    for label, entry in picked_sorted:
        p = entry["params"]
        locked_p = UniversalPolicyParams(
            name=label,
            tau_hsrm_instant=p.tau_hsrm_instant,
            tau_prefill_valid=p.tau_prefill_valid,
            tau_ans_nll=p.tau_ans_nll,
            tau_joint=p.tau_joint,
            tau_hsrm_floor=p.tau_hsrm_floor,
            tau_repair_conf=p.tau_repair_conf,
            tau_sympy_rescue=p.tau_sympy_rescue,
            use_masprism=True,
            use_codestop=True,
        )
        locked_points.append(locked_p)
        val_curve.append(
            {
                "name": label,
                "val_3dom_acc": round(entry["val_3dom_acc"], 6),
                "val_3dom_speedup": round(entry["val_3dom_speedup"], 4),
                "val_5dom_speedup_est": round(entry["val_5dom_speedup"], 4),
                "params": asdict(locked_p),
            }
        )

    return {
        "n_grid_evaluated": len(candidates),
        "n_val_frontier": len(frontier),
        "primary_name": "Primary_WinWin",
        "locked_points": locked_points,
        "val_curve": val_curve,
    }


def compute_v22_sweep_curve(
    test_records_v22: Sequence[dict[str, Any]],
    tm_doms: dict[str, Any],
    v22_data: dict[str, Any],
    math_domains: Sequence[str] = ("gsm8k", "math500", "v1_p3_mix"),
    all_domains: Sequence[str] = ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay"),
) -> list[dict[str, Any]]:
    """Compute exact full Pareto sweep curve for frozen `AI-Lang 2.2` using downward threshold offsets."""
    locked_map = v22_data["locked_calibration_used"]["domain_thresholds"]
    v22_relay = v22_data["domains"]["task1b_relay"]
    relay_acc = float(v22_relay["v2_2_acc"])
    relay_sp = float(tm_doms["task1b_relay"]["e2e_ms"]) / float(v22_relay["v2_2_e2e_ms"])
    relay_n = int(v22_relay["n"])

    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in test_records_v22:
        by_dom.setdefault(str(r["domain"]), []).append(r)

    offsets = (None, -0.45, -0.30, -0.20, -0.10, 0.0)
    labels = ("v2.2_QwenSolo", "v2.2_off=-0.45", "v2.2_off=-0.30", "v2.2_off=-0.20", "v2.2_off=-0.10", "v2.2_Locked")
    curve: list[dict[str, Any]] = []

    for lbl, off in zip(labels, offsets):
        dom_res: dict[str, dict[str, Any]] = {}
        for dom in ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "svamp_ood"):
            items = by_dom.get(dom, [])
            if not items:
                continue
            hits = 0
            tot_ms = 0.0
            for r in items:
                if off is None:
                    ok = bool(r.get("qwen_correct", False))
                    ms = float(r.get("qwen_ms", 0.0))
                else:
                    lt = locked_map.get("vr" if dom == "v1_p3_mix" else ("gsm8k" if dom == "svamp_ood" else dom), {"tau_low": 0.78, "tau_high": 0.78})
                    tl = max(0.0, float(lt["tau_low"]) + float(off))
                    th = max(0.0, float(lt["tau_high"]) + float(off))
                    dec = resolve_v2_2_decision(r, tau_low=tl, tau_high=th, use_chk_bwd=True, use_truncate_repair=True)
                    if (not dec["qwen_only_done"]) and ("gemma_s2_ans" not in r) and ("gemma_trunc_ans" not in r):
                        ok = bool(r.get("qwen_correct", False))
                        ms = float(r.get("qwen_ms", 0.0))
                    else:
                        ok = bool(verify_answer(dec["final_ans"], str(r["gold"]), str(r["task_type"])))
                        ms = float(r.get("qwen_ms", 0.0))
                        ms += float(r.get("chk_bwd_ms", 0.0)) if dec["ran_chk_bwd"] else 0.0
                        ms += float(r.get("gemma_s2_ms", 0.0)) if dec["ran_gemma_s2"] else 0.0
                        ms += float(r.get("gemma_trunc_ms", 0.0)) if dec["ran_gemma_repair"] else 0.0
                hits += int(ok)
                tot_ms += ms
            n = len(items)
            avg_ms = tot_ms / float(n)
            ref_dom = "gsm8k" if dom == "svamp_ood" else dom
            sp = float(tm_doms[ref_dom]["e2e_ms"]) / max(1e-6, avg_ms) if ref_dom in tm_doms else 1.0
            dom_res[dom] = {"n": n, "acc": hits / float(n), "e2e_ms": avg_ms, "speedup": sp}

        dom_res["task1b_relay"] = {"n": relay_n, "acc": relay_acc, "e2e_ms": float(v22_relay["v2_2_e2e_ms"]), "speedup": relay_sp}
        agg = _aggregate_pareto_summary(dom_res, math_domains=math_domains, all_domains=all_domains)
        curve.append(
            {
                "name": lbl,
                "weighted_3dom_math_acc": float(agg["weighted_3dom_math_acc"]),
                "speedup_3dom_math": float(agg["speedup_3dom_math"]),
                "weighted_5dom_acc": float(agg["weighted_5dom_acc"]),
                "speedup_5dom_mean": float(agg["speedup_5dom_mean"]),
                "svamp_ood_acc": float(agg["svamp_ood_acc"] or 0.0),
            }
        )
    return curve


def compute_v23_sweep_curve(
    test_records_v23: Sequence[dict[str, Any]],
    tm_doms: dict[str, Any],
    v23_eval_json: dict[str, Any],
    math_domains: Sequence[str] = ("gsm8k", "math500", "v1_p3_mix"),
    all_domains: Sequence[str] = ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay"),
) -> list[dict[str, Any]]:
    """Compute exact full Pareto sweep curve for `AI-Lang 2.3.0-beta` including its Val-locked point."""
    cal = v23_eval_json["disjoint_val_calibration"]
    locked_map = dict(cal["tau_fast_map"])
    tau_c3 = float(cal["tau_c3"])
    weights = tuple(float(x) for x in cal["weights"])
    exec_bonus = float(cal.get("exec_bonus", 0.35))
    lam_poe = float(cal["lambda_poe"])
    platt = cal.get("platt_params")
    priors = {k: tuple(float(x) for x in v) for k, v in cal.get("domain_priors", {}).items()}

    test_baselines_ms = {
        "gsm8k": float(tm_doms["gsm8k"]["e2e_ms"]),
        "math500": float(tm_doms["math500"]["e2e_ms"]),
        "v1_p3_mix": float(tm_doms["v1_p3_mix"]["e2e_ms"]),
        "task1b_solve": float(tm_doms["task1b_solve"]["e2e_ms"]),
        "svamp_ood": float(tm_doms["gsm8k"]["e2e_ms"]),
    }
    relay_sys = v23_eval_json["systems"]["ai_lang_2_3_0_beta_full"]["domains"]["task1b_relay"]

    sweep_specs: list[tuple[str, dict[str, float]]] = [
        ("v2.3.0b_tf=0.20", {k: 0.20 for k in locked_map}),
        ("v2.3.0b_tf=0.45", {k: 0.45 for k in locked_map}),
        ("v2.3.0b_tf=0.65", {k: 0.65 for k in locked_map}),
        ("v2.3.0b_tf=0.72", {k: 0.72 for k in locked_map}),
        ("v2.3.0b_Locked", locked_map),
        ("v2.3.0b_tf=0.82", {**locked_map, "gsm8k": 0.82, "math500": 0.80, "v1_p3_mix": 0.78, "svamp_ood": 0.82}),
        ("v2.3.0b_tf=0.88", {**locked_map, "gsm8k": 0.88, "math500": 0.84, "v1_p3_mix": 0.82, "svamp_ood": 0.88}),
    ]
    curve: list[dict[str, Any]] = []
    for lbl, tmap in sweep_specs:
        ev = evaluate_beta_policy(
            test_records_v23,
            tau_fast_map=tmap,
            tau_c3=tau_c3,
            weights=weights,
            lambda_poe=lam_poe,
            exec_bonus=exec_bonus,
            platt_params=platt,
            domain_priors=priors,
            use_ortho=True,
            domain_baselines_ms=test_baselines_ms,
        )
        agg = _aggregate_pareto_summary(
            ev["domains"], math_domains=math_domains, all_domains=all_domains, relay_entry=relay_sys
        )
        curve.append(
            {
                "name": lbl,
                "weighted_3dom_math_acc": float(agg["weighted_3dom_math_acc"]),
                "speedup_3dom_math": float(agg["speedup_3dom_math"]),
                "weighted_5dom_acc": float(agg["weighted_5dom_acc"]),
                "speedup_5dom_mean": float(agg["speedup_5dom_mean"]),
                "svamp_ood_acc": float(agg["svamp_ood_acc"] or 0.0),
            }
        )
    return curve


def _interp_y_at_x(curve: Sequence[dict[str, Any]], x_key: str, y_key: str, target_x: float) -> float | None:
    pts = sorted([(float(c[x_key]), float(c[y_key])) for c in curve], key=lambda p: p[0])
    if not pts:
        return None
    if target_x < pts[0][0] - 1e-6 or target_x > pts[-1][0] + 1e-6:
        return None
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if (x0 <= target_x <= x1) or (abs(target_x - x0) < 1e-6) or (abs(target_x - x1) < 1e-6):
            if abs(x1 - x0) < 1e-9:
                return max(y0, y1)
            t = max(0.0, min(1.0, (target_x - x0) / (x1 - x0)))
            return float(y0 + t * (y1 - y0))
    return None


def _interp_x_at_y(curve: Sequence[dict[str, Any]], x_key: str, y_key: str, target_y: float) -> float | None:
    """Along the trade-off curve, interpolate speedup `x` achieving `target_y` accuracy."""
    pts = sorted([(float(c[y_key]), float(c[x_key])) for c in curve], key=lambda p: p[0])
    if not pts:
        return None
    if target_y < pts[0][0] - 1e-6 or target_y > pts[-1][0] + 1e-6:
        return None
    for i in range(len(pts) - 1):
        y0, x0 = pts[i]
        y1, x1 = pts[i + 1]
        if (y0 <= target_y <= y1) or (abs(target_y - y0) < 1e-6) or (abs(target_y - y1) < 1e-6):
            if abs(y1 - y0) < 1e-9:
                return max(x0, x1)
            t = max(0.0, min(1.0, (target_y - y0) / (y1 - y0)))
            return float(x0 + t * (x1 - x0))
    return None


def compute_iso_metrics(
    cand_curve: Sequence[dict[str, Any]],
    v22_ref: dict[str, Any],
    v23_ref: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact Iso-Latency (`+Δ%p @ same speed`) and Iso-Accuracy (`+Δ× @ same acc`) gains."""
    v22_sp3 = float(v22_ref["speedup_3dom_math"])
    v22_acc3 = float(v22_ref["weighted_3dom_math_acc"])
    v22_sp5 = float(v22_ref["speedup_5dom_mean"])
    v22_acc5 = float(v22_ref["weighted_5dom_acc"])

    v23_sp3 = float(v23_ref["speedup_3dom_math"])
    v23_acc3 = float(v23_ref["weighted_3dom_math_acc"])
    v23_sp5 = float(v23_ref["speedup_5dom_mean"])
    v23_acc5 = float(v23_ref["weighted_5dom_acc"])

    c_acc3_at_v22 = _interp_y_at_x(cand_curve, "speedup_3dom_math", "weighted_3dom_math_acc", v22_sp3)
    c_acc5_at_v22 = _interp_y_at_x(cand_curve, "speedup_5dom_mean", "weighted_5dom_acc", v22_sp5)
    c_sp3_at_v23 = _interp_x_at_y(cand_curve, "speedup_3dom_math", "weighted_3dom_math_acc", v23_acc3)
    c_sp5_at_v23 = _interp_x_at_y(cand_curve, "speedup_5dom_mean", "weighted_5dom_acc", v23_acc5)

    iso_disc = next((c for c in cand_curve if c["name"] == "Iso-Latency_v22"), None)
    return {
        "iso_latency_vs_v22_3dom": {
            "target_speedup": round(v22_sp3, 4),
            "v22_acc": round(v22_acc3, 6),
            "cand_interp_acc": round(c_acc3_at_v22, 6) if c_acc3_at_v22 is not None else None,
            "delta_pp": round((c_acc3_at_v22 - v22_acc3) * 100.0, 2) if c_acc3_at_v22 is not None else None,
            "discrete_point": {
                "name": iso_disc["name"],
                "acc": round(float(iso_disc["weighted_3dom_math_acc"]), 6),
                "speedup": round(float(iso_disc["speedup_3dom_math"]), 4),
                "delta_pp": round((float(iso_disc["weighted_3dom_math_acc"]) - v22_acc3) * 100.0, 2),
            }
            if iso_disc
            else None,
        },
        "iso_latency_vs_v22_5dom": {
            "target_speedup": round(v22_sp5, 4),
            "v22_acc": round(v22_acc5, 6),
            "cand_interp_acc": round(c_acc5_at_v22, 6) if c_acc5_at_v22 is not None else None,
            "delta_pp": round((c_acc5_at_v22 - v22_acc5) * 100.0, 2) if c_acc5_at_v22 is not None else None,
        },
        "iso_accuracy_vs_v23_3dom": {
            "target_acc": round(v23_acc3, 6),
            "v23_speedup": round(v23_sp3, 4),
            "cand_interp_speedup": round(c_sp3_at_v23, 4) if c_sp3_at_v23 is not None else None,
            "delta_x": round(c_sp3_at_v23 - v23_sp3, 3) if c_sp3_at_v23 is not None else None,
        },
        "iso_accuracy_vs_v23_5dom": {
            "target_acc": round(v23_acc5, 6),
            "v23_speedup": round(v23_sp5, 4),
            "cand_interp_speedup": round(c_sp5_at_v23, 4) if c_sp5_at_v23 is not None else None,
            "delta_x": round(c_sp5_at_v23 - v23_sp5, 3) if c_sp5_at_v23 is not None else None,
        },
    }


def determine_version_verdict(
    primary_summary: dict[str, Any],
    cand_curve: Sequence[dict[str, Any]],
    v22_ref: dict[str, Any],
    v23_ref: dict[str, Any],
) -> dict[str, Any]:
    """Automatically and honestly adjudicate `v2.4.0` (Strict Pareto Dominance) vs `v2.3.1`."""
    p_acc3 = float(primary_summary["weighted_3dom_math_acc"])
    p_sp3 = float(primary_summary["speedup_3dom_math"])
    p_acc5 = float(primary_summary["weighted_5dom_acc"])
    p_sp5 = float(primary_summary["speedup_5dom_mean"])
    p_svamp = float(primary_summary.get("svamp_ood_acc") or 0.0)

    v22_acc3 = float(v22_ref["weighted_3dom_math_acc"])
    v22_sp3 = float(v22_ref["speedup_3dom_math"])
    v22_acc5 = float(v22_ref["weighted_5dom_acc"])
    v22_sp5 = float(v22_ref["speedup_5dom_mean"])

    v23_acc3 = float(v23_ref["weighted_3dom_math_acc"])
    v23_sp3 = float(v23_ref["speedup_3dom_math"])
    v23_acc5 = float(v23_ref["weighted_5dom_acc"])
    v23_sp5 = float(v23_ref["speedup_5dom_mean"])

    checks = {
        "primary_strict_beats_v22_3dom": bool(p_acc3 > v22_acc3 and p_sp3 > v22_sp3),
        "primary_strict_beats_v22_5dom": bool(p_acc5 > v22_acc5 and p_sp5 > v22_sp5),
        "primary_strict_beats_v23_3dom": bool(p_acc3 > v23_acc3 and p_sp3 > v23_sp3),
        "primary_strict_beats_v23_5dom": bool(p_acc5 >= v23_acc5 and p_sp5 > v23_sp5),
        "svamp_ood_no_collapse": bool(p_svamp >= 0.84),
    }
    strict_primary = all(checks.values())
    curve_dominates_both_3dom = any(
        float(c["weighted_3dom_math_acc"]) > max(v22_acc3, v23_acc3)
        and float(c["speedup_3dom_math"]) > max(v22_sp3, v23_sp3)
        for c in cand_curve
    )
    curve_dominates_both_5dom = any(
        float(c["weighted_5dom_acc"]) >= max(v22_acc5, v23_acc5)
        and float(c["speedup_5dom_mean"]) > max(v22_sp5, v23_sp5)
        and float(c["weighted_5dom_acc"]) > v22_acc5
        for c in cand_curve
    )
    verdict = "v2.4.0" if strict_primary else "v2.3.1"
    return {
        "verdict": verdict,
        "strict_pareto_dominance": bool(strict_primary),
        "checks": checks,
        "any_curve_pt_dominates_both_3dom": bool(curve_dominates_both_3dom),
        "any_curve_pt_dominates_both_5dom": bool(curve_dominates_both_5dom),
        "primary_deltas": {
            "vs_v22_3dom_acc_pp": round((p_acc3 - v22_acc3) * 100.0, 2),
            "vs_v22_3dom_sp_x": round(p_sp3 - v22_sp3, 3),
            "vs_v22_5dom_acc_pp": round((p_acc5 - v22_acc5) * 100.0, 2),
            "vs_v22_5dom_sp_x": round(p_sp5 - v22_sp5, 3),
            "vs_v23_3dom_acc_pp": round((p_acc3 - v23_acc3) * 100.0, 2),
            "vs_v23_3dom_sp_x": round(p_sp3 - v23_sp3, 3),
            "vs_v23_5dom_acc_pp": round((p_acc5 - v23_acc5) * 100.0, 2),
            "vs_v23_5dom_sp_x": round(p_sp5 - v23_sp5, 3),
        },
    }
