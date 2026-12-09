"""Step 3: Domain-Agnostic Closed-Form 1-DOF Bayes VoI Router & Optional Pre-Gen Prefill Gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v2_4_0_declarative.router import _consensus_pick_3way, _fast_equiv, _fast_verify
from v2_4_0_tournament.pte_and_policies import PTEBenchmarkProfile, compute_item_pte


@dataclass
class BayesVoIParams:
    """Fold-estimated plug-in estimators + single 1-DOF scalar `lambda_cost` (acc per second)."""

    lambda_cost: float
    r_fix_pure: float = 0.35
    r_fix_kernel: float = 0.45
    esc_bias_s: float = 1.8
    esc_slope_s: float = 0.004
    rep_bias_s: float = 3.2
    rep_slope_s: float = 0.008
    use_pregen_gate: bool = False


def fit_fold_voi_estimators(train_records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Fit fold-only empirical fix rates and prompt-length latency estimators (0 routing DOF)."""
    q_wrong = [r for r in train_records if not bool(r.get("qwen_ok", False))]
    if q_wrong:
        r_fix_pure = sum(
            1 for r in q_wrong if _fast_verify(str(r.get("gemma_repair_ans", "")), str(r["gold"]), str(r["task_type"]))
        ) / float(len(q_wrong))
        r_fix_kernel = sum(
            1
            for r in q_wrong
            if _fast_verify(str(r.get("kernel_ans", "")), str(r["gold"]), str(r["task_type"]))
            or _fast_verify(str(r.get("gemma_repair_ans", "")), str(r["gold"]), str(r["task_type"]))
        ) / float(len(q_wrong))
    else:
        r_fix_pure, r_fix_kernel = 0.35, 0.45

    # Clamp empirical fix rates to reasonable Bayesian prior [0.15, 0.85]
    r_fix_pure = float(min(0.85, max(0.15, r_fix_pure)))
    r_fix_kernel = float(min(0.85, max(0.15, r_fix_kernel)))

    def _fit_lin(xs: list[float], ys: list[float], d_b: float, d_s: float) -> tuple[float, float]:
        if len(xs) < 8:
            return d_b, d_s
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        var_x = float(np.var(x_arr))
        if var_x < 1e-6:
            return float(np.mean(y_arr)), 0.0
        slope = float(np.cov(x_arr, y_arr, bias=True)[0, 1] / var_x)
        slope = float(min(0.025, max(0.0, slope)))
        bias = float(max(0.2, np.mean(y_arr) - slope * float(np.mean(x_arr))))
        return round(bias, 5), round(slope, 6)

    xl = [float(r.get("qwen_prefill_tokens", 150)) for r in train_records]
    ys_esc = [
        (float(r.get("parse_prefill_ms", 40.0)) + 0.5 * float(r.get("kernel_ms", 800.0)) + 0.5 * float(r.get("gemma_repair_ms", 2000.0)))
        / 1000.0
        for r in train_records
    ]
    ys_rep = [float(r.get("gemma_repair_ms", 2500.0)) / 1000.0 for r in train_records]

    eb, es = _fit_lin(xl, ys_esc, 1.8, 0.004)
    rb, rs = _fit_lin(xl, ys_rep, 3.2, 0.008)
    return {
        "r_fix_pure": round(r_fix_pure, 5),
        "r_fix_kernel": round(r_fix_kernel, 5),
        "esc_bias_s": eb,
        "esc_slope_s": es,
        "rep_bias_s": rb,
        "rep_slope_s": rs,
    }


def _clip_lat(bias: float, slope: float, x_len: float, lo: float = 0.25, hi: float = 8.0) -> float:
    return float(min(hi, max(lo, bias + slope * x_len)))


def decide_item_bayes_voi(
    rec: dict[str, Any],
    params: BayesVoIParams,
    mode: str = "kernel",
    pte_prof: PTEBenchmarkProfile | None = None,
) -> dict[str, Any]:
    """Evaluate 1-DOF closed-form Bayes Value-of-Information routing on one item."""
    prof = pte_prof or PTEBenchmarkProfile()
    q_ans = str(rec.get("qwen_ans", "") or "").strip()
    q_ms = float(rec.get("qwen_ms", 0.0))
    q_prefill = float(rec.get("qwen_prefill_tokens", 120.0))
    q_decode = float(rec.get("total_gen_tokens", 0.0))
    has_exp = bool(rec.get("has_explicit_answer", bool(q_ans)))
    sym_fail = int(rec.get("sympy_fail", 0))

    raw_hsrm = float(rec.get("hsrm_prob", 0.0))
    p_hat_1 = raw_hsrm if (has_exp and sym_fail == 0 and q_ans) else 0.0
    lam = float(params.lambda_cost)
    r_fix = float(params.r_fix_kernel if mode == "kernel" else params.r_fix_pure)

    # Optional Pre-Generation Prefill Gate (~18ms): skip Qwen Declarative generation straight to AI-Kernel IR
    if mode == "kernel" and params.use_pregen_gate and ("pg_p_kern" in rec):
        dp = float(rec["pg_p_kern"]) - float(rec["pg_p_decl"])
        dt_s = (float(rec["pg_t_kern_ms"]) - float(rec["pg_t_decl_ms"])) / 1000.0
        if dp > lam * dt_s:
            pg_ms = float(rec.get("pregen_prefill_ms", 18.5))
            k_ans = str(rec.get("kernel_ans", "") or "").strip()
            k_exec = bool(rec.get("kernel_exec_ok", False))
            k_cert = bool(rec.get("kernel_cert_ok", False))
            k_ms = float(rec.get("kernel_ms", 0.0))
            k_pref = float(rec.get("kernel_prefill_tokens", 150.0))
            k_dec = float(rec.get("kernel_decode_tokens", 0.0))

            if k_exec and k_cert and k_ans:
                pte_info = compute_item_pte(q_prefill + k_pref, k_dec, 0.0, 0.0, prof)
                return {
                    "example_id": str(rec["example_id"]),
                    "domain": str(rec["domain"]),
                    "route": "pregen_kernel_direct",
                    "final_ans": k_ans,
                    "correct": _fast_verify(k_ans, str(rec["gold"]), str(rec["task_type"])),
                    "e2e_ms": pg_ms + k_ms,
                    "qwen_ms": pg_ms,
                    "prefill_ms": 0.0,
                    "kernel_ms": k_ms,
                    "repair_ms": 0.0,
                    "repair_tokens": 0,
                    "wire_bytes": len(str(rec.get("kernel_wire", "")).encode("utf-8")),
                    **pte_info,
                }
            # Fallback repair only if uncertified or failed execution
            g_ans = str(rec.get("gemma_repair_ans", "") or "").strip()
            g_ms = float(rec.get("gemma_repair_ms", 0.0))
            g_pref = float(rec.get("gemma_repair_prefill_tokens", 180.0))
            g_dec = float(rec.get("gemma_repair_tokens", 0.0))
            chosen = k_ans if (k_exec and not g_ans) else (g_ans if not (k_exec and k_ans) else (_consensus_pick_3way("", k_ans, k_exec, k_cert, g_ans)[0]))
            pte_info = compute_item_pte(q_prefill + k_pref, k_dec, g_pref, g_dec, prof)
            return {
                "example_id": str(rec["example_id"]),
                "domain": str(rec["domain"]),
                "route": "pregen_kernel_plus_repair",
                "final_ans": chosen,
                "correct": _fast_verify(chosen, str(rec["gold"]), str(rec["task_type"])),
                "e2e_ms": pg_ms + k_ms + g_ms,
                "qwen_ms": pg_ms,
                "prefill_ms": 0.0,
                "kernel_ms": k_ms,
                "repair_ms": g_ms,
                "repair_tokens": int(g_dec),
                "wire_bytes": len(str(rec.get("kernel_wire", "")).encode("utf-8")),
                **pte_info,
            }

    # Stage 1 Bayes VoI Fast-Path: skip Gemma/Kernel when (1 - p_hat_1) * r_fix <= lambda * delta_T_esc
    dt_esc_s = _clip_lat(params.esc_bias_s, params.esc_slope_s, q_prefill)
    if (1.0 - p_hat_1) * r_fix <= lam * dt_esc_s:
        pte_info = compute_item_pte(q_prefill, q_decode, 0.0, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "bayes_stage1_fast",
            "final_ans": q_ans,
            "correct": _fast_verify(q_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms,
            "qwen_ms": q_ms,
            "prefill_ms": 0.0,
            "kernel_ms": 0.0,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    p_valid = float(rec.get("parse_p_valid", 0.0))
    prefill_ms = float(rec.get("parse_prefill_ms", 0.0))
    prefill_tok = float(rec.get("parse_prefill_tokens", 0.0))
    p_hat_2 = (0.5 * (p_hat_1 + p_valid)) if (has_exp and sym_fail == 0 and q_ans) else 0.0
    dt_rep_s = _clip_lat(params.rep_bias_s, params.rep_slope_s, q_prefill)

    if mode == "pure":
        if (1.0 - p_hat_2) * r_fix <= lam * dt_rep_s:
            pte_info = compute_item_pte(q_prefill, q_decode, prefill_tok, 0.0, prof)
            return {
                "example_id": str(rec["example_id"]),
                "domain": str(rec["domain"]),
                "route": "bayes_parse_accept",
                "final_ans": q_ans,
                "correct": _fast_verify(q_ans, str(rec["gold"]), str(rec["task_type"])),
                "e2e_ms": q_ms + prefill_ms,
                "qwen_ms": q_ms,
                "prefill_ms": prefill_ms,
                "kernel_ms": 0.0,
                "repair_ms": 0.0,
                "repair_tokens": 0,
                "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
                **pte_info,
            }
        g_ans = str(rec.get("gemma_repair_ans", "") or "").strip()
        g_ms = float(rec.get("gemma_repair_ms", 0.0))
        g_pref = float(rec.get("gemma_repair_prefill_tokens", 180.0))
        g_dec = float(rec.get("gemma_repair_tokens", 0.0))
        chosen = g_ans if g_ans else q_ans
        pte_info = compute_item_pte(q_prefill, q_decode, prefill_tok + g_pref, g_dec, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "bayes_gemma_repair",
            "final_ans": chosen,
            "correct": _fast_verify(chosen, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms + g_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": 0.0,
            "repair_ms": g_ms,
            "repair_tokens": int(g_dec),
            "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    # Mode == "kernel": run AI-Kernel coprocessor
    k_ans = str(rec.get("kernel_ans", "") or "").strip()
    k_exec = bool(rec.get("kernel_exec_ok", False))
    k_cert = bool(rec.get("kernel_cert_ok", False))
    k_ms = float(rec.get("kernel_ms", 0.0))
    k_pref = float(rec.get("kernel_prefill_tokens", 120.0))
    k_dec = float(rec.get("kernel_decode_tokens", 0.0))

    if k_exec and k_ans and q_ans and _fast_equiv(q_ans, k_ans):
        pte_info = compute_item_pte(q_prefill + k_pref, q_decode + k_dec, 0.0, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "bayes_qk_agree",
            "final_ans": k_ans,
            "correct": _fast_verify(k_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + k_ms,
            "qwen_ms": q_ms,
            "prefill_ms": 0.0,
            "kernel_ms": k_ms,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("kernel_wire", "")).encode("utf-8")),
            **pte_info,
        }

    # Disagreement: check certified kernel or Bayes VoI repair condition
    if k_exec and k_cert and k_ans and ((1.0 - max(p_hat_2, 0.65)) * r_fix <= lam * dt_rep_s):
        pte_info = compute_item_pte(q_prefill + k_pref, q_decode + k_dec, prefill_tok, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "bayes_kernel_cert",
            "final_ans": k_ans,
            "correct": _fast_verify(k_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms + k_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": k_ms,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("kernel_wire", "")).encode("utf-8")),
            **pte_info,
        }

    if (not k_exec or not k_ans) and (1.0 - p_hat_2) * r_fix <= lam * dt_rep_s:
        pte_info = compute_item_pte(q_prefill + k_pref, q_decode + k_dec, prefill_tok, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "bayes_parse_over_failed_kernel",
            "final_ans": q_ans,
            "correct": _fast_verify(q_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms + k_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": k_ms,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    # Escalate to Merged Gemma MASPrism 3-tier repair + 3-way consensus
    g_ans = str(rec.get("gemma_repair_ans", "") or "").strip()
    g_ms = float(rec.get("gemma_repair_ms", 0.0))
    g_pref = float(rec.get("gemma_repair_prefill_tokens", 180.0))
    g_dec = float(rec.get("gemma_repair_tokens", 0.0))
    chosen, vote_tag = _consensus_pick_3way(q_ans, k_ans, k_exec, k_cert, g_ans)
    pte_info = compute_item_pte(q_prefill + k_pref, q_decode + k_dec, prefill_tok + g_pref, g_dec, prof)
    return {
        "example_id": str(rec["example_id"]),
        "domain": str(rec["domain"]),
        "route": f"bayes_repair_{vote_tag}",
        "final_ans": chosen,
        "correct": _fast_verify(chosen, str(rec["gold"]), str(rec["task_type"])),
        "e2e_ms": q_ms + prefill_ms + k_ms + g_ms,
        "qwen_ms": q_ms,
        "prefill_ms": prefill_ms,
        "kernel_ms": k_ms,
        "repair_ms": g_ms,
        "repair_tokens": int(g_dec),
        "wire_bytes": len(str(rec.get("kernel_wire", "") or rec.get("qwen_text", "")).encode("utf-8")),
        **pte_info,
    }


def evaluate_bayes_policy(
    records: Sequence[dict[str, Any]],
    params: BayesVoIParams,
    mode: str = "kernel",
    pte_prof: PTEBenchmarkProfile | None = None,
) -> list[dict[str, Any]]:
    """Run closed-form Bayes VoI router deterministically across a dataset."""
    prof = pte_prof or PTEBenchmarkProfile()
    return [decide_item_bayes_voi(rec, params=params, mode=mode, pte_prof=prof) for rec in records]


class PreGenPrefillGate(nn.Module):
    """Lightweight (~20ms amortized) 4-head prompt gate predicting `(p_decl, p_kern, T_decl_ms, T_kern_ms)`."""

    def __init__(self, hidden_dim: int = 2560, num_layers: int = 3) -> None:
        super().__init__()
        in_dim = hidden_dim + 1  # mean-pooled layer state + log1p(prompt_len)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 4),
        )
        self.register_buffer("t_mean", torch.zeros(2, dtype=torch.float32))
        self.register_buffer("t_std", torch.ones(2, dtype=torch.float32))

    def _featurize(self, h_prompt: torch.Tensor, prompt_len: torch.Tensor) -> torch.Tensor:
        h_mean = h_prompt.float().mean(dim=1)
        h_mean = F.normalize(h_mean, dim=-1)
        lp = torch.log1p(prompt_len.float().clamp_min(1.0)).unsqueeze(-1) / 8.0
        return torch.cat([h_mean, lp], dim=-1)

    def forward(self, h_prompt: torch.Tensor, prompt_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(self._featurize(h_prompt, prompt_len))
        p_decl = torch.sigmoid(out[:, 0])
        p_kern = torch.sigmoid(out[:, 1])
        t_decl = (out[:, 2] * self.t_std[0] + self.t_mean[0]).clamp_min(50.0)
        t_kern = (out[:, 3] * self.t_std[1] + self.t_mean[1]).clamp_min(50.0)
        return p_decl, p_kern, t_decl, t_kern


def fit_pregen_gate_on_pool_b(
    h_prompt: torch.Tensor,
    prompt_len: torch.Tensor,
    y_decl: torch.Tensor,
    y_kern: torch.Tensor,
    t_decl_ms: torch.Tensor,
    t_kern_ms: torch.Tensor,
    seed: int = 202649,
) -> PreGenPrefillGate:
    """Train 4-head Pre-Generation Prefill Gate strictly on Disjoint Pool B (`N=600`)."""
    torch.manual_seed(seed)
    gate = PreGenPrefillGate(hidden_dim=int(h_prompt.shape[-1]), num_layers=int(h_prompt.shape[1]))
    ts = torch.stack([t_decl_ms.float(), t_kern_ms.float()], dim=-1)
    gate.t_mean.copy_(ts.mean(dim=0))
    gate.t_std.copy_(ts.std(dim=0).clamp_min(50.0))

    opt = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=0.05)
    n = int(h_prompt.shape[0])
    gen = torch.Generator().manual_seed(seed)
    for _ in range(60):
        gate.train()
        perm = torch.randperm(n, generator=gen)
        for st in range(0, n, 64):
            idx = perm[st : st + 64]
            x_in = gate._featurize(h_prompt[idx], prompt_len[idx])
            out = gate.net(x_in)
            loss_p = F.binary_cross_entropy_with_logits(out[:, 0], y_decl[idx].float()) + F.binary_cross_entropy_with_logits(
                out[:, 1], y_kern[idx].float()
            )
            tgt_t = (ts[idx] - gate.t_mean) / gate.t_std
            loss_t = F.smooth_l1_loss(out[:, 2:], tgt_t)
            loss = loss_p + 0.5 * loss_t
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    gate.eval()
    return gate
