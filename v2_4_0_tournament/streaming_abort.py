"""Track C: Streaming Mid-Generation Early-Abort & Speculative Trajectory Steering."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch
from transformers import LogitsProcessor


def _ngram_repeat_ratio(tokens: Sequence[int], n: int = 6, window: int = 40) -> float:
    tail = list(tokens[-window:]) if len(tokens) > window else list(tokens)
    if len(tail) < n + 4:
        return 0.0
    grams = [tuple(tail[i : i + n]) for i in range(len(tail) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - (len(set(grams)) / float(len(grams)))


@dataclass
class StreamingAbortConfig:
    """Universal (domain-agnostic) Streaming Early-Abort configuration."""

    enabled: bool = True
    abort_min_tokens: int = 64
    window: int = 16
    ent_hi: float = 0.85
    margin_lo: float = 1.60
    p1_lo: float = 0.72
    loop_repeat_thresh: float = 0.35
    ramble_len: int = 144
    ramble_mean_p1: float = 0.86
    top_k: int = 64


class StreamingAbortProcessor(LogitsProcessor):
    """Zero-extra-forward-pass mid-generation trajectory monitor & early-abort processor.

    Monitors rolling top-1 probability, logit margin, Shannon entropy, and 6-gram repeats.
    Aborts ONLY when no final answer marker (`Answer:` / `<Z_END>` / `\\boxed{`) has started
    and sustained confusion/looping indicates a doomed rollout.
    """

    def __init__(
        self,
        tok: Any,
        prompt_len: int,
        eos_id: int,
        cfg: StreamingAbortConfig | None = None,
        answer_marker_tokens: Sequence[str] = ("Answer:", "<Z_END>", "\\boxed{"),
        answer_marker_ids: Sequence[int] = (),
        record_all_steps: bool = False,
    ) -> None:
        self.tok = tok
        self.prompt_len = int(prompt_len)
        self.eos_id = int(eos_id)
        self.cfg = cfg or StreamingAbortConfig()
        self.answer_marker_tokens = tuple(answer_marker_tokens)
        self.answer_marker_ids = set(int(x) for x in answer_marker_ids)
        self.record_all_steps = bool(record_all_steps)

        self.done: set[int] = set()
        self.aborted: dict[int, bool] = {}
        self.abort_step: dict[int, int] = {}
        self.abort_reason: dict[int, str] = {}
        self._gpu_p1: list[torch.Tensor] = []
        self._gpu_margin: list[torch.Tensor] = []
        self._gpu_entropy: list[torch.Tensor] = []
        self.step_p1: list[list[float]] = []
        self.step_margin: list[list[float]] = []
        self.step_entropy: list[list[float]] = []

    def finalize_cpu(self) -> None:
        """Transfer accumulated GPU tensors to CPU lists in ONE batch sync after generate()."""
        if not self._gpu_p1 or self.step_p1:
            return
        self.step_p1 = torch.stack(self._gpu_p1, dim=0).cpu().tolist()
        self.step_margin = torch.stack(self._gpu_margin, dim=0).cpu().tolist()
        self.step_entropy = torch.stack(self._gpu_entropy, dim=0).cpu().tolist()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        bsz = int(scores.shape[0])
        gen_len = int(input_ids.shape[1]) - self.prompt_len

        # Skip GPU entropy/margin math completely on short prefixes when not recording full calibration curves
        need_stats = self.record_all_steps or (
            self.cfg.enabled and gen_len >= max(0, int(self.cfg.abort_min_tokens) - int(self.cfg.window))
        )
        if need_stats:
            with torch.no_grad():
                k = min(self.cfg.top_k, int(scores.shape[-1]))
                top_vals = scores.topk(k, dim=-1).values.float()
                lse = torch.logsumexp(top_vals, dim=-1, keepdim=True)
                log_probs = top_vals - lse
                probs = torch.exp(log_probs)
                self._gpu_p1.append(probs[:, 0])
                self._gpu_margin.append(top_vals[:, 0] - (top_vals[:, 1] if k > 1 else top_vals[:, 0]))
                self._gpu_entropy.append(-(probs * log_probs).sum(dim=-1))

        if not self.cfg.enabled:
            return scores

        if gen_len >= self.cfg.abort_min_tokens and gen_len % 8 == 0 and self._gpu_entropy:
            w = min(self.cfg.window, len(self._gpu_entropy))
            with torch.no_grad():
                mean_e_t = torch.stack(self._gpu_entropy[-w:], dim=0).mean(dim=0)
                mean_m_t = torch.stack(self._gpu_margin[-w:], dim=0).mean(dim=0)
                mean_p_t = torch.stack(self._gpu_p1[-w:], dim=0).mean(dim=0)
                mean_all_p_t = torch.stack(self._gpu_p1, dim=0).mean(dim=0)
                stats_cpu = torch.stack((mean_e_t, mean_m_t, mean_p_t, mean_all_p_t), dim=0).cpu().tolist()
            rows = input_ids[:, self.prompt_len :].detach().cpu().tolist()
            for bi in range(bsz):
                if bi in self.done:
                    continue
                seq = rows[bi]
                # Never abort if final answer output or `<Z_END>` has already started
                if self.answer_marker_ids and any(int(tid) in self.answer_marker_ids for tid in seq):
                    continue
                txt = self.tok.decode(seq[-min(len(seq), 160) :], skip_special_tokens=False)
                if any(mk in txt for mk in self.answer_marker_tokens):
                    continue

                # 1. Degenerate repetition loop abort
                rep = _ngram_repeat_ratio(seq, n=6, window=40)
                if rep >= self.cfg.loop_repeat_thresh:
                    self.done.add(bi)
                    self.aborted[bi] = True
                    self.abort_step[bi] = gen_len
                    self.abort_reason[bi] = "abort_loop"
                    continue

                mean_e, mean_m, mean_p, mean_p_all = stats_cpu[0][bi], stats_cpu[1][bi], stats_cpu[2][bi], stats_cpu[3][bi]
                # 2. High-entropy + collapsed-margin confusion thrash
                if w >= 8 and mean_e >= self.cfg.ent_hi and mean_m <= self.cfg.margin_lo and mean_p <= self.cfg.p1_lo:
                    self.done.add(bi)
                    self.aborted[bi] = True
                    self.abort_step[bi] = gen_len
                    self.abort_reason[bi] = "abort_entropy_thrash"
                    continue

                # 3. Over-compressed step budget exceeded without convergence (`ramble_len`)
                if gen_len >= self.cfg.ramble_len and w >= 8 and mean_p_all <= self.cfg.ramble_mean_p1:
                    self.done.add(bi)
                    self.aborted[bi] = True
                    self.abort_step[bi] = gen_len
                    self.abort_reason[bi] = "abort_long_ramble"
                    continue

        if self.done:
            for bi in self.done:
                if bi < bsz:
                    scores[bi].fill_(-1e4)
                    scores[bi, self.eos_id] = 20.0
        return scores


def simulate_abort_on_trajectories(
    trajectories: Sequence[dict[str, Any]],
    cfg: StreamingAbortConfig,
    ms_per_tok: float = 9.0,
) -> dict[str, Any]:
    """Evaluate `StreamingAbortConfig` over logged Val per-step trajectories for calibration."""
    if not trajectories:
        return {"n": 0, "wasted_token_reduction_pct": 0.0, "false_abort_rate": 0.0}

    err_orig_tok = 0
    err_new_tok = 0
    err_aborted = 0
    err_tot = 0
    ok_aborted = 0
    ok_tot = 0
    aborted_orig_tok = 0
    aborted_new_tok = 0

    for tr in trajectories:
        is_ok = bool(tr["correct"])
        p1_seq: list[float] = tr["step_p1"]
        m_seq: list[float] = tr["step_margin"]
        e_seq: list[float] = tr["step_entropy"]
        tok_seq: list[int] = tr["gen_tokens_ids"]
        ans_step = int(tr.get("ans_start_step", 10**9))
        n_tok = len(p1_seq)

        abort_at = None
        w = max(8, cfg.window)
        for t in range(cfg.abort_min_tokens, min(n_tok + 1, ans_step), 4):
            rep = _ngram_repeat_ratio(tok_seq[:t], n=6, window=40)
            if rep >= cfg.loop_repeat_thresh:
                abort_at = t
                break
            lo = max(0, t - w)
            mean_e = sum(e_seq[lo:t]) / float(t - lo)
            mean_m = sum(m_seq[lo:t]) / float(t - lo)
            mean_p = sum(p1_seq[lo:t]) / float(t - lo)
            if mean_e >= cfg.ent_hi and mean_m <= cfg.margin_lo and mean_p <= cfg.p1_lo:
                abort_at = t
                break
            if t >= cfg.ramble_len:
                mean_p_all = sum(p1_seq[:t]) / float(t)
                if mean_p_all <= cfg.ramble_mean_p1:
                    abort_at = t
                    break

        new_tok = abort_at if abort_at is not None else n_tok
        if abort_at is not None:
            aborted_orig_tok += n_tok
            aborted_new_tok += new_tok
        if is_ok:
            ok_tot += 1
            if abort_at is not None:
                ok_aborted += 1
        else:
            err_tot += 1
            err_orig_tok += n_tok
            err_new_tok += new_tok
            if abort_at is not None:
                err_aborted += 1

    red_aborted = (aborted_orig_tok - aborted_new_tok) / float(max(1, aborted_orig_tok))
    red_err_all = (err_orig_tok - err_new_tok) / float(max(1, err_orig_tok))
    false_abort = ok_aborted / float(max(1, ok_tot))
    saved_tok_total = (err_orig_tok - err_new_tok)
    return {
        "cfg": cfg,
        "err_tot": err_tot,
        "err_aborted": err_aborted,
        "err_abort_rate": err_aborted / float(max(1, err_tot)),
        "ok_tot": ok_tot,
        "ok_aborted": ok_aborted,
        "false_abort_rate": false_abort,
        "wasted_token_reduction_aborted_pct": 100.0 * red_aborted,
        "wasted_token_reduction_all_err_pct": 100.0 * red_err_all,
        "saved_ms_total_est": float(saved_tok_total * ms_per_tok),
    }


def calibrate_streaming_abort_on_val(
    trajectories: Sequence[dict[str, Any]],
    max_false_abort_rate: float = 0.03,
) -> dict[str, Any]:
    """Grid-search universal `StreamingAbortConfig` strictly on Disjoint Val trajectories."""
    best: dict[str, Any] | None = None
    best_score = -1e9
    for min_tok in (48, 64, 80):
        for ent_hi in (0.65, 0.80, 0.95, 1.10):
            for margin_lo in (1.20, 1.60, 2.00):
                for p1_lo in (0.68, 0.76, 0.82):
                    for ramble_len in (112, 136, 160, 192):
                        for ramble_p1 in (0.84, 0.88, 0.91):
                            cfg = StreamingAbortConfig(
                                enabled=True,
                                abort_min_tokens=min_tok,
                                window=16,
                                ent_hi=ent_hi,
                                margin_lo=margin_lo,
                                p1_lo=p1_lo,
                                loop_repeat_thresh=0.35,
                                ramble_len=ramble_len,
                                ramble_mean_p1=ramble_p1,
                            )
                            res = simulate_abort_on_trajectories(trajectories, cfg)
                            if res["false_abort_rate"] > max_false_abort_rate:
                                continue
                            # Objective: maximize error token reduction while penalizing false aborts on correct items
                            score = res["wasted_token_reduction_all_err_pct"] - 150.0 * res["false_abort_rate"]
                            if score > best_score:
                                best_score = score
                                best = res
    if best is None:
        cfg_safe = StreamingAbortConfig(enabled=True, abort_min_tokens=80, ent_hi=1.05, margin_lo=1.20, p1_lo=0.70, ramble_len=160, ramble_mean_p1=0.86)
        best = simulate_abort_on_trajectories(trajectories, cfg_safe)
    return best
