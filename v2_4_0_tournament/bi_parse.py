"""GPU-PLE PARSE, MASPrism Root-Cause Repair, and Bidirectional Cross-Architecture Bi-PARSE PoE."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from transformers import LogitsProcessor, LogitsProcessorList

from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache
from v2_1_interagent.gemma_overlay import format_gemma4_chat, get_gemma4_eos_ids
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.evidentiality_and_ecc import check_deterministic_parity
from v2_3_0_beta.anchors import WhitenedAnchorSpace
from v2_3_0_beta.sculptor import (
    SYS_CHISEL2_ORTHO,
    answers_equivalent,
    build_chisel2_prompt,
    compute_generation_confidence,
    extract_sculptor_answer,
    select_hsrm_guided_directive,
)
from v2_4_pareto.code_stop import build_masprism_repair_prompt
from v2_4_pareto.prefill_verifier import (
    SYS_PARSE_PREFILL,
    benchmark_prefill_b1,
    run_gemma_parse_prefill_batch,
)


@functools.lru_cache(maxsize=65536)
def _fast_equiv_bi(a: str, b: str) -> bool:
    return bool(a and b and answers_equivalent(a, b))


def _first_token_ids(tok: Any, words: Sequence[str]) -> list[int]:
    ids: list[int] = []
    for w in words:
        enc = tok.encode(w, add_special_tokens=False)
        if enc:
            tid = int(enc[0])
            if tid not in ids:
                ids.append(tid)
    if not ids and tok.eos_token_id is not None:
        ids.append(int(tok.eos_token_id))
    return ids


def format_candidate_for_verdict(
    query: str,
    candidate_body: str,
    candidate_ans: str,
    is_code: bool = False,
) -> str:
    """Format any candidate trace/code + final answer into a unified verification prompt."""
    q_clean = (query or "").strip()
    body = (candidate_body or "").strip()
    if len(body) > 1200:
        body = body[-1200:]
    ans_clean = (candidate_ans or "").strip() or "none"
    hdr = "Candidate program:" if is_code else "Candidate derivation:"
    return (
        f"Problem:\n{q_clean}\n\n"
        f"{hdr}\n{body}\n"
        f"Final Answer: {ans_clean}\n\n"
        "Is the candidate derivation and final answer completely correct?"
    )


@torch.no_grad()
def score_candidates_prefill_batch(
    model: nn.Module,
    tok: Any,
    items: Sequence[dict[str, Any]],
    is_gemma: bool = True,
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "cand_prefill",
) -> tuple[list[dict[str, Any]], float]:
    """Run 0-decode-token 1-pass Verification Prefill on arbitrary candidate derivations/programs.

    Each item in `items` has: `query`, `body`, `ans`, and optional `is_code` (bool).
    Returns per-item `{p_valid, prefill_tokens, prefill_ms}` and measured Peak VRAM (GB).
    """
    if not items:
        return [], 0.0
    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    fmt_fn = format_gemma4_chat if is_gemma else _format_qwen_chat
    encoded_list: list[tuple[int, list[int]]] = []
    for idx, it in enumerate(items):
        user_txt = format_candidate_for_verdict(
            it.get("query", ""),
            it.get("body", ""),
            it.get("ans", ""),
            is_code=bool(it.get("is_code", False)),
        )
        chat = fmt_fn(tok, SYS_PARSE_PREFILL, user_txt)
        ids = tok.encode(chat, add_special_tokens=False)
        if len(ids) > 1024:
            ids = ids[-1024:]
        encoded_list.append((idx, ids))

    # Length-sort to minimize left padding waste
    encoded_sorted = sorted(encoded_list, key=lambda x: len(x[1]))

    pos_ids = _first_token_ids(tok, ("Correct", "Yes", " Correct", " Yes"))
    neg_ids = _first_token_ids(tok, ("Incorrect", "No", " Incorrect", " No"))

    out_rows: dict[int, dict[str, Any]] = {}
    peak_vram = 0.0
    model.eval()

    for start in range(0, len(encoded_sorted), batch_size):
        chunk = encoded_sorted[start : start + batch_size]
        max_len = max(len(ids) for _, ids in chunk)
        bsz = len(chunk)
        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
        for bi, (_, ids) in enumerate(chunk):
            lp = max_len - len(ids)
            inp[bi, lp:] = torch.tensor(ids, dtype=torch.long, device="cuda")
            mask[bi, lp:] = 1

        _reset_stale_rope_deltas(model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=inp, attention_mask=mask, use_cache=False)
        last = out.logits[:, -1, :].float()
        l_ok = torch.logsumexp(last[:, pos_ids], dim=-1)
        l_bad = torch.logsumexp(last[:, neg_ids], dim=-1)
        probs = torch.sigmoid(l_ok - l_bad).detach().cpu().tolist()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        del out, last, inp, mask

        tot_toks = max(1, sum(len(ids) for _, ids in chunk))
        for bi, (orig_idx, ids) in enumerate(chunk):
            pv = float(max(1e-4, min(1.0 - 1e-4, probs[bi])))
            out_rows[orig_idx] = {
                "p_valid": pv,
                "prefill_tokens": int(len(ids)),
                "prefill_ms": float(wall_ms * (len(ids) / float(tot_toks))),
            }
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{start}"))

    ordered = [out_rows[i] for i in range(len(items))]
    return ordered, float(peak_vram)


@dataclass
class BiParseWeights:
    """Universal (domain-agnostic) Bidirectional PoE arbitration weights."""

    w_gemma: float = 1.0
    w_qwen: float = 0.70
    cert_bonus: float = 1.15
    exec_bonus: float = 0.55
    prior_bias_by_role: tuple[float, float, float] = (0.0, 0.35, 0.25)  # draft, kernel_or_qbase, gemma


def bi_parse_arbitrate(
    candidates: Sequence[dict[str, Any]],
    weights: BiParseWeights | None = None,
) -> dict[str, Any]:
    """Arbitrate competing candidate answers across neural/symbolic sources via Bi-PARSE PoE.

    Each candidate dict may supply:
      - `ans`: str
      - `role`: int (`0`=Qwen-RL draft, `1`=Qwen-Base/AI-Kernel, `2`=Gemma-4 GPU-PLE)
      - `p_gemma`: float in `(0, 1)` (0-decode Gemma PARSE verdict probability)
      - `p_qwen`: float in `(0, 1)` (0-decode Qwen PARSE verdict probability)
      - `conf`: float in `(0, 1)` (generator intrinsic confidence)
      - `cert_ok`: bool (deterministic backward-substitution / F_p kernel certificate)
      - `exec_ok`: bool (sandbox execution success)
      - `det_parity_ok`: bool
    """
    wt = weights or BiParseWeights()
    valid = [c for c in candidates if str(c.get("ans", "")).strip()]
    if not valid:
        return {"chosen_ans": "", "method": "empty", "winning_roles": [], "score": -999.0}

    # Group mathematically equivalent answers into PoE consensus clusters
    clusters: list[list[dict[str, Any]]] = []
    for c in valid:
        placed = False
        for cl in clusters:
            if _fast_equiv_bi(str(c["ans"]), str(cl[0]["ans"])):
                cl.append(c)
                placed = True
                break
        if not placed:
            clusters.append([c])

    # Immediate cross-architecture / cross-modal agreement check
    best_cluster: dict[str, Any] | None = None
    best_score = -1e9
    all_scores: list[dict[str, Any]] = []

    for cl in clusters:
        roles = sorted({int(x.get("role", 0)) for x in cl})
        s_cl = 0.0
        for item in cl:
            pg = float(max(0.01, min(0.99, item.get("p_gemma", 0.5))))
            pq = float(max(0.01, min(0.99, item.get("p_qwen", 0.5))))
            cf = float(max(0.01, min(0.99, item.get("conf", 0.5))))
            lg = math.log(pg / (1.0 - pg))
            lq = math.log(pq / (1.0 - pq))
            lc = math.log(cf / (1.0 - cf))
            role = max(0, min(2, int(item.get("role", 0))))
            rbias = float(wt.prior_bias_by_role[role])
            c_term = float(wt.cert_bonus) if bool(item.get("cert_ok", False)) else 0.0
            e_term = float(wt.exec_bonus) if bool(item.get("exec_ok", False)) else 0.0
            p_term = 0.0 if bool(item.get("det_parity_ok", True)) else -1.5
            s_cl += wt.w_gemma * lg + wt.w_qwen * lq + 0.35 * lc + rbias + c_term + e_term + p_term

        # Cross-modal / cross-architecture agreement super-bonus (PoE intersection)
        if len(roles) >= 2:
            s_cl += 1.60 * (len(roles) - 1)

        rep = max(
            cl,
            key=lambda x: (
                1 if bool(x.get("cert_ok", False)) else 0,
                1 if bool(x.get("exec_ok", False)) else 0,
                float(x.get("p_gemma", 0.5)),
            ),
        )
        entry = {
            "rep_ans": str(rep["ans"]),
            "roles": roles,
            "score": float(s_cl),
        }
        all_scores.append(entry)
        if s_cl > best_score:
            best_score = s_cl
            best_cluster = entry

    assert best_cluster is not None
    return {
        "chosen_ans": best_cluster["rep_ans"],
        "method": "consensus" if len(best_cluster["roles"]) >= 2 else "bi_parse_poe",
        "winning_roles": best_cluster["roles"],
        "score": float(best_cluster["score"]),
        "clusters": all_scores,
    }


SYS_GEMMA_KERNEL_VERIFY = (
    "You are Agent Two. Check Agent One's Python program and computed result concisely without restating the problem. "
    "Confirm if the logic and arithmetic are sound or fix any mistake in brief inline equations, "
    "and always end with 'Answer: <exact value>'."
)


class Top2ConfidenceProcessor(LogitsProcessor):
    """Zero-sync lightweight top-64 logit recorder; call `finalize()` once after generate()."""

    def __init__(self, top_k: int = 64) -> None:
        self.top_k = int(max(4, top_k))
        self._gpu_lp: list[torch.Tensor] = []
        self._gpu_mar: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        with torch.no_grad():
            k = min(self.top_k, int(scores.shape[-1]))
            tv = scores.topk(k, dim=-1).values.float()
            lse = torch.logsumexp(tv, dim=-1)
            self._gpu_lp.append(tv[:, 0] - lse)
            self._gpu_mar.append(tv[:, 0] - (tv[:, 1] if k > 1 else tv[:, 0]))
        return scores

    def finalize(self) -> tuple[list[list[float]], list[list[float]]]:
        if not self._gpu_lp:
            return [], []
        return torch.stack(self._gpu_lp, dim=0).cpu().tolist(), torch.stack(self._gpu_mar, dim=0).cpu().tolist()


def _two_tier_generate_gemma(
    model: nn.Module,
    tok: Any,
    prepared: Sequence[dict[str, Any]],  # {"eid": str, "ids": list[int], "len": int, ...}
    tier1_max_new: int = 160,
    total_max_new: int = 512,
    tier1_bsz: int = 8,
    tier2_bsz: int = 4,
    vram_limit_gb: float = 10.0,
    tag: str = "gemma_2tier",
) -> tuple[dict[str, dict[str, Any]], float]:
    """2/3-Tier Continuation Batching (`160 -> 300 -> total`) eliminating padding stalls.

    All prompts are sorted by length. Tier 1 (`B=8`, 160 tok) and Tier 2 (`B=8`, 300 tok when
    `total_max_new > 300`) finish short/medium items fast without blocking on 512-token tails.
    """
    if not prepared:
        return {}, 0.0
    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)
    eos_ids = get_gemma4_eos_ids(tok)
    eos_set = set(int(x) for x in eos_ids)

    stage_caps: list[tuple[int, int]] = (
        [(tier1_max_new, tier1_bsz), (300, tier1_bsz), (total_max_new, tier2_bsz)]
        if total_max_new > 300
        else [(tier1_max_new, tier1_bsz), (total_max_new, tier2_bsz)]
    )

    out_raw: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = [
        {**p, "cont_ids": list(p["ids"]), "gen_ids": [], "lp": [], "mar": [], "acc_ms": 0.0}
        for p in sorted(prepared, key=lambda x: x["len"])
    ]
    peak_vram = 0.0
    prev_cap = 0
    model.eval()

    for s_idx, (cap, bsz) in enumerate(stage_caps):
        step_budget = int(cap - prev_cap)
        if not pending or step_budget <= 0:
            break
        pending.sort(key=lambda x: len(x["cont_ids"]))
        next_pending: list[dict[str, Any]] = []
        is_last = (s_idx == len(stage_caps) - 1) or (cap >= total_max_new)

        for st in range(0, len(pending), bsz):
            chunk = pending[st : st + bsz]
            ml = max(len(c["cont_ids"]) for c in chunk)
            inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((len(chunk), ml), dtype=torch.long, device="cuda")
            for bi, c in enumerate(chunk):
                seq = c["cont_ids"]
                lp = ml - len(seq)
                inp[bi, lp:] = torch.tensor(seq, dtype=torch.long, device="cuda")
                mask[bi, lp:] = 1

            conf_proc = Top2ConfidenceProcessor(top_k=64)
            _reset_stale_rope_deltas(model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            seqs = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=step_budget,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
                logits_processor=LogitsProcessorList([conf_proc]),
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            lp_list, mar_list = conf_proc.finalize()

            rows_gen = seqs[:, ml:].detach().cpu().tolist()
            gen_lens, stopped_flags, trimmed = [], [], []
            for rids in rows_gen:
                cut = len(rids)
                stopped = False
                for ti, tid in enumerate(rids):
                    if int(tid) in eos_set:
                        cut = ti + 1
                        stopped = True
                        break
                trimmed.append(rids[:cut])
                gen_lens.append(cut)
                stopped_flags.append(stopped)

            sum_tok = max(1, sum(gen_lens))
            for bi, c in enumerate(chunk):
                ntok = gen_lens[bi]
                n_sc = min(ntok, len(lp_list))
                new_gen = c["gen_ids"] + trimmed[bi]
                new_lp = c["lp"] + [lp_list[t][bi] for t in range(n_sc)]
                new_mar = c["mar"] + [mar_list[t][bi] for t in range(n_sc)]
                new_ms = float(c["acc_ms"] + wall_ms * (max(1, ntok) / float(sum_tok)))
                if stopped_flags[bi] or is_last:
                    out_raw[c["eid"]] = {
                        "gen_ids": new_gen,
                        "lp": new_lp,
                        "mar": new_mar,
                        "ms": new_ms,
                        "is_cutoff": (not stopped_flags[bi]) and len(new_gen) >= total_max_new,
                        "prefill_tokens": int(c["len"]),
                        "meta": c,
                    }
                else:
                    next_pending.append(
                        {
                            **c,
                            "cont_ids": (c["ids"] + new_gen)[-960:],
                            "gen_ids": new_gen,
                            "lp": new_lp,
                            "mar": new_mar,
                            "acc_ms": new_ms,
                        }
                    )
            del seqs, conf_proc, inp, mask
            clear_cuda_cache()
            peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_s{s_idx}_{st}"))
        pending = next_pending
        prev_cap = cap

    return out_raw, float(peak_vram)


@torch.no_grad()
def run_gemma_gpu_ple_repair_batch(
    model: nn.Module,
    tok: Any,
    items: Sequence[dict[str, Any]],
    parse_map: dict[str, dict[str, Any]],
    r1_map: dict[str, dict[str, Any]],
    anchor_families: Sequence[str],
    hsrm_grads: dict[str, torch.Tensor] | None = None,
    use_masprism: bool = False,
    max_new_tokens: int = 512,
    vram_limit_gb: float = 10.0,
    tag: str = "gemma_gpu_ple",
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run fast GPU-PLE Gemma-4 C2_ortho(512) / MASPrism repair with Two-Tier `160 -> 512` continuation batching."""
    if not items:
        return {}, 0.0
    prepared: list[dict[str, Any]] = []
    for it in items:
        eid = str(it["example_id"])
        pr = parse_map[eid]
        r1 = r1_map.get(eid, {})
        directive = None
        if r1.get("r") is not None and r1.get("g_anchor") is not None:
            directive = select_hsrm_guided_directive(
                r1["r"],
                r1["g_anchor"],
                anchor_families=anchor_families,
                top_k_toxic=2,
                top_k_keep=2,
            )

        keep_len = int(pr.get("prefix_keep_len", 0)) if use_masprism else 0
        if keep_len > 0:
            sys_m, usr_m = build_masprism_repair_prompt(
                it["query"],
                list(pr.get("steps", [])),
                prefix_keep_len=keep_len,
                anchor_directive=directive,
            )
        else:
            sys_m, usr_m = build_chisel2_prompt(
                it["query"],
                ortho=True,
                structural_hint="Check domain constraints and conserved invariants.",
                anchor_directive=directive,
            )
        chat = format_gemma4_chat(tok, sys_m, usr_m)
        ids = tok.encode(chat, add_special_tokens=False)[-768:]
        prepared.append({"eid": eid, "ids": ids, "len": len(ids), "keep_len": keep_len})

    raw_map, peak_vram = _two_tier_generate_gemma(
        model, tok, prepared, tier1_max_new=160, total_max_new=max_new_tokens, tier1_bsz=8, tier2_bsz=6, vram_limit_gb=vram_limit_gb, tag=tag
    )
    out_map: dict[str, dict[str, Any]] = {}
    for eid, r in raw_map.items():
        raw_txt = tok.decode(r["gen_ids"], skip_special_tokens=True).strip()
        ext = extract_sculptor_answer(raw_txt, hit_token_limit=bool(r["is_cutoff"]))
        par_ok, _ = check_deterministic_parity(raw_txt, ext["ans"])
        mlp = sum(r["lp"]) / float(max(1, len(r["lp"])))
        mmar = sum(r["mar"]) / float(max(1, len(r["mar"])))
        conf = compute_generation_confidence(mlp, mmar, bool(ext["has_explicit_tag"]), bool(ext["is_cutoff"]), bool(par_ok))
        out_map[eid] = {
            "ans": ext["ans"],
            "raw": raw_txt,
            "has_explicit_tag": bool(ext["has_explicit_tag"]),
            "is_cutoff": bool(ext["is_cutoff"]),
            "parity_ok": bool(par_ok),
            "conf": float(conf),
            "mean_top1_lp": float(mlp),
            "mean_margin": float(mmar),
            "gen_tokens": int(len(r["gen_ids"])),
            "prefill_tokens": int(r["prefill_tokens"]),
            "ms": float(r["ms"]),
            "keep_len": int(r["meta"]["keep_len"]),
        }
    return out_map, float(peak_vram)


@torch.no_grad()
def run_gemma_kernel_verify_batch(
    model: nn.Module,
    tok: Any,
    items: Sequence[dict[str, Any]],
    ai_kernel_map: dict[str, dict[str, Any]],
    ai_kernel_fix_map: dict[str, dict[str, Any]],
    max_new_tokens: int = 384,
    vram_limit_gb: float = 10.0,
    tag: str = "gemma_kverify",
) -> tuple[dict[str, dict[str, Any]], float]:
    """Verify/repair executed AI-Kernel programs concisely (~53-86 tok) using Two-Tier GPU-PLE batching."""
    prepared: list[dict[str, Any]] = []
    for it in items:
        eid = str(it["example_id"])
        k1 = ai_kernel_map.get(eid) or {}
        k2 = ai_kernel_fix_map.get(eid) or {}
        best = k2 if (not k1.get("exec_ok") and k2.get("exec_ok")) else k1
        if not best.get("exec_ok") or not best.get("ans"):
            continue
        code_snip = str(best.get("code", "")).strip()[:700]
        usr = (
            f"Problem:\n{(it['query'] or '').strip()}\n\n"
            f"[Agent One Python]\n```python\n{code_snip}\n```\n"
            f"Computed Result: {best['ans']}\n\n"
            "Verify logic and arithmetic, fix any mistake, and end with 'Answer: <exact value>'."
        )
        chat = format_gemma4_chat(tok, SYS_GEMMA_KERNEL_VERIFY, usr)
        ids = tok.encode(chat, add_special_tokens=False)[-768:]
        prepared.append({"eid": eid, "ids": ids, "len": len(ids)})

    if not prepared:
        return {}, 0.0
    raw_map, peak_vram = _two_tier_generate_gemma(
        model, tok, prepared, tier1_max_new=128, total_max_new=max_new_tokens, tier1_bsz=8, tier2_bsz=6, vram_limit_gb=vram_limit_gb, tag=tag
    )
    out_map: dict[str, dict[str, Any]] = {}
    for eid, r in raw_map.items():
        raw_txt = tok.decode(r["gen_ids"], skip_special_tokens=True).strip()
        ext = extract_sculptor_answer(raw_txt, hit_token_limit=bool(r["is_cutoff"]))
        par_ok, _ = check_deterministic_parity(raw_txt, ext["ans"])
        mlp = sum(r["lp"]) / float(max(1, len(r["lp"])))
        mmar = sum(r["mar"]) / float(max(1, len(r["mar"])))
        conf = compute_generation_confidence(mlp, mmar, bool(ext["has_explicit_tag"]), bool(ext["is_cutoff"]), bool(par_ok))
        out_map[eid] = {
            "ans": ext["ans"],
            "raw": raw_txt,
            "has_explicit_tag": bool(ext["has_explicit_tag"]),
            "is_cutoff": bool(ext["is_cutoff"]),
            "parity_ok": bool(par_ok),
            "conf": float(conf),
            "gen_tokens": int(len(r["gen_ids"])),
            "prefill_tokens": int(r["prefill_tokens"]),
            "ms": float(r["ms"]),
        }
    return out_map, float(peak_vram)
