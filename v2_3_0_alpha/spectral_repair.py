"""2D LDPC Spectral Repair, Disjoint-Val Threshold Calibration, and Task 1B 4-Way Interventions."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import random
import re
import statistics
from typing import Any

from v2_1_interagent.protocol import AILangPacketV21
from v2_1_interagent.v2_1_1_gate_and_arb import clean_answer_text
from v2_hangul.data import _extract_balanced_boxed, verify_answer
from v2_3_0_alpha.grid import (
    TannerGrid2D,
    VarNode,
    compile_tanner_graph,
    hdc_bind_node_256,
    serialize_grid_2d,
    v22_packet_to_grid2d,
)
from v2_3_0_alpha.syndrome import (
    SyndromeReport,
    apply_patches_and_propagate,
    compute_syndrome,
    locate_exceptions_ldpc,
    parse_patch_response,
    render_masked_grid_prompt,
)
from v2_3_0_alpha.train_denoising_oplora import StopAfterAnsTagProcessor
from v2_3_0_alpha.xor_wire import encode_xor_delta, pack_grid_frame

__all__ = [
    "StopAfterAnsTagProcessor",
    "SYS_GEMMA_R2_GUIDED",
    "build_r2_guided_prompt",
    "extract_ans_tag_or_fallback",
    "lift_v22_record_to_grid2d",
    "build_r1_masked_prompt_for_record",
    "resolve_v23_item",
    "calibrate_v23_policy_on_val",
    "build_task1b_4way_grids",
]

SYS_GEMMA_R2_GUIDED = (
    "You are an impartial 2D Tanner Grid repair verifier. Do NOT repeat the problem. "
    "Use any Verified Anchors when helpful, derive concisely in 3-8 compact inline equation lines "
    "(NO prose paragraphs, NO $$ display blocks), and ALWAYS end immediately with '<ANS><exact final answer></ANS>'."
)


def extract_ans_tag_or_fallback(raw_text: str) -> tuple[str, bool]:
    """Extract '<ANS>...</ANS>' cleanly or conservative fallbacks; tracks completeness."""
    txt = str(raw_text or "").strip()
    m_ans = re.findall(r"<ANS>(.*?)</ANS>", txt, flags=re.DOTALL)
    if m_ans:
        ans = clean_answer_text(m_ans[-1])
        return ans, bool(ans)
    m_lbl = re.findall(r"(?:Final Answer|Answer)\s*[:：]\s*([^\n]+)", txt, flags=re.IGNORECASE)
    if m_lbl:
        ans = clean_answer_text(m_lbl[-1])
        return ans, bool(ans)
    boxed = _extract_balanced_boxed(txt)
    if boxed:
        ans = clean_answer_text(boxed)
        return ans, bool(ans)
    return "", False


def build_r2_guided_prompt(query: str, grid: TannerGrid2D | None, syndrome: SyndromeReport | None) -> str:
    """Render Round-2 concise derivation prompt with ONLY verified G/D anchors (no corrupted nodes)."""
    anchor_lines: list[str] = []
    if grid is not None and syndrome is not None:
        bad_ids: set[int] = set()
        for vc in syndrome.violated_checks:
            if vc.get("kind") in ("ALG", "GOAL", "DET_PARITY"):
                for vi in vc.get("var_indices", []):
                    bad_ids.add(int(vi))
        for nd in grid.nodes:
            if nd.state in ("CLAMPED_G", "CLAMPED_D") and nd.node_id not in bad_ids:
                anchor_lines.append(f"v{nd.node_id}: {nd.op}({nd.expr})={nd.value}")
    anchor_str = " ; ".join(anchor_lines[:5]) if anchor_lines else "(none)"
    return (
        f"Problem:\n{query}\n\n"
        f"Verified Grid Anchors: {anchor_str}\n"
        "Residual syndrome mismatch detected in draft trace. Solve cleanly from Verified Anchors "
        "(no prose, 3-8 short equation lines, no $$ blocks) and end with '<ANS><exact final answer></ANS>'."
    )


def lift_v22_record_to_grid2d(rec: dict[str, Any]) -> tuple[TannerGrid2D | None, SyndromeReport | None]:
    """Deterministically lift a frozen v2.2 AILangPacketV21 record into a 2D TannerGrid2D + SyndromeReport."""
    pkt = AILangPacketV21.from_dict(rec["packet"])
    tagged = (rec.get("evidentiality") or {}).get("tagged_steps")
    grid = v22_packet_to_grid2d(pkt, fallback_ans=str(rec.get("qwen_ans", "")), tagged_steps=tagged)
    if grid is None:
        return None, None
    syn = compute_syndrome(grid, query=str(rec.get("query", "")), task_type=str(rec.get("task_type", "")))
    return grid, syn


def build_r1_masked_prompt_for_record(
    query: str,
    task_type: str,
    grid: TannerGrid2D | None,
    syndrome: SyndromeReport | None,
    hsrm_prob: float | None = None,
    max_exceptions: int = 2,
) -> tuple[str, list[int]]:
    """Run LDPC 1-Pass BP localization and build Gemma Masked-Grid prompt."""
    if grid is None or syndrome is None:
        fallback_mask = (
            "@GRID2D|R=1|C=1\n<Z>parse_fail</Z>\nv0(0,0)|H|SET|ans=[MASK@v0]|[MASK@v0]\nSYNDROME: grid_parse_failed"
        )
        return f"Problem:\n{query}\n\nMasked Grid:\n{fallback_mask}", [0]
    loc = locate_exceptions_ldpc(grid, syndrome, hsrm_prob=hsrm_prob, max_exceptions=max_exceptions)
    masked = render_masked_grid_prompt(grid, loc.exception_ids, syndrome)
    return f"Problem:\n{query}\n\nMasked Grid:\n{masked}", loc.exception_ids


def resolve_v23_item(
    rec: dict[str, Any],
    grid0: TannerGrid2D | None,
    syn0: SyndromeReport | None,
    r1_out: dict[str, Any] | None,
    r2_out: dict[str, Any] | None,
    tau_fast: float,
    tau_r2: float = 0.70,
    max_rounds: int = 2,
) -> dict[str, Any]:
    """Execute Fast-Path -> LDPC Masked R1 -> Anchored R2 pipeline and measure exact XOR Delta bytes."""
    q_ans = clean_answer_text(str(rec.get("qwen_ans", "")))
    q_ms = float(rec.get("qwen_ms", 0.0))
    gold = str(rec.get("gold", ""))
    task_type = str(rec.get("task_type", "gsm8k"))
    p_hsrm = float(rec.get("hsrm_prob", 0.5))
    det_ok = bool(rec.get("det_parity_ok", True))

    f0 = pack_grid_frame(grid0) if grid0 is not None else b""
    frame_bytes = len(f0)
    zero_syn0 = bool(grid0 is not None and syn0 is not None and syn0.is_zero_syndrome and det_ok)

    # 1. Fast-Path (0 ms extra, 0-byte XOR consensus delta)
    if zero_syn0 and p_hsrm >= tau_fast and bool(q_ans):
        return {
            "route": "fast_path_2d",
            "final_ans": q_ans,
            "correct": bool(verify_answer(q_ans, gold, task_type)),
            "repair_incomplete": False,
            "rounds_used": 0,
            "e2e_ms": q_ms,
            "frame_bytes": frame_bytes,
            "xor_delta_bytes": 0,
            "r1_zero_syndrome": True,
        }

    # 2. Round 1: Masked-Grid Denoiser + SymPy Cascade
    r1_ms = float(r1_out.get("ms", 0.0)) if r1_out else 0.0
    r1_raw = str(r1_out.get("raw", "")) if r1_out else ""
    patches, r1_ans_raw, r1_complete = parse_patch_response(r1_raw) if r1_raw else ({}, "", False)
    r1_ans = clean_answer_text(r1_ans_raw)

    if grid0 is not None and patches:
        grid1 = apply_patches_and_propagate(grid0, patches, ans_override=(r1_ans or None))
        syn1 = compute_syndrome(grid1, query=str(rec.get("query", "")), task_type=task_type)
        r1_zero_syn = bool(syn1.is_zero_syndrome)
        r1_alg_repaired = bool(
            syn0 is not None
            and syn0.sympy_fail > 0
            and syn1.sympy_fail < syn0.sympy_fail
            and r1_zero_syn
        )
        f1 = pack_grid_frame(grid1)
    else:
        grid1 = grid0
        syn1 = syn0
        r1_zero_syn = False
        r1_alg_repaired = False
        f1 = f0

    cand_r1_ans = r1_ans or (clean_answer_text(grid1.answer) if grid1 is not None else "")
    need_r2 = (
        int(max_rounds) >= 2
        and r2_out is not None
        and (
            (not r1_complete)
            or (not patches)
            or (not r1_zero_syn)
            or ((not r1_alg_repaired) and (p_hsrm < float(tau_r2)))
        )
    )

    if not need_r2:
        if r1_complete and cand_r1_ans:
            delta_b = len(encode_xor_delta(f0, f1)) if f0 else len(f1)
            return {
                "route": "r1_patch_repair",
                "final_ans": cand_r1_ans,
                "correct": bool(verify_answer(cand_r1_ans, gold, task_type)),
                "repair_incomplete": False,
                "r2_incomplete": False,
                "rounds_used": 1,
                "e2e_ms": q_ms + r1_ms,
                "frame_bytes": frame_bytes,
                "xor_delta_bytes": delta_b,
                "r1_zero_syndrome": r1_zero_syn,
            }
        # Incomplete R1 without R2 fallback
        fb = cand_r1_ans or q_ans
        delta_b = len(encode_xor_delta(f0, f1)) if (f0 and patches) else 0
        return {
            "route": "r1_incomplete_fallback",
            "final_ans": fb,
            "correct": bool(fb and verify_answer(fb, gold, task_type)),
            "repair_incomplete": True,
            "r2_incomplete": False,
            "rounds_used": 1,
            "e2e_ms": q_ms + r1_ms,
            "frame_bytes": frame_bytes,
            "xor_delta_bytes": delta_b,
            "r1_zero_syndrome": r1_zero_syn,
        }

    # 3. Round 2: Grid-Anchored Concise Derivation
    r2_ms = float(r2_out.get("ms", 0.0)) if r2_out else 0.0
    r2_ans = clean_answer_text(str(r2_out.get("ans", ""))) if r2_out else ""
    r2_complete = bool(r2_out.get("complete", False)) if r2_out else False

    final_ans = r2_ans if (r2_complete and r2_ans) else (cand_r1_ans or r2_ans or q_ans)
    incomplete = not (r2_complete and bool(r2_ans)) and not (r1_complete and bool(cand_r1_ans))
    # Build minimal final patch frame if answer changed
    if grid1 is not None and final_ans:
        grid2 = apply_patches_and_propagate(grid1, {}, ans_override=final_ans)
        f2 = pack_grid_frame(grid2)
        delta_b = len(encode_xor_delta(f0, f2)) if f0 else len(f2)
    else:
        delta_b = len(encode_xor_delta(f0, f1)) if f0 else 0

    return {
        "route": "r2_guided_repair" if not incomplete else "r2_incomplete_fallback",
        "final_ans": final_ans,
        "correct": bool(final_ans and verify_answer(final_ans, gold, task_type)),
        "repair_incomplete": bool(incomplete),
        "r2_incomplete": bool(not r2_complete),
        "rounds_used": 2,
        "e2e_ms": q_ms + r1_ms + r2_ms,
        "frame_bytes": frame_bytes,
        "xor_delta_bytes": delta_b,
        "r1_zero_syndrome": r1_zero_syn,
    }


def calibrate_v23_policy_on_val(
    val_records: list[dict[str, Any]],
    grids_and_syns: list[tuple[TannerGrid2D | None, SyndromeReport | None]],
    r1_map: dict[int, dict[str, Any]],
    r2_map: dict[int, dict[str, Any]],
    domains: tuple[str, ...] = ("gsm8k", "math500", "vr", "task1b_solve"),
) -> dict[str, Any]:
    """Tune tau_fast, tau_r2, and max_rounds strictly on Disjoint Val N=190 via max-margin centroid tie-breaking."""
    tau_grid = (0.50, 0.62, 0.72, 0.78, 0.85, 0.92, 1.01)
    tau_r2_grid = (0.0, 0.55, 0.78, 1.01)

    best_max_rounds = 2
    best_global_score = (-1.0, -1.0)
    best_cfg: dict[str, Any] = {}

    for max_r in (1, 2):
        dom_cfg: dict[str, dict[str, float]] = {}
        total_correct = 0
        total_n = 0
        total_ms = 0.0
        dom_accs: dict[str, float] = {}

        for dom in domains:
            idxs = [i for i, r in enumerate(val_records) if r["domain"] == dom]
            if not idxs:
                dom_cfg[dom] = {"tau_fast": 0.72, "tau_r2": 0.78}
                continue
            r2_cands = (0.0,) if max_r == 1 else tau_r2_grid
            grid_scores: list[tuple[int, float, float, float]] = []
            for tf in tau_grid:
                for tr2 in r2_cands:
                    c_cnt = 0
                    ms_sum = 0.0
                    for idx in idxs:
                        g0, s0 = grids_and_syns[idx]
                        res = resolve_v23_item(
                            val_records[idx], g0, s0, r1_map.get(idx), r2_map.get(idx), tf, tr2, max_r
                        )
                        c_cnt += int(res["correct"])
                        ms_sum += float(res["e2e_ms"])
                    grid_scores.append((c_cnt, -ms_sum, tf, tr2))

            best_c = max(x[0] for x in grid_scores)
            ties = [x for x in grid_scores if x[0] == best_c]
            mid_tf = statistics.median(x[2] for x in ties)
            mid_tr2 = statistics.median(x[3] for x in ties)
            chosen = min(ties, key=lambda x: (abs(x[2] - mid_tf) + abs(x[3] - mid_tr2), -x[1]))

            dom_cfg[dom] = {"tau_fast": float(chosen[2]), "tau_r2": float(chosen[3])}
            total_correct += int(best_c)
            total_n += len(idxs)
            total_ms += float(-chosen[1])
            dom_accs[dom] = float(best_c / max(1, len(idxs)))

        val_acc = float(total_correct / max(1, total_n))
        g_score = (round(val_acc, 6), -total_ms)
        if g_score > best_global_score:
            best_global_score = g_score
            best_max_rounds = max_r
            best_cfg = {
                "max_rounds": int(best_max_rounds),
                "domain_thresholds": dom_cfg,
                "val_overall_acc": val_acc,
                "val_domain_acc": dom_accs,
                "val_total_ms": float(total_ms),
            }

    return best_cfg


def build_task1b_4way_grids(
    grids: list[TannerGrid2D | None],
    seed: int = 20263,
) -> dict[str, list[str]]:
    """Build Normal, Scramble (broken variable binding), Zero (empty), and Random 2D Grids for Task 1B Causal Audit."""
    rng = random.Random(seed)
    valid_indices = [i for i, g in enumerate(grids) if g is not None and len(g.nodes) >= 2]
    n = len(grids)

    # Derangement for Random
    perm = list(range(n))
    if n >= 2:
        for _ in range(10):
            rng.shuffle(perm)
            if all(perm[i] != i for i in range(n)):
                break
        if any(perm[i] == i for i in range(n)):
            perm = [(i + 1) % n for i in range(n)]

    normal_txts: list[str] = []
    scramble_txts: list[str] = []
    zero_txts: list[str] = []
    random_txts: list[str] = []

    empty_txt = "@GRID2D|R=1|C=1\n<Z>empty_ablation</Z>\nv0(0,0)|H|SET|unknown=0|0\n<ANS>0</ANS>"

    for i, g in enumerate(grids):
        if g is None or not g.nodes:
            fallback = serialize_grid_2d(grids[valid_indices[0]]) if valid_indices else empty_txt
            normal_txts.append(empty_txt)
            scramble_txts.append(empty_txt)
            zero_txts.append(empty_txt)
            random_txts.append(fallback)
            continue

        normal_txts.append(serialize_grid_2d(g))
        zero_txts.append(empty_txt)

        # Scramble: rotate all node values cleanly across variable nodes to break exact HDC/variable-value binding
        vals = [nd.value for nd in g.nodes]
        if len(vals) >= 2:
            rot_vals = vals[1:] + vals[:1]
            # Guarantee non-identical answer-carrying value if possible
            if rot_vals == vals:
                rot_vals = [str(int(v) + 17) if v.lstrip("-").isdigit() else v for v in vals]
        else:
            rot_vals = [str(int(vals[0]) + 17) if vals[0].lstrip("-").isdigit() else "0"]

        sc_nodes: list[VarNode] = []
        for nd, rv in zip(g.nodes, rot_vals):
            nc = copy.copy(nd)
            nc.value = rv
            if nc.op == "SET" and "=" in nc.expr:
                nc.expr = f"{nc.expr.split('=', 1)[0]}={rv}"
            nc.hdc_256 = hdc_bind_node_256(nc.state, nc.op, nc.row, nc.col, [])
            sc_nodes.append(nc)
        sc_grid = compile_tanner_graph(g.rows, g.cols, g.z_plan, sc_nodes, sc_nodes[-1].value)
        scramble_txts.append(serialize_grid_2d(sc_grid))

        # Random: another problem's complete 2D grid
        other = grids[perm[i]]
        random_txts.append(serialize_grid_2d(other) if other is not None else empty_txt)

    return {
        "normal": normal_txts,
        "scramble": scramble_txts,
        "zero": zero_txts,
        "random": random_txts,
    }
