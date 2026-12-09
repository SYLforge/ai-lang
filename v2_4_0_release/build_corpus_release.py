"""Pillar A: Scaled Pool A+ & Hard-Example Best-of-N Length-Minimal Declarative Self-Distillation (0% Leakage)."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
from typing import Any

from datasets import load_dataset
import torch

from ai_lang.training import clear_cuda_cache, seed_everything
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.data_and_audit import (
    _extract_gsm8k_gold,
    _is_forbidden,
    _normalize_problem_for_dedup,
    build_all_forbidden_eval_hashes,
)
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_4_0_declarative.build_corpus import (
    _batch_generate,
    _dict_to_example,
    _example_to_dict,
    _norm_prefix,
    _read_jsonl,
    _verify_and_format_relay_wire,
    _write_jsonl,
)
from v2_4_0_declarative.declarative_format import (
    SYS_DECL_RELAY_SEND,
    SYS_DECL_SOLVE,
    check_declarative_sympy_consistency,
    compress_verified_declarative,
    parse_declarative_trace,
    verify_zero_digits_v240,
)
from v2_4_0_declarative.train_declarative_oplora import load_val_190
from v2_4_0_final.zebralogic_eval import load_virgin_zebralogic_80
from v2_4_0_release.release_inference import load_qwen_bf16_text_only
from v2_hangul.data import (
    CommExample,
    _problem_sha256,
    build_asymmetric_multihop_dataset,
    build_task1b_solve_dataset,
    build_verifiable_reasoning_dataset,
    load_math_train_deduped,
)


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CONTAM_PATH = ROOT_DIR / "contamination_audit.json"
REPLAY_SRC = Path("v2_4_0_declarative/data/replay_shared_450.jsonl")
QWEN_MODEL_ID = "Qwen/Qwen3.5-4B"


def _build_full_forbidden_sets() -> tuple[dict[str, Any], set[str], set[str], set[str]]:
    forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    f_shas = set(forb["all_shas"])
    f_norms = set(forb["all_norms"])
    f_prefixes = set(forb["all_prefixes"])

    # Also forbid Virgin ZebraLogic (80) & Replay (450) from Polluting Pools A+/B
    zl = load_virgin_zebralogic_80(n_samples=80, seed=20264)
    for z in zl:
        for txt in (z["puzzle"], z["query"]):
            nrm = _normalize_problem_for_dedup(txt)
            f_shas.add(_problem_sha256(txt))
            f_shas.add(_problem_sha256(nrm))
            f_norms.add(nrm)
            if len(nrm) >= 80:
                f_prefixes.add(nrm[:80])

    rep_rows = _read_jsonl(REPLAY_SRC)
    for r in rep_rows:
        for key in ("receiver_query", "sender_input", "user_msg", "dedup_text"):
            val = str(r.get(key, "") or "").strip()
            if val:
                nrm = _normalize_problem_for_dedup(val)
                f_shas.add(_problem_sha256(val))
                f_norms.add(nrm)
                pref = _norm_prefix(val)
                if pref:
                    f_prefixes.add(pref)
    return forb, f_shas, f_norms, f_prefixes


def prepare_release_pools(seed: int = 202677) -> dict[str, Any]:
    """Assemble mutually disjoint Pool B (600), Pool A+ (4,080), Hard Overflow Pool, and Val Relay (30)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    forb, f_shas, f_norms, f_prefixes = _build_full_forbidden_sets()

    # Build Disjoint Val Task1B-Relay (30) first & forbid it too so Val Relay has 0 overlaps
    val_relay_raw = build_asymmetric_multihop_dataset(45, seed=202699, bilingual=True, split_tag="v240_rel_val_relay")
    val_relay: list[CommExample] = []
    for ex in val_relay_raw:
        if not _is_forbidden(ex.sender_input, f_shas, f_norms, f_prefixes):
            val_relay.append(ex)
            nrm = _normalize_problem_for_dedup(ex.sender_input)
            f_shas.add(_problem_sha256(ex.sender_input))
            f_norms.add(nrm)
            pref = _norm_prefix(ex.sender_input)
            if pref:
                f_prefixes.add(pref)
            if len(val_relay) >= 30:
                break
    assert len(val_relay) == 30, f"Expected 30 Val Relay items, got {len(val_relay)}"

    used_shas: set[str] = set()
    used_norms: set[str] = set()
    used_prefixes: set[str] = set()

    def _register_clean(text: str) -> bool:
        if _is_forbidden(text, f_shas, f_norms, f_prefixes):
            return False
        sha = _problem_sha256(text)
        nrm = _normalize_problem_for_dedup(text)
        pref = _norm_prefix(text)
        if sha in used_shas or nrm in used_norms or (pref and pref in used_prefixes):
            return False
        used_shas.add(sha)
        used_norms.add(nrm)
        if pref:
            used_prefixes.add(pref)
        return True

    rng = random.Random(seed)
    gsm_raw = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_raw)
    gsm_clean: list[CommExample] = []
    for row in gsm_raw:
        q = str(row.get("question", "")).strip()
        rat = str(row.get("answer", "")).strip()
        ans = _extract_gsm8k_gold(rat)
        if not q or not ans or not _register_clean(q):
            continue
        gsm_clean.append(
            CommExample(
                example_id=f"rel240_gsm_{len(gsm_clean):04d}",
                task_type="gsm8k",
                lang="en",
                sender_input=q,
                receiver_query=q,
                answer=ans,
                rationale=rat,
                difficulty=2,
            )
        )
        if len(gsm_clean) >= 2600:
            break

    math_raw, math_contam = load_math_train_deduped(max_samples=6500, seed=seed + 3, max_sol_chars=2800)
    assert math_contam["final_overlap_count"] == 0
    math_clean: list[CommExample] = []
    for ex in math_raw:
        if not _register_clean(ex.receiver_query):
            continue
        math_clean.append(
            CommExample(
                example_id=f"rel240_math_{len(math_clean):04d}",
                task_type="math_train",
                lang="en",
                sender_input=ex.receiver_query,
                receiver_query=ex.receiver_query,
                answer=ex.answer,
                rationale=ex.rationale,
                difficulty=ex.difficulty,
            )
        )
        if len(math_clean) >= 3200:
            break

    def _clean_vr(n_target: int, split_tag: str, vr_seed: int) -> list[CommExample]:
        raw = build_verifiable_reasoning_dataset(n_target + 140, seed=vr_seed, split_tag=split_tag)
        out: list[CommExample] = []
        for ex in raw:
            if _register_clean(ex.receiver_query):
                out.append(ex)
                if len(out) >= n_target:
                    break
        return out

    vr_b = _clean_vr(100, "v240rel_hsrm_vr", seed + 11)
    vr_a = _clean_vr(400, "v240rel_qwen_vr", seed + 22)

    t1bs_raw = build_task1b_solve_dataset(320, seed=seed + 33, bilingual=True, split_tag="v240rel_qw_t1bs")
    t1bs_a = [ex for ex in t1bs_raw if _register_clean(ex.receiver_query)][:240]

    t1br_raw = build_asymmetric_multihop_dataset(320, seed=seed + 44, bilingual=True, split_tag="v240rel_qw_t1br")
    t1br_a = [ex for ex in t1br_raw if _register_clean(ex.sender_input)][:240]

    assert len(gsm_clean) >= 2450 and len(math_clean) >= 3050, f"Insufficient clean: gsm={len(gsm_clean)}, math={len(math_clean)}"

    # Partition strictly: Pool B (600), Pool A+ (4,080), Hard Reserve (for optional Iter 2)
    pool_b = gsm_clean[0:250] + math_clean[0:250] + vr_b
    pool_a_solve = gsm_clean[250:1850] + math_clean[250:1850] + vr_a + t1bs_a
    pool_a_hard_reserve = gsm_clean[1850:2450] + math_clean[1850:3050]

    def _pack(items: list[CommExample], is_relay: bool = False) -> list[dict[str, Any]]:
        rows = []
        for x in items:
            d = _example_to_dict(x)
            d["dedup_text"] = x.sender_input if is_relay else x.receiver_query
            if is_relay:
                d["domain"] = "task1b_relay"
            rows.append(d)
        return rows

    _write_jsonl(DATA_DIR / "pool_b_hsrm.jsonl", _pack(pool_b, is_relay=False))
    _write_jsonl(DATA_DIR / "pool_a_plus_prompts.jsonl", _pack(pool_a_solve, is_relay=False) + _pack(t1br_a, is_relay=True))
    _write_jsonl(DATA_DIR / "pool_hard_reserve.jsonl", _pack(pool_a_hard_reserve, is_relay=False))
    _write_jsonl(DATA_DIR / "val_task1b_relay_30.jsonl", _pack(val_relay, is_relay=True))

    audit = run_contamination_audit_release(forb)
    return {
        "pool_b_count": len(pool_b),
        "pool_a_plus_count": len(pool_a_solve) + len(t1br_a),
        "pool_hard_reserve_count": len(pool_a_hard_reserve),
        "val_relay_count": len(val_relay),
        "contamination": audit,
        "zero_digit_prompts": verify_zero_digits_v240(),
    }


def run_contamination_audit_release(forb: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit SHA-256 + norm + 80-char prefix ZERO overlaps across ALL release data, Test, Val, SVAMP, ZebraLogic."""
    if forb is None:
        forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    f_shas = set(forb["all_shas"])
    f_norms = set(forb["all_norms"])
    f_prefixes = set(forb["all_prefixes"])

    zl = load_virgin_zebralogic_80(n_samples=80, seed=20264)
    zl_shas: set[str] = set()
    zl_norms: set[str] = set()
    for z in zl:
        for txt in (z["puzzle"], z["query"]):
            nt = _normalize_problem_for_dedup(txt)
            zl_shas.add(_problem_sha256(txt))
            zl_shas.add(_problem_sha256(nt))
            zl_norms.add(nt)

    def _check_file(path: Path) -> tuple[dict[str, Any], set[str]]:
        rows = _read_jsonl(path)
        ev_ov = 0
        zl_ov = 0
        shas: set[str] = set()
        for r in rows:
            txt = str(r.get("dedup_text") or (r.get("sender_input") if r.get("domain") == "task1b_relay" else r.get("receiver_query")) or r.get("user_msg") or "").strip()
            if not txt:
                continue
            shas.add(_problem_sha256(txt))
            if _is_forbidden(txt, f_shas, f_norms, f_prefixes):
                ev_ov += 1
            nt = _normalize_problem_for_dedup(txt)
            if _problem_sha256(txt) in zl_shas or nt in zl_norms:
                zl_ov += 1
        return {"rows": len(rows), "eval_overlaps": ev_ov, "zebralogic_overlaps": zl_ov}, shas

    files_checked: dict[str, Any] = {}
    sha_sets: dict[str, set[str]] = {}
    tot_eval_ov = 0
    tot_zl_ov = 0
    for fn in (
        "pool_b_hsrm.jsonl",
        "pool_a_plus_prompts.jsonl",
        "pool_hard_reserve.jsonl",
        "val_task1b_relay_30.jsonl",
        "qwen_release_train.jsonl",
    ):
        p = DATA_DIR / fn
        if p.exists():
            res, shas = _check_file(p)
            files_checked[fn] = res
            sha_sets[fn] = shas
            tot_eval_ov += res["eval_overlaps"]
            tot_zl_ov += res["zebralogic_overlaps"]

    a_b_ov = len(sha_sets.get("pool_a_plus_prompts.jsonl", set()) & sha_sets.get("pool_b_hsrm.jsonl", set()))
    out = {
        "zero_contamination": bool(tot_eval_ov == 0 and tot_zl_ov == 0 and a_b_ov == 0 and forb["counts"]["val_test_overlaps"] == 0),
        "test_overlaps": tot_eval_ov,
        "val_test_overlaps": int(forb["counts"]["val_test_overlaps"]),
        "svamp_vs_val_overlaps": int(forb["counts"]["svamp_vs_val_overlaps"]),
        "zebralogic_overlaps": tot_zl_ov,
        "pool_a_vs_pool_b_overlaps": a_b_ov,
        "strict_isolation_cross_model_outputs": 0,
        "files": files_checked,
    }
    CONTAM_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    assert out["zero_contamination"], f"Contamination detected: {out}"
    return out


def _evaluate_candidate_trace(
    txt: str,
    ex: CommExample,
    tok: Any,
    raw_tokens: int,
) -> dict[str, Any] | None:
    comp = compress_verified_declarative(txt, ex.answer, ex.task_type)
    if comp is None:
        return None
    tr = parse_declarative_trace(comp)
    sym = check_declarative_sympy_consistency(tr)
    if sym["sympy_fail"] != 0:
        return None
    comp_tokens = len(tok.encode(comp, add_special_tokens=False))
    if comp_tokens > 512:
        return None
    return {
        "ex": ex,
        "raw_tokens": int(raw_tokens),
        "comp_text": comp,
        "comp_tokens": int(comp_tokens),
    }


def distill_qwen_pool_a_plus(seed: int = 202677) -> dict[str, Any]:
    """Run Base Qwen BF16 Pass 1 greedy + Hard-Example K=3 length-minimal rejection sampling on Pool A+."""
    seed_everything(seed)
    rows = _read_jsonl(DATA_DIR / "pool_a_plus_prompts.jsonl")
    examples = [_dict_to_example(r) for r in rows]
    solve_exs = [ex for ex, r in zip(examples, rows) if r.get("domain") != "task1b_relay"]
    relay_exs = [ex for ex, r in zip(examples, rows) if r.get("domain") == "task1b_relay"]

    model, tok = load_qwen_bf16_text_only(QWEN_MODEL_ID, gradient_checkpointing=False)
    eos_ids = sorted(get_qwen_eos_ids(tok))
    prompts_s1 = [_format_qwen_chat(tok, SYS_DECL_SOLVE, ex.receiver_query) for ex in solve_exs]

    # Pass 1: greedy rollouts on BF16 Base Qwen
    outs_1, pv1 = _batch_generate(
        model, tok, prompts_s1, eos_ids, max_new_tokens=512, batch_size=8, do_sample=False, vram_limit_gb=10.0, tag="rel_p1"
    )
    best: dict[int, dict[str, Any]] = {}
    missed_idxs: list[int] = []
    long_idxs: list[int] = []
    p1_pass = Counter()
    p1_tot = Counter()

    for idx, (ex, out) in enumerate(zip(solve_exs, outs_1)):
        p1_tot[ex.task_type] += 1
        cand = _evaluate_candidate_trace(out["text"], ex, tok, out["tokens"])
        if cand is not None:
            p1_pass[ex.task_type] += 1
            best[idx] = cand
            if cand["comp_tokens"] > 380:
                long_idxs.append(idx)
        else:
            missed_idxs.append(idx)

    # Pass 2: Hard-Example K=3 Stochastic Self-Distillation (shortest verified trace wins)
    hard_targets = (missed_idxs + long_idxs)[:900]
    p2_recovered = 0
    p2_shortened = 0
    pv2 = 0.0
    if hard_targets:
        print(f"[Pool A+ Pass 2 K=3] Sampling K=3 on {len(hard_targets)} hard/missed items (missed={len(missed_idxs)}, long={len(long_idxs)})...", flush=True)
        for k_round in range(3):
            seed_everything(seed + 100 + k_round)
            r_prompts = [prompts_s1[i] for i in hard_targets]
            r_outs, pv_k = _batch_generate(
                model,
                tok,
                r_prompts,
                eos_ids,
                max_new_tokens=576,
                batch_size=8,
                do_sample=True,
                temperature=0.65,
                top_p=0.95,
                vram_limit_gb=10.0,
                tag=f"rel_p2_k{k_round}",
            )
            pv2 = max(pv2, pv_k)
            for idx, out in zip(hard_targets, r_outs):
                cand = _evaluate_candidate_trace(out["text"], solve_exs[idx], tok, out["tokens"])
                if cand is None:
                    continue
                if idx not in best:
                    best[idx] = cand
                    p2_recovered += 1
                elif cand["comp_tokens"] < best[idx]["comp_tokens"]:
                    best[idx] = cand
                    p2_shortened += 1

    # Relay rollouts
    rel_prompts = [_format_qwen_chat(tok, SYS_DECL_RELAY_SEND, ex.sender_input) for ex in relay_exs]
    rel_outs, pv3 = _batch_generate(
        model, tok, rel_prompts, eos_ids, max_new_tokens=160, batch_size=8, do_sample=False, vram_limit_gb=10.0, tag="rel_p1_relay"
    )
    relay_ok: list[tuple[CommExample, str]] = []
    for ex, out in zip(relay_exs, rel_outs):
        ok, clean_wire = _verify_and_format_relay_wire(out["text"], ex.sender_input)
        if ok:
            relay_ok.append((ex, clean_wire))

    del model
    clear_cuda_cache()

    replay_rows = _read_jsonl(REPLAY_SRC)
    sft_rows: list[dict[str, Any]] = []
    final_by_dom = Counter()
    for idx in sorted(best.keys()):
        item = best[idx]
        ex = item["ex"]
        final_by_dom[ex.task_type] += 1
        sft_rows.append(
            {
                "example_id": f"rel_{ex.example_id}",
                "domain": ex.task_type,
                "kind": "decl_solve",
                "sys_msg": SYS_DECL_SOLVE,
                "user_msg": ex.receiver_query,
                "target_msg": item["comp_text"],
                "dedup_text": ex.receiver_query,
                "origin_model": "qwen_bf16_self_distill",
            }
        )
    for ex, wire in relay_ok:
        final_by_dom["task1b_relay"] += 1
        sft_rows.append(
            {
                "example_id": f"relr_{ex.example_id}",
                "domain": "task1b_relay",
                "kind": "decl_relay_send",
                "sys_msg": SYS_DECL_RELAY_SEND,
                "user_msg": ex.sender_input,
                "target_msg": wire,
                "dedup_text": ex.sender_input,
                "origin_model": "qwen_bf16_self_distill",
            }
        )
    for rep in replay_rows:
        sft_rows.append({**rep, "origin_model": "shared_replay"})

    _write_jsonl(DATA_DIR / "qwen_release_train.jsonl", sft_rows)
    contam_final = run_contamination_audit_release()
    stats = {
        "pool_a_plus_solve_total": len(solve_exs),
        "pass1_counts": dict(p1_pass),
        "pass1_totals": dict(p1_tot),
        "pass2_hard_targets": len(hard_targets),
        "pass2_newly_recovered": p2_recovered,
        "pass2_shortened": p2_shortened,
        "final_verified_by_domain": dict(final_by_dom),
        "replay_rows": len(replay_rows),
        "total_sft_rows": len(sft_rows),
        "peak_vram_gb": round(max(pv1, pv2, pv3), 4),
        "zero_contamination": contam_final["zero_contamination"],
        "strict_isolation_cross_model_outputs": 0,
    }
    (DATA_DIR / "qwen_distill_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Scaled Release Corpus via Hard-Example Rejection Sampling")
    parser.add_argument("--stage", choices=("dry-run", "qwen", "audit", "all"), default="all")
    args = parser.parse_args()

    if args.stage in ("dry-run", "all"):
        print(json.dumps(prepare_release_pools(), indent=2), flush=True)
    if args.stage in ("qwen", "all"):
        distill_qwen_pool_a_plus()
    if args.stage == "audit":
        print(json.dumps(run_contamination_audit_release(), indent=2), flush=True)


if __name__ == "__main__":
    main()
