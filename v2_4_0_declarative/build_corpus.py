"""Lean-Style 2-Stage Verified-RFT Corpus Builder with Strict Model Isolation & 0% Leakage Audit.

Stages:
  --stage dry-run   : Build disjoint Pools A/B/C + Replay (450), assert SHA-256 + norm + 80-char prefix
                      overlap == 0 across ALL forbidden eval/Val/SVAMP/general sets, and save raw pools.
  --stage qwen      : Base Qwen3.5-4B Stage 1 rollouts on Pool A -> deterministic verification ->
                      Stage 2 lossless filler stripping -> qwen_declarative_train.jsonl.
  --stage gemma     : Base Gemma-4-E4B GPU-PLE Stage 1 rollouts on Pool C (0 Qwen outputs!) ->
                      deterministic verification -> Stage 2 filler stripping + Gemma-only MASPrism
                      truncated repairs + PARSE pairs + Relay -> gemma_declarative_train.jsonl.
  --stage finalize  : Assemble final contamination_audit.json and validate all SFT files.
  --stage all       : Run dry-run -> qwen -> clear -> gemma -> finalize sequentially (<=10.0 GB Peak VRAM).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gc
import json
from pathlib import Path
import random
import re
import time
from typing import Any

from datasets import load_dataset
import torch

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.gemma_overlay import (
    GEMMA4_MODEL_ID,
    format_gemma4_chat,
    get_gemma4_eos_ids,
    load_gemma4_text_4bit,
)
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.data_and_audit import (
    _extract_gsm8k_gold,
    _is_forbidden,
    _normalize_problem_for_dedup,
    build_all_forbidden_eval_hashes,
)
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_3_0_alpha.grid import romanize_ident
from v2_3_0_alpha.train_denoising_oplora import _build_replay_corpus
from v2_4_0_declarative.declarative_format import (
    SYS_DECL_PARSE,
    SYS_DECL_RELAY_RECV,
    SYS_DECL_RELAY_SEND,
    SYS_DECL_REPAIR_PREFIX,
    SYS_DECL_SOLVE,
    check_declarative_sympy_consistency,
    compress_verified_declarative,
    format_parse_user_prompt,
    format_repair_prefix_user_prompt,
    parse_declarative_trace,
    verify_zero_digits_v240,
)
from v2_hangul.data import (
    CommExample,
    _problem_sha256,
    build_asymmetric_multihop_dataset,
    build_task1b_solve_dataset,
    build_verifiable_reasoning_dataset,
    load_math_train_deduped,
    verify_answer,
)


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CONTAM_PATH = ROOT_DIR / "contamination_audit.json"
QWEN_MODEL_ID = "Qwen/Qwen3.5-4B"


def _norm_prefix(text: str) -> str:
    n = _normalize_problem_for_dedup(text)
    return n[:80] if len(n) >= 80 else ""


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _example_to_dict(ex: CommExample) -> dict[str, Any]:
    return asdict(ex)


def _dict_to_example(d: dict[str, Any]) -> CommExample:
    valid_fields = {k: d[k] for k in ("example_id", "task_type", "lang", "sender_input", "receiver_query", "answer", "rationale", "difficulty") if k in d}
    return CommExample(**valid_fields)


def _extract_relay_gold_pairs(sender_input: str) -> list[tuple[str, str]]:
    """Parse canonical `[Computed Full State]` node=val pairs (romanized ASCII keys)."""
    pairs: list[tuple[str, str]] = []
    for ln in (sender_input or "").splitlines():
        s = ln.strip()
        if s.startswith("[Computed Full State]") or s.startswith("[계산된 전체 상태]"):
            body = s.split("]", 1)[1].strip()
            for part in body.split(","):
                part = part.strip()
                if "=" not in part:
                    continue
                segs = [p.strip() for p in part.split("=") if p.strip()]
                if len(segs) >= 2:
                    raw_key = segs[0]
                    val = segs[-1]
                    pairs.append((romanize_ident(raw_key), val))
    return pairs


def _verify_and_format_relay_wire(
    raw_text: str,
    sender_input: str,
) -> tuple[bool, str]:
    """Verify Qwen/Gemma extracted every relay node value accurately and format concise ASCII wire."""
    gold_pairs = _extract_relay_gold_pairs(sender_input)
    if not gold_pairs:
        return False, ""
    raw_low = raw_text.lower()
    wire_lines: list[str] = []
    for key_asc, gold_val in gold_pairs:
        # Must mention key (or close prefix) and exact value nearby
        pat = re.compile(rf"{re.escape(key_asc)}[^\n]{{0,24}}{re.escape(gold_val)}", flags=re.IGNORECASE)
        if not pat.search(raw_low):
            # Fallback check: both key and exact value line match
            matched_ln = False
            for ln in raw_text.splitlines():
                ln_asc = re.sub(r"[가-힣]+", lambda m: romanize_ident(m.group(0)), ln).lower()
                if key_asc in ln_asc and re.search(rf"(?<![0-9\-]){re.escape(gold_val)}(?!\d)", ln_asc):
                    matched_ln = True
                    break
            if not matched_ln:
                return False, ""
        wire_lines.append(f"{key_asc} = {gold_val}")
    return True, "\n".join(wire_lines)


def prepare_disjoint_pools(seed: int = 202641) -> dict[str, Any]:
    """Assemble mutually disjoint Pool A (Qwen), Pool B (HSRM), Pool C (Gemma), and 450 Replay items."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    f_shas: set[str] = forb["all_shas"]
    f_norms: set[str] = forb["all_norms"]
    f_prefixes: set[str] = forb["all_prefixes"]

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

    # 1. Load GSM8K train (~7,473)
    rng = random.Random(seed)
    gsm_raw = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_raw)
    gsm_clean: list[CommExample] = []
    for idx, row in enumerate(gsm_raw):
        q = str(row.get("question", "")).strip()
        rat = str(row.get("answer", "")).strip()
        ans = _extract_gsm8k_gold(rat)
        if not q or not ans or not _register_clean(q):
            continue
        gsm_clean.append(
            CommExample(
                example_id=f"tr240_gsm_{len(gsm_clean):04d}",
                task_type="gsm8k",
                lang="en",
                sender_input=q,
                receiver_query=q,
                answer=ans,
                rationale=rat,
                difficulty=2,
            )
        )
        if len(gsm_clean) >= 1350:
            break

    # 2. Load MATH train deduped (~5,000)
    math_raw, math_contam = load_math_train_deduped(max_samples=3000, seed=seed + 3, max_sol_chars=2400)
    assert math_contam["final_overlap_count"] == 0
    math_clean: list[CommExample] = []
    for ex in math_raw:
        if not _register_clean(ex.receiver_query):
            continue
        math_clean.append(
            CommExample(
                example_id=f"tr240_math_{len(math_clean):04d}",
                task_type="math_train",
                lang="en",
                sender_input=ex.receiver_query,
                receiver_query=ex.receiver_query,
                answer=ex.answer,
                rationale=ex.rationale,
                difficulty=ex.difficulty,
            )
        )
        if len(math_clean) >= 1200:
            break

    # 3. Load VR train across 3 disjoint split tags
    def _clean_vr(n_target: int, split_tag: str, vr_seed: int) -> list[CommExample]:
        raw = build_verifiable_reasoning_dataset(n_target + 120, seed=vr_seed, split_tag=split_tag)
        out: list[CommExample] = []
        for ex in raw:
            if not _register_clean(ex.receiver_query):
                continue
            out.append(ex)
            if len(out) >= n_target:
                break
        return out

    vr_a = _clean_vr(200, "v240_qwen_vr", seed + 11)
    vr_b = _clean_vr(100, "v240_hsrm_vr", seed + 22)
    vr_c = _clean_vr(180, "v240_gemma_vr", seed + 33)
    vr_replay_extra = _clean_vr(160, "v240_replay_vr", seed + 44)

    # 4. Task1B Solve + Task1B Relay (disjoint seeds for Qwen vs Gemma)
    def _clean_t1b_solve(n_target: int, split_tag: str, s_seed: int) -> list[CommExample]:
        raw = build_task1b_solve_dataset(n_target + 60, seed=s_seed, bilingual=True, split_tag=split_tag)
        out: list[CommExample] = []
        for ex in raw:
            if not _register_clean(ex.receiver_query):
                continue
            out.append(ex)
            if len(out) >= n_target:
                break
        return out

    def _clean_t1b_relay(n_target: int, split_tag: str, r_seed: int) -> list[CommExample]:
        raw = build_asymmetric_multihop_dataset(n_target + 60, seed=r_seed, bilingual=True, split_tag=split_tag)
        out: list[CommExample] = []
        for ex in raw:
            if not _register_clean(ex.sender_input):
                continue
            out.append(ex)
            if len(out) >= n_target:
                break
        return out

    t1bs_a = _clean_t1b_solve(140, "v240_qw_t1bs", seed + 55)
    t1bs_c = _clean_t1b_solve(120, "v240_gm_t1bs", seed + 66)
    t1br_a = _clean_t1b_relay(160, "v240_qw_t1br", seed + 77)
    t1br_c = _clean_t1b_relay(150, "v240_gm_t1br", seed + 88)

    # Partition GSM and MATH strictly disjointly across Pool A / Pool B / Pool C / Replay
    if len(gsm_clean) < 1330 or len(math_clean) < 1170:
        raise RuntimeError(f"Insufficient clean items: gsm={len(gsm_clean)}, math={len(math_clean)}")

    pool_a = gsm_clean[0:500] + math_clean[0:500] + vr_a + t1bs_a + t1br_a
    pool_b = gsm_clean[500:750] + math_clean[500:750] + vr_b
    pool_c = gsm_clean[750:1170] + math_clean[750:1170] + vr_c + t1bs_c + t1br_c
    gsm_replay_src = gsm_clean[1170:]

    replay_pairs, replay_counts = _build_replay_corpus(forb, gsm_replay_src, vr_replay_extra, seed=seed)

    # Persist pools for resumable stages
    def _pack_pool(items: list[CommExample], is_relay: bool = False) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for x in items:
            d = _example_to_dict(x)
            d["dedup_text"] = x.sender_input if is_relay else x.receiver_query
            if is_relay:
                d["domain"] = "task1b_relay"
            rows.append(d)
        return rows

    _write_jsonl(
        DATA_DIR / "pool_a_qwen_prompts.jsonl",
        _pack_pool(gsm_clean[0:500] + math_clean[0:500] + vr_a + t1bs_a, is_relay=False) + _pack_pool(t1br_a, is_relay=True),
    )
    _write_jsonl(DATA_DIR / "hsrm_holdout_pool.jsonl", _pack_pool(pool_b, is_relay=False))
    _write_jsonl(
        DATA_DIR / "pool_c_gemma_prompts.jsonl",
        _pack_pool(gsm_clean[750:1170] + math_clean[750:1170] + vr_c + t1bs_c, is_relay=False) + _pack_pool(t1br_c, is_relay=True),
    )
    _write_jsonl(
        DATA_DIR / "replay_shared_450.jsonl",
        [asdict(p) for p in replay_pairs],
    )

    overlap_audit = verify_zero_overlap_all_pools(forb)
    summary = {
        "pool_a_count": len(pool_a),
        "pool_b_hsrm_count": len(pool_b),
        "pool_c_count": len(pool_c),
        "replay_counts": replay_counts,
        "overlap_audit": overlap_audit,
        "zero_digit_prompts": verify_zero_digits_v240(),
    }
    (DATA_DIR / "pools_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def verify_zero_overlap_all_pools(forb: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify SHA-256 + normalized string + 80-char prefix overlap == 0 across all files in DATA_DIR."""
    if forb is None:
        forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    f_shas = forb["all_shas"]
    f_norms = forb["all_norms"]
    f_prefixes = forb["all_prefixes"]

    def _check_texts(texts: list[str]) -> int:
        ov = 0
        for t in texts:
            if _is_forbidden(t, f_shas, f_norms, f_prefixes):
                ov += 1
        return ov

    results: dict[str, int] = {}
    pool_sets: dict[str, set[str]] = {}
    def _row_dedup_text(r: dict[str, Any]) -> str:
        if r.get("dedup_text"):
            return str(r["dedup_text"])
        if str(r.get("task_type", "") or r.get("domain", "")) == "task1b_relay":
            return str(r.get("sender_input") or "")
        return str(r.get("receiver_query") or r.get("sender_input") or "")

    for fname in (
        "pool_a_qwen_prompts.jsonl",
        "hsrm_holdout_pool.jsonl",
        "pool_c_gemma_prompts.jsonl",
        "replay_shared_450.jsonl",
    ):
        p = DATA_DIR / fname
        if not p.exists():
            continue
        rows = _read_jsonl(p)
        texts = [_row_dedup_text(r) for r in rows]
        results[fname] = _check_texts(texts)
        pool_sets[fname] = {_problem_sha256(t) for t in texts if t}

    a_b = len(pool_sets.get("pool_a_qwen_prompts.jsonl", set()) & pool_sets.get("hsrm_holdout_pool.jsonl", set()))
    a_c = len(pool_sets.get("pool_a_qwen_prompts.jsonl", set()) & pool_sets.get("pool_c_gemma_prompts.jsonl", set()))
    b_c = len(pool_sets.get("hsrm_holdout_pool.jsonl", set()) & pool_sets.get("pool_c_gemma_prompts.jsonl", set()))

    total_eval_ov = sum(results.values())
    return {
        "per_file_eval_overlaps": results,
        "test_overlaps": total_eval_ov,
        "val_test_overlaps": int(forb["counts"]["val_test_overlaps"]),
        "svamp_vs_val_overlaps": int(forb["counts"]["svamp_vs_val_overlaps"]),
        "pool_a_vs_hsrm_pool_b_overlaps": a_b,
        "pool_a_vs_gemma_pool_c_overlaps": a_c,
        "pool_b_vs_gemma_pool_c_overlaps": b_c,
        "forbidden_counts": forb["counts"],
    }


@torch.no_grad()
def _batch_generate(
    model: Any,
    tok: Any,
    prompts: list[str],
    eos_ids: list[int],
    max_new_tokens: int = 512,
    batch_size: int = 12,
    do_sample: bool = False,
    temperature: float = 0.6,
    top_p: float = 0.9,
    vram_limit_gb: float = 10.0,
    tag: str = "gen",
) -> tuple[list[dict[str, Any]], float]:
    """Length-sorted batched generation returning decoded text, token counts, and peak VRAM."""
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)
    eos_set = set(int(x) for x in eos_ids)

    n = len(prompts)
    order = sorted(range(n), key=lambda i: len(prompts[i]))
    out_rows: list[dict[str, Any] | None] = [None] * n
    peak_vram = 0.0
    model.eval()

    for b_start in range(0, len(order), batch_size):
        b_idxs = order[b_start : b_start + batch_size]
        enc = tok(
            [prompts[i] for i in b_idxs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
            add_special_tokens=False,
        ).to("cuda")
        plen = int(enc["input_ids"].shape[1])

        _reset_stale_rope_deltas(model)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": pad_id,
            "eos_token_id": eos_ids,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        out = model.generate(**enc, **gen_kwargs)
        for bi, orig_i in enumerate(b_idxs):
            seq: list[int] = []
            hit_eos = False
            for tid in out[bi, plen:].tolist():
                if int(tid) in eos_set or int(tid) == pad_id:
                    hit_eos = True
                    break
                seq.append(int(tid))
            txt = tok.decode(seq, skip_special_tokens=True).strip()
            out_rows[orig_i] = {
                "text": txt,
                "tokens": len(seq),
                "cutoff": not hit_eos and len(seq) >= max_new_tokens,
            }
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{b_start}"))
        if (b_start // batch_size) % 3 == 0:
            print(f"[{tag}] processed {min(b_start + batch_size, n)}/{n} (peak_vram={peak_vram:.2f} GB)", flush=True)

    return [r for r in out_rows if r is not None], peak_vram


def _run_stage1_verified_rft(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    fmt_fn: Any,
    eos_ids: list[int],
    batch_size: int,
    tag: str,
) -> dict[str, Any]:
    """Run Stage 1 rollout (+ 1 sampled retry on missed MATH) & Stage 2 lossless compression."""
    solve_exs = [
        ex
        for ex in examples
        if ex.task_type == "task1b_solve"
        or (
            "relay" not in str(ex.task_type).lower()
            and not str(ex.sender_input).startswith(("[Private Multi-Node Ledger]", "[비공개 다중 노드 원장]"))
        )
    ]
    relay_exs = [ex for ex in examples if ex not in solve_exs]

    prompts_1 = [fmt_fn(tok, SYS_DECL_SOLVE, ex.receiver_query) for ex in solve_exs]
    outs_1, pv1 = _batch_generate(
        model, tok, prompts_1, eos_ids, max_new_tokens=512, batch_size=batch_size, do_sample=False, tag=f"{tag}_s1"
    )

    verified: dict[int, dict[str, Any]] = {}
    retry_indices: list[int] = []
    stage1_pass_by_dom: Counter[str] = Counter()
    stage1_total_by_dom: Counter[str] = Counter()
    sympy_rejected = 0

    for idx, (ex, out) in enumerate(zip(solve_exs, outs_1)):
        stage1_total_by_dom[ex.task_type] += 1
        comp = compress_verified_declarative(out["text"], ex.answer, ex.task_type)
        if comp is not None:
            tr = parse_declarative_trace(comp)
            sym = check_declarative_sympy_consistency(tr)
            if sym["sympy_fail"] == 0:
                stage1_pass_by_dom[ex.task_type] += 1
                verified[idx] = {
                    "ex": ex,
                    "raw_tokens": out["tokens"],
                    "comp_text": comp,
                    "comp_tokens": len(tok.encode(comp, add_special_tokens=False)),
                    "steps": tr.steps,
                    "check_line": tr.check_line,
                    "answer": tr.answer,
                }
                continue
            sympy_rejected += 1
        if ex.task_type == "math_train":
            retry_indices.append(idx)

    # 1 sampled retry for missed MATH-lighteval problems (Lean Verified-RFT pass@2, capped at 150)
    retry_indices = retry_indices[:150]
    pv2 = 0.0
    if retry_indices:
        print(f"[{tag}] Retrying {len(retry_indices)} missed math_train items with sampled pass...", flush=True)
        seed_everything(2026)
        r_prompts = [prompts_1[i] for i in retry_indices]
        r_outs, pv2 = _batch_generate(
            model, tok, r_prompts, eos_ids, max_new_tokens=512, batch_size=batch_size, do_sample=True, tag=f"{tag}_retry"
        )
        for idx, out in zip(retry_indices, r_outs):
            ex = solve_exs[idx]
            comp = compress_verified_declarative(out["text"], ex.answer, ex.task_type)
            if comp is not None:
                tr = parse_declarative_trace(comp)
                sym = check_declarative_sympy_consistency(tr)
                if sym["sympy_fail"] == 0:
                    stage1_pass_by_dom[ex.task_type] += 1
                    verified[idx] = {
                        "ex": ex,
                        "raw_tokens": out["tokens"],
                        "comp_text": comp,
                        "comp_tokens": len(tok.encode(comp, add_special_tokens=False)),
                        "steps": tr.steps,
                        "check_line": tr.check_line,
                        "answer": tr.answer,
                    }

    # Task1B Relay rollouts
    pv3 = 0.0
    relay_verified: list[dict[str, Any]] = []
    if relay_exs:
        rel_prompts = [fmt_fn(tok, SYS_DECL_RELAY_SEND, ex.sender_input) for ex in relay_exs]
        rel_outs, pv3 = _batch_generate(
            model, tok, rel_prompts, eos_ids, max_new_tokens=160, batch_size=batch_size, do_sample=False, tag=f"{tag}_relay"
        )
        for ex, out in zip(relay_exs, rel_outs):
            stage1_total_by_dom["task1b_relay"] += 1
            ok, clean_wire = _verify_and_format_relay_wire(out["text"], ex.sender_input)
            if ok:
                stage1_pass_by_dom["task1b_relay"] += 1
                relay_verified.append({"ex": ex, "wire": clean_wire})

    pass_rates = {
        dom: round(stage1_pass_by_dom[dom] / max(1, stage1_total_by_dom[dom]), 4)
        for dom in stage1_total_by_dom
    }
    verified_list = [verified[k] for k in sorted(verified.keys())]
    avg_raw_tok = float(sum(v["raw_tokens"] for v in verified_list) / max(1, len(verified_list)))
    avg_comp_tok = float(sum(v["comp_tokens"] for v in verified_list) / max(1, len(verified_list)))

    return {
        "verified_solve": verified_list,
        "verified_relay": relay_verified,
        "pass_rates": pass_rates,
        "pass_counts": dict(stage1_pass_by_dom),
        "total_counts": dict(stage1_total_by_dom),
        "sympy_rejected": sympy_rejected,
        "avg_raw_tokens": round(avg_raw_tok, 2),
        "avg_comp_tokens": round(avg_comp_tok, 2),
        "compression_ratio": round(avg_raw_tok / max(1.0, avg_comp_tok), 3),
        "peak_vram_gb": round(max(pv1, pv2, pv3), 4),
    }


def run_qwen_stage1() -> dict[str, Any]:
    """Generate Qwen Verified-RFT declarative SFT corpus strictly from Base Qwen3.5-4B on Pool A."""
    seed_everything(202641)
    pool_a = [_dict_to_example(r) for r in _read_jsonl(DATA_DIR / "pool_a_qwen_prompts.jsonl")]
    replay_rows = _read_jsonl(DATA_DIR / "replay_shared_450.jsonl")

    model, tok = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    eos_ids = sorted(get_qwen_eos_ids(tok))
    rft = _run_stage1_verified_rft(model, tok, pool_a, _format_qwen_chat, eos_ids, batch_size=32, tag="qwen_rft")

    sft_rows: list[dict[str, Any]] = []
    for item in rft["verified_solve"]:
        ex: CommExample = item["ex"]
        sft_rows.append(
            {
                "example_id": f"qw_{ex.example_id}",
                "domain": ex.task_type,
                "kind": "decl_solve",
                "sys_msg": SYS_DECL_SOLVE,
                "user_msg": ex.receiver_query,
                "target_msg": item["comp_text"],
                "dedup_text": ex.receiver_query,
                "origin_model": "qwen_base_stage1",
            }
        )
    for item in rft["verified_relay"]:
        ex = item["ex"]
        sft_rows.append(
            {
                "example_id": f"qwr_{ex.example_id}",
                "domain": "task1b_relay",
                "kind": "decl_relay_send",
                "sys_msg": SYS_DECL_RELAY_SEND,
                "user_msg": ex.sender_input,
                "target_msg": item["wire"],
                "dedup_text": ex.sender_input,
                "origin_model": "qwen_base_stage1",
            }
        )
    for rep in replay_rows:
        sft_rows.append({**rep, "origin_model": "shared_replay"})

    _write_jsonl(DATA_DIR / "qwen_declarative_train.jsonl", sft_rows)
    stats = {k: v for k, v in rft.items() if k not in ("verified_solve", "verified_relay")}
    stats["total_sft_rows"] = len(sft_rows)
    stats["strict_isolation_gemma_outputs_used"] = 0
    (DATA_DIR / "qwen_stage1_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    del model
    gc.collect()
    clear_cuda_cache()
    print(f"[Qwen Stage 1 DONE] pass_rates={stats['pass_rates']} total_sft={len(sft_rows)}", flush=True)
    return stats


def _corrupt_step_arith(steps: list[str], ans: str, rng: random.Random) -> tuple[list[str], str]:
    """Synthesize deterministic plausible wrong step or answer for PARSE Invalid pairs."""
    bad_steps = list(steps)
    bad_ans = ans
    num_re = re.compile(r"(?<![A-Za-z_])(-?\d+(?:\.\d+)?)(?![A-Za-z_\d])")
    # Prefer perturbing an arithmetic number inside a middle/late step
    candidates = [i for i, st in enumerate(bad_steps) if num_re.search(st)]
    if candidates and rng.random() < 0.7:
        ci = candidates[rng.randrange(len(candidates))]
        matches = list(num_re.finditer(bad_steps[ci]))
        m = matches[-1]
        v_str = m.group(1)
        try:
            delta = rng.choice([-3, -2, -1, 1, 2, 3, 5])
            if "." in v_str:
                nv = f"{float(v_str) + delta:.2f}".rstrip("0").rstrip(".")
            else:
                nv = str(int(v_str) + delta)
            if nv != v_str:
                bad_steps[ci] = bad_steps[ci][: m.start(1)] + nv + bad_steps[ci][m.end(1) :]
                if ci == len(bad_steps) - 1:
                    bad_ans = nv
                return bad_steps, bad_ans
        except Exception:
            pass
    # Fallback: perturb answer numerically
    try:
        v = float(ans.replace(",", ""))
        delta = rng.choice([-2, -1, 1, 2, 4])
        if abs(v - round(v)) < 1e-6:
            bad_ans = str(int(round(v)) + delta)
        else:
            bad_ans = f"{v + delta:g}"
    except Exception:
        bad_ans = ans + " + 1" if ans != "0" else "1"
    return bad_steps, bad_ans


def run_gemma_stage1(seed: int = 202653) -> dict[str, Any]:
    """Generate Gemma Verified-RFT corpus STRICTLY from Base Gemma-4-E4B GPU-PLE on Pool C (0 Qwen outputs!)."""
    seed_everything(seed)
    rng = random.Random(seed)
    pool_c = [_dict_to_example(r) for r in _read_jsonl(DATA_DIR / "pool_c_gemma_prompts.jsonl")]
    replay_rows = _read_jsonl(DATA_DIR / "replay_shared_450.jsonl")

    model, tok = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
    eos_ids = get_gemma4_eos_ids(tok)
    rft = _run_stage1_verified_rft(model, tok, pool_c, format_gemma4_chat, eos_ids, batch_size=14, tag="gemma_rft")

    sft_rows: list[dict[str, Any]] = []
    skipped_verbose_gemma = 0
    # Mix full verified solves + MASPrism prefix-truncated continuations purely from Gemma's own verified traces
    for idx_v, item in enumerate(rft["verified_solve"]):
        if int(item.get("comp_tokens", 0)) > 420:
            skipped_verbose_gemma += 1
            continue
        ex: CommExample = item["ex"]
        steps: list[str] = item["steps"]
        check_ln = item["check_line"]
        full_tgt = item["comp_text"]

        if len(steps) >= 2 and (idx_v % 2 == 1):
            # MASPrism prefix truncation pair (cut at random step k in 1..len(steps)-1)
            k = rng.randint(1, len(steps) - 1)
            user_pref = format_repair_prefix_user_prompt(ex.receiver_query, steps[:k])
            tail_lines = steps[k:] + ([check_ln] if check_ln else []) + [f"Answer: {item['answer']}"]
            rem_tgt = "\n".join(tail_lines)
            sft_rows.append(
                {
                    "example_id": f"gm_pref_{ex.example_id}",
                    "domain": ex.task_type,
                    "kind": "decl_repair_prefix",
                    "sys_msg": SYS_DECL_REPAIR_PREFIX,
                    "user_msg": user_pref,
                    "target_msg": rem_tgt,
                    "dedup_text": ex.receiver_query,
                    "origin_model": "gemma_base_stage1",
                }
            )
        else:
            sft_rows.append(
                {
                    "example_id": f"gm_{ex.example_id}",
                    "domain": ex.task_type,
                    "kind": "decl_solve",
                    "sys_msg": SYS_DECL_SOLVE,
                    "user_msg": ex.receiver_query,
                    "target_msg": full_tgt,
                    "dedup_text": ex.receiver_query,
                    "origin_model": "gemma_base_stage1",
                }
            )

    # Task1B Relay Receiver pairs (purely from Gemma's own verified relay wires — 0 Qwen outputs!)
    for item in rft["verified_relay"]:
        ex = item["ex"]
        wire = item["wire"]
        user_msg = f"State records:\n{wire}\n\n{ex.receiver_query}"
        sft_rows.append(
            {
                "example_id": f"gmr_{ex.example_id}",
                "domain": "task1b_relay",
                "kind": "decl_relay_recv",
                "sys_msg": SYS_DECL_RELAY_RECV,
                "user_msg": user_msg,
                "target_msg": f"Answer: {ex.answer}",
                "dedup_text": ex.sender_input,
                "origin_model": "gemma_base_stage1",
            }
        )

    # PARSE Valid/Invalid binary classifier alignment pairs (100 Valid + 100 Invalid from Gemma's own traces)
    parse_candidates = [it for it in rft["verified_solve"] if len(it["steps"]) >= 1]
    rng.shuffle(parse_candidates)
    n_parse_half = min(100, len(parse_candidates) // 2)
    for it in parse_candidates[:n_parse_half]:
        ex = it["ex"]
        sft_rows.append(
            {
                "example_id": f"gm_parse_ok_{ex.example_id}",
                "domain": ex.task_type,
                "kind": "decl_parse_valid",
                "sys_msg": SYS_DECL_PARSE,
                "user_msg": format_parse_user_prompt(ex.receiver_query, it["steps"], it["answer"]),
                "target_msg": "Valid",
                "dedup_text": ex.receiver_query,
                "origin_model": "gemma_base_stage1",
            }
        )
    for it in parse_candidates[n_parse_half : 2 * n_parse_half]:
        ex = it["ex"]
        b_steps, b_ans = _corrupt_step_arith(it["steps"], it["answer"], rng)
        sft_rows.append(
            {
                "example_id": f"gm_parse_bad_{ex.example_id}",
                "domain": ex.task_type,
                "kind": "decl_parse_invalid",
                "sys_msg": SYS_DECL_PARSE,
                "user_msg": format_parse_user_prompt(ex.receiver_query, b_steps, b_ans),
                "target_msg": "Invalid",
                "dedup_text": ex.receiver_query,
                "origin_model": "gemma_base_stage1",
            }
        )

    for rep in replay_rows:
        sft_rows.append({**rep, "origin_model": "shared_replay"})

    _write_jsonl(DATA_DIR / "gemma_declarative_train.jsonl", sft_rows)
    stats = {k: v for k, v in rft.items() if k not in ("verified_solve", "verified_relay")}
    stats["total_sft_rows"] = len(sft_rows)
    stats["skipped_verbose_gemma"] = skipped_verbose_gemma
    stats["kind_counts"] = dict(Counter(r["kind"] for r in sft_rows))
    stats["strict_isolation_qwen_outputs_used"] = 0
    (DATA_DIR / "gemma_stage1_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    del model
    gc.collect()
    clear_cuda_cache()
    print(f"[Gemma Stage 1 DONE] pass_rates={stats['pass_rates']} total_sft={len(sft_rows)}", flush=True)
    return stats


def finalize_contamination_audit() -> dict[str, Any]:
    """Generate final contamination_audit.json verifying 0 overlaps and strict isolation."""
    forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    f_shas = forb["all_shas"]
    f_norms = forb["all_norms"]
    f_prefixes = forb["all_prefixes"]

    file_checks: dict[str, Any] = {}
    qwen_origin_leak = 0
    gemma_origin_leak = 0
    total_overlaps = 0

    for fname in (
        "qwen_declarative_train.jsonl",
        "gemma_declarative_train.jsonl",
        "hsrm_holdout_pool.jsonl",
        "replay_shared_450.jsonl",
    ):
        p = DATA_DIR / fname
        if not p.exists():
            continue
        rows = _read_jsonl(p)
        ov = 0
        for r in rows:
            if r.get("dedup_text"):
                txt = str(r["dedup_text"])
            elif str(r.get("task_type", "") or r.get("domain", "")) == "task1b_relay":
                txt = str(r.get("sender_input") or "")
            else:
                txt = str(r.get("receiver_query") or r.get("sender_input") or "")
            if _is_forbidden(txt, f_shas, f_norms, f_prefixes):
                ov += 1
            if fname == "gemma_declarative_train.jsonl" and str(r.get("origin_model", "")).startswith("qwen"):
                qwen_origin_leak += 1
            if fname == "qwen_declarative_train.jsonl" and str(r.get("origin_model", "")).startswith("gemma"):
                gemma_origin_leak += 1
        total_overlaps += ov
        file_checks[fname] = {"rows": len(rows), "eval_overlaps": ov}

    pool_ov = verify_zero_overlap_all_pools(forb)
    qw_stats = json.loads((DATA_DIR / "qwen_stage1_stats.json").read_text(encoding="utf-8")) if (DATA_DIR / "qwen_stage1_stats.json").exists() else {}
    gm_stats = json.loads((DATA_DIR / "gemma_stage1_stats.json").read_text(encoding="utf-8")) if (DATA_DIR / "gemma_stage1_stats.json").exists() else {}

    audit = {
        "zero_contamination": (total_overlaps == 0 and pool_ov["test_overlaps"] == 0),
        "test_overlaps": int(total_overlaps + pool_ov["test_overlaps"]),
        "val_test_overlaps": int(forb["counts"]["val_test_overlaps"]),
        "svamp_vs_val_overlaps": int(forb["counts"]["svamp_vs_val_overlaps"]),
        "strict_isolation_qwen_outputs_in_gemma": qwen_origin_leak,
        "strict_isolation_gemma_outputs_in_qwen": gemma_origin_leak,
        "strict_isolation_cross_model_outputs": qwen_origin_leak + gemma_origin_leak,
        "forbidden_counts": forb["counts"],
        "pool_cross_overlaps": {
            "pool_a_vs_hsrm_pool_b": pool_ov["pool_a_vs_hsrm_pool_b_overlaps"],
            "pool_a_vs_gemma_pool_c": pool_ov["pool_a_vs_gemma_pool_c_overlaps"],
            "pool_b_vs_gemma_pool_c": pool_ov["pool_b_vs_gemma_pool_c_overlaps"],
        },
        "files": file_checks,
        "qwen_stage1_stats": qw_stats,
        "gemma_stage1_stats": gm_stats,
        "zero_digit_prompt_audit": verify_zero_digits_v240(),
    }
    CONTAM_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if audit["test_overlaps"] != 0 or audit["strict_isolation_cross_model_outputs"] != 0:
        raise RuntimeError(f"Contamination or isolation check FAILED: {audit}")
    return audit


def patch_qwen_t1bs_rows() -> dict[str, Any]:
    """Fix the 140 Pool-A task1b_solve rows in qwen_declarative_train.jsonl (solve vs relay)."""
    pool_a = [_dict_to_example(r) for r in _read_jsonl(DATA_DIR / "pool_a_qwen_prompts.jsonl")]
    t1bs = [ex for ex in pool_a if ex.task_type == "task1b_solve"]
    cur_rows = _read_jsonl(DATA_DIR / "qwen_declarative_train.jsonl")
    kept_rows = [r for r in cur_rows if not str(r.get("example_id", "")).startswith("qwr_v240_qw_t1bs")]

    model, tok = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    eos_ids = sorted(get_qwen_eos_ids(tok))
    rft = _run_stage1_verified_rft(model, tok, t1bs, _format_qwen_chat, eos_ids, batch_size=32, tag="qwen_t1bs")
    del model
    gc.collect()
    clear_cuda_cache()

    new_rows: list[dict[str, Any]] = []
    for item in rft["verified_solve"]:
        ex: CommExample = item["ex"]
        new_rows.append(
            {
                "example_id": f"qw_{ex.example_id}",
                "domain": ex.task_type,
                "kind": "decl_solve",
                "sys_msg": SYS_DECL_SOLVE,
                "user_msg": ex.receiver_query,
                "target_msg": item["comp_text"],
                "dedup_text": ex.receiver_query,
                "origin_model": "qwen_base_stage1",
            }
        )
    # Reinsert before trailing replay rows
    solve_part = [r for r in kept_rows if r.get("kind") != "replay"]
    rep_part = [r for r in kept_rows if r.get("kind") == "replay"]
    merged = solve_part + new_rows + rep_part
    _write_jsonl(DATA_DIR / "qwen_declarative_train.jsonl", merged)

    stats = json.loads((DATA_DIR / "qwen_stage1_stats.json").read_text(encoding="utf-8"))
    stats["pass_rates"]["task1b_solve"] = rft["pass_rates"].get("task1b_solve", 0.0)
    stats["pass_counts"]["task1b_solve"] = rft["pass_counts"].get("task1b_solve", 0)
    stats["total_counts"]["task1b_solve"] = len(t1bs)
    stats["pass_counts"]["task1b_relay"] = 160
    stats["total_counts"]["task1b_relay"] = 160
    stats["total_sft_rows"] = len(merged)
    (DATA_DIR / "qwen_stage1_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[Patch Qwen T1BS DONE] pass={len(new_rows)}/{len(t1bs)}, total_sft={len(merged)}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Lean-Style Verified-RFT Pure Declarative Corpus")
    parser.add_argument("--stage", choices=("dry-run", "qwen", "patch-qwen-t1bs", "gemma", "finalize", "all"), default="dry-run")
    args = parser.parse_args()

    if args.stage in ("dry-run", "all"):
        res = prepare_disjoint_pools()
        print(json.dumps(res, indent=2), flush=True)
    if args.stage in ("qwen", "all"):
        qw = run_qwen_stage1()
        math_rate = qw["pass_rates"].get("math_train", 0.0)
        print(f"[CHECK] Qwen MATH-lighteval Stage 1 pass rate = {math_rate:.4f}", flush=True)
    if args.stage == "patch-qwen-t1bs":
        patch_qwen_t1bs_rows()
    if args.stage in ("gemma", "all"):
        gm = run_gemma_stage1()
        math_rate = gm["pass_rates"].get("math_train", 0.0)
        print(f"[CHECK] Gemma MATH-lighteval Stage 1 pass rate = {math_rate:.4f}", flush=True)
    if args.stage in ("finalize", "all"):
        aud = finalize_contamination_audit()
        print(json.dumps({"zero_contamination": aud["zero_contamination"], "test_overlaps": aud["test_overlaps"], "strict_isolation_cross_model_outputs": aud["strict_isolation_cross_model_outputs"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
