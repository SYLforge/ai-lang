"""Strict-Isolation 2D Tanner Grid OPLoRA Training, Denoiser Tuning & 2D-HSRM Probe for AI-Lang 2.3.0-alpha.

Stages:
  - --dry-run : CPU-only corpus assembly, SHA-256 zero-leakage verification, strict-isolation check,
                tokenizer replay survival check (450/450), and sample packet print.
  - --stage qwen  : Phase 2A — Qwen3.5-4B 2D-Grid Sender OPLoRA (k=16) + Zero-Forgetting Audit (<=10 GB VRAM).
  - --stage gemma : Phase 2B — Gemma-4-E4B Masked-Grid Denoiser OPLoRA (k=16) + Zero-Forgetting Audit (<=10 GB VRAM).
  - --stage hsrm  : Phase 2C — 2D-Grid 0-ms HSRM Probe collection on Val (N=190) + Train (N=600) + 5-fold CV (<=10 GB VRAM).
  - --stage all   : Runs qwen -> clear -> gemma -> clear -> hsrm strictly sequentially.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

from datasets import load_dataset
from peft import PeftModel, get_peft_model
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas, make_text_lora_config
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.gemma_overlay import (
    _apply_softcap,
    format_gemma4_chat,
    get_gemma4_eos_ids,
    get_gemma_softcap,
    get_gemma_text_model,
    load_gemma4_text_4bit,
    make_gemma_text_lora_config,
)
from v2_1_interagent.v2_1_1_gate_and_arb import clean_answer_text
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.data_and_audit import (
    _extract_gsm8k_gold,
    _is_forbidden,
    build_all_forbidden_eval_hashes,
    build_hsrm_train_pool,
)
from v2_2_ecc_hsrm.hsrm import (
    DEFAULT_HSRM_LAYERS,
    SCALAR_FEATURE_DIM,
    BatchedHSRMEnsemble,
    RichLogprobCollector,
    ZeroOverheadHSRMCollector,
    benchmark_hsrm_latency_ms,
    extract_scalar_features,
    load_hsrm_ensemble,
    train_hsrm_5fold_cv,
)
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_hangul.data import (
    CommExample,
    _problem_sha256,
    build_asymmetric_multihop_dataset,
    build_synthetic_symbolic_math_dataset,
    build_task1b_solve_dataset,
    build_verifiable_reasoning_dataset,
    load_math_train_deduped,
    verify_answer,
)
from v2_hangul.dual_track import _get_inner_backbone
from v2_hangul.stage3_oplora import (
    audit_oplora_interference,
    folded_oplora_eval,
    install_oplora_projections,
)
from v2_hangul.stage4_nonforgetting_audit import (
    _load_general_eval_suites,
    evaluate_general_suite,
)
from v2_3_0_alpha.grid import (
    TannerGrid2D,
    corrupt_grid_synthetic,
    gsm8k_to_grid2d,
    math_to_grid2d,
    parse_grid_2d,
    serialize_grid_2d,
    task1b_to_grid2d,
    vr_to_grid2d,
)
from v2_3_0_alpha.syndrome import (
    compute_syndrome,
    locate_exceptions_ldpc,
    render_masked_grid_prompt,
)

ROOT_DIR = Path(__file__).resolve().parent
CKPT_DIR = ROOT_DIR / "checkpoints"
CACHE_DIR = ROOT_DIR / "cache"
RESULTS_DIR = ROOT_DIR / "results"

QWEN_MODEL_ID = "Qwen/Qwen3.5-4B"
GEMMA_MODEL_ID = "google/gemma-4-E4B-it"
QWEN_SVD_CACHE = Path("v2_hangul/cache/oplora_uv_k16.pt")
GEMMA_SVD_CACHE = Path("v2_1_interagent/cache/gemma4_oplora_uv_k16.pt")

SYS_QWEN_GRID2D = (
    "You are an AI-Lang 2.3 2D Tanner Grid solver. Output ONLY a valid canonical 2D grid packet:\n"
    "@GRID2D|R=<rows>|C=<cols>\n"
    "<Z><short ASCII plan></Z>\n"
    "v0(r,c)|G/D/H|OP|expr|value\n"
    "...\n"
    "<ANS><exact final answer></ANS>\n"
    "Rules: No prose, no markdown fences, no <think> tags. Mark givens as G, verified derivations as D, final target as H."
)

SYS_GEMMA_DENOISER = (
    "You are an AI-Lang 2.3 Masked-Grid Denoiser. Inspect the Problem, the masked @GRID2D (locked G/D nodes and [MASK@v_i] targets), "
    "and any violated SYNDROME checks. Repair ONLY the masked nodes using exact symbolic/arithmetic computation. "
    "Keep locked nodes consistent unless contradicted, optionally add 1-2 short 'CALC: ...' lines, "
    "and ALWAYS output one line per masked node '[PATCH@v_i]=<exact value>' followed by '<ANS><exact final answer></ANS>'."
)

SYS_GEMMA_RELAY_RECV = (
    "You are an AI-Lang 2.3 2D Tanner Grid relay receiver. Read the universal ASCII @GRID2D state grid "
    "and answer the target query using ONLY '<ANS><exact value></ANS>'."
)


@dataclass
class SFTPair:
    example_id: str
    domain: str
    kind: str
    sys_msg: str
    user_msg: str
    target_msg: str
    dedup_text: str


class StopAfterAnsTagProcessor(LogitsProcessor):
    """Stop batch sequence early once '</ANS>' has been generated after prompt_len."""

    def __init__(self, tok: Any, prompt_len: int, eos_token_id: int) -> None:
        self.tok = tok
        self.prompt_len = int(prompt_len)
        self.eos_token_id = int(eos_token_id)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] <= self.prompt_len + 2:
            return scores
        for bi in range(input_ids.shape[0]):
            tail_ids = input_ids[bi, max(self.prompt_len, input_ids.shape[1] - 12) :].tolist()
            tail_txt = self.tok.decode(tail_ids, skip_special_tokens=False)
            if "</ANS>" in tail_txt:
                scores[bi].fill_(-1e4)
                scores[bi, self.eos_token_id] = 0.0
        return scores


def _make_gemma_calc_hint(clean_grid: TannerGrid2D, masked_ids: list[int]) -> str:
    node_map = {nd.node_id: nd for nd in clean_grid.nodes}
    lines: list[str] = []
    for vid in masked_ids[:2]:
        nd = node_map.get(vid)
        if nd is not None:
            lines.append(f"CALC: v{vid}={nd.op}({nd.expr})={nd.value}")
    return "\n".join(lines)


def _build_replay_corpus(
    forb: dict[str, Any],
    gsm_pool: list[CommExample],
    vr_pool: list[CommExample],
    seed: int = 20263,
) -> tuple[list[SFTPair], dict[str, int]]:
    """Build 450 General Non-Forgetting Replay items (150 GSM-MC + 150 ARC-Train + 150 VR QA)."""
    rng = random.Random(seed + 77)
    f_shas = forb["all_shas"]
    f_norms = forb["all_norms"]
    f_prefixes = forb["all_prefixes"]

    replay: list[SFTPair] = []
    counts = {"gsm_mc": 0, "arc_train": 0, "vr_qa": 0}

    # 1. 150 GSM8K Multiple-Choice (A/B/C/D)
    for ex in gsm_pool:
        if counts["gsm_mc"] >= 150:
            break
        try:
            gnum = float(str(ex.answer).replace(",", "").strip())
            is_int = abs(gnum - round(gnum)) < 1e-6
        except ValueError:
            continue
        distractors: list[str] = []
        for off in (1, 2, -1, 3, 5, 10, -2, 4):
            c = gnum + off
            if c != gnum:
                sc = str(int(round(c))) if is_int else f"{c:g}"
                if sc not in distractors:
                    distractors.append(sc)
            if len(distractors) == 3:
                break
        if len(distractors) < 3:
            continue
        gs = str(int(round(gnum))) if is_int else f"{gnum:g}"
        opts = [gs] + distractors
        rng.shuffle(opts)
        let = chr(65 + opts.index(gs))
        qc = ex.receiver_query.replace("Give only the final numeric answer after 'Answer: '.", "").strip()
        mc = (
            f"Question: {qc}\n"
            + "\n".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(opts))
            + "\nAnswer with a single capital letter (A, B, C, or D) only."
        )
        replay.append(
            SFTPair(
                example_id=f"rep_gsm_{counts['gsm_mc']:03d}",
                domain="replay_mc",
                kind="replay",
                sys_msg="Answer multiple choice questions concisely with a single capital letter (A, B, C, or D).",
                user_msg=mc,
                target_msg=let,
                dedup_text=ex.receiver_query,
            )
        )
        counts["gsm_mc"] += 1

    # 2. 150 ARC-Challenge train (strictly deduped against eval)
    arc_train = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"))
    rng.shuffle(arc_train)
    seen_arc: set[str] = set()
    for row in arc_train:
        if counts["arc_train"] >= 150:
            break
        q_raw = str(row.get("question", "")).strip()
        if not q_raw or _is_forbidden(q_raw, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(q_raw)
        if sha in seen_arc:
            continue
        choices = row.get("choices", {})
        labels = list(choices.get("label", []))
        texts = list(choices.get("text", []))
        ans_key = str(row.get("answerKey", "")).strip().upper()
        if ans_key in {"1", "2", "3", "4"}:
            ans_key = chr(64 + int(ans_key))
        if len(labels) != 4 or len(texts) != 4:
            continue
        norm_labels = []
        for idx_l, lb in enumerate(labels):
            u = str(lb).strip().upper()
            norm_labels.append(chr(65 + idx_l) if u in {"1", "2", "3", "4"} else u)
        if ans_key not in norm_labels:
            continue
        seen_arc.add(sha)
        opt_lines = "\n".join(f"{lb}. {tx}" for lb, tx in zip(norm_labels, texts))
        user_txt = (
            f"Question: {q_raw}\n{opt_lines}\n"
            "Answer with a single capital letter (A, B, C, or D) only."
        )
        replay.append(
            SFTPair(
                example_id=f"rep_arc_{counts['arc_train']:03d}",
                domain="replay_arc",
                kind="replay",
                sys_msg="Answer science multiple choice questions concisely with a single capital letter (A, B, C, or D).",
                user_msg=user_txt,
                target_msg=ans_key,
                dedup_text=q_raw,
            )
        )
        counts["arc_train"] += 1

    # 3. 150 VR QA concise direct responses
    for ex in vr_pool:
        if counts["vr_qa"] >= 150:
            break
        q = f"{ex.receiver_query}\nRespond concisely and end with 'Answer: <final answer>'."
        rat_line = (ex.rationale or "").strip().splitlines()[0][:120]
        tgt = f"{rat_line}\nAnswer: {ex.answer}" if rat_line else f"Answer: {ex.answer}"
        replay.append(
            SFTPair(
                example_id=f"rep_vr_{counts['vr_qa']:03d}",
                domain="replay_vr",
                kind="replay",
                sys_msg="Solve concisely and end with 'Answer: <final answer>'.",
                user_msg=q,
                target_msg=tgt,
                dedup_text=ex.receiver_query,
            )
        )
        counts["vr_qa"] += 1

    if sum(counts.values()) != 450:
        raise RuntimeError(f"Expected 450 replay items, got {counts}")
    return replay, counts


def build_strict_isolation_corpora(seed: int = 20263) -> dict[str, Any]:
    """Build strictly isolated Qwen Sender 2D-Grid + Gemma Denoiser + Shared Replay corpora (0% leakage)."""
    rng = random.Random(seed)
    forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    f_shas = forb["all_shas"]
    f_norms = forb["all_norms"]
    f_prefixes = forb["all_prefixes"]

    # Deterministic Ground-Truth Grid Sources (NEVER reads Qwen/Gemma inference outputs)
    verified_grids: list[tuple[CommExample, str, TannerGrid2D]] = []
    seen_q_shas: set[str] = set()

    # 1. GSM8K train -> target ~500 grids
    gsm_raw = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_raw)
    gsm_examples_clean: list[CommExample] = []
    gsm_grid_count = 0
    for row in gsm_raw:
        q = str(row.get("question", "")).strip()
        rat = str(row.get("answer", "")).strip()
        if not q or _is_forbidden(q, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(q)
        if sha in seen_q_shas:
            continue
        ans = _extract_gsm8k_gold(rat)
        if not ans:
            continue
        ex = CommExample(
            example_id=f"tr23_gsm_{len(gsm_examples_clean):04d}",
            task_type="gsm8k",
            lang="en",
            sender_input=q,
            receiver_query=q,
            answer=ans,
            rationale=rat,
            difficulty=2,
        )
        gsm_examples_clean.append(ex)
        if gsm_grid_count < 500:
            g = gsm8k_to_grid2d(q, rat, ans)
            if g is not None and len(g.nodes) >= 2:
                syn = compute_syndrome(g, query=q, task_type="gsm8k")
                if syn.is_zero_syndrome:
                    seen_q_shas.add(sha)
                    verified_grids.append((ex, "gsm8k", g))
                    gsm_grid_count += 1
        if len(gsm_examples_clean) >= 750 and gsm_grid_count >= 500:
            break

    # 2. MATH train deduped + Synthetic Symbolic Math
    math_raw, math_contam = load_math_train_deduped(max_samples=2500, seed=seed, max_sol_chars=1600)
    assert math_contam["final_overlap_count"] == 0, f"MATH leak: {math_contam}"
    math_grid_count = 0
    for ex in math_raw:
        if math_grid_count >= 300:
            break
        if _is_forbidden(ex.receiver_query, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(ex.receiver_query)
        if sha in seen_q_shas:
            continue
        g = math_to_grid2d(ex.receiver_query, ex.rationale, ex.answer, kind="math")
        if g is not None and len(g.nodes) >= 2:
            syn = compute_syndrome(g)
            if syn.is_zero_syndrome:
                seen_q_shas.add(sha)
                verified_grids.append((ex, "math", g))
                math_grid_count += 1

    sym_raw = build_synthetic_symbolic_math_dataset(220, seed=4041, split_tag="v23_sym")
    sym_grid_count = 0
    for ex in sym_raw:
        if sym_grid_count >= 160:
            break
        if _is_forbidden(ex.receiver_query, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(ex.receiver_query)
        if sha in seen_q_shas:
            continue
        g = math_to_grid2d(ex.receiver_query, ex.rationale, ex.answer, kind="sym_math")
        if g is not None and len(g.nodes) >= 2:
            syn = compute_syndrome(g)
            if syn.is_zero_syndrome:
                seen_q_shas.add(sha)
                verified_grids.append((ex, "sym_math", g))
                sym_grid_count += 1

    # 3. Verifiable Reasoning (solve + replay QA reserve)
    vr_raw = build_verifiable_reasoning_dataset(460, seed=4041, split_tag="v23_vr")
    vr_clean = [ex for ex in vr_raw if not _is_forbidden(ex.receiver_query, f_shas, f_norms, f_prefixes)]
    vr_grid_count = 0
    vr_replay_pool: list[CommExample] = []
    for ex in vr_clean:
        sha = _problem_sha256(ex.receiver_query)
        if vr_grid_count < 240 and sha not in seen_q_shas:
            g = vr_to_grid2d(ex.receiver_query, ex.rationale, ex.answer)
            if g is not None and len(g.nodes) >= 2:
                syn = compute_syndrome(g)
                if syn.is_zero_syndrome:
                    seen_q_shas.add(sha)
                    verified_grids.append((ex, "vr", g))
                    vr_grid_count += 1
                    continue
        vr_replay_pool.append(ex)

    # 4. Task 1B Solve + Task 1B Relay (Universal-ASCII state table)
    t1b_solve_raw = build_task1b_solve_dataset(180, seed=4041, bilingual=True, split_tag="v23_t1bs")
    t1b_solve_count = 0
    for ex in t1b_solve_raw:
        if t1b_solve_count >= 140:
            break
        if _is_forbidden(ex.receiver_query, f_shas, f_norms, f_prefixes):
            continue
        g = task1b_to_grid2d(ex.sender_input, ex.answer, target_query=ex.receiver_query)
        if g is not None and len(g.nodes) >= 2:
            syn = compute_syndrome(g)
            if syn.is_zero_syndrome:
                verified_grids.append((ex, "task1b_solve", g))
                t1b_solve_count += 1

    t1b_relay_raw = build_asymmetric_multihop_dataset(260, seed=4041, bilingual=True, split_tag="v23_t1br")
    t1b_relay_grids: list[tuple[CommExample, TannerGrid2D]] = []
    for ex in t1b_relay_raw:
        if len(t1b_relay_grids) >= 200:
            break
        if _is_forbidden(ex.sender_input, f_shas, f_norms, f_prefixes):
            continue
        g = task1b_to_grid2d(ex.sender_input, ex.answer, target_query=None)
        if g is not None and len(g.nodes) >= 2:
            syn = compute_syndrome(g)
            if syn.is_zero_syndrome:
                t1b_relay_grids.append((ex, g))

    # Build Replay Corpus (450 items: 150 GSM-MC + 150 ARC-Train + 150 VR QA)
    gsm_replay_src = [ex for ex in gsm_examples_clean if _problem_sha256(ex.receiver_query) not in seen_q_shas]
    if len(gsm_replay_src) < 160:
        gsm_replay_src = gsm_examples_clean
    if len(vr_replay_pool) < 160:
        vr_replay_pool = vr_clean
    replay_pairs, replay_counts = _build_replay_corpus(forb, gsm_replay_src, vr_replay_pool, seed=seed)

    # Assemble Qwen Sender SFT Pairs (Solve 2D Grids + Task 1B Relay 2D Grids)
    qwen_grid_pairs: list[SFTPair] = []
    for ex, dom, g in verified_grids:
        qwen_grid_pairs.append(
            SFTPair(
                example_id=f"qw_{ex.example_id}",
                domain=dom,
                kind="grid2d_solve",
                sys_msg=SYS_QWEN_GRID2D,
                user_msg=ex.receiver_query,
                target_msg=serialize_grid_2d(g),
                dedup_text=ex.receiver_query,
            )
        )
    for ex, g in t1b_relay_grids:
        qwen_grid_pairs.append(
            SFTPair(
                example_id=f"qwr_{ex.example_id}",
                domain="task1b_relay",
                kind="grid2d_relay_send",
                sys_msg=SYS_QWEN_GRID2D,
                user_msg=ex.sender_input,
                target_msg=serialize_grid_2d(g),
                dedup_text=ex.sender_input,
            )
        )

    # Assemble Gemma Denoiser SFT Pairs (100% synthetic corruption on GT grids — ZERO Qwen outputs!)
    gemma_denoise_pairs: list[SFTPair] = []
    gemma_kind_counts: Counter[str] = Counter()
    for idx_g, (ex, dom, g) in enumerate(verified_grids):
        roll = idx_g % 20
        if roll < 3:
            # 15% Clean-grid terminal confirmation (anti-regression)
            exc_ids = [g.nodes[-1].node_id]
            syn = compute_syndrome(g, query=ex.receiver_query, task_type=ex.task_type)
            masked_txt = render_masked_grid_prompt(g, exc_ids, syn)
            gt_patch = f"[PATCH@v{exc_ids[0]}]={g.nodes[-1].value}"
            kind_lbl = "clean_confirm"
            calc_hint = _make_gemma_calc_hint(g, exc_ids) if dom in ("math", "sym_math") else ""
        else:
            # 55% 1-node, 20% 2-node corruption relative to overall denoiser split
            n_corr = 2 if (roll in (3, 4, 5, 6) and len(g.nodes) >= 3) else 1
            corr_g, gt_patches, chosen = corrupt_grid_synthetic(g, rng, num_corrupt=n_corr)
            syn = compute_syndrome(corr_g, query=ex.receiver_query, task_type=ex.task_type)
            loc = locate_exceptions_ldpc(corr_g, syn, hsrm_prob=0.3, max_exceptions=max(2, n_corr))
            exc_ids = sorted(set(chosen) | set(loc.exception_ids[:n_corr]))[: max(2, n_corr)]
            if not set(chosen).issubset(set(exc_ids)):
                exc_ids = sorted(set(chosen))
            masked_txt = render_masked_grid_prompt(corr_g, exc_ids, syn)
            node_map = {nd.node_id: nd for nd in g.nodes}
            patch_lines = [f"[PATCH@v{vid}]={node_map[vid].value}" for vid in exc_ids if vid in node_map]
            gt_patch = "\n".join(patch_lines)
            kind_lbl = f"corrupt_{len(chosen)}node"
            calc_hint = _make_gemma_calc_hint(g, exc_ids) if dom in ("math", "sym_math") else ""

        tgt_parts = [p for p in [calc_hint, gt_patch, f"<ANS>{g.answer}</ANS>"] if p]
        user_prompt = f"Problem:\n{ex.receiver_query}\n\nMasked Grid:\n{masked_txt}"
        gemma_denoise_pairs.append(
            SFTPair(
                example_id=f"gm_{ex.example_id}",
                domain=dom,
                kind=kind_lbl,
                sys_msg=SYS_GEMMA_DENOISER,
                user_msg=user_prompt,
                target_msg="\n".join(tgt_parts),
                dedup_text=ex.receiver_query,
            )
        )
        gemma_kind_counts[kind_lbl] += 1

    # Add Task 1B Relay Receiver items (~10-12% of Gemma corpus)
    for ex, g in t1b_relay_grids[:180]:
        user_prompt = f"Grid Packet:\n{serialize_grid_2d(g)}\n\nQuery:\n{ex.receiver_query}"
        gemma_denoise_pairs.append(
            SFTPair(
                example_id=f"gmr_{ex.example_id}",
                domain="task1b_relay",
                kind="relay_recv",
                sys_msg=SYS_GEMMA_RELAY_RECV,
                user_msg=user_prompt,
                target_msg=f"<ANS>{ex.answer}</ANS>",
                dedup_text=ex.sender_input,
            )
        )
        gemma_kind_counts["relay_recv"] += 1

    # Strict SHA-256 Zero-Overlap Audit across ALL items
    all_pairs = qwen_grid_pairs + gemma_denoise_pairs + replay_pairs
    overlap_count = 0
    for p in all_pairs:
        if _is_forbidden(p.dedup_text, f_shas, f_norms, f_prefixes):
            overlap_count += 1
    if overlap_count != 0:
        raise RuntimeError(f"Zero-leakage audit FAILED: {overlap_count} overlapping prompts detected!")

    audit = {
        "seed": seed,
        "train_eval_overlaps": overlap_count,
        "val_test_overlaps": forb["counts"]["val_test_overlaps"],
        "svamp_vs_val_overlaps": forb["counts"]["svamp_vs_val_overlaps"],
        "strict_isolation_qwen_outputs_used": 0,
        "strict_isolation_gemma_outputs_used": 0,
        "qwen_grid_counts": dict(Counter(p.domain for p in qwen_grid_pairs)),
        "qwen_total": len(qwen_grid_pairs),
        "gemma_denoise_counts": dict(gemma_kind_counts),
        "gemma_domain_counts": dict(Counter(p.domain for p in gemma_denoise_pairs)),
        "gemma_total": len(gemma_denoise_pairs),
        "replay_counts": replay_counts,
        "replay_total": len(replay_pairs),
        "forbidden_counts": forb["counts"],
    }
    return {
        "qwen_grid_pairs": qwen_grid_pairs,
        "gemma_denoise_pairs": gemma_denoise_pairs,
        "replay_pairs": replay_pairs,
        "forb": forb,
        "audit": audit,
    }


def _tokenize_sft_pairs(
    pairs: list[SFTPair],
    tok: Any,
    model_kind: str,
    max_seq_len: int = 768,
) -> tuple[list[tuple[list[int], list[int], SFTPair]], int, int]:
    """Tokenize SFT pairs with exact assistant masking (`len(f_ids) <= len(p_ids)` guard)."""
    encoded: list[tuple[list[int], list[int], SFTPair]] = []
    dropped_len = 0
    dropped_replay = 0
    eos_tok = tok.eos_token or ""
    if model_kind == "gemma" and "<end_of_turn>" in tok.get_vocab():
        eos_tok = "<end_of_turn>"

    for p in pairs:
        if model_kind == "qwen":
            prompt_txt = _format_qwen_chat(tok, p.sys_msg, p.user_msg)
        else:
            prompt_txt = format_gemma4_chat(tok, p.sys_msg, p.user_msg)
        full_txt = f"{prompt_txt}{p.target_msg}{eos_tok}"

        p_ids = tok.encode(prompt_txt, add_special_tokens=False)
        f_ids = tok.encode(full_txt, add_special_tokens=False)
        if len(f_ids) <= len(p_ids):
            if p.kind == "replay":
                dropped_replay += 1
            continue
        if len(f_ids) > max_seq_len:
            dropped_len += 1
            if p.kind == "replay":
                dropped_replay += 1
            continue
        labels = ([-100] * len(p_ids)) + [int(t) for t in f_ids[len(p_ids) :]]
        encoded.append(([int(t) for t in f_ids], labels, p))
    return encoded, dropped_len, dropped_replay


def _run_dry_run(seed: int = 20263) -> None:
    print("[Dry-Run] Building strictly isolated 2D-grid corpora on CPU...", flush=True)
    t0 = time.perf_counter()
    data = build_strict_isolation_corpora(seed=seed)
    audit = data["audit"]

    q_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID, trust_remote_code=True, local_files_only=True)
    g_tok = AutoTokenizer.from_pretrained(GEMMA_MODEL_ID, trust_remote_code=True, local_files_only=True)

    q_enc, q_drop_len, q_drop_rep = _tokenize_sft_pairs(data["qwen_grid_pairs"] + data["replay_pairs"], q_tok, "qwen")
    g_enc, g_drop_len, g_drop_rep = _tokenize_sft_pairs(data["gemma_denoise_pairs"] + data["replay_pairs"], g_tok, "gemma")

    q_rep_ok = sum(1 for _, _, p in q_enc if p.kind == "replay")
    g_rep_ok = sum(1 for _, _, p in g_enc if p.kind == "replay")
    assert q_rep_ok == 450, f"Qwen replay dropped! got {q_rep_ok}/450 (dropped={q_drop_rep})"
    assert g_rep_ok == 450, f"Gemma replay dropped! got {g_rep_ok}/450 (dropped={g_drop_rep})"

    # Round-trip sanity verify every generated clean target
    rt_ok = 0
    for p in data["qwen_grid_pairs"][:50]:
        g_rt, errs = parse_grid_2d(p.target_msg)
        if g_rt is not None and not errs:
            rt_ok += 1

    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"\n[Tokenizer Check] Qwen total={len(q_enc)} (drop_len={q_drop_len}, replay={q_rep_ok}/450)")
    print(f"[Tokenizer Check] Gemma total={len(g_enc)} (drop_len={g_drop_len}, replay={g_rep_ok}/450)")
    print(f"[Round-Trip Sample] {rt_ok}/50 grids parsed cleanly in {(time.perf_counter() - t0):.1f}s")

    print("\n--- SAMPLE 1: Qwen 2D-Grid SFT ---")
    sp_q = next(p for p in data["qwen_grid_pairs"] if p.domain == "gsm8k")
    print("PROMPT:\n" + sp_q.user_msg[:240])
    print("TARGET:\n" + sp_q.target_msg)

    print("\n--- SAMPLE 2: Gemma Masked-Grid Denoiser SFT ---")
    sp_g = next(p for p in data["gemma_denoise_pairs"] if p.kind.startswith("corrupt_"))
    print("PROMPT:\n" + sp_g.user_msg[:480])
    print("TARGET:\n" + sp_g.target_msg)


def _train_oplora_epoch_loop(
    model: Any,
    encoded: list[tuple[list[int], list[int], SFTPair]],
    pad_id: int,
    model_kind: str,
    epochs: int = 2,
    lr: float = 1.5e-4,
    batch_size: int = 2,
    grad_accum: int = 8,
    seed: int = 20263,
    vram_limit_gb: float = 10.0,
) -> dict[str, Any]:
    rng = random.Random(seed)
    device = torch.device("cuda")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    n_items = len(encoded)
    steps_per_epoch = math.ceil(n_items / batch_size)
    total_opt_steps = max(1, math.ceil((steps_per_epoch * epochs) / grad_accum))
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def _lr_scale(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = (step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_scale)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    if model_kind == "qwen":
        inner = _get_inner_backbone(model)
        lm_head = model.get_output_embeddings()
        softcap = None
    else:
        inner = get_gemma_text_model(model)
        lm_head = model.get_output_embeddings()
        softcap = get_gemma_softcap(model)

    peak_vram = 0.0
    total_tokens = 0
    losses: list[float] = []
    micro_step = 0
    opt_step = 0
    t0 = time.perf_counter()

    for ep in range(epochs):
        order = list(range(n_items))
        rng.shuffle(order)
        # Mild length bucketing inside 32-item windows for minimal padding
        bucketed: list[int] = []
        for s in range(0, len(order), 32):
            win = sorted(order[s : s + 32], key=lambda idx: len(encoded[idx][0]))
            bucketed.extend(win)

        for start in range(0, len(bucketed), batch_size):
            b_idxs = bucketed[start : start + batch_size]
            max_l = max(len(encoded[i][0]) for i in b_idxs)
            inp = torch.full((len(b_idxs), max_l), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(b_idxs), max_l), dtype=torch.long, device=device)
            lbl = torch.full((len(b_idxs), max_l), -100, dtype=torch.long, device=device)

            for bi, idx in enumerate(b_idxs):
                ids_i, lbl_i, _ = encoded[idx]
                L = len(ids_i)
                inp[bi, :L] = torch.tensor(ids_i, dtype=torch.long, device=device)
                attn[bi, :L] = 1
                lbl[bi, :L] = torch.tensor(lbl_i, dtype=torch.long, device=device)
                total_tokens += L

            _reset_stale_rope_deltas(model)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = inner(input_ids=inp, attention_mask=attn, use_cache=False)
                shift_h = out.last_hidden_state[:, :-1, :]
                shift_l = lbl[:, 1:]
                msk = shift_l != -100
                if bool(msk.any().item()):
                    logits = lm_head(shift_h[msk]).float()
                    if softcap is not None and softcap > 0.0:
                        logits = _apply_softcap(logits, softcap)
                    loss = F.cross_entropy(logits, shift_l[msk])
                else:
                    loss = shift_h.sum() * 0.0

            loss_val = float(loss.detach().item())
            losses.append(loss_val)
            (loss / float(grad_accum)).backward()
            micro_step += 1

            is_last_batch = (ep == epochs - 1) and (start + batch_size >= len(bucketed))
            if (micro_step % grad_accum == 0) or is_last_batch:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            if (micro_step % 40 == 0) or is_last_batch:
                vram = check_vram_guard(vram_limit_gb, context=f"{model_kind}_ep{ep}_m{micro_step}")
                peak_vram = max(peak_vram, vram)
                avg_l = sum(losses[-40:]) / max(1, len(losses[-40:]))
                print(
                    f"[{model_kind} ep {ep + 1}/{epochs}] batch={start + len(b_idxs)}/{n_items} "
                    f"opt={opt_step}/{total_opt_steps} loss={avg_l:.4f} vram={vram:.2f}GB",
                    flush=True,
                )

    return {
        "epochs": epochs,
        "opt_steps": opt_step,
        "total_tokens": int(total_tokens),
        "final_loss_avg50": float(sum(losses[-50:]) / max(1, len(losses[-50:]))),
        "train_wall_s": float(time.perf_counter() - t0),
        "peak_vram_gb": float(peak_vram),
    }


def _load_frozen_base_general(model_kind: str) -> dict[str, float]:
    if model_kind == "qwen":
        p = Path("results/v2_hangul/stage4_nonforgetting_audit.json")
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))["models"]["Base_Qwen3.5-4B"]
            return {
                "mmlu": float(raw["mmlu"]["accuracy"]),
                "arc_challenge": float(raw["arc_challenge"]["accuracy"]),
                "bbh": float(raw["bbh"]["accuracy"]),
            }
    else:
        p = Path("results/v2_1_interagent/stageB_gemma4_ailang.json")
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))["nonforgetting_audit"]["base"]
            return {
                "mmlu": float(raw["mmlu"]["accuracy"]),
                "arc_challenge": float(raw["arc_challenge"]["accuracy"]),
            }
    return {}


def run_stage_qwen(seed: int = 20263, vram_limit_gb: float = 10.0) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    data = build_strict_isolation_corpora(seed=seed)
    all_pairs = data["qwen_grid_pairs"] + data["replay_pairs"]

    print("[Phase 2A] Loading Qwen/Qwen3.5-4B (4-bit NF4 + grad_ckpt)...", flush=True)
    model, tok = load_causal_lm(
        QWEN_MODEL_ID,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        gradient_checkpointing=True,
    )
    lcfg = make_text_lora_config(model, r=16, alpha=32, dropout=0.0)
    model = get_peft_model(model, lcfg, adapter_name="policy")
    svd_cache = torch.load(QWEN_SVD_CACHE, map_location="cpu", weights_only=True)
    n_attached = install_oplora_projections(model, svd_cache, adapter_names=("policy",))
    init_audit = audit_oplora_interference(model, adapter_name="policy")
    print(f"[Phase 2A] OPLoRA attached={n_attached}, init max_rho_k={init_audit['max_rho_k']:.2e}", flush=True)

    encoded, drop_len, drop_rep = _tokenize_sft_pairs(all_pairs, tok, "qwen", max_seq_len=768)
    print(f"[Phase 2A] Encoded={len(encoded)} (drop_len={drop_len}, drop_rep={drop_rep})", flush=True)

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    tr_stats = _train_oplora_epoch_loop(
        model,
        encoded,
        pad_id=pad_id,
        model_kind="qwen",
        epochs=2,
        lr=1.5e-4,
        batch_size=2,
        grad_accum=8,
        seed=seed,
        vram_limit_gb=vram_limit_gb,
    )
    final_audit = audit_oplora_interference(model, adapter_name="policy")
    assert final_audit["max_rho_k"] <= 1e-12, f"OPLoRA violation: {final_audit}"

    save_dir = CKPT_DIR / "qwen_grid2d_oplora"
    model.save_pretrained(str(save_dir))
    tok.save_pretrained(str(save_dir))

    # Zero-Forgetting General Suite Audit
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    suites, suite_contam = _load_general_eval_suites(seed=42)
    with folded_oplora_eval(model, "policy"):
        gen_eval = evaluate_general_suite(model, tok, suites, batch_size=16, suppress_z=False)
    vram_eval = check_vram_guard(vram_limit_gb, context="qwen_general_audit")

    base_ref = _load_frozen_base_general("qwen")
    deltas = {k: float(gen_eval[k]["accuracy"]) - base_ref[k] for k in base_ref if k in gen_eval}
    out = {
        "model": QWEN_MODEL_ID,
        "stage": "phase2a_qwen_grid2d_oplora",
        "checkpoint_dir": str(save_dir),
        "oplora_layers": n_attached,
        "oplora_init_audit": init_audit,
        "oplora_final_audit": final_audit,
        "train_stats": tr_stats,
        "encoded_samples": len(encoded),
        "dropped_len": drop_len,
        "corpus_audit": data["audit"],
        "general_eval": gen_eval,
        "base_ref": base_ref,
        "deltas_vs_base": deltas,
        "suite_contam": suite_contam,
        "peak_vram_gb": max(tr_stats["peak_vram_gb"], vram_eval),
    }
    out_path = RESULTS_DIR / "phase2a_qwen_grid2d_oplora.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 2A] Saved {out_path} (peak VRAM {out['peak_vram_gb']:.2f} GB, deltas={deltas})", flush=True)

    del model, tok
    gc.collect()
    clear_cuda_cache()
    return out


def run_stage_gemma(seed: int = 20264, vram_limit_gb: float = 10.0) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    data = build_strict_isolation_corpora(seed=20263)
    all_pairs = data["gemma_denoise_pairs"] + data["replay_pairs"]

    print("[Phase 2B] Loading google/gemma-4-E4B-it (4-bit + CPU-PLE)...", flush=True)
    model, tok = load_gemma4_text_4bit(
        model_id=GEMMA_MODEL_ID,
        gradient_checkpointing=True,
        offload_ple_to_cpu=True,
    )
    lcfg = make_gemma_text_lora_config(r=16, alpha=32, dropout=0.0)
    model = get_peft_model(model, lcfg, adapter_name="policy")
    svd_cache = torch.load(GEMMA_SVD_CACHE, map_location="cpu", weights_only=True)
    n_attached = install_oplora_projections(model, svd_cache, adapter_names=("policy",))
    init_audit = audit_oplora_interference(model, adapter_name="policy")
    print(f"[Phase 2B] OPLoRA attached={n_attached}, init max_rho_k={init_audit['max_rho_k']:.2e}", flush=True)

    encoded, drop_len, drop_rep = _tokenize_sft_pairs(all_pairs, tok, "gemma", max_seq_len=896)
    print(f"[Phase 2B] Encoded={len(encoded)} (drop_len={drop_len}, drop_rep={drop_rep})", flush=True)

    eos_ids = get_gemma4_eos_ids(tok)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0])
    tr_stats = _train_oplora_epoch_loop(
        model,
        encoded,
        pad_id=pad_id,
        model_kind="gemma",
        epochs=2,
        lr=1.5e-4,
        batch_size=2,
        grad_accum=8,
        seed=seed,
        vram_limit_gb=vram_limit_gb,
    )
    final_audit = audit_oplora_interference(model, adapter_name="policy")
    assert final_audit["max_rho_k"] <= 1e-12, f"OPLoRA violation: {final_audit}"

    save_dir = CKPT_DIR / "gemma_denoiser_oplora"
    model.save_pretrained(str(save_dir))
    tok.save_pretrained(str(save_dir))

    # Zero-Forgetting Audit (OPLoRA + Base BBH comparison)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    suites, suite_contam = _load_general_eval_suites(seed=42)
    with folded_oplora_eval(model, "policy"):
        gen_eval = evaluate_general_suite(model, tok, suites, batch_size=8, suppress_z=False)
    vram_eval = check_vram_guard(vram_limit_gb, context="gemma_general_audit")

    base_ref = _load_frozen_base_general("gemma")
    if "bbh" not in base_ref:
        with model.disable_adapter():
            base_all = evaluate_general_suite(model, tok, suites, batch_size=8, suppress_z=False)
        base_ref = {k: float(base_all[k]["accuracy"]) for k in ("mmlu", "arc_challenge", "bbh")}

    deltas = {k: float(gen_eval[k]["accuracy"]) - base_ref[k] for k in base_ref if k in gen_eval}
    out = {
        "model": GEMMA_MODEL_ID,
        "stage": "phase2b_gemma_denoiser_oplora",
        "checkpoint_dir": str(save_dir),
        "oplora_layers": n_attached,
        "oplora_init_audit": init_audit,
        "oplora_final_audit": final_audit,
        "train_stats": tr_stats,
        "encoded_samples": len(encoded),
        "dropped_len": drop_len,
        "corpus_audit": data["audit"],
        "general_eval": gen_eval,
        "base_ref": base_ref,
        "deltas_vs_base": deltas,
        "suite_contam": suite_contam,
        "peak_vram_gb": max(tr_stats["peak_vram_gb"], vram_eval),
    }
    out_path = RESULTS_DIR / "phase2b_gemma_denoiser_oplora.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 2B] Saved {out_path} (peak VRAM {out['peak_vram_gb']:.2f} GB, deltas={deltas})", flush=True)

    del model, tok
    gc.collect()
    clear_cuda_cache()
    return out


def _find_ans_boundary_idx(gen_ids: list[int], tok: Any, eff_len: int) -> int | None:
    """Locate token index where '<ANS>' starts in generated 2D grid sequence."""
    acc = ""
    for idx, tid in enumerate(gen_ids[:eff_len]):
        piece = tok.decode([int(tid)], skip_special_tokens=False)
        acc += piece
        if "<ANS>" in acc:
            return idx
    return None


@torch.no_grad()
def collect_qwen_grid2d_with_hsrm(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    domains: list[str],
    sys_msg: str = SYS_QWEN_GRID2D,
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "grid2d_hsrm",
) -> dict[str, Any]:
    """Run greedy @GRID2D generation while collecting 0-ms hidden states + RichLogprob + 2D syndrome."""
    device = torch.device("cuda")
    tok.padding_side = "left"
    eos_ids = set(get_qwen_eos_ids(tok))
    eos_list = sorted(eos_ids)
    primary_eos = eos_list[0]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)

    n_total = len(examples)
    prompts = [_format_qwen_chat(tok, sys_msg, ex.receiver_query) for ex in examples]
    order = sorted(range(n_total), key=lambda i: (1 if domains[i] == "math500" else 0, len(prompts[i])))

    states_slots: list[torch.Tensor | None] = [None] * n_total
    scalars_slots: list[list[float] | None] = [None] * n_total
    labels_slots: list[int] = [0] * n_total
    records_slots: list[dict[str, Any] | None] = [None] * n_total
    peak_vram = 0.0
    model.eval()

    for b_start in range(0, len(order), batch_size):
        b_idxs = order[b_start : b_start + batch_size]
        max_new = 340 if any(domains[i] == "math500" for i in b_idxs) else 240
        b_prompts = [prompts[i] for i in b_idxs]
        enc = tok(
            b_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        ).to(device)
        prompt_len = int(enc["input_ids"].shape[1])

        rich_lp = RichLogprobCollector(batch_size=len(b_idxs), max_steps=max_new, device=device)
        stop_proc = StopAfterAnsTagProcessor(tok, prompt_len, primary_eos)

        _reset_stale_rope_deltas(model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with ZeroOverheadHSRMCollector(
            model, batch_size=len(b_idxs), max_steps=max_new, layer_indices=DEFAULT_HSRM_LAYERS, device=device
        ) as collector:
            out = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_list,
                logits_processor=LogitsProcessorList([rich_lp, stop_proc]),
                use_cache=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_ms = (time.perf_counter() - t0) * 1000.0

        raw_seqs: list[list[int]] = []
        eff_lens: list[int] = []
        for bi in range(len(b_idxs)):
            seq: list[int] = []
            for tid in out[bi, prompt_len:].tolist():
                seq.append(int(tid))
                if tid in eos_ids:
                    break
            raw_seqs.append(seq)
            eff_lens.append(max(1, len(seq)))
        sum_eff = max(1, sum(eff_lens))

        for bi, orig_i in enumerate(b_idxs):
            ex = examples[orig_i]
            dom = domains[orig_i]
            gen_ids = raw_seqs[bi]
            eff_len = eff_lens[bi]
            raw_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()

            grid, parse_errs = parse_grid_2d(raw_txt)
            if grid is not None:
                syn = compute_syndrome(grid, query=ex.receiver_query, task_type=ex.task_type)
                ans_clean = clean_answer_text(grid.answer)
                n_nodes = len(grid.nodes)
                n_free_h = sum(1 for nd in grid.nodes if nd.state == "FREE_H")
                sym_ok = syn.sympy_ok
                sym_fail = syn.sympy_fail
                det_ok = syn.det_parity_ok
                det_reason = syn.det_parity_reason
                s_nz = syn.s_nonzero_count
                is_zero_syn = syn.is_zero_syndrome
                chk_fail = syn.check_construction_failed
                raw_grid_txt = grid.raw_text
                # Check consistency between last node and <ANS>
                ans_cons = 0.0 if any(vc["kind"] == "GOAL" for vc in syn.violated_checks) else 1.0
            else:
                ans_m = re.findall(r"<ANS>(.*?)</ANS>", raw_txt, flags=re.DOTALL)
                if ans_m:
                    ans_clean = clean_answer_text(ans_m[-1])
                else:
                    ans_m2 = re.findall(r"Answer\s*[:：]\s*([^\n]+)", raw_txt, flags=re.IGNORECASE)
                    ans_clean = clean_answer_text(ans_m2[-1]) if ans_m2 else ""
                n_nodes = 0
                n_free_h = 2
                sym_ok = 0
                sym_fail = 1
                det_ok = False
                det_reason = "grid_parse_fail"
                s_nz = 99
                is_zero_syn = False
                chk_fail = 1
                raw_grid_txt = raw_txt
                ans_cons = 0.0

            ans_tok_idx = _find_ans_boundary_idx(gen_ids, tok, eff_len)
            sentinel_id = -999999
            fake_ids = list(gen_ids)
            if ans_tok_idx is not None:
                fake_ids[ans_tok_idx] = sentinel_id
            st_b = collector.extract_sample_states(
                bi,
                gen_ids=fake_ids,
                id_z_end=sentinel_id,
                eos_ids=eos_ids,
            ).cpu()
            ans_toks = max(0, eff_len - (ans_tok_idx if ans_tok_idx is not None else eff_len))
            z_toks = max(0, eff_len - ans_toks)
            sc_b = extract_scalar_features(
                rich_lp.stats[bi],
                gen_ids=fake_ids,
                id_z_end=sentinel_id,
                eos_ids=eos_ids,
                z_tok_count=z_toks,
                ans_tok_count=ans_toks,
                n_steps=n_nodes,
                sympy_ok=sym_ok,
                sympy_fail=sym_fail,
                answer_consistency=ans_cons,
                has_z_end=(grid is not None),
                has_empty_ans=(not bool(ans_clean)),
                sample_states=st_b,
                n_hyp=n_free_h,
                det_parity_ok=det_ok,
            )
            correct = 1 if (ans_clean and verify_answer(ans_clean, ex.answer, ex.task_type)) else 0
            states_slots[orig_i] = st_b
            scalars_slots[orig_i] = sc_b
            labels_slots[orig_i] = correct
            records_slots[orig_i] = {
                "example_id": ex.example_id,
                "domain": dom,
                "task_type": ex.task_type,
                "query": ex.receiver_query,
                "gold": ex.answer,
                "qwen_raw": raw_txt,
                "qwen_grid_text": raw_grid_txt,
                "grid_parsed": bool(grid is not None),
                "parse_errs": parse_errs,
                "qwen_ans": ans_clean,
                "qwen_correct": bool(correct),
                "qwen_ms": float(batch_ms * (eff_len / sum_eff)),
                "total_gen_tokens": int(eff_len),
                "utf8_bytes": len(raw_grid_txt.encode("utf-8")),
                "n_nodes": int(n_nodes),
                "sympy_ok": int(sym_ok),
                "sympy_fail": int(sym_fail),
                "s_nonzero_count": int(s_nz),
                "is_zero_syndrome": bool(is_zero_syn),
                "check_construction_failed": int(chk_fail),
                "det_parity_ok": bool(det_ok),
                "det_parity_reason": det_reason,
                "scalar_mean_ans_lp": float(sc_b[0]),
            }

        vram_now = check_vram_guard(vram_limit_gb, context=f"{tag}_b{b_start}")
        peak_vram = max(peak_vram, vram_now)
        if ((b_start // batch_size) % 10 == 0) or (b_start + len(b_idxs) >= len(order)):
            done_recs = [r for r in records_slots if r is not None]
            acc_so_far = sum(1 for r in done_recs if r["qwen_correct"]) / max(1, len(done_recs))
            parse_so_far = sum(1 for r in done_recs if r["grid_parsed"]) / max(1, len(done_recs))
            print(
                f"[{tag}] {len(done_recs)}/{n_total} parse={parse_so_far * 100:.1f}% "
                f"acc={acc_so_far * 100:.1f}% vram={vram_now:.2f}GB",
                flush=True,
            )

    return {
        "states": torch.stack([s for s in states_slots if s is not None], dim=0),
        "scalars": torch.tensor([s for s in scalars_slots if s is not None], dtype=torch.float32),
        "labels": torch.tensor(labels_slots, dtype=torch.long),
        "domains": list(domains),
        "records": [r for r in records_slots if r is not None],
        "peak_vram_gb": float(peak_vram),
    }


def score_hsrm_batch(
    ckpt_path: Path,
    states: torch.Tensor,
    scalars: torch.Tensor,
    device: str = "cuda",
) -> list[float]:
    probes, _meta = load_hsrm_ensemble(str(ckpt_path), device=device)
    ens = BatchedHSRMEnsemble.from_probes(probes).to(device)
    ens.eval()
    probs: list[float] = []
    with torch.no_grad():
        for s in range(0, states.shape[0], 64):
            logits = ens(states[s : s + 64].to(device), scalars[s : s + 64].to(device))
            probs.extend(torch.sigmoid(logits).cpu().tolist())
    return [float(p) for p in probs]


def run_stage_hsrm(seed: int = 20263, vram_limit_gb: float = 10.0) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    adapter_dir = CKPT_DIR / "qwen_grid2d_oplora" / "policy"
    if not adapter_dir.exists():
        adapter_dir = CKPT_DIR / "qwen_grid2d_oplora"

    forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    val_suites = forb["val_suites"]
    val_items: list[CommExample] = []
    val_domains: list[str] = []
    for dom in ("gsm8k", "math500", "vr", "task1b_solve"):
        for ex in val_suites[dom]:
            val_items.append(ex)
            val_domains.append(dom)

    train_items, train_audit = build_hsrm_train_pool(n_gsm=180, n_math=180, n_vr=90, seed=414159)
    assert train_audit["train_eval_overlaps"] == 0
    train_domains = [
        "gsm8k" if ex.task_type == "gsm8k" else ("math500" if ex.task_type in ("math_train", "math500") else "vr")
        for ex in train_items
    ]

    raw_cache = CACHE_DIR / "hsrm_v23_raw_rollouts.pt"
    if raw_cache.exists():
        print(f"[Phase 2C] Loading cached rollouts from {raw_cache}...", flush=True)
        cached = torch.load(raw_cache, map_location="cpu", weights_only=False)
        val_out = cached["val_out"]
        tr_out = cached["tr_out"]
        peak_vram = float(cached["peak_vram_gb"])
    else:
        print(f"[Phase 2C] Loading Qwen + {adapter_dir} for 2D HSRM rollouts...", flush=True)
        base_model, tok = load_causal_lm(
            QWEN_MODEL_ID,
            dtype=torch.bfloat16,
            load_in_4bit=True,
            gradient_checkpointing=False,
        )
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), adapter_name="policy")
        vram_load = check_vram_guard(vram_limit_gb, context="phase2c_loaded")

        with folded_oplora_eval(model, "policy"):
            val_out = collect_qwen_grid2d_with_hsrm(
                model, tok, val_items, val_domains, batch_size=8, vram_limit_gb=vram_limit_gb, tag="val190"
            )
            tr_out = collect_qwen_grid2d_with_hsrm(
                model, tok, train_items, train_domains, batch_size=8, vram_limit_gb=vram_limit_gb, tag="hsrm_tr450"
            )

        peak_vram = max(vram_load, val_out["peak_vram_gb"], tr_out["peak_vram_gb"])
        torch.save({"val_out": val_out, "tr_out": tr_out, "peak_vram_gb": peak_vram}, raw_cache)
        del model, base_model, tok
        gc.collect()
        clear_cuda_cache()

    val_parse_rate = sum(1 for r in val_out["records"] if r["grid_parsed"]) / len(val_out["records"])
    val_acc = sum(1 for r in val_out["records"] if r["qwen_correct"]) / len(val_out["records"])
    val_zero_syn = sum(1 for r in val_out["records"] if r["is_zero_syndrome"]) / len(val_out["records"])
    print(
        f"[Phase 2C Val-190 Check] parse={val_parse_rate * 100:.1f}%, "
        f"zero_syndrome={val_zero_syn * 100:.1f}%, qwen_acc={val_acc * 100:.1f}%",
        flush=True,
    )

    res = train_hsrm_5fold_cv(
        tr_out["states"],
        tr_out["scalars"],
        tr_out["labels"],
        tr_out["domains"],
        val_out["states"],
        val_out["scalars"],
        val_out["labels"],
        val_out["domains"],
        mode="full",
        n_folds=5,
        seed=seed,
        device="cuda",
    )

    ckpt_path = CKPT_DIR / "hsrm_grid2d_v23.pt"
    torch.save(
        {
            "mode": "full",
            "hidden_size": int(tr_out["states"].shape[-1]),
            "num_layers": int(tr_out["states"].shape[2]),
            "proj_dim": res.proj_dim,
            "scalar_dim": SCALAR_FEATURE_DIM,
            "layer_indices": list(DEFAULT_HSRM_LAYERS),
            "param_count": res.param_count,
            "mlp_in_dim": int(res.ensemble_state_dicts[0]["mlp.0.weight"].shape[1]),
            "state_dicts": res.ensemble_state_dicts,
        },
        ckpt_path,
    )

    probes, _ = load_hsrm_ensemble(str(ckpt_path), device="cuda")
    latency_ms = benchmark_hsrm_latency_ms(
        probes,
        hidden_size=int(tr_out["states"].shape[-1]),
        num_layers=int(tr_out["states"].shape[2]),
        device="cuda",
    )
    val_probs = score_hsrm_batch(ckpt_path, val_out["states"], val_out["scalars"], device="cuda")
    for rec, p in zip(val_out["records"], val_probs):
        rec["hsrm_prob"] = float(p)

    # Cache Disjoint Val rollouts with HSRM scores for Step 4 calibration
    (CACHE_DIR / "qwen_v23_val_rollouts.json").write_text(
        json.dumps({"records": val_out["records"]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    out = {
        "stage": "phase2c_grid2d_hsrm",
        "checkpoint_path": str(ckpt_path),
        "param_count": int(res.param_count),
        "train_n": len(train_items),
        "val_n": len(val_items),
        "train_eval_overlaps": train_audit["train_eval_overlaps"],
        "val_parse_rate": float(val_parse_rate),
        "val_zero_syndrome_rate": float(val_zero_syn),
        "val_qwen_acc": float(val_acc),
        "cv_oof_auroc": float(res.cv_oof_auroc),
        "val_auroc_overall": float(res.val_auroc_overall),
        "val_auroc_gsm8k": float(res.val_auroc_gsm8k),
        "val_auroc_math500": float(res.val_auroc_math500),
        "val_auroc_vr": float(res.val_auroc_vr),
        "val_ece": float(res.val_ece),
        "latency_ms": float(latency_ms),
        "peak_vram_gb": float(peak_vram),
    }
    out_path = RESULTS_DIR / "phase2c_grid2d_hsrm.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 2C] Saved {out_path} (val_auroc={res.val_auroc_overall:.4f}, lat={latency_ms:.3f}ms)", flush=True)
    clear_cuda_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Lang 2.3.0-alpha Strict-Isolation OPLoRA + 2D HSRM Trainer")
    parser.add_argument("--dry-run", action="store_true", help="Run CPU-only corpus & tokenizer audit.")
    parser.add_argument("--stage", choices=("qwen", "gemma", "hsrm", "all"), default="all")
    parser.add_argument("--seed", type=int, default=20263)
    parser.add_argument("--vram-limit-gb", type=float, default=10.0)
    args = parser.parse_args()

    if args.dry_run:
        _run_dry_run(seed=args.seed)
        return
    if args.stage in ("qwen", "all"):
        run_stage_qwen(seed=args.seed, vram_limit_gb=args.vram_limit_gb)
    if args.stage in ("gemma", "all"):
        run_stage_gemma(seed=args.seed + 1, vram_limit_gb=args.vram_limit_gb)
    if args.stage in ("hsrm", "all"):
        run_stage_hsrm(seed=args.seed, vram_limit_gb=args.vram_limit_gb)


if __name__ == "__main__":
    main()
