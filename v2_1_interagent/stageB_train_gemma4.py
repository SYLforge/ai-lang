"""Stage B: Strict-Isolation Training of `google/gemma-4-E4B-it` as AI-Lang 2.1 Interlingua Agent.

Strict Scientific Guarantees:
  1. Zero `Qwen3.5-4B` Stage 4 outputs/packets/rollouts in Gemma-4 training data
     (`strict_isolation_qwen_stage4_outputs_used == 0`).
  2. Uses standard compressed step cache (`v2_hangul/cache/s25_teacher_compressed_v2.json`) +
     clean procedural Task1B / VR / SyntheticMath + in-domain non-<Z> replay.
  3. Programmatic 0% contamination check against ALL 500 MATH-500, GSM8K test, Task1B test,
     v1_p3_mix, MMLU (200), and ARC-Challenge (200).
  4. Text-only OPLoRA (k=16, 294 layers, max_rho_k < 1e-5) + 24-atom Op(16)xRole(8) + <REG>
     + CPUOffloadPLE keeping peak VRAM <= 11.5 GB on RTX 5080 (16 GB).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from transformers import LogitsProcessorList

from ai_lang.eval.tasks import (
    CommExample,
    build_asymmetric_multihop_dataset,
    build_verifiable_reasoning_dataset,
    load_gsm8k_subset,
)
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_hangul.data import (
    DualTrackStep,
    _problem_sha256,
    build_synthetic_symbolic_math_dataset,
    build_task1b_solve_dataset,
    extract_cot_steps_and_pivots,
    get_frozen_eval_suites,
    load_math_train_deduped,
    verify_answer,
)
from v2_hangul.metrics import compute_efficiency_metrics
from v2_hangul.stage3_compositional_jamo import (
    COMP_ATOM_COUNT,
    NUM_OP_ATOMS,
    NUM_ROLE_ATOMS,
    CompositionalJamoCompressor,
    compute_compositional_vocab_audit,
)
from v2_hangul.stage3_oplora import (
    audit_oplora_interference,
    extract_oplora_svd_cache,
    folded_oplora_eval,
    install_oplora_projections,
)
from v2_hangul.stage4_goldilocks import predict_goldilocks_budget
from v2_hangul.stage4_nonforgetting_audit import _extract_mc_letter, _load_general_eval_suites
from v2_1_interagent.gemma_overlay import (
    GEMMA4_MODEL_ID,
    GEMMA4_OP_BASE,
    GEMMA4_REG,
    GEMMA4_ROLE_BASE,
    GEMMA4_SOFTCAP,
    GEMMA4_Z_END,
    GEMMA4_Z_START,
    GemmaDualTrackEmbedWrapper,
    GemmaDualTrackLMHeadWrapper,
    GemmaSelectiveLoopBreaker,
    compute_gemma_chunked_fp32_dapo_rft_backward,
    compute_gemma_chunked_fp32_logprobs_no_grad,
    compute_gemma_sparse_causal_loss,
    format_gemma4_chat,
    get_gemma4_eos_ids,
    get_gemma_text_model,
    install_gemma_dual_track_overlay,
    load_gemma4_text_4bit,
    make_gemma_text_lora_config,
    save_gemma_ailang_ckpt,
    split_gemma_z_and_answer,
    verify_gemma_reg_equations_sympy,
)
from v2_1_interagent.protocol import GEMMA4_DIALECT, AILangPacketV21, decode_ids_to_packet, packet_bit_and_byte_stats

SYS_GEMMA_SOLVE = (
    "[AI-Lang 2.1 Mode] Autonomous Dual-Track reasoning (<Z> Op/Role atoms + <REG> exact symbolic steps </Z>). "
    "Emit concise <REG> invariants inside <Z>...</Z>, then immediately output 'Answer: <result>'."
)
SYS_GEMMA_VERIFY_REPAIR = (
    "[AI-Lang 2.1 Verify & Repair] Inspect the problem and [Incoming AI-Lang Packet]. "
    "If the discrete <REG> derivation and conclusion are valid, emit concise verification <Z> chk:ok=<ans> </Z> Answer: <ans>. "
    "Otherwise repair the faulty step(s) in <Z>...</Z> and output 'Answer: <fixed>'."
)
SYS_GEMMA_GENERAL = (
    "You are a precise, helpful AI assistant. Follow the user's output format instruction exactly."
)


def build_verify_repair_prompt_ids(tok: Any, query: str, incoming_z_ids: list[int]) -> list[int]:
    """Place incoming `<Z>` packet tokens cleanly inside the Gemma-4 user turn."""
    marker = "__AI_LANG_PKT_SLOT__"
    tmpl = format_gemma4_chat(tok, SYS_GEMMA_VERIFY_REPAIR, f"{query}\n\n[Incoming AI-Lang Packet]\n{marker}")
    pre_str, post_str = tmpl.split(marker, 1)
    pre_ids = tok.encode(pre_str, add_special_tokens=False)
    post_ids = tok.encode(post_str, add_special_tokens=False)
    return pre_ids + [int(t) for t in incoming_z_ids] + post_ids


def _extract_relay_full_steps(ex: CommExample) -> list[DualTrackStep]:
    """Parse ALL nodes (chain + standby distractor) from Task 1B Relay `sender_input`."""
    m = re.search(r"\[(?:Computed Full State|계산된 전체 상태)\]\s*(.+)", ex.sender_input)
    if m:
        line = m.group(1).strip()
        parts = [p.strip() for p in line.split(",") if "=" in p]
        out: list[DualTrackStep] = []
        for p in parts:
            lhs = p.split("=", 1)[0].strip()
            out.append(DualTrackStep(concept_text=f"node {lhs}", exact_pivot=p.replace(" ", "")[:32]))
        if out:
            return out
    return extract_cot_steps_and_pivots(ex, include_check_step=False)


def _encode_random_dialect_z_ids(
    tok: Any,
    steps: list[DualTrackStep],
    rng: random.Random,
    max_reg_tok: int = 44,
) -> list[int]:
    """Synthesize Gemma-encoded `<Z>` packet with UNIFORMLY RANDOMIZED `<Op>/<Role>` IDs.

    Because Gemma never sees Qwen3.5 atoms during Stage B, training with random `<Op_i>/<Role_j>`
    forces the receiver circuit to read `<REG>` invariants agnostic of sender control-atom permutations.
    """
    z_ids = [GEMMA4_Z_START]
    for st in steps:
        z_ids.append(GEMMA4_OP_BASE + rng.randint(0, NUM_OP_ATOMS - 1))
        z_ids.append(GEMMA4_ROLE_BASE + rng.randint(0, NUM_ROLE_ATOMS - 1))
        piv = st.exact_pivot.strip()
        if piv:
            pids = tok.encode(f" {piv}", add_special_tokens=False)[:max_reg_tok]
            if pids:
                z_ids.append(GEMMA4_REG)
                z_ids.extend(int(t) for t in pids)
    z_ids.append(GEMMA4_Z_END)
    return z_ids


def _perturb_num_str(raw: str, rng: random.Random) -> str:
    try:
        v = float(raw)
        is_int = abs(v - round(v)) < 1e-6 and "." not in raw
        delta = rng.choice([1, 2, 3, 4, 5, 10, -1, -2, -3])
        if is_int:
            nv = int(round(v)) + delta
            if nv == int(round(v)):
                nv += 2
            return str(nv)
        nv_f = v + float(delta)
        return f"{nv_f:.2f}".rstrip("0").rstrip(".")
    except ValueError:
        return raw


def _eval_binary(a_str: str, op: str, b_str: str) -> str | None:
    try:
        a = float(a_str)
        b = float(b_str)
        res = a + b if op == "+" else (a - b if op == "-" else a * b)
        if abs(res - round(res)) < 1e-6 and "." not in a_str and "." not in b_str:
            return str(int(round(res)))
        return f"{res:.2f}".rstrip("0").rstrip(".")
    except Exception:
        return None


def synthesize_corrupted_steps(
    clean_steps: list[DualTrackStep],
    gold_answer: str,
    rng: random.Random,
) -> tuple[list[DualTrackStep], str]:
    """Create 5 realistic synthetic reasoning errors without touching any foreign model outputs."""
    steps = [DualTrackStep(s.concept_text, s.exact_pivot) for s in clean_steps]
    if not steps:
        return [DualTrackStep("guess", f"ans={_perturb_num_str(gold_answer, rng)}")], "arith_rhs"

    _bin_re = re.compile(r"(-?\d+(?:\.\d+)?)\s*([+\-*])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)")
    mode_roll = rng.random()
    # 1. Premature truncation (drop last 1 or 2 steps -> stops on partial intermediate)
    if mode_roll < 0.16 and len(steps) >= 3:
        drop = 2 if (len(steps) >= 4 and rng.random() < 0.4) else 1
        return steps[:-drop], "truncate"

    # 2. Wrong final conclusion / unit slip on last step
    if mode_roll < 0.34:
        last = steps[-1].exact_pivot
        nums = list(re.finditer(r"-?\d+(?:\.\d+)?", last))
        if nums:
            m = nums[-1]
            wrong_v = _perturb_num_str(m.group(0), rng)
            new_p = last[: m.start()] + wrong_v + last[m.end() :]
            steps[-1] = DualTrackStep(steps[-1].concept_text, new_p)
            return steps, "wrong_final"

    # 3. Operator/sign flip inside a calculation step (self-consistent wrong op when binary)
    if mode_roll < 0.56:
        op_candidates = [i for i, st in enumerate(steps) if any(op in st.exact_pivot for op in (" + ", " - ", " * ", "+", "-"))]
        if op_candidates:
            idx = rng.choice(op_candidates)
            piv = steps[idx].exact_pivot
            bm = _bin_re.search(piv)
            if bm:
                a_s, op_s, b_s, _ = bm.groups()
                new_op = "-" if op_s == "+" else ("+" if op_s == "-" else "+")
                new_rhs = _eval_binary(a_s, new_op, b_s)
                if new_rhs is not None:
                    new_seg = f"{a_s} {new_op} {b_s} = {new_rhs}" if " " in bm.group(0) else f"{a_s}{new_op}{b_s}={new_rhs}"
                    piv = piv[: bm.start()] + new_seg + piv[bm.end() :]
                    steps[idx] = DualTrackStep(steps[idx].concept_text, piv)
                    return steps, "op_flip"
            if "+" in piv:
                piv = piv.replace("+", "-", 1)
            elif "-" in piv:
                piv = piv.replace("-", "+", 1)
            elif "*" in piv:
                piv = piv.replace("*", "+", 1)
            nums = list(re.finditer(r"-?\d+(?:\.\d+)?", piv))
            if nums:
                m = nums[-1]
                piv = piv[: m.start()] + _perturb_num_str(m.group(0), rng) + piv[m.end() :]
            steps[idx] = DualTrackStep(steps[idx].concept_text, piv)
            return steps, "op_flip"

    # 4. Premise/operand misread in step 0 or 1 (self-consistent wrong premise arithmetic when binary)
    if mode_roll < 0.72:
        idx = min(len(steps) - 1, 0 if rng.random() < 0.6 else 1)
        piv = steps[idx].exact_pivot
        bm = _bin_re.search(piv)
        if bm:
            a_s, op_s, b_s, _ = bm.groups()
            new_b = _perturb_num_str(b_s, rng)
            new_rhs = _eval_binary(a_s, op_s, new_b)
            if new_rhs is not None:
                new_seg = f"{a_s} {op_s} {new_b} = {new_rhs}" if " " in bm.group(0) else f"{a_s}{op_s}{new_b}={new_rhs}"
                piv = piv[: bm.start()] + new_seg + piv[bm.end() :]
                steps[idx] = DualTrackStep(steps[idx].concept_text, piv)
                return steps, "premise_slip"
        nums = list(re.finditer(r"-?\d+(?:\.\d+)?", piv))
        if nums:
            m = nums[0]
            piv = piv[: m.start()] + _perturb_num_str(m.group(0), rng) + piv[m.end() :]
            steps[idx] = DualTrackStep(steps[idx].concept_text, piv)
            return steps, "premise_slip"

    # 5. Arithmetic RHS slip on an intermediate or final step
    cand_indices = [i for i, st in enumerate(steps) if re.search(r"-?\d+(?:\.\d+)?", st.exact_pivot)]
    idx = cand_indices[-1] if cand_indices else (len(steps) - 1)
    if len(cand_indices) >= 2 and rng.random() < 0.5:
        idx = rng.choice(cand_indices[:-1])
    piv = steps[idx].exact_pivot
    nums = list(re.finditer(r"-?\d+(?:\.\d+)?", piv))
    if nums:
        m = nums[-1]
        piv = piv[: m.start()] + _perturb_num_str(m.group(0), rng) + piv[m.end() :]
    else:
        piv = f"{piv} + 1"
    steps[idx] = DualTrackStep(steps[idx].concept_text, piv)
    return steps, "arith_rhs"


@dataclass
class RelayRecvItem:
    example_id: str
    task_type: str
    query: str
    graph_identity: str
    steps: list[DualTrackStep]
    answer: str


@dataclass
class VerifyRepairItem:
    example_id: str
    task_type: str
    query: str
    incoming_steps: list[DualTrackStep]
    clean_steps: list[DualTrackStep]
    answer: str
    is_corrupted: bool
    error_type: str


@dataclass
class DirectReplayItem:
    prompt: str
    target: str


def _norm_dedup(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\\(text|mathrm|left|right)", "", s.lower())).strip()


def assemble_strict_isolation_datasets(
    s25_cache_path: Path,
    seed: int = 101,
) -> dict[str, Any]:
    """Assemble strictly Qwen-isolated Gemma-4 train/RL pools with 0% eval overlap assertion."""
    with open(s25_cache_path, "r", encoding="utf-8") as f:
        s25 = json.load(f)

    eval_suites = get_frozen_eval_suites()
    gen_suites, _ = _load_general_eval_suites(seed=42)

    from datasets import load_dataset

    m500_full = load_dataset("HuggingFaceH4/MATH-500", split="test")
    eval_hashes: set[str] = {_problem_sha256(str(r["problem"])) for r in m500_full}
    for dom in ("task1b_relay", "task1b_solve", "gsm8k", "math500", "v1_p3_mix"):
        for ex in eval_suites[dom]:
            if dom == "task1b_relay":
                eval_hashes.add(_problem_sha256(ex.sender_input))
            else:
                eval_hashes.add(_problem_sha256(ex.receiver_query))
    for gdom in ("mmlu", "arc_challenge"):
        for it in gen_suites[gdom]:
            eval_hashes.add(_problem_sha256(it["raw_q"]))

    # Load all raw candidate train splits (separate seeds from eval + strict procedural dedup!)
    gsm_all = load_gsm8k_subset("train", max_samples=1200, seed=101)
    math_all, math_contam = load_math_train_deduped(max_samples=920, seed=101, max_sol_chars=950)
    assert math_contam["final_overlap_count"] == 0, f"MATH-500 leak: {math_contam}"

    t1b_relay_all = build_asymmetric_multihop_dataset(340, seed=3030, bilingual=True, split_tag="v21_tr_mh")
    t1b_solve_all = build_task1b_solve_dataset(340, seed=3030, bilingual=True, split_tag="v21_tr_mhs")
    vr_raw = build_verifiable_reasoning_dataset(380, seed=3030, split_tag="v21_tr_vr")
    vr_all = [ex for ex in vr_raw if _problem_sha256(ex.receiver_query) not in eval_hashes]
    sym_all = build_synthetic_symbolic_math_dataset(140, seed=3030, split_tag="v21_tr_sym")

    step_map: dict[str, list[DualTrackStep]] = {}
    gsm_cache = s25.get("gsm8k", {})
    gsm_verified: list[CommExample] = []
    for ex in gsm_all:
        rec = gsm_cache.get(ex.example_id)
        if rec and rec.get("verified") and 1 <= len(rec.get("steps", [])) <= 7:
            step_map[ex.example_id] = [DualTrackStep(s["concept_text"], s["exact_pivot"]) for s in rec["steps"]]
            gsm_verified.append(ex)

    math_cache = s25.get("math_train", {})
    math_verified: list[CommExample] = []
    for ex in math_all:
        rec = math_cache.get(ex.example_id)
        if rec and rec.get("verified") and 1 <= len(rec.get("steps", [])) <= 7:
            step_map[ex.example_id] = [DualTrackStep(s["concept_text"], s["exact_pivot"]) for s in rec["steps"]]
            math_verified.append(ex)

    for ex in t1b_solve_all + vr_all + sym_all:
        step_map[ex.example_id] = extract_cot_steps_and_pivots(ex, include_check_step=False)
    for ex in t1b_relay_all:
        step_map[ex.example_id] = _extract_relay_full_steps(ex)

    # Disjoint SFT vs Unseen RL slices
    gsm_sft, gsm_rl = gsm_verified[:900], gsm_verified[900:1010]
    math_sft, math_rl = math_verified[:540], math_verified[540:630]
    t1b_solve_sft, t1b_solve_rl = t1b_solve_all[:220], t1b_solve_all[220:260]
    vr_sft, vr_rl = vr_all[:220], vr_all[220:270]
    sym_sft = sym_all[:110]

    # Standalone Solve SFT pool (~1,520 selected balanced subset for fast crisp SFT)
    rng = random.Random(seed)
    solve_sft_pool = gsm_sft[:620] + math_sft[:400] + t1b_solve_sft[:180] + vr_sft[:180] + sym_sft[:100]
    # Task 1B Relay Sender SFT pool (bilingual 220)
    relay_send_sft_pool = t1b_relay_all[:220]
    # Task 1B Relay Receiver SFT pool (bilingual 220, using randomized Op/Role IDs!)
    relay_recv_pool = [
        RelayRecvItem(
            example_id=ex.example_id,
            task_type="asymmetric_multihop",
            query=ex.receiver_query,
            graph_identity=ex.sender_input,
            steps=step_map[ex.example_id],
            answer=ex.answer,
        )
        for ex in t1b_relay_all[:220]
    ]
    # Add 100 Task 1B Solve Relay items with ZERO ledger text (only final node question!)
    for ex in t1b_solve_sft[:100]:
        q_only = ex.receiver_query.splitlines()[-1].strip()
        relay_recv_pool.append(
            RelayRecvItem(
                example_id=ex.example_id,
                task_type="task1b_solve",
                query=q_only,
                graph_identity=ex.receiver_query,
                steps=step_map[ex.example_id],
                answer=ex.answer,
            )
        )

    # Surgical Verify & Repair SFT pool (760 items: 55% clean-accept, 45% synthetic-corrupted)
    vr_src = gsm_sft[620:900] + gsm_sft[:100] + math_sft[360:540] + math_sft[:40] + vr_sft[:160]
    verify_sft_pool: list[VerifyRepairItem] = []
    for idx_v, ex in enumerate(vr_src):
        c_steps = step_map[ex.example_id]
        is_corr = (idx_v % 20) >= 11  # 11 clean (55%), 9 corrupted (45%)
        if is_corr:
            inc_steps, err_t = synthesize_corrupted_steps(c_steps, ex.answer, rng)
        else:
            inc_steps, err_t = c_steps, "clean"
        verify_sft_pool.append(
            VerifyRepairItem(
                example_id=ex.example_id,
                task_type=ex.task_type,
                query=ex.receiver_query,
                incoming_steps=inc_steps,
                clean_steps=c_steps,
                answer=ex.answer,
                is_corrupted=is_corr,
                error_type=err_t,
            )
        )

    # Unseen RL pool (240 items: 140 solve + 100 Verify & Repair)
    rl_solve_pool = gsm_rl[:60] + math_rl[:50] + vr_rl[:20] + t1b_solve_rl[:15]
    rl_vr_src = gsm_rl[60:110] + math_rl[50:85] + vr_rl[20:40]
    rl_verify_pool: list[VerifyRepairItem] = []
    for idx_r, ex in enumerate(rl_vr_src[:100]):
        c_steps = step_map[ex.example_id]
        is_corr = (idx_r % 2 == 1)
        inc_steps, err_t = synthesize_corrupted_steps(c_steps, ex.answer, rng) if is_corr else (c_steps, "clean")
        rl_verify_pool.append(
            VerifyRepairItem(
                example_id=ex.example_id,
                task_type=ex.task_type,
                query=ex.receiver_query,
                incoming_steps=inc_steps,
                clean_steps=c_steps,
                answer=ex.answer,
                is_corrupted=is_corr,
                error_type=err_t,
            )
        )

    # In-domain non-<Z> Direct Replay (180 items: 0% overlap with MMLU/ARC-C/eval)
    replay_pool: list[DirectReplayItem] = []
    for ex in gsm_sft[:100]:
        try:
            gnum = float(str(ex.answer).replace(",", "").strip())
            is_int = abs(gnum - round(gnum)) < 1e-6
        except ValueError:
            continue
        distractors: list[str] = []
        for off in (1, 2, -1, 3, 5, 10, -2):
            c = gnum + off
            if c != gnum:
                sc = str(int(round(c))) if is_int else f"{c:g}"
                if sc not in distractors:
                    distractors.append(sc)
            if len(distractors) == 3:
                break
        gs = str(int(round(gnum))) if is_int else f"{gnum:g}"
        opts = [gs] + distractors
        rng.shuffle(opts)
        let = chr(65 + opts.index(gs))
        qc = ex.receiver_query.replace("Give only the final numeric answer after 'Answer: '.", "").strip()
        mc = f"Question: {qc}\n" + "\n".join(f"{chr(65+k)}. {o}" for k, o in enumerate(opts)) + "\nAnswer with a single capital letter (A, B, C, or D) only."
        replay_pool.append(DirectReplayItem(prompt=mc, target=let))

    for ex in vr_sft[:80]:
        q = f"{ex.receiver_query}\nRespond concisely and end with 'Answer: <final answer>'."
        rat_line = (ex.rationale or "").strip().splitlines()[0][:120]
        tgt = f"{rat_line}\nAnswer: {ex.answer}" if rat_line else f"Answer: {ex.answer}"
        replay_pool.append(DirectReplayItem(prompt=q, target=tgt))

    # Strict 0% Evaluation Contamination Check
    train_queries = (
        [e.receiver_query for e in (solve_sft_pool + rl_solve_pool)]
        + [e.sender_input for e in relay_send_sft_pool]
        + [it.graph_identity for it in relay_recv_pool]
        + [it.query for it in (verify_sft_pool + rl_verify_pool)]
        + [it.prompt for it in replay_pool]
    )
    train_hashes = {_problem_sha256(q) for q in train_queries}
    overlaps = len(train_hashes & eval_hashes)
    assert overlaps == 0, f"Stage B training set contaminated eval ({overlaps} overlaps)!"

    return {
        "solve_sft": solve_sft_pool,
        "relay_send_sft": relay_send_sft_pool,
        "relay_recv_sft": relay_recv_pool,
        "verify_sft": verify_sft_pool,
        "replay_sft": replay_pool,
        "rl_solve": rl_solve_pool,
        "rl_verify": rl_verify_pool,
        "step_map": step_map,
        "eval_suites": eval_suites,
        "gen_suites": gen_suites,
        "contamination_audit": {
            "strict_isolation_qwen_stage4_outputs_used": 0,
            "math500_checked": len(m500_full),
            "math500_candidate_drops": math_contam["dropped_overlaps"],
            "eval_domains_checked": ["math500_500", "task1b_relay_120", "task1b_solve_120", "gsm8k_100", "v1_p3_mix_60", "mmlu_200", "arc_challenge_200"],
            "total_eval_overlaps": overlaps,
            "zero_contamination": True,
        },
        "pool_counts": {
            "solve_sft": len(solve_sft_pool),
            "relay_send_sft": len(relay_send_sft_pool),
            "relay_recv_sft": len(relay_recv_pool),
            "verify_sft": len(verify_sft_pool),
            "replay_sft": len(replay_pool),
            "rl_solve": len(rl_solve_pool),
            "rl_verify": len(rl_verify_pool),
        },
    }


def _build_gemma_pass1_step_hiddens(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    device: torch.device,
    step_map: dict[str, list[DualTrackStep]],
) -> tuple[list[list[DualTrackStep]], list[torch.Tensor], int]:
    steps_per_ex = [
        step_map.get(ex.example_id) or extract_cot_steps_and_pivots(ex, include_check_step=False)
        for ex in examples
    ]
    ids_batch: list[list[int]] = []
    pos_per_ex: list[list[int]] = []
    tot_tokens = 0
    for ex, steps in zip(examples, steps_per_ex):
        q_txt = ex.sender_input if ex.task_type in ("asymmetric_multihop", "task1b_relay") else ex.receiver_query
        cur_ids = tok.encode(format_gemma4_chat(tok, SYS_GEMMA_SOLVE, q_txt), add_special_tokens=False)[:448]
        pos_list: list[int] = []
        for st in steps:
            seg = tok.encode(f" {st.concept_text}", add_special_tokens=False)[:28]
            if not seg:
                seg = [int(tok.eos_token_id)]
            cur_ids.extend(seg)
            pos_list.append(len(cur_ids) - 1)
        ids_batch.append(cur_ids)
        pos_per_ex.append(pos_list)
        tot_tokens += len(cur_ids)

    max_l = max(len(x) for x in ids_batch)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    inp = torch.full((len(examples), max_l), pad_id, dtype=torch.long, device=device)
    msk = torch.zeros((len(examples), max_l), dtype=torch.long, device=device)
    for bi, seq in enumerate(ids_batch):
        inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        msk[bi, : len(seq)] = 1

    with torch.no_grad():
        lm = get_gemma_text_model(model)
        out = lm(input_ids=inp, attention_mask=msk, use_cache=False)
        last_h = out.last_hidden_state

    h_list = [
        last_h[bi, torch.tensor(pos_l, dtype=torch.long, device=device), :].detach()
        for bi, pos_l in enumerate(pos_per_ex)
    ]
    return steps_per_ex, h_list, tot_tokens


def _snapshot_gemma_to_cpu(
    model: Any,
    emb_wrap: GemmaDualTrackEmbedWrapper,
    head_wrap: GemmaDualTrackLMHeadWrapper,
    compressor: CompositionalJamoCompressor,
) -> dict[str, Any]:
    lora_cpu = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if ".policy." in n and "lora_" in n}
    return {
        "lora": lora_cpu,
        "jamo_embed": emb_wrap.jamo_embed.weight.detach().cpu().clone(),
        "jamo_head": head_wrap.jamo_head.weight.detach().cpu().clone(),
        "compressor": {k: v.detach().cpu().clone() for k, v in compressor.state_dict().items()},
    }


def _restore_gemma_snapshot(
    model: Any,
    emb_wrap: GemmaDualTrackEmbedWrapper,
    head_wrap: GemmaDualTrackLMHeadWrapper,
    compressor: CompositionalJamoCompressor,
    snap: dict[str, Any],
    target_adapter: str = "teacher",
    requires_grad: bool = False,
) -> None:
    lora_cpu: dict[str, torch.Tensor] = snap["lora"]
    marker = f".{target_adapter}."
    for n, p in model.named_parameters():
        if marker in n:
            pol_n = n.replace(marker, ".policy.")
            if pol_n in lora_cpu:
                p.data.copy_(lora_cpu[pol_n].to(device=p.device, dtype=p.dtype))
            p.requires_grad_(requires_grad)


@torch.no_grad()
def evaluate_gemma_standalone(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    domain: str,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate standalone Gemma-4 AI-Lang inference on a frozen domain."""
    model.eval()
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = get_gemma4_eos_ids(tok)

    head_wrap = model.get_output_embeddings()
    saved_dtype = None
    if isinstance(head_wrap, GemmaDualTrackLMHeadWrapper) and head_wrap.jamo_head.weight.dtype != torch.bfloat16:
        saved_dtype = head_wrap.jamo_head.weight.dtype
        head_wrap.jamo_head.to(dtype=torch.bfloat16)

    correct_flags: list[bool] = []
    tok_counts: list[int] = []
    bits_list: list[float] = []
    lats: list[float] = []
    all_ops: set[int] = set()
    all_roles: set[int] = set()

    try:
        with folded_oplora_eval(model, "policy"):
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                max_bud = max(predict_goldilocks_budget(ex.receiver_query, tok)[1] for ex in batch)
                max_bud = min(224 if domain == "math500" else 144, max_bud)
                prompts = [format_gemma4_chat(tok, SYS_GEMMA_SOLVE, ex.receiver_query) for ex in batch]
                enc = tok(
                    prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False
                ).to(device)
                plen = int(enc["input_ids"].shape[1])
                lp = LogitsProcessorList([GemmaSelectiveLoopBreaker(prompt_len=plen, max_reg_tokens=44)])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_bud,
                    do_sample=False,
                    repetition_penalty=1.0,
                    logits_processor=lp,
                    pad_token_id=pad_id,
                    eos_token_id=eos_ids,
                )
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

                for bi, ex in enumerate(batch):
                    oids: list[int] = []
                    for tid in gen[bi, plen:].tolist():
                        if tid in eos_ids or tid == pad_id:
                            break
                        oids.append(int(tid))
                    z_ids, atom_ids, ans_txt = split_gemma_z_and_answer(oids, tok)
                    for a in atom_ids:
                        if GEMMA4_OP_BASE <= a < GEMMA4_ROLE_BASE:
                            all_ops.add(a - GEMMA4_OP_BASE)
                        elif GEMMA4_ROLE_BASE <= a < GEMMA4_ROLE_BASE + NUM_ROLE_ATOMS:
                            all_roles.add(a - GEMMA4_ROLE_BASE)
                    ok = verify_answer(ans_txt, ex.answer, ex.task_type)
                    correct_flags.append(bool(ok))
                    tok_counts.append(len(oids))
                    pkt = decode_ids_to_packet(z_ids, tok, GEMMA4_DIALECT, sender_model=GEMMA4_MODEL_ID)
                    st = packet_bit_and_byte_stats(pkt, z_ids, tok)
                    ans_bits = float(len(ans_txt.encode("utf-8")) * 8)
                    bits_list.append(st["wire_bits"] + ans_bits)
                    lats.append(dt_ms)
    finally:
        if saved_dtype is not None and isinstance(head_wrap, GemmaDualTrackLMHeadWrapper):
            head_wrap.jamo_head.to(dtype=saved_dtype)

    eff = compute_efficiency_metrics(correct_flags, tok_counts, bits_list, lats)
    eff["op_utilization"] = float(len(all_ops)) / float(NUM_OP_ATOMS)
    eff["role_utilization"] = float(len(all_roles)) / float(NUM_ROLE_ATOMS)
    eff["atom_utilization"] = float(len(all_ops) + len(all_roles)) / float(COMP_ATOM_COUNT)
    return eff


@torch.no_grad()
def evaluate_gemma_nonforgetting(
    model: Any,
    tok: Any,
    gen_suites: dict[str, list[dict[str, Any]]],
    batch_size: int = 8,
) -> dict[str, Any]:
    """Compare Base Gemma-4 vs OPLoRA Gemma-4 on MMLU (200) and ARC-Challenge (200)."""
    model.eval()
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = get_gemma4_eos_ids(tok)
    z_block_ids = GEMMA4_DIALECT.all_reserved_ids

    results: dict[str, Any] = {}
    for label in ("base", "ai_lang_direct"):
        dom_res: dict[str, Any] = {}
        ctx = model.disable_adapter() if label == "base" else folded_oplora_eval(model, "policy")
        with ctx:
            for dom in ("mmlu", "arc_challenge"):
                items = gen_suites[dom]
                ok_cnt = 0
                stray_z = 0
                for start in range(0, len(items), batch_size):
                    batch = items[start : start + batch_size]
                    prompts = [format_gemma4_chat(tok, SYS_GEMMA_GENERAL, it["prompt"]) for it in batch]
                    enc = tok(
                        prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False
                    ).to(device)
                    plen = int(enc["input_ids"].shape[1])
                    gen = model.generate(
                        **enc,
                        max_new_tokens=16,
                        do_sample=False,
                        repetition_penalty=1.0,
                        suppress_tokens=z_block_ids,
                        pad_token_id=pad_id,
                        eos_token_id=eos_ids,
                    )
                    for bi, it in enumerate(batch):
                        oids = [int(t) for t in gen[bi, plen:].tolist() if t not in eos_ids and t != pad_id]
                        if any(GEMMA4_DIALECT.is_reserved(t) for t in oids):
                            stray_z += 1
                        txt = tok.decode(oids, skip_special_tokens=True).strip()
                        pred = _extract_mc_letter(txt, it.get("labels"))
                        if pred == str(it["gold"]).strip().upper():
                            ok_cnt += 1
                dom_res[dom] = {
                    "count": len(items),
                    "accuracy": float(ok_cnt) / float(max(1, len(items))),
                    "stray_z_rate": float(stray_z) / float(max(1, len(items))),
                }
        results[label] = dom_res

    deltas = {
        dom: results["ai_lang_direct"][dom]["accuracy"] - results["base"][dom]["accuracy"]
        for dom in ("mmlu", "arc_challenge")
    }
    results["deltas"] = deltas
    results["mean_delta"] = sum(deltas.values()) / 2.0
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B: Strict-Isolation Gemma-4-E4B-it AI-Lang Training")
    parser.add_argument("--svd-cache", type=str, default="v2_1_interagent/cache/gemma4_oplora_uv_k16.pt")
    parser.add_argument("--s25-cache", type=str, default="v2_hangul/cache/s25_teacher_compressed_v2.json")
    parser.add_argument("--ckpt-dir", type=str, default="v2_1_interagent/checkpoints/Gemma4_E4B_AILang_v2_1")
    parser.add_argument("--output", type=str, default="results/v2_1_interagent/stageB_gemma4_ailang.json")
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--rl-group-size", type=int, default=4)
    parser.add_argument("--vram-limit-gb", type=float, default=11.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    data = assemble_strict_isolation_datasets(Path(args.s25_cache), seed=args.seed)
    print(f"[Stage B] Strict-Isolation Pools: {data['pool_counts']}")
    print(f"[Stage B] Contamination Audit: {data['contamination_audit']}")

    # 1. Extract CPU Gram SVD cache for Gemma-4 text decoder (294 layers, k=16)
    svd_cache = extract_oplora_svd_cache(Path(args.svd_cache), model_id=GEMMA4_MODEL_ID, k=16)
    assert int(svd_cache["num_layers"]) == 294, f"Expected 294 text layers, got {svd_cache['num_layers']}"

    # 2. Load 4-bit CPU-PLE Gemma-4 + OPLoRA + Dual-Track overlay
    model, tok = load_gemma4_text_4bit(model_id=GEMMA4_MODEL_ID, gradient_checkpointing=True, offload_ple_to_cpu=True)
    lora_cfg = make_gemma_text_lora_config(r=16, alpha=32, dropout=0.0)
    from peft import get_peft_model

    model = get_peft_model(model, lora_cfg, adapter_name="policy")
    attached = install_oplora_projections(model, svd_cache, adapter_names=("policy",))
    lora_mod_cnt = sum(1 for _, mod in model.named_modules() if hasattr(mod, "lora_A"))
    assert attached == lora_mod_cnt and attached >= 258, f"Expected all {lora_mod_cnt} active LoRA layers covered by OPLoRA, attached={attached}"
    init_oplora = audit_oplora_interference(model, "policy")
    assert init_oplora["max_rho_k"] < 1e-5, f"OPLoRA init check failed: {init_oplora}"

    emb_wrap, head_wrap = install_gemma_dual_track_overlay(model)
    head_wrap.jamo_head.to(dtype=torch.float32)
    dim = int(emb_wrap.weight.shape[1])
    compressor = CompositionalJamoCompressor(hidden_size=dim, bottleneck_dim=128).to(device="cuda", dtype=torch.float32)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    overlay_params = list(emb_wrap.jamo_embed.parameters()) + list(head_wrap.jamo_head.parameters())
    comp_params = list(compressor.parameters())
    all_sft_params = comp_params + overlay_params + lora_params

    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    turn_end_tok = "<turn|>"
    peak_vram = check_vram_guard(args.vram_limit_gb, "stageB_init")
    print(f"[Stage B] Init VRAM={peak_vram:.2f} GB | Active params={sum(p.numel() for p in all_sft_params):,}")

    # Build unified SFT schedule descriptors: ("solve", ex), ("relay_send", ex), ("relay_recv", item), ("verify", item)
    sft_items: list[tuple[str, Any]] = []
    for ex in data["solve_sft"]:
        sft_items.append(("solve", ex))
    for ex in data["relay_send_sft"]:
        sft_items.append(("relay_send", ex))
    for it in data["relay_recv_sft"]:
        sft_items.append(("relay_recv", it))
    for it in data["verify_sft"]:
        sft_items.append(("verify", it))

    replay_pool: list[DirectReplayItem] = data["replay_sft"]
    step_map: dict[str, list[DualTrackStep]] = data["step_map"]

    batch_size = 2
    grad_accum = 8
    total_micro_per_ep = (len(sft_items) + batch_size - 1) // batch_size + max(1, len(sft_items) // (batch_size * 12))
    est_opt_steps = max(1, args.sft_epochs * (total_micro_per_ep // grad_accum))
    warmup_s = max(1, int(0.05 * est_opt_steps))

    def _lr_lam(step: int) -> float:
        if step < warmup_s:
            return float(step + 1) / float(warmup_s)
        prog = min(1.0, max(0.0, float(step - warmup_s) / float(max(1, est_opt_steps - warmup_s))))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    opt_sft = bnb.optim.AdamW8bit(
        [
            {"params": comp_params, "lr": 1.0e-3},
            {"params": overlay_params, "lr": 8.0e-4},
            {"params": lora_params, "lr": 1.6e-4},
        ],
        weight_decay=0.01,
    )
    sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, lr_lambda=_lr_lam)
    rng_tr = random.Random(args.seed + 7)
    tot_train_tokens = 0

    def _step_fsq_examples(exs: list[CommExample], is_relay_send: bool = False) -> None:
        nonlocal tot_train_tokens
        steps_per_ex, h_list, p1_tok = _build_gemma_pass1_step_hiddens(model, tok, exs, device, step_map)
        tot_train_tokens += p1_tok
        flat_h = torch.cat(h_list, dim=0)
        comp_out = compressor(flat_h, emb_wrap.jamo_code_table())
        type_tgts = torch.tensor(
            [1 if st.exact_pivot.strip() else 0 for steps in steps_per_ex for st in steps],
            dtype=torch.long,
            device=device,
        )
        gate_loss = F.cross_entropy(comp_out.type_logits, type_tgts)

        e_z_start = emb_wrap.structural_embed(GEMMA4_Z_START).unsqueeze(0)
        e_z_end = emb_wrap.structural_embed(GEMMA4_Z_END).unsqueeze(0)
        e_reg = emb_wrap.structural_embed(GEMMA4_REG).unsqueeze(0)

        p2_embs, p2_ids, p2_lbls, p3_ids, p3_lbls = [], [], [], [], []
        offset = 0
        for ex, steps in zip(exs, steps_per_ex):
            n_s = len(steps)
            ste_op = comp_out.ste_op_embeds[offset : offset + n_s]
            ste_rl = comp_out.ste_role_embeds[offset : offset + n_s]
            op_ids = (GEMMA4_OP_BASE + comp_out.op_indices[offset : offset + n_s]).detach().tolist()
            rl_ids = (GEMMA4_ROLE_BASE + comp_out.role_indices[offset : offset + n_s]).detach().tolist()
            offset += n_s

            q_txt = ex.sender_input if is_relay_send else ex.receiver_query
            x_ids = tok.encode(format_gemma4_chat(tok, SYS_GEMMA_SOLVE, q_txt), add_special_tokens=False)[:448]
            if is_relay_send:
                node_str = ", ".join(st.exact_pivot for st in steps if st.exact_pivot)
                y_str = f"Answer: {node_str}{turn_end_tok}"
            else:
                y_str = f"Answer: {ex.answer}{turn_end_tok}"
            y_ids = tok.encode(y_str, add_special_tokens=False)[:192]

            z_parts: list[torch.Tensor] = [e_z_start]
            z_seq: list[int] = [GEMMA4_Z_START]
            for si, st in enumerate(steps):
                z_parts.append(ste_op[si : si + 1])
                z_parts.append(ste_rl[si : si + 1])
                z_seq.append(int(op_ids[si]))
                z_seq.append(int(rl_ids[si]))
                if st.exact_pivot.strip():
                    piv_ids = tok.encode(f" {st.exact_pivot.strip()}", add_special_tokens=False)[:44]
                    if piv_ids:
                        z_parts.append(e_reg)
                        z_parts.append(emb_wrap(torch.tensor(piv_ids, dtype=torch.long, device=device)))
                        z_seq.append(GEMMA4_REG)
                        z_seq.extend(piv_ids)
            z_parts.append(e_z_end)
            z_seq.append(GEMMA4_Z_END)

            e_x = emb_wrap(torch.tensor(x_ids, dtype=torch.long, device=device))
            e_y = emb_wrap(torch.tensor(y_ids, dtype=torch.long, device=device))
            p2_embs.append(torch.cat([e_x] + z_parts + [e_y], dim=0))
            full_seq = x_ids + z_seq + y_ids
            p2_ids.append(full_seq)
            p2_lbls.append([-100] * (len(x_ids) + len(z_seq)) + y_ids)

            p3_ids.append(full_seq)
            p3_lbls.append([-100] * len(x_ids) + z_seq + y_ids)
            tot_train_tokens += 2 * len(full_seq)

        # Pass 2: STE backprop into compressor & jamo_embed (with mandatory per_layer_inputs from p2_ids!)
        max_l2 = max(e.shape[0] for e in p2_embs)
        d_emb, dt_emb = p2_embs[0].shape[1], p2_embs[0].dtype
        pad_e = emb_wrap(torch.tensor([[pad_id]], dtype=torch.long, device=device))[0, 0]
        b_emb = pad_e.view(1, 1, d_emb).expand(len(exs), max_l2, d_emb).clone()
        b_id2 = torch.full((len(exs), max_l2), pad_id, dtype=torch.long, device=device)
        b_msk = torch.zeros((len(exs), max_l2), dtype=torch.long, device=device)
        b_lbl = torch.full((len(exs), max_l2), -100, dtype=torch.long, device=device)
        for bi, (e_s, i_s, l_s) in enumerate(zip(p2_embs, p2_ids, p2_lbls)):
            ln = e_s.shape[0]
            b_emb[bi, :ln] = e_s.to(dtype=dt_emb)
            b_id2[bi, :ln] = torch.tensor(i_s, dtype=torch.long, device=device)
            b_msk[bi, :ln] = 1
            b_lbl[bi, :ln] = torch.tensor(l_s, dtype=torch.long, device=device)

        ce2 = compute_gemma_sparse_causal_loss(
            model, emb_wrap, head_wrap, b_msk, b_lbl, input_ids=b_id2, inputs_embeds=b_emb
        )
        ((ce2 + 0.5 * comp_out.sigreg_loss + 0.3 * gate_loss) / float(grad_accum)).backward()

        # Pass 3: Direct CE on <Z> + Answer
        max_l3 = max(len(x) for x in p3_ids)
        b_ids = torch.full((len(exs), max_l3), pad_id, dtype=torch.long, device=device)
        b_msk3 = torch.zeros((len(exs), max_l3), dtype=torch.long, device=device)
        b_lbl3 = torch.full((len(exs), max_l3), -100, dtype=torch.long, device=device)
        for bi, (s, l) in enumerate(zip(p3_ids, p3_lbls)):
            b_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            b_msk3[bi, : len(s)] = 1
            b_lbl3[bi, : len(s)] = torch.tensor(l, dtype=torch.long, device=device)
        ce3 = compute_gemma_sparse_causal_loss(model, emb_wrap, head_wrap, b_msk3, b_lbl3, input_ids=b_ids)
        (ce3 / float(grad_accum)).backward()

    def _step_ce_sequences(seqs: list[tuple[list[int], list[int]]]) -> None:
        nonlocal tot_train_tokens
        max_l = max(len(x) for x, _ in seqs)
        b_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
        b_msk = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        b_lbl = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
        for bi, (s, l) in enumerate(seqs):
            tot_train_tokens += len(s)
            b_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            b_msk[bi, : len(s)] = 1
            b_lbl[bi, : len(s)] = torch.tensor(l, dtype=torch.long, device=device)
        ce = compute_gemma_sparse_causal_loss(model, emb_wrap, head_wrap, b_msk, b_lbl, input_ids=b_ids)
        (ce / float(grad_accum)).backward()

    def _run_mixed_microbatch(kind: str, objs: list[Any]) -> None:
        if kind == "solve":
            _step_fsq_examples(objs, is_relay_send=False)
        elif kind == "relay_send":
            _step_fsq_examples(objs, is_relay_send=True)
        elif kind == "relay_recv":
            seqs: list[tuple[list[int], list[int]]] = []
            for it in objs:
                x_ids = tok.encode(format_gemma4_chat(tok, SYS_GEMMA_SOLVE, it.query), add_special_tokens=False)[:256]
                z_rand = _encode_random_dialect_z_ids(tok, it.steps, rng_tr)[:220]
                y_ids = tok.encode(f"Answer: {it.answer}{turn_end_tok}", add_special_tokens=False)[:48]
                full = x_ids + z_rand + y_ids
                lbl = [-100] * (len(x_ids) + len(z_rand)) + y_ids
                seqs.append((full, lbl))
            _step_ce_sequences(seqs)
        elif kind == "verify":
            seqs_v: list[tuple[list[int], list[int]]] = []
            for it in objs:
                z_inc = _encode_random_dialect_z_ids(tok, it.incoming_steps, rng_tr)[:260]
                p_ids = build_verify_repair_prompt_ids(tok, it.query, z_inc)[:640]
                if not it.is_corrupted:
                    ans_s = str(it.answer).strip()[:28]
                    tgt_ids = (
                        [GEMMA4_Z_START, GEMMA4_OP_BASE + 15, GEMMA4_ROLE_BASE + 7, GEMMA4_REG]
                        + tok.encode(f" chk:ok={ans_s}", add_special_tokens=False)[:24]
                        + [GEMMA4_Z_END]
                        + tok.encode(f" Answer: {it.answer}{turn_end_tok}", add_special_tokens=False)[:48]
                    )
                else:
                    tgt_ids = [GEMMA4_Z_START]
                    for si, st in enumerate(it.clean_steps[:6]):
                        tgt_ids.extend(
                            [
                                GEMMA4_OP_BASE + (si % NUM_OP_ATOMS),
                                GEMMA4_ROLE_BASE + 7,
                                GEMMA4_REG,
                            ]
                            + tok.encode(f" {st.exact_pivot.strip()}", add_special_tokens=False)[:40]
                        )
                    tgt_ids.append(GEMMA4_Z_END)
                    tgt_ids.extend(tok.encode(f" Answer: {it.answer}{turn_end_tok}", add_special_tokens=False)[:48])
                full = p_ids + tgt_ids
                lbl = [-100] * len(p_ids) + tgt_ids
                seqs_v.append((full, lbl))
            _step_ce_sequences(seqs_v)
        else:
            raise ValueError(f"Unknown SFT kind: {kind}")

    print(f"\n=== [Stage B SFT] Training Gemma-4-E4B-it ({len(sft_items)} items x {args.sft_epochs} epochs) ===")
    t_sft0 = time.perf_counter()
    for ep in range(args.sft_epochs):
        model.train()
        compressor.train()
        # Group into homogeneous micro-batches of size 2 for clean batching without type mismatches
        by_kind: dict[str, list[Any]] = {}
        for k, obj in sft_items:
            by_kind.setdefault(k, []).append(obj)
        batches: list[tuple[str, list[Any]]] = []
        for k, lst in by_kind.items():
            rng_tr.shuffle(lst)
            for s in range(0, len(lst), batch_size):
                batches.append((k, lst[s : s + batch_size]))
        rng_tr.shuffle(batches)

        rep_perm = list(range(len(replay_pool)))
        rng_tr.shuffle(rep_perm)
        rep_cur = 0
        opt_sft.zero_grad(set_to_none=True)
        step_cnt = 0

        for bi, (kind, objs) in enumerate(batches):
            _run_mixed_microbatch(kind, objs)
            step_cnt += 1
            if bi % 12 == 0 and replay_pool:
                r_objs = [replay_pool[rep_perm[(rep_cur + j) % len(rep_perm)]] for j in range(batch_size)]
                rep_cur += len(r_objs)
                r_seqs = []
                for rex in r_objs:
                    px = tok.encode(format_gemma4_chat(tok, SYS_GEMMA_GENERAL, rex.prompt), add_special_tokens=False)[:384]
                    py = tok.encode(f"{rex.target}{turn_end_tok}", add_special_tokens=False)[:192]
                    r_seqs.append((px + py, [-100] * len(px) + py))
                _step_ce_sequences(r_seqs)
                step_cnt += 1

            if step_cnt % grad_accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(all_sft_params, 1.0)
                opt_sft.step()
                sched_sft.step()
                opt_sft.zero_grad(set_to_none=True)

            if (bi + 1) % 150 == 0:
                cur_v = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3))
                print(
                    f"    [SFT Ep {ep+1}] batch {bi+1}/{len(batches)} | "
                    f"elapsed={(time.perf_counter()-t_sft0)/60:.1f}m | peak_VRAM={cur_v:.2f}GB",
                    flush=True,
                )

        clear_cuda_cache()
        vram_ep = check_vram_guard(args.vram_limit_gb, f"stageB_sft_ep{ep}")
        peak_vram = max(peak_vram, vram_ep)
        print(f"  [SFT Epoch {ep+1}/{args.sft_epochs}] elapsed={(time.perf_counter()-t_sft0)/60:.1f}m | VRAM={vram_ep:.2f} GB", flush=True)

    sft_ckpt = Path(f"{args.ckpt_dir}_sft")
    save_gemma_ailang_ckpt(sft_ckpt, model, emb_wrap, head_wrap, compressor, extra_meta={"stage": "sft"})

    # 3. 1-Round Chunked FP32 DAPO + RFT RL Refinement (unseen train slice: Solve + Verify & Repair)
    print(f"\n=== [Stage B RL] 1-Round Chunked FP32 DAPO+RFT (solve={len(data['rl_solve'])}, vr={len(data['rl_verify'])}, G={args.rl_group_size}) ===")
    model.add_adapter("teacher", lora_cfg)
    install_oplora_projections(model, svd_cache, adapter_names=("teacher",))
    snap_sft = _snapshot_gemma_to_cpu(model, emb_wrap, head_wrap, compressor)
    _restore_gemma_snapshot(model, emb_wrap, head_wrap, compressor, snap_sft, target_adapter="teacher", requires_grad=False)

    rl_params = lora_params + overlay_params
    opt_rl = bnb.optim.AdamW8bit(rl_params, lr=6.0e-6, weight_decay=0.01)
    eos_ids = get_gemma4_eos_ids(tok)
    g_size = int(args.rl_group_size)

    rl_tasks: list[tuple[str, Any]] = [("solve", ex) for ex in data["rl_solve"]] + [("verify", it) for it in data["rl_verify"]]
    rng_tr.shuffle(rl_tasks)
    dapo_skipped = 0
    rft_applied = 0
    rl_accs: list[float] = []

    for mb_s in range(0, len(rl_tasks), 4):
        mb = rl_tasks[mb_s : mb_s + 4]
        rollouts: list[dict[str, Any]] = []

        for t_kind, obj in mb:
            if t_kind == "solve":
                p_txt = format_gemma4_chat(tok, SYS_GEMMA_SOLVE, obj.receiver_query)
                p_ids = tok.encode(p_txt, add_special_tokens=False)[:448]
                max_bud = min(176, predict_goldilocks_budget(obj.receiver_query, tok)[1])
                gold_ans = obj.answer
                t_type = obj.task_type
                is_vr = False
                is_corr = False
            else:
                z_inc = _encode_random_dialect_z_ids(tok, obj.incoming_steps, rng_tr)[:260]
                p_ids = build_verify_repair_prompt_ids(tok, obj.query, z_inc)[:640]
                max_bud = 144 if obj.is_corrupted else 96
                gold_ans = obj.answer
                t_type = obj.task_type
                is_vr = True
                is_corr = obj.is_corrupted

            trim_p = len(p_ids)
            inp_p = torch.tensor([p_ids], dtype=torch.long, device=device).repeat(g_size, 1)
            msk_p = torch.ones_like(inp_p)
            lp = LogitsProcessorList([GemmaSelectiveLoopBreaker(prompt_len=trim_p, max_reg_tokens=44)])

            model.set_adapter("policy")
            model.eval()
            with torch.no_grad(), folded_oplora_eval(model, "policy"):
                gen = model.generate(
                    input_ids=inp_p,
                    attention_mask=msk_p,
                    max_new_tokens=max_bud,
                    do_sample=True,
                    temperature=0.80,
                    top_p=0.95,
                    logits_processor=lp,
                    pad_token_id=pad_id,
                    eos_token_id=eos_ids,
                )

            g_seqs: list[list[int]] = []
            tot_r: list[float] = []
            acc_eff_k: list[float] = []
            spans_k: list[list[tuple[int, int]]] = []
            for g in range(g_size):
                g_ids: list[int] = []
                for tid in gen[g, trim_p:].tolist():
                    g_ids.append(int(tid))
                    if tid in eos_ids:
                        break
                if not g_ids:
                    g_ids = [eos_ids[-1]]
                z_ids, _, ans_txt = split_gemma_z_and_answer(g_ids, tok)
                is_ok = 1.0 if verify_answer(ans_txt, gold_ans, t_type) else 0.0
                has_valid_z = (GEMMA4_Z_START in z_ids) and (GEMMA4_Z_END in z_ids)
                is_ok_eff = is_ok if (is_vr or (len(z_ids) >= 6 and GEMMA4_REG in z_ids and has_valid_z)) else 0.0

                s_res = verify_gemma_reg_equations_sympy(g_ids, tok, dialect=GEMMA4_DIALECT, timeout_s=0.08)
                sym_b = s_res.r_sym if has_valid_z else 0.0
                len_pen = 0.05 * max(0.0, float(len(g_ids)) / float(max(1, max_bud)) - 0.75)

                if is_vr and not is_corr:
                    concise_b = 0.15 if (is_ok_eff > 0.5 and len(g_ids) <= 24) else 0.0
                    rew = is_ok_eff * (1.0 - len_pen) + concise_b - (0.25 if is_ok_eff < 0.5 else 0.0)
                elif is_vr and is_corr:
                    rew = is_ok_eff * (1.0 - len_pen) + sym_b + (0.15 if is_ok_eff > 0.5 else 0.0)
                else:
                    rew = is_ok_eff * (1.0 - len_pen) + sym_b

                g_seqs.append(g_ids)
                tot_r.append(rew)
                acc_eff_k.append(is_ok_eff)
                spans_k.append(s_res.verified_token_spans)
                rl_accs.append(is_ok)

            if max(acc_eff_k) < 0.5:
                dapo_skipped += 1
                continue

            max_g = max(1, max(len(gs) for gs in g_seqs))
            seq_full = torch.full((g_size, trim_p + max_g), pad_id, dtype=torch.long, device=device)
            tok_mask = torch.zeros((g_size, max_g), dtype=torch.float32, device=device)
            ver_mask = torch.zeros((g_size, max_g), dtype=torch.float32, device=device)
            for g, (gs, sp_l) in enumerate(zip(g_seqs, spans_k)):
                seq_full[g, :trim_p] = torch.tensor(p_ids, dtype=torch.long, device=device)
                seq_full[g, trim_p : trim_p + len(gs)] = torch.tensor(gs, dtype=torch.long, device=device)
                tok_mask[g, : len(gs)] = 1.0
                for s_i, e_i in sp_l:
                    ver_mask[g, s_i : min(e_i, len(gs))] = 1.0

            model.set_adapter("teacher")
            ref_lp, _ = compute_gemma_chunked_fp32_logprobs_no_grad(model, head_wrap, seq_full, trim_p, max_g, chunk_size=12)
            model.set_adapter("policy")
            old_lp, _ = compute_gemma_chunked_fp32_logprobs_no_grad(model, head_wrap, seq_full, trim_p, max_g, chunk_size=12)
            rollouts.append(
                {
                    "seq_full": seq_full,
                    "tok_mask": tok_mask,
                    "ver_mask": ver_mask,
                    "ref_lp": ref_lp.detach(),
                    "old_lp": old_lp.detach(),
                    "rewards": torch.tensor(tot_r, dtype=torch.float32, device=device),
                    "acc_rewards": torch.tensor(acc_eff_k, dtype=torch.float32, device=device),
                    "trim_p": trim_p,
                    "max_g": max_g,
                }
            )

        if not rollouts:
            continue

        opt_rl.zero_grad(set_to_none=True)
        model.set_adapter("policy")
        for n, p in model.named_parameters():
            if ".policy." in n:
                p.requires_grad_(True)
            elif ".teacher." in n:
                p.requires_grad_(False)
        for p in overlay_params:
            p.requires_grad_(True)
        model.train()

        used_bwd = False
        for rec in rollouts:
            st_rl = compute_gemma_chunked_fp32_dapo_rft_backward(
                model=model,
                head_wrap=head_wrap,
                full_ids=rec["seq_full"],
                prompt_len=rec["trim_p"],
                gen_len=rec["max_g"],
                old_lp=rec["old_lp"],
                ref_lp=rec["ref_lp"],
                rewards=rec["rewards"],
                acc_rewards=rec["acc_rewards"],
                tok_mask=rec["tok_mask"],
                verified_step_mask=rec["ver_mask"],
                chunk_size=12,
                loss_scale=float(len(rollouts)),
                kl_beta=0.025,
                dapo_filter=True,
                rft_anchor_weight=0.25,
                softcap=GEMMA4_SOFTCAP,
            )
            if st_rl.get("dapo_skipped", 0.0) < 0.5:
                used_bwd = True
            rft_applied += int(st_rl.get("rft_applied", 0.0))

        if used_bwd:
            torch.nn.utils.clip_grad_norm_(rl_params, 1.0)
            opt_rl.step()

        if ((mb_s // 4) + 1) % 16 == 0:
            cur_acc = sum(rl_accs) / float(max(1, len(rl_accs)))
            cur_v = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3))
            print(
                f"    [RL Group {min(len(rl_tasks), mb_s + 4)}/{len(rl_tasks)}] "
                f"rollout_acc={cur_acc:.3f} skip={dapo_skipped} rft={rft_applied} | VRAM={cur_v:.2f}GB",
                flush=True,
            )

    clear_cuda_cache()
    vram_rl = check_vram_guard(args.vram_limit_gb, "stageB_rl_end")
    peak_vram = max(peak_vram, vram_rl)

    # Remove teacher adapter before clean final save & evaluation
    model.set_adapter("policy")
    model.delete_adapter("teacher")
    clear_cuda_cache()

    final_oplora = audit_oplora_interference(model, "policy")
    assert final_oplora["max_rho_k"] < 1e-5, f"OPLoRA orthogonality violated: {final_oplora}"
    print(f"[Stage B] OPLoRA Final Audit PASS: max_rho_k={final_oplora['max_rho_k']:.2e}")

    save_gemma_ailang_ckpt(
        Path(args.ckpt_dir),
        model,
        emb_wrap,
        head_wrap,
        compressor,
        extra_meta={"stage": "final", "oplora_final_audit": final_oplora, "contamination_audit": data["contamination_audit"]},
    )

    # 4. Evaluate Standalone Gemma-4 AI-Lang & Non-Forgetting
    eval_suites = data["eval_suites"]
    standalone_res: dict[str, Any] = {}
    for dom in ("task1b_solve", "gsm8k", "math500", "v1_p3_mix"):
        res_d = evaluate_gemma_standalone(model, tok, eval_suites[dom], domain=dom, batch_size=8)
        standalone_res[dom] = res_d
        print(
            f"[Stage B Eval Standalone][{dom}] acc={res_d['accuracy']:.3f} | "
            f"tok={res_d['tokens_per_sample']:.1f} | lat={res_d['wall_clock_ms']:.1f}ms | "
            f"op_util={res_d['op_utilization']:.2f} role_util={res_d['role_utilization']:.2f}",
            flush=True,
        )

    nonforgetting_res = evaluate_gemma_nonforgetting(model, tok, data["gen_suites"], batch_size=8)
    print(
        f"[Stage B Non-Forgetting] MMLU base={nonforgetting_res['base']['mmlu']['accuracy']:.3f} -> "
        f"AI-Lang={nonforgetting_res['ai_lang_direct']['mmlu']['accuracy']:.3f} | "
        f"ARC-C base={nonforgetting_res['base']['arc_challenge']['accuracy']:.3f} -> "
        f"AI-Lang={nonforgetting_res['ai_lang_direct']['arc_challenge']['accuracy']:.3f}",
        flush=True,
    )

    vram_eval = check_vram_guard(12.0, "stageB_eval")
    peak_vram = max(peak_vram, vram_eval)

    report = {
        "model": GEMMA4_MODEL_ID,
        "training_mode": "Strict-Isolation OPLoRA (k=16) + Compositional Op(16)xRole(8) + <REG> + CPUOffloadPLE",
        "checkpoint_dir": str(args.ckpt_dir),
        "strict_isolation_qwen_stage4_outputs_used": 0,
        "contamination_audit": data["contamination_audit"],
        "pool_counts": data["pool_counts"],
        "oplora_layers_attached": attached,
        "oplora_init_audit": init_oplora,
        "oplora_final_audit": final_oplora,
        "rl_stats": {
            "prompts": len(rl_tasks),
            "group_size": g_size,
            "rollout_accuracy": sum(rl_accs) / float(max(1, len(rl_accs))),
            "dapo_skipped": dapo_skipped,
            "rft_applied": rft_applied,
        },
        "total_train_tokens": tot_train_tokens,
        "peak_vram_gb": peak_vram,
        "standalone_domains": standalone_res,
        "nonforgetting_audit": nonforgetting_res,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[Stage B] Saved {out_path} (Peak VRAM={peak_vram:.2f} GB)")


if __name__ == "__main__":
    main()
