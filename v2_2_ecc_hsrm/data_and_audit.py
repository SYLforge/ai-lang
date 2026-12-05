"""Zero-leakage dataset builders and SVAMP OOD loader for AI-Lang 2.2."""

from __future__ import annotations

import random
import re
from typing import Any

from datasets import load_dataset

from ai_lang.eval.tasks import CommExample, build_verifiable_reasoning_dataset
from v2_1_interagent.v2_1_1_gate_and_arb import build_disjoint_calibration_split
from v2_hangul.data import (
    _extract_balanced_boxed,
    _normalize_problem_for_dedup,
    _problem_sha256,
    get_frozen_eval_suites,
)
from v2_hangul.stage4_nonforgetting_audit import _load_general_eval_suites


def _prefix_core(text: str, length: int = 80) -> str:
    norm = _normalize_problem_for_dedup(text)
    return norm[:length] if len(norm) >= length else norm


def _svamp_query(row: dict[str, Any]) -> str:
    body = str(row.get("Body", "")).strip()
    question = str(row.get("Question", "")).strip()
    if body and not body.endswith((".", "!", "?")):
        body = f"{body}."
    if body and question:
        return f"{body} {question}"
    return str(row.get("question_concat", "")).strip()


def _normalize_svamp_answer(raw: Any) -> str:
    s = str(raw).strip()
    try:
        val = float(s)
        if val.is_integer():
            return str(int(val))
    except Exception:
        pass
    return s


def load_svamp_ood_eval(max_samples: int = 100, seed: int = 42) -> list[CommExample]:
    """Load unseen ChilleD/SVAMP split='test' deterministically for OOD evaluation."""
    ds = list(load_dataset("ChilleD/SVAMP", split="test"))
    rng = random.Random(seed)
    rng.shuffle(ds)

    items: list[CommExample] = []
    seen_shas: set[str] = set()
    for row in ds:
        query = _svamp_query(row)
        sha = _problem_sha256(query)
        if not query or sha in seen_shas:
            continue
        seen_shas.add(sha)
        ans = _normalize_svamp_answer(row.get("Answer", ""))
        row_id = str(row.get("ID", len(items)))
        items.append(
            CommExample(
                example_id=f"svamp_ood_{len(items):03d}_{row_id}",
                task_type="svamp_ood",
                lang="en",
                sender_input=query,
                receiver_query=query,
                answer=ans,
                rationale=str(row.get("Equation", "")).strip(),
                difficulty=1,
            )
        )
        if len(items) >= max_samples:
            break
    if len(items) < max_samples:
        raise RuntimeError(f"Expected {max_samples} SVAMP OOD items, got {len(items)}")
    return items


def _register_text(
    text: str,
    shas: set[str],
    norms: set[str],
    prefixes: set[str],
    bucket: set[str] | None = None,
) -> None:
    norm = _normalize_problem_for_dedup(text)
    if not norm:
        return
    sha = _problem_sha256(text)
    shas.add(sha)
    norms.add(norm)
    if len(norm) >= 80:
        prefixes.add(norm[:80])
    if bucket is not None:
        bucket.add(sha)


def build_all_forbidden_eval_hashes(
    val_seed: int = 20261,
    svamp_seed: int = 42,
    svamp_samples: int = 100,
) -> dict[str, Any]:
    """Build strict forbidden hash sets across frozen test, MATH-500, SVAMP, MMLU/ARC, and Disjoint Val."""
    all_shas: set[str] = set()
    all_norms: set[str] = set()
    all_prefixes: set[str] = set()

    test_shas: set[str] = set()
    val_shas: set[str] = set()
    svamp_shas: set[str] = set()

    # 1. Frozen 2.0/2.1.1 eval suites (6 domains)
    frozen = get_frozen_eval_suites()
    frozen_count = 0
    for dom, items in frozen.items():
        for ex in items:
            frozen_count += 1
            _register_text(ex.receiver_query, all_shas, all_norms, all_prefixes, test_shas)
            _register_text(ex.sender_input, all_shas, all_norms, all_prefixes, test_shas)

    # 2. Full HuggingFaceH4/MATH-500 test split (500 items)
    math500_all = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    for row in math500_all:
        _register_text(str(row.get("problem", "")), all_shas, all_norms, all_prefixes, test_shas)

    # 3. Full openai/gsm8k test split (1319 items)
    gsm8k_test = list(load_dataset("openai/gsm8k", "main", split="test"))
    for row in gsm8k_test:
        _register_text(str(row.get("question", "")), all_shas, all_norms, all_prefixes, test_shas)

    # 4. ChilleD/SVAMP OOD (all 300 in test split registered as forbidden for HSRM train; track 100 eval split)
    svamp_eval = load_svamp_ood_eval(max_samples=svamp_samples, seed=svamp_seed)
    for ex in svamp_eval:
        _register_text(ex.receiver_query, all_shas, all_norms, all_prefixes, svamp_shas)
    for row in load_dataset("ChilleD/SVAMP", split="test"):
        _register_text(_svamp_query(row), all_shas, all_norms, all_prefixes, test_shas)

    # 5. General benchmark non-forgetting suites (MMLU 200, ARC-Challenge 200, BBH 150)
    general_suites, _ = _load_general_eval_suites(seed=42)
    gen_count = 0
    for gname, gitems in general_suites.items():
        for it in gitems:
            gen_count += 1
            raw_q = str(it.get("raw_q", it.get("prompt", "")))
            _register_text(raw_q, all_shas, all_norms, all_prefixes, test_shas)

    # 6. Disjoint validation split (190 items)
    val_suites, val_audit = build_disjoint_calibration_split(seed=val_seed)
    val_count = 0
    for dom, items in val_suites.items():
        for ex in items:
            val_count += 1
            _register_text(ex.receiver_query, all_shas, all_norms, all_prefixes, val_shas)
            _register_text(ex.sender_input, all_shas, all_norms, all_prefixes, val_shas)

    val_test_overlaps = len(val_shas & test_shas)
    if val_test_overlaps != 0:
        raise RuntimeError(f"Disjoint validation overlaps with test suites: {val_test_overlaps}")

    svamp_vs_val_overlaps = len(svamp_shas & val_shas)
    if svamp_vs_val_overlaps != 0:
        raise RuntimeError(f"SVAMP OOD overlaps with Disjoint Val: {svamp_vs_val_overlaps}")

    return {
        "all_shas": all_shas,
        "all_norms": all_norms,
        "all_prefixes": all_prefixes,
        "test_shas": test_shas,
        "val_shas": val_shas,
        "svamp_shas": svamp_shas,
        "val_suites": val_suites,
        "val_audit": val_audit,
        "svamp_eval": svamp_eval,
        "counts": {
            "frozen_eval_items": frozen_count,
            "math500_full": len(math500_all),
            "gsm8k_test_full": len(gsm8k_test),
            "svamp_eval": len(svamp_eval),
            "general_eval": gen_count,
            "disjoint_val": val_count,
            "val_test_overlaps": val_test_overlaps,
            "svamp_vs_val_overlaps": svamp_vs_val_overlaps,
        },
    }


def _is_forbidden(
    text: str,
    forbidden_shas: set[str],
    forbidden_norms: set[str],
    forbidden_prefixes: set[str],
) -> bool:
    norm = _normalize_problem_for_dedup(text)
    if not norm:
        return True
    sha = _problem_sha256(text)
    if sha in forbidden_shas or norm in forbidden_norms:
        return True
    if len(norm) >= 80 and norm[:80] in forbidden_prefixes:
        return True
    return False


def _parse_math_level(raw_level: Any) -> int:
    m = re.search(r"(\d+)", str(raw_level or ""))
    if m:
        return max(1, min(5, int(m.group(1))))
    return 3


def _extract_gsm8k_gold(raw_answer: str) -> str:
    if "####" in raw_answer:
        return raw_answer.split("####")[-1].strip().replace(",", "")
    return raw_answer.strip()


def build_hsrm_train_pool(
    n_gsm: int = 500,
    n_math: int = 500,
    n_vr: int = 200,
    seed: int = 314159,
    val_seed: int = 20261,
    svamp_seed: int = 42,
) -> tuple[list[CommExample], dict[str, Any]]:
    """Build 0%-overlap HSRM training pool (GSM8K train + MATH-lighteval train + VR train)."""
    forb = build_all_forbidden_eval_hashes(val_seed=val_seed, svamp_seed=svamp_seed)
    f_shas = forb["all_shas"]
    f_norms = forb["all_norms"]
    f_prefixes = forb["all_prefixes"]

    rng = random.Random(seed)
    seen_train_shas: set[str] = set()
    train_items: list[CommExample] = []

    # 1. GSM8K train (openai/gsm8k main split=train)
    gsm_ds = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_ds)
    gsm_picked = 0
    for row in gsm_ds:
        q = str(row.get("question", "")).strip()
        if _is_forbidden(q, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(q)
        if sha in seen_train_shas:
            continue
        seen_train_shas.add(sha)
        ans = _extract_gsm8k_gold(str(row.get("answer", "")))
        if not ans:
            continue
        train_items.append(
            CommExample(
                example_id=f"hsrm_tr_gsm_{gsm_picked:04d}",
                task_type="gsm8k",
                lang="en",
                sender_input=q,
                receiver_query=q,
                answer=ans,
                rationale=str(row.get("answer", "")).strip(),
                difficulty=1,
            )
        )
        gsm_picked += 1
        if gsm_picked >= n_gsm:
            break

    # 2. MATH-lighteval train (DigitalLearningGmbH/MATH-lighteval split=train)
    math_ds = list(load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train"))
    rng.shuffle(math_ds)
    math_picked = 0
    for row in math_ds:
        prob = str(row.get("problem", "")).strip()
        sol = str(row.get("solution", "")).strip()
        if _is_forbidden(prob, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(prob)
        if sha in seen_train_shas:
            continue
        gold = _extract_balanced_boxed(sol)
        if not gold:
            continue
        seen_train_shas.add(sha)
        diff = _parse_math_level(row.get("level", 3))
        train_items.append(
            CommExample(
                example_id=f"hsrm_tr_math_{math_picked:04d}",
                task_type="math_train",
                lang="en",
                sender_input=prob,
                receiver_query=prob,
                answer=gold.strip(),
                rationale=sol,
                difficulty=diff,
            )
        )
        math_picked += 1
        if math_picked >= n_math:
            break

    # 3. Verifiable Reasoning train (disjoint seed & split_tag)
    vr_raw = build_verifiable_reasoning_dataset(
        num_samples=n_vr + 150,
        seed=seed + 777,
        split_tag="hsrm_vr_train",
    )
    vr_picked = 0
    for ex in vr_raw:
        if _is_forbidden(ex.receiver_query, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(ex.receiver_query)
        if sha in seen_train_shas:
            continue
        seen_train_shas.add(sha)
        train_items.append(
            CommExample(
                example_id=f"hsrm_tr_vr_{vr_picked:04d}",
                task_type=ex.task_type,
                lang=ex.lang,
                sender_input=ex.sender_input,
                receiver_query=ex.receiver_query,
                answer=ex.answer,
                rationale=ex.rationale,
                difficulty=ex.difficulty,
            )
        )
        vr_picked += 1
        if vr_picked >= n_vr:
            break

    if gsm_picked < n_gsm or math_picked < n_math or vr_picked < n_vr:
        raise RuntimeError(
            f"Insufficient clean train samples: gsm={gsm_picked}/{n_gsm}, "
            f"math={math_picked}/{n_math}, vr={vr_picked}/{n_vr}"
        )

    # Hard final leakage check across all train items
    train_norms = {_normalize_problem_for_dedup(ex.receiver_query) for ex in train_items}
    train_prefixes = {_prefix_core(ex.receiver_query) for ex in train_items if len(_normalize_problem_for_dedup(ex.receiver_query)) >= 80}
    sha_overlap = len(seen_train_shas & f_shas)
    norm_overlap = len(train_norms & f_norms)
    pref_overlap = len(train_prefixes & f_prefixes)
    total_overlap = sha_overlap + norm_overlap + pref_overlap
    if total_overlap != 0:
        raise RuntimeError(
            f"Zero-leakage check FAILED: sha={sha_overlap}, norm={norm_overlap}, pref={pref_overlap}"
        )

    audit = {
        "seed": seed,
        "val_seed": val_seed,
        "svamp_seed": svamp_seed,
        "counts": {
            "gsm8k_train": gsm_picked,
            "math_train": math_picked,
            "vr_train": vr_picked,
            "total_train": len(train_items),
        },
        "forbidden_counts": forb["counts"],
        "train_eval_overlaps": total_overlap,
        "val_test_overlaps": forb["counts"]["val_test_overlaps"],
        "svamp_vs_val_overlaps": forb["counts"]["svamp_vs_val_overlaps"],
        "zero_leakage_verified": True,
    }
    return train_items, audit
