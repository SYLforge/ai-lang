"""Shared Deterministic Virgin ZebraLogic (N=80) Loader, Verifier & Zero-Leakage Helpers."""

from __future__ import annotations

import ast
import re
from typing import Any

from datasets import load_dataset
import numpy as np


def load_virgin_zebralogic_80(n_samples: int = 80, seed: int = 20264) -> list[dict[str, Any]]:
    """Load deterministic public `WildEval/ZebraLogic` (`mc_mode`) virgin benchmark puzzles (`N=80`)."""
    ds = load_dataset("WildEval/ZebraLogic", "mc_mode", split="test")
    # Pick unique puzzle IDs so 80 distinct grid puzzles are represented (1 question per puzzle)
    by_puzzle: dict[str, list[dict[str, Any]]] = {}
    for row in ds:
        pid_full = str(row["id"])
        p_base = pid_full.split("#")[0]
        by_puzzle.setdefault(p_base, []).append(
            {
                "example_id": pid_full,
                "puzzle_id": p_base,
                "puzzle": str(row["puzzle"]),
                "question": str(row["question"]),
                "choices": row["choices"] if isinstance(row["choices"], list) else ast.literal_eval(str(row["choices"])),
                "answer": str(row["answer"]).strip(),
            }
        )

    rng = np.random.default_rng(seed)
    keys = sorted(by_puzzle.keys())
    picks = rng.choice(len(keys), size=min(n_samples, len(keys)), replace=False)
    items: list[dict[str, Any]] = []
    for idx in sorted(picks.tolist()):
        cand_list = by_puzzle[keys[idx]]
        q_pick = cand_list[int(rng.integers(0, len(cand_list)))]
        choices_str = "\n".join(f"({chr(65 + j)}) {c}" for j, c in enumerate(q_pick["choices"]))
        q_pick["query"] = (
            f"{q_pick['puzzle']}\n\n"
            f"Question: {q_pick['question']}\n"
            f"Choices:\n{choices_str}\n"
            f"Respond with the exact choice text (or option letter) in Answer: <value>."
        )
        q_pick["gold_letter"] = ""
        for j, c in enumerate(q_pick["choices"]):
            if str(c).strip().lower() == q_pick["answer"].lower():
                q_pick["gold_letter"] = chr(65 + j)
                break
        items.append(q_pick)
    return items


def verify_zebralogic_answer(pred: str, item: dict[str, Any]) -> bool:
    """Verify multiple-choice ZebraLogic prediction against exact answer text or mapped letter."""
    raw = (pred or "").strip()
    if not raw:
        return False
    gold = str(item["answer"]).strip()
    gold_let = str(item.get("gold_letter", "")).strip().upper()
    choices: list[str] = list(item.get("choices", []))

    # Direct case-insensitive containment/exact match
    low_raw = raw.lower().strip("().`'\" ")
    low_gold = gold.lower().strip()
    if low_raw == low_gold:
        return True

    # Check if prediction is option letter A..F matching gold_letter
    m_let = re.match(r"^\(?([A-Ha-h])\)?(?:[\s:.\-]|$)", raw)
    if m_let and gold_let:
        let = m_let.group(1).upper()
        if let == gold_let:
            return True
        idx = ord(let) - 65
        if 0 <= idx < len(choices) and choices[idx].strip().lower() == low_gold:
            return True

    # Check last line/token explicit option letter (e.g., "Answer is (B)" or "Choice: C")
    tail_orig = raw.splitlines()[-1].strip()
    m_tail = re.search(r"(?:answer|choice|option)\s*(?:is|:)\s*\*{0,2}\(?([A-Ha-h])\)?\*{0,2}\b", tail_orig, flags=re.IGNORECASE)
    if m_tail and gold_let:
        let = m_tail.group(1).upper()
        if let == gold_let:
            return True
        idx = ord(let) - 65
        if 0 <= idx < len(choices) and choices[idx].strip().lower() == low_gold:
            return True

    # Check last line/token exact option substring match (ensure unique choice match)
    tail = tail_orig.lower()
    matched = [c for c in choices if c.strip().lower() in tail]
    if len(matched) == 1 and matched[0].strip().lower() == low_gold:
        return True
    return False
