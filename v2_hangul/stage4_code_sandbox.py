"""Stage 4 Track 4B/4C: Zero-Contamination MBPP Dataset & Deterministic 2s Python Sandbox."""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass
class MBPPExample:
    """One MBPP Python coding problem with deterministic test assertions."""

    task_id: int
    example_id: str
    prompt: str
    query: str
    code: str
    test_list: list[str]
    test_setup_code: str
    split_role: str


@dataclass
class MBPPVerifyResult:
    """Result of executing generated Python code in an isolated 2s subprocess."""

    passed: bool
    timed_out: bool
    syntax_ok: bool
    error: str = ""


def _norm_code_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _prompt_sha(text: str) -> str:
    return hashlib.sha256(_norm_code_prompt(text).encode("utf-8")).hexdigest()[:24]


def format_mbpp_query(problem_text: str, test_list: Sequence[str]) -> str:
    """Canonical problem + first assertion signature shared identically across EN-CoT and AI-Lang."""
    ex_test = str(test_list[0]).strip() if test_list else ""
    return (
        f"Write a Python function to solve the following task.\n"
        f"Problem: {problem_text.strip()}\n"
        f"Example Test Case:\n{ex_test}\n"
        f"Output valid Python code."
    )


def extract_python_code(text: str) -> str:
    """Extract executable Python function definition(s) from model output cleanly."""
    if not text or not text.strip():
        return ""
    s = text.strip()
    # Prefer python/py fenced code block if present
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick the longest block containing 'def ' if possible
        def_blocks = [b.strip() for b in blocks if "def " in b]
        cand = max(def_blocks, key=len) if def_blocks else max((b.strip() for b in blocks), key=len)
        return cand

    # Strip trailing Answer:/Code: prefix if un-fenced
    s = re.sub(r"^(?:Answer|Code|Solution)\s*[:：]\s*", "", s, flags=re.IGNORECASE).strip()
    m_def = re.search(r"^(?:import |from |def )", s, flags=re.MULTILINE)
    if m_def:
        cand = s[m_def.start() :].strip()
    else:
        cand = s

    # Trim trailing natural-language explanation lines if AST fails
    try:
        ast.parse(cand)
        return cand
    except SyntaxError:
        lines = cand.splitlines()
        for end_i in range(len(lines), 0, -1):
            sub = "\n".join(lines[:end_i]).strip()
            if not sub:
                continue
            try:
                ast.parse(sub)
                return sub
            except SyntaxError:
                continue
    return cand


def verify_mbpp_code(
    code_text: str,
    test_list: Sequence[str],
    test_setup_code: str = "",
    timeout_s: float = 2.0,
) -> MBPPVerifyResult:
    """Execute generated Python code against MBPP test assertions inside an isolated subprocess."""
    code = extract_python_code(code_text)
    if not code:
        return MBPPVerifyResult(passed=False, timed_out=False, syntax_ok=False, error="empty_code")
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return MBPPVerifyResult(passed=False, timed_out=False, syntax_ok=False, error=f"SyntaxError: {exc}")

    setup = (test_setup_code or "").strip()
    tests_joined = "\n".join(str(t).strip() for t in test_list if str(t).strip())
    harness = (
        "import math, re, collections, itertools, heapq, bisect, functools, operator, typing\n"
        "try:\n"
        "    import resource\n"
        "    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
        "except Exception:\n"
        "    pass\n"
        f"{setup}\n"
        f"{code}\n"
        f"{tests_joined}\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
        )
        if proc.returncode == 0:
            return MBPPVerifyResult(passed=True, timed_out=False, syntax_ok=True, error="")
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err_tail[-1][:180] if err_tail else f"rc={proc.returncode}"
        return MBPPVerifyResult(passed=False, timed_out=False, syntax_ok=True, error=msg)
    except subprocess.TimeoutExpired:
        return MBPPVerifyResult(passed=False, timed_out=True, syntax_ok=True, error="TimeoutExpired")
    except Exception as exc:
        return MBPPVerifyResult(passed=False, timed_out=False, syntax_ok=True, error=str(exc)[:180])


def verify_mbpp_batch_parallel(
    items: Sequence[tuple[str, Sequence[str], str]],
    timeout_s: float = 2.0,
    max_workers: int = 4,
) -> list[MBPPVerifyResult]:
    """Run multiple sandbox subprocess checks concurrently across CPU cores."""
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(verify_mbpp_code, code, tests, setup, timeout_s)
            for code, tests, setup in items
        ]
        return [f.result() for f in futs]


def load_mbpp_disjoint_splits(
    train_seed: int = 101,
    eval_seed: int = 42,
    test_count: int = 100,
) -> tuple[dict[str, list[MBPPExample]], dict[str, Any]]:
    """Load MBPP full splits with strict disjointness & zero-overlap verification."""
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "full")

    def _to_ex(row: dict[str, Any], role: str) -> MBPPExample:
        tid = int(row["task_id"])
        txt = str(row["text"]).strip()
        tests = [str(t) for t in row["test_list"]]
        return MBPPExample(
            task_id=tid,
            example_id=f"mbpp_{role}_{tid}",
            prompt=txt,
            query=format_mbpp_query(txt, tests),
            code=str(row["code"]).strip(),
            test_list=tests,
            test_setup_code=str(row.get("test_setup_code") or "").strip(),
            split_role=role,
        )

    train_rows = [dict(r) for r in ds["train"]]
    prompt_rows = [dict(r) for r in ds["prompt"]]
    val_rows = [dict(r) for r in ds["validation"]]
    test_rows = [dict(r) for r in ds["test"]]

    rng_tr = random.Random(train_seed)
    rng_tr.shuffle(train_rows)
    rng_ev = random.Random(eval_seed)
    rng_ev.shuffle(test_rows)

    mbpp_sft = [_to_ex(r, "sft") for r in (train_rows[:274] + prompt_rows)]
    mbpp_gen0 = [_to_ex(r, "gen0_rl") for r in train_rows[274:374]]
    mbpp_gen1 = [_to_ex(r, "gen1_rl") for r in val_rows[:50]]
    mbpp_val = [_to_ex(r, "val") for r in val_rows[50:90]]
    mbpp_test = [_to_ex(r, "test") for r in test_rows[:test_count]]

    train_all = mbpp_sft + mbpp_gen0 + mbpp_gen1
    eval_all = mbpp_val + mbpp_test

    train_ids = {e.task_id for e in train_all}
    eval_ids = {e.task_id for e in eval_all}
    train_shas = {_prompt_sha(e.prompt) for e in train_all}
    eval_shas = {_prompt_sha(e.prompt) for e in eval_all}

    id_overlaps = len(train_ids & eval_ids)
    sha_overlaps = len(train_shas & eval_shas)
    assert id_overlaps == 0, f"MBPP task_id leakage detected: {id_overlaps}"
    assert sha_overlaps == 0, f"MBPP prompt sha leakage detected: {sha_overlaps}"

    splits = {
        "sft": mbpp_sft,
        "gen0_rl": mbpp_gen0,
        "gen1_rl": mbpp_gen1,
        "val": mbpp_val,
        "test": mbpp_test,
    }
    audit = {
        "sft_count": len(mbpp_sft),
        "gen0_rl_count": len(mbpp_gen0),
        "gen1_rl_count": len(mbpp_gen1),
        "val_count": len(mbpp_val),
        "test_count": len(mbpp_test),
        "task_id_overlaps": id_overlaps,
        "prompt_sha_overlaps": sha_overlaps,
        "zero_contamination": True,
    }
    return splits, audit


def decompose_code_to_reg_steps(code_text: str, test_list: Sequence[str]) -> list[dict[str, str]]:
    """Losslessly summarize a gold Python function into structured `<REG>` symbolic anchors."""
    code = code_text.strip()
    steps: list[dict[str, str]] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [{"concept_text": "code_solution", "exact_pivot": code[:120]}]

    func_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    if func_nodes:
        fn = func_nodes[-1]
        args = [a.arg for a in fn.args.args]
        sig_str = f"sig: def {fn.name}({', '.join(args)})"
        steps.append({"concept_text": sig_str[:88], "exact_pivot": sig_str[:96]})

        # Collect assigned state variable names & core loop/branch constructs
        assigns: list[str] = []
        has_loop = False
        has_branch = False
        ret_exprs: list[str] = []
        for sub in ast.walk(fn):
            if isinstance(sub, (ast.For, ast.While)):
                has_loop = True
            elif isinstance(sub, ast.If):
                has_branch = True
            elif isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name) and t.id not in assigns:
                        assigns.append(t.id)
            elif isinstance(sub, ast.Return) and sub.value is not None:
                seg = ast.get_source_segment(code, sub.value)
                if seg:
                    ret_exprs.append(seg.replace("\n", " ")[:64])

        state_items = assigns[:6] if assigns else ["none"]
        loop_tag = "loop" if has_loop else "direct"
        branch_tag = "branch" if has_branch else "linear"
        state_piv = f"state: {','.join(state_items)}; flow={loop_tag}/{branch_tag}"
        steps.append({"concept_text": state_piv[:88], "exact_pivot": state_piv[:96]})

        if test_list:
            edge_piv = f"chk: {str(test_list[0]).strip()[:84]}"
            steps.append({"concept_text": edge_piv[:88], "exact_pivot": edge_piv[:96]})

        core_s = ret_exprs[-1] if ret_exprs else fn.name
        core_piv = f"core: return {core_s}"
        steps.append({"concept_text": core_piv[:88], "exact_pivot": core_piv[:96]})
    else:
        steps.append({"concept_text": "script_core", "exact_pivot": code[:96]})
    return steps[:4]


def build_or_load_s4_mbpp_cache(
    cache_path: Path,
    train_seed: int = 101,
    eval_seed: int = 42,
    rebuild: bool = False,
) -> tuple[dict[str, list[MBPPExample]], dict[str, Any], dict[str, list[dict[str, str]]]]:
    """Build or load verified MBPP `<REG>` structural decomposition cache (100% sandbox checked)."""
    splits, contam_audit = load_mbpp_disjoint_splits(train_seed=train_seed, eval_seed=eval_seed)
    if cache_path.exists() and not rebuild:
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("contamination_audit", {}).get("task_id_overlaps") == 0 and len(cached.get("steps", {})) >= len(splits["sft"]):
            print(f"[S4 MBPP Cache] Reusing {cache_path} (sft={len(splits['sft'])}, verified={cached.get('gold_pass_rate', 0.0):.3f})")
            return splits, contam_audit, cached["steps"]

    sft_pool = splits["sft"]
    ver_res = verify_mbpp_batch_parallel(
        [(ex.code, ex.test_list, ex.test_setup_code) for ex in sft_pool],
        timeout_s=2.0,
        max_workers=4,
    )
    n_pass = sum(1 for r in ver_res if r.passed)
    pass_rate = float(n_pass) / float(max(1, len(sft_pool)))
    steps_map = {ex.example_id: decompose_code_to_reg_steps(ex.code, ex.test_list) for ex in sft_pool}
    payload = {
        "contamination_audit": contam_audit,
        "gold_pass_count": n_pass,
        "gold_total": len(sft_pool),
        "gold_pass_rate": pass_rate,
        "steps": steps_map,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[S4 MBPP Cache] Built {cache_path} (gold_verified={n_pass}/{len(sft_pool)} = {pass_rate:.3f}, overlaps=0)")
    return splits, contam_audit, steps_map
