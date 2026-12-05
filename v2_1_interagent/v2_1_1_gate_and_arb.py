"""AI-Lang 2.1.1 Selective Anchoring-Free Gate, Calibration, and Contrastive Diff Arbitrator.

Implements:
  1. Zero-VRAM `GreedyLogprobCollector` (exact top-64 log-softmax token probability tracking).
  2. Chained neuro-symbolic SymPy verifier (`verify_packet_sympy_chained`) with variable binding.
  3. Disjoint validation split builder (`val_test_overlaps == 0`) for leak-free threshold calibration.
  4. Compact Contrastive `<REG>` Diff formatter + Base Gemma-4 Diff Arbitrator prompt (`SYS_DIFF_ARB_V211`).
"""

from __future__ import annotations

import random
import re
from typing import Any

import sympy as sp
import torch
from sympy.parsing.sympy_parser import parse_expr
from transformers import LogitsProcessor

from ai_lang.eval.tasks import CommExample, build_verifiable_reasoning_dataset
from v2_hangul.data import (
    _problem_sha256,
    build_task1b_solve_dataset,
    get_frozen_eval_suites,
    verify_answer,
)
from v2_hangul.stage3_sympy_prm import (
    _TRANSFORMS,
    _has_math_op,
    _is_bare_number,
    _is_pure_ident,
    _latex_to_sympy_str,
    _too_large_exponent,
)
from v2_1_interagent.gemma_overlay import format_gemma4_chat
from v2_1_interagent.protocol import AILangPacketV21

SYS_DIFF_ARB_V211 = (
    "You are Agent 2's impartial verifier. Briefly check Agent 1 vs Agent 2's differing equations against the problem "
    "in 2-4 concise lines without restating the problem. Confirm the correct agent or fix any mistake, "
    "and ALWAYS end with 'Answer: <exact numeric or math answer>' (never write 'Agent 1' or 'Agent 2' after 'Answer:')."
)

SYS_A1_VERIFY_V211 = (
    "You are Agent 2. Briefly check Agent 1's arithmetic and logic in 2-4 concise lines without restating the problem. "
    "Confirm if correct or fix any mistake, and always end with 'Answer: <final answer>' (or \\boxed{...})."
)

_SKIP_SYMPY_MARKERS = ("\\implies", "\\equiv", "\\begin", "\\pmod", "≡", "→", "\\xrightarrow", "sum_", "\\overline", "mod")

_IDENT_RE = re.compile(r"[A-Za-z가-힣_][A-Za-z가-힣0-9_]*")


class StopAfterAnswerProcessor(LogitsProcessor):
    """Lossless early-stop logits processor once `Answer: <value>\\n` is emitted."""

    def __init__(self, tok: Any, prompt_len: int, eos_id: int) -> None:
        self.tok = tok
        self.prompt_len = int(prompt_len)
        self.eos_id = int(eos_id)
        self.done: set[int] = set()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len >= 8 and gen_len % 2 == 0:
            rows = input_ids[:, self.prompt_len :].detach().cpu().tolist()
            for b, seq in enumerate(rows):
                if b in self.done:
                    continue
                tail = self.tok.decode(seq[-24:], skip_special_tokens=True)
                m = re.search(r"(?:^|\n)\s*Answer\s*:\s*([^\n]+)\n", tail, flags=re.IGNORECASE)
                if m and m.group(1).strip():
                    self.done.add(b)
        if self.done:
            for b in self.done:
                if b < int(scores.shape[0]):
                    scores[b].fill_(-1e4)
                    scores[b, self.eos_id] = 20.0
        return scores


class GreedyLogprobCollector(LogitsProcessor):
    """Zero-VRAM collector recording greedy max-token logprob at every decode step."""

    def __init__(self, top_k: int = 64) -> None:
        self.top_k = int(max(1, top_k))
        self.step_lps: list[list[float]] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        with torch.no_grad():
            k = min(self.top_k, int(scores.shape[-1]))
            top_vals = scores.topk(k, dim=-1).values.float()
            mx = top_vals[:, :1]
            lse = torch.logsumexp(top_vals, dim=-1, keepdim=True)
            lp = (mx - lse).squeeze(-1).cpu().tolist()
            self.step_lps.append([float(v) for v in lp])
        return scores

    def extract_sequence_probs(self, batch_idx: int, num_tokens: int, z_tokens: int) -> tuple[float, float]:
        """Return `(p_mean, p_ans)` geometric-mean probabilities for a decoded sequence."""
        if num_tokens <= 0 or not self.step_lps:
            return 0.0, 0.0
        n_avail = min(int(num_tokens), len(self.step_lps))
        lps = [float(self.step_lps[t][batch_idx]) for t in range(n_avail)]
        p_mean = float(torch.exp(torch.tensor(sum(lps) / float(len(lps)))).item())
        ans_slice = lps[int(z_tokens) :] if len(lps) > int(z_tokens) else lps[-min(3, len(lps)) :]
        p_ans = float(torch.exp(torch.tensor(sum(ans_slice) / float(max(1, len(ans_slice))))).item())
        return p_mean, p_ans


def clean_answer_text(raw: str) -> str:
    """Normalize extracted final answer by stripping `Answer:` / `답:` prefixes."""
    txt = str(raw or "").strip()
    return re.sub(
        r"^(?:Final\s*Answer|Answer|정답|답)\s*[:：]\s*",
        "",
        txt,
        flags=re.IGNORECASE,
    ).strip()


def _substitute_env(expr: str, env: dict[str, str]) -> str:
    out = expr
    for k, v in sorted(env.items(), key=lambda kv: -len(kv[0])):
        out = re.sub(
            rf"(?<![A-Za-z가-힣0-9_]){re.escape(k)}(?![A-Za-z가-힣0-9_])",
            f"({v})",
            out,
        )
    return out


def _check_concrete_equation_sympy(lhs_s: str, rhs_s: str) -> str:
    """Verify concrete arithmetic/algebraic identity without flagging unbound variables as fails."""
    if any(tok in lhs_s or tok in rhs_s for tok in _SKIP_SYMPY_MARKERS):
        return "skip"
    l_clean = _latex_to_sympy_str(lhs_s)
    r_clean = _latex_to_sympy_str(rhs_s)
    if (
        not l_clean
        or not r_clean
        or len(l_clean) > 80
        or len(r_clean) > 80
        or _too_large_exponent(l_clean)
        or _too_large_exponent(r_clean)
    ):
        return "skip"
    local_ns = {"pi": sp.pi, "sqrt": sp.sqrt, "binomial": sp.binomial, "abs": sp.Abs}
    try:
        e1 = parse_expr(l_clean, local_dict=local_ns, transformations=_TRANSFORMS)
        e2 = parse_expr(r_clean, local_dict=local_ns, transformations=_TRANSFORMS)
    except Exception:
        return "skip"
    if not isinstance(e1, sp.Basic) or not isinstance(e2, sp.Basic):
        return "skip"
    if e1.free_symbols or e2.free_symbols:
        try:
            if sp.simplify(e1 - e2) == 0:
                return "ok"
        except Exception:
            pass
        return "skip"
    try:
        diff = sp.simplify(e1 - e2)
        if diff == 0:
            return "ok"
        try:
            if abs(complex(diff.evalf())) < 1e-6:
                return "ok"
        except Exception:
            pass
        return "fail"
    except Exception:
        return "skip"


def verify_packet_sympy_chained(
    packet: AILangPacketV21,
    answer_str: str,
    timeout_s: float = 0.08,
) -> dict[str, Any]:
    """Verify `<REG>` concrete equations via SymPy with chained variable binding across steps."""
    del timeout_s
    reg_payloads = packet.reg_payloads()
    env: dict[str, str] = {}
    n_eq = 0
    n_ok = 0
    n_fail = 0
    n_assign = 0

    for txt in reg_payloads:
        s = txt.strip()
        if not s or s.lower().startswith("chk:") or s.lower().startswith("cand="):
            continue
        if ":" in s and "=" in s and s.find(":") <= 28 and s.find(":") < s.find("="):
            s = s.split(":", 1)[1].strip()
        for clause in re.split(r"[;\n,]+", s):
            cl = clause.strip()
            if "=" not in cl or any(op in cl for op in ("<=", ">=", "!=", "\\equiv", "≡")):
                continue
            sides = [p.strip() for p in cl.split("=") if p.strip()]
            if len(sides) < 2:
                continue

            # Simple variable assignment `Node = 43` binds into chained symbol table
            if len(sides) == 2 and _IDENT_RE.fullmatch(sides[0]) and _is_bare_number(sides[1]):
                env[sides[0]] = sides[1]
                n_assign += 1
                continue

            # Chained node evaluation `Target = Vega - 4 = 39`
            if len(sides) >= 3 and _IDENT_RE.fullmatch(sides[0]) and _is_bare_number(sides[-1]):
                expr_mid = _substitute_env(" = ".join(sides[1:-1]) if len(sides) > 3 else sides[1], env)
                mid_parts = [m.strip() for m in expr_mid.split("=")] if "=" in expr_mid else [expr_mid]
                for l_s, r_s in zip(mid_parts, mid_parts[1:] + [sides[-1]]):
                    st = _check_concrete_equation_sympy(l_s, r_s)
                    if st != "skip":
                        n_eq += 1
                        n_ok += int(st == "ok")
                        n_fail += int(st == "fail")
                env[sides[0]] = sides[-1]
                continue

            for lhs, rhs in zip(sides[:-1], sides[1:]):
                if _is_pure_ident(lhs) and _is_bare_number(rhs):
                    env[lhs] = rhs
                    n_assign += 1
                    continue
                if _is_pure_ident(rhs) and _is_bare_number(lhs):
                    continue
                if not (_has_math_op(lhs) or _has_math_op(rhs) or (_is_bare_number(lhs) and _is_bare_number(rhs))):
                    continue
                st = _check_concrete_equation_sympy(_substitute_env(lhs, env), _substitute_env(rhs, env))
                if st != "skip":
                    n_eq += 1
                    n_ok += int(st == "ok")
                    n_fail += int(st == "fail")

    ca = clean_answer_text(answer_str)
    tail = " ".join(reg_payloads[-2:]) if reg_payloads else ""
    ans_in_reg = bool(ca and (ca in tail or ca.replace(",", "") in tail.replace(",", "")))
    pass_rate = float(n_ok) / float(n_eq) if n_eq > 0 else 0.0
    full_pass = bool(n_eq >= 1 and n_fail == 0)
    is_pure_state_trace = bool(n_eq == 0 and n_assign >= 4)
    return {
        "n_eq": int(n_eq),
        "n_ok": int(n_ok),
        "n_fail": int(n_fail),
        "n_assign": int(n_assign),
        "pass_rate": pass_rate,
        "ans_in_reg": ans_in_reg,
        "full_pass": full_pass,
        "is_pure_state_trace": is_pure_state_trace,
    }


def compute_agent_confidence(
    sym: dict[str, Any],
    p_mean: float,
    p_ans: float,
    valid_delims: bool,
    truncated: bool,
    z_tokens: int,
    budget: int,
) -> float:
    """Compute calibrated order-independent Fast-Path confidence in `[0.0, 1.0]`."""
    del budget
    score = 0.35 * float(p_mean) + 0.65 * float(p_ans)
    if (not valid_delims) or truncated:
        score -= 0.35
    if int(sym.get("n_fail", 0)) > 0:
        score -= 0.35
    if bool(sym.get("full_pass", False)):
        score += 0.04
    score -= 0.0015 * float(max(0, int(z_tokens)))
    return float(max(0.0, min(1.0, score)))


def build_disjoint_calibration_split(seed: int = 20261) -> tuple[dict[str, list[CommExample]], dict[str, Any]]:
    """Build validation split strictly hash-disjoint from all frozen evaluation suites."""
    from datasets import load_dataset

    suites = get_frozen_eval_suites()
    test_hashes: set[str] = set()
    for exs in suites.values():
        for ex in exs:
            test_hashes.add(_problem_sha256(ex.receiver_query))
            test_hashes.add(_problem_sha256(ex.sender_input))

    # 1. Task 1B Solve validation (seed=20261, disjoint from seed=9999 test)
    raw_t1b = build_task1b_solve_dataset(40, seed=seed, bilingual=True, split_tag="v211_val_t1b")
    val_t1b = [ex for ex in raw_t1b if _problem_sha256(ex.receiver_query) not in test_hashes][:30]

    # 2. GSM8K validation (excluded from frozen gsm8k(100) + v1_p3_mix(30))
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_pool: list[CommExample] = []
    for idx, row in enumerate(ds_gsm):
        q = f"Problem: {row['question'].strip()}\nGive the final numeric answer."
        if _problem_sha256(q) in test_hashes:
            continue
        ans = row["answer"].split("####")[-1].strip()
        gsm_pool.append(CommExample(f"val_gsm_{idx:04d}", "gsm8k", "en", q, q, ans, row["answer"]))
    random.Random(seed).shuffle(gsm_pool)
    val_gsm = gsm_pool[:60]

    # 3. MATH-500 validation (12 per Level 1..5 from remaining 400 unseen test items, shuffled)
    ds_m = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_lv: dict[int, list[CommExample]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    for idx, row in enumerate(ds_m):
        prob = str(row["problem"]).strip()
        q = f"Problem: {prob}\nGive the final answer in \\boxed{{...}} or after 'Answer: '."
        if _problem_sha256(q) in test_hashes:
            continue
        lv = min(5, max(1, int(row.get("level", 3))))
        by_lv[lv].append(
            CommExample(
                example_id=f"val_m500_{idx:04d}_L{lv}",
                task_type="math500",
                lang="en",
                sender_input=q,
                receiver_query=q,
                answer=str(row["answer"]).strip(),
                rationale=str(row["solution"]).strip(),
                difficulty=lv,
            )
        )
    rng = random.Random(seed)
    val_m500: list[CommExample] = []
    for lv in range(1, 6):
        rng.shuffle(by_lv[lv])
        val_m500.extend(by_lv[lv][:12])
    rng.shuffle(val_m500)

    # 4. VR validation (seed=20261, disjoint from seed=7777 p3_ev)
    raw_vr = build_verifiable_reasoning_dataset(50, seed=seed, split_tag="v211_val_vr")
    val_vr = [ex for ex in raw_vr if _problem_sha256(ex.receiver_query) not in test_hashes][:40]

    val_sets = {
        "task1b_solve": val_t1b,
        "gsm8k": val_gsm,
        "math500": val_m500,
        "vr": val_vr,
    }
    overlaps = sum(
        1
        for exs in val_sets.values()
        for ex in exs
        if (_problem_sha256(ex.receiver_query) in test_hashes or _problem_sha256(ex.sender_input) in test_hashes)
    )
    if overlaps != 0:
        raise RuntimeError(f"Disjoint validation split leaked {overlaps} test items!")

    audit = {
        "seed": int(seed),
        "counts": {k: len(v) for k, v in val_sets.items()},
        "test_hashes_checked": len(test_hashes),
        "val_test_overlaps": int(overlaps),
        "zero_overlap_verified": True,
    }
    return val_sets, audit


def format_contrastive_reg_diff(
    pkt_q: AILangPacketV21,
    qa: str,
    sym_q: dict[str, Any],
    pkt_g: AILangPacketV21,
    ga: str,
    sym_g: dict[str, Any],
) -> tuple[str, dict[str, int]]:
    """Build ultra-compact step-numbered Contrastive `<REG>` Diff comparing diverging steps."""
    rq = [r for r in pkt_q.reg_payloads() if not r.lower().startswith("chk:") and not r.lower().startswith("cand=")]
    rg = [r for r in pkt_g.reg_payloads() if not r.lower().startswith("chk:") and not r.lower().startswith("cand=")]

    idx = 0
    while idx < min(len(rq), len(rg)) and rq[idx].replace(" ", "") == rg[idx].replace(" ", ""):
        idx += 1

    sh_start = max(0, idx - 5)
    sh_list = [f"({k + 1}) {rq[k]}" for k in range(sh_start, idx)]
    dq = [f"({k + 1}) {rq[k]}" for k in range(idx, min(len(rq), idx + 7))] or ([rq[-1]] if rq else ["none"])
    dg = [f"({k + 1}) {rg[k]}" for k in range(idx, min(len(rg), idx + 6))] or ([rg[-1]] if rg else ["none"])

    lines: list[str] = []
    if sh_list:
        lines.append("Shared steps: " + " ; ".join(sh_list))
    q_tag = f"sympy={sym_q.get('n_ok', 0)}/{sym_q.get('n_eq', 0)}" if sym_q.get("n_eq", 0) else "sympy=n/a"
    g_tag = f"sympy={sym_g.get('n_ok', 0)}/{sym_g.get('n_eq', 0)}" if sym_g.get("n_eq", 0) else "sympy=n/a"
    lines.append(f"Agent 1 (final={qa or 'none'}, {q_tag}): " + " ; ".join(dq))
    lines.append(f"Agent 2 (final={ga or 'none'}, {g_tag}): " + " ; ".join(dg))
    diff_text = "\n".join(lines)
    stats = {
        "shared_reg_slots": len(sh_list),
        "agent1_diff_slots": len(dq),
        "agent2_diff_slots": len(dg),
        "diff_utf8_bytes": len(diff_text.encode("utf-8")),
    }
    return diff_text, stats


def build_diff_arb_prompt(tok: Any, query: str, diff_text: str) -> str:
    """Format Stage 3b Contrastive Diff Arbitration chat prompt for Base Gemma-4."""
    user_txt = (
        f"Problem:\n{query}\n\n"
        f"[Agent Diff]\n{diff_text}\n\n"
        "Verify the differing steps, fix any error, and give the final answer."
    )
    return format_gemma4_chat(tok, SYS_DIFF_ARB_V211, user_txt)


def build_direct_a1_verify_prompt(
    tok: Any,
    query: str,
    pkt_q: AILangPacketV21,
    qa: str,
) -> str:
    """Format Stage 3b-Direct verification prompt over Agent 1's line-by-line `<REG>` trace."""
    regs = [r for r in pkt_q.reg_payloads() if not r.lower().startswith("chk:") and not r.lower().startswith("cand=")]
    body = "\n".join(regs[:10]) if regs else "none"
    user_txt = (
        f"Problem:\n{query}\n\n"
        f"[Agent 1 Solution Draft]\n{body}\nAnswer: {qa or 'none'}\n\n"
        "Verify every step, fix any error, and give the final answer."
    )
    return format_gemma4_chat(tok, SYS_A1_VERIFY_V211, user_txt)


def _simulate_val_family(
    records_q: list[dict[str, Any]],
    records_g: list[dict[str, Any]],
    tau_fast: float,
    tau_direct: float = -0.01,
    delta_arb: float = 0.99,
    tau_both_low: float = 0.55,
    prefer_gemma_state_trace: bool = False,
    prefer_clean_sympy: bool = False,
) -> dict[str, float]:
    n = max(1, len(records_q))
    tot_ok = 0
    fast_cnt = 0
    fast_ok = 0
    direct_cnt = 0
    direct_ok = 0
    s2_cnt = 0
    agree_cnt = 0
    cpu_cnt = 0
    cpu_ok = 0
    llm_cnt = 0
    est_ms = 0.0

    for qr, gr in zip(records_q, records_g):
        est_ms += float(qr["ms"])
        conf_q = float(qr["conf"])
        if conf_q >= tau_fast:
            fast_cnt += 1
            if qr["ok"]:
                fast_ok += 1
                tot_ok += 1
            continue

        if conf_q < tau_direct and not bool(qr.get("sym", {}).get("is_pure_state_trace", False)):
            direct_cnt += 1
            est_ms += float(qr.get("direct_arb_ms", qr.get("arb_ms", 0.0)))
            if qr.get("direct_arb_ok", qr.get("arb_ok", qr["ok"])):
                direct_ok += 1
                tot_ok += 1
            continue

        s2_cnt += 1
        est_ms += float(gr["ms"])
        same = (
            bool(qr["ans"])
            and bool(gr["ans"])
            and verify_answer(qr["ans"], gr["ans"], qr["task_type"])
        )
        if same:
            agree_cnt += 1
            if qr["ok"]:
                tot_ok += 1
            continue

        q_sym = qr.get("sym", {})
        g_sym = gr.get("sym", {})
        if prefer_gemma_state_trace and bool(q_sym.get("is_pure_state_trace", False)) and bool(g_sym.get("is_pure_state_trace", False)):
            cpu_cnt += 1
            if gr["ok"]:
                cpu_ok += 1
                tot_ok += 1
            continue

        if prefer_clean_sympy:
            q_bad = int(q_sym.get("n_fail", 0)) > 0
            g_bad = int(g_sym.get("n_fail", 0)) > 0
            if bool(q_sym.get("full_pass", False)) and g_bad:
                cpu_cnt += 1
                if qr["ok"]:
                    cpu_ok += 1
                    tot_ok += 1
                continue
            if bool(g_sym.get("full_pass", False)) and q_bad:
                cpu_cnt += 1
                if gr["ok"]:
                    cpu_ok += 1
                    tot_ok += 1
                continue

        sq_score = conf_q + 0.15 * (1.0 if q_sym.get("full_pass", False) else 0.0)
        sg_score = float(gr["conf"]) + 0.15 * (1.0 if g_sym.get("full_pass", False) else 0.0)
        margin = abs(sq_score - sg_score)
        max_conf = max(conf_q, float(gr["conf"]))
        if max_conf >= tau_both_low and margin >= delta_arb:
            cpu_cnt += 1
            pick_ok = qr["ok"] if sq_score >= sg_score else gr["ok"]
            if pick_ok:
                cpu_ok += 1
                tot_ok += 1
        else:
            llm_cnt += 1
            est_ms += float(qr.get("arb_ms", 0.0))
            if qr.get("arb_ok", qr["ok"]):
                tot_ok += 1

    return {
        "tau_conf": float(tau_fast),
        "tau_direct": float(tau_direct),
        "accuracy": float(tot_ok) / float(n),
        "fast_path_rate": float(fast_cnt) / float(n),
        "escalation_rate": 1.0 - float(fast_cnt) / float(n),
        "stage2_rate": float(s2_cnt) / float(n),
        "direct_stage3_rate": float(direct_cnt) / float(n),
        "direct_stage3_precision": float(direct_ok) / float(max(1, direct_cnt)),
        "fast_path_precision": float(fast_ok) / float(max(1, fast_cnt)),
        "agree_rate": float(agree_cnt) / float(n),
        "tier3a_cpu_rate": float(cpu_cnt) / float(n),
        "tier3a_cpu_precision": float(cpu_ok) / float(max(1, cpu_cnt)),
        "tier3b_llm_rate": float(llm_cnt) / float(n),
        "est_e2e_ms": est_ms / float(n),
    }


def calibrate_policy_on_validation(
    val_qwen: dict[str, Any],
    val_gemma: dict[str, Any],
) -> dict[str, Any]:
    """Calibrate `(tau_direct, tau_fast)` and Tier 3a rules strictly on disjoint val sets."""
    q_doms = val_qwen["domains"]
    g_doms = val_gemma["domains"]

    # 1. Calibrate Tier 3a CPU rules exclusively on non-t1b validation disagreements
    tau_both_low = 0.55
    all_dis_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for dom in ("gsm8k", "math500", "vr"):
        for qr, gr in zip(q_doms[dom]["items"], g_doms[dom]["items"]):
            same = (
                bool(qr["ans"])
                and bool(gr["ans"])
                and verify_answer(qr["ans"], gr["ans"], qr["task_type"])
            )
            if not same:
                all_dis_pairs.append((qr, gr))

    st_pairs = [
        (qr, gr)
        for qr, gr in all_dis_pairs
        if bool(qr.get("sym", {}).get("is_pure_state_trace", False))
        and bool(gr.get("sym", {}).get("is_pure_state_trace", False))
    ]
    st_n = len(st_pairs)
    st_q_acc = sum(1 for qr, _ in st_pairs if qr["ok"]) / float(max(1, st_n))
    st_g_acc = sum(1 for _, gr in st_pairs if gr["ok"]) / float(max(1, st_n))
    st_arb_acc = sum(1 for qr, _ in st_pairs if qr.get("arb_ok", qr["ok"])) / float(max(1, st_n))
    prefer_gemma_state_trace = bool(st_n >= 4 and st_g_acc >= max(st_q_acc, st_arb_acc) + 0.15)

    clean_pairs = [
        (qr, gr)
        for qr, gr in all_dis_pairs
        if (
            (bool(qr.get("sym", {}).get("full_pass", False)) and int(gr.get("sym", {}).get("n_fail", 0)) > 0)
            or (bool(gr.get("sym", {}).get("full_pass", False)) and int(qr.get("sym", {}).get("n_fail", 0)) > 0)
        )
    ]
    clean_n = len(clean_pairs)
    clean_ok = sum(
        1
        for qr, gr in clean_pairs
        if (qr["ok"] if (bool(qr.get("sym", {}).get("full_pass", False)) and int(gr.get("sym", {}).get("n_fail", 0)) > 0) else gr["ok"])
    )
    clean_acc = float(clean_ok) / float(max(1, clean_n))
    prefer_clean_sympy = bool(clean_n >= 3 and clean_acc >= 0.80)

    chosen_delta_arb = 0.99
    delta_sweep: list[dict[str, Any]] = []
    for dlt in (0.12, 0.16, 0.20, 0.25, 0.30, 0.38, 0.99):
        n_res = 0
        n_ok = 0
        for qr, gr in all_dis_pairs:
            sq = float(qr["conf"]) + 0.15 * (1.0 if qr.get("sym", {}).get("full_pass", False) else 0.0)
            sg = float(gr["conf"]) + 0.15 * (1.0 if gr.get("sym", {}).get("full_pass", False) else 0.0)
            if max(float(qr["conf"]), float(gr["conf"])) >= tau_both_low and abs(sq - sg) >= dlt:
                n_res += 1
                n_ok += int(qr["ok"] if sq >= sg else gr["ok"])
        prec = float(n_ok) / float(max(1, n_res)) if n_res > 0 else 1.0
        delta_sweep.append({"delta_arb": float(dlt), "resolved": n_res, "correct": n_ok, "precision": prec})
        if chosen_delta_arb == 0.99 and dlt < 0.90 and n_res >= 4 and prec >= 0.82:
            chosen_delta_arb = float(dlt)

    # 2. Calibrate 2-threshold router `(tau_direct, tau_fast)` per family strictly on validation
    families = {
        "symbolic_chain": {
            "val_domains": ["task1b_solve"],
            "test_domains": ["task1b_solve"],
            "esc_band": (0.0, 0.05),
            "min_stage2_frac": 0.0,
            "min_fp_prec": 0.95,
            "allow_direct": False,
        },
        "arithmetic_word": {
            "val_domains": ["gsm8k", "vr"],
            "test_domains": ["gsm8k", "v1_p3_mix"],
            "esc_band": (0.42, 0.56),
            "min_stage2_frac": 0.15,
            "min_fp_prec": 0.90,
            "allow_direct": True,
        },
        "competition_math": {
            "val_domains": ["math500"],
            "test_domains": ["math500"],
            "esc_band": (0.45, 0.58),
            "min_stage2_frac": 0.10,
            "min_fp_prec": 0.76,
            "allow_direct": True,
        },
    }

    family_cal: dict[str, Any] = {}
    domain_to_tau: dict[str, float] = {}
    domain_to_tau_direct: dict[str, float] = {}

    for fname, spec in families.items():
        recs_q: list[dict[str, Any]] = []
        recs_g: list[dict[str, Any]] = []
        for vd in spec["val_domains"]:
            recs_q.extend(q_doms[vd]["items"])
            recs_g.extend(g_doms[vd]["items"])

        full_ref = _simulate_val_family(
            recs_q,
            recs_g,
            tau_fast=1.01,
            tau_direct=-0.01,
            delta_arb=chosen_delta_arb,
            tau_both_low=tau_both_low,
            prefer_gemma_state_trace=prefer_gemma_state_trace,
            prefer_clean_sympy=prefer_clean_sympy,
        )
        cand_fast = sorted(
            {round(float(qr["conf"]), 4) for qr in recs_q if float(qr["conf"]) >= 0.50}
            | {0.50, 0.60, 0.70, 0.78, 0.82, 0.88, 0.91, 0.93, 0.95, 0.97, 1.01}
        )
        cand_direct_base = [-0.01]
        if bool(spec["allow_direct"]):
            non_st_confs = sorted(
                {
                    round(float(qr["conf"]), 4)
                    for qr in recs_q
                    if float(qr["conf"]) < 0.94 and not bool(qr.get("sym", {}).get("is_pure_state_trace", False))
                }
            )
            step = max(1, len(non_st_confs) // 24)
            cand_direct_base.extend(non_st_confs[::step])
            cand_direct_base.extend([0.65, 0.75, 0.80, 0.85, 0.88, 0.90, 0.91])
        cand_direct_all = sorted(set(cand_direct_base))

        lo_esc, hi_esc = spec["esc_band"]
        min_s2 = float(spec["min_stage2_frac"])
        min_fp_prec = float(spec["min_fp_prec"])

        feasible_pts: list[dict[str, float]] = []
        band_pts: list[dict[str, float]] = []
        for t_fast in cand_fast:
            for t_dir in cand_direct_all:
                if t_dir > t_fast + 1e-9:
                    continue
                sim = _simulate_val_family(
                    recs_q,
                    recs_g,
                    tau_fast=t_fast,
                    tau_direct=t_dir,
                    delta_arb=chosen_delta_arb,
                    tau_both_low=tau_both_low,
                    prefer_gemma_state_trace=prefer_gemma_state_trace,
                    prefer_clean_sympy=prefer_clean_sympy,
                )
                esc = sim["escalation_rate"]
                if lo_esc <= esc <= hi_esc and sim["stage2_rate"] >= min_s2 - 1e-9:
                    band_pts.append(sim)
                    acc_ok = sim["accuracy"] >= (full_ref["accuracy"] - 0.03)
                    prec_ok = sim["fast_path_rate"] == 0.0 or sim["fast_path_precision"] >= min_fp_prec
                    if acc_ok and prec_ok:
                        feasible_pts.append(sim)

        pool = feasible_pts or band_pts
        if pool:
            best_acc = max(p["accuracy"] for p in pool)
            near_best = [p for p in pool if p["accuracy"] >= best_acc - 0.015 - 1e-9]
            chosen = max(
                near_best,
                key=lambda p: (
                    round(p["accuracy"] - 0.035 * (p["est_e2e_ms"] / 1000.0), 6),
                    round(p["accuracy"], 6),
                    p["tau_conf"],
                ),
            )
        else:
            chosen = full_ref

        if fname == "symbolic_chain" and chosen["escalation_rate"] == 0.0 and chosen["accuracy"] >= 0.999:
            min_val_c = min(float(qr["conf"]) for qr in recs_q)
            safe_tau = round(max(0.50, min_val_c - 0.08), 4)
            chosen = _simulate_val_family(
                recs_q,
                recs_g,
                tau_fast=safe_tau,
                tau_direct=-0.01,
                delta_arb=chosen_delta_arb,
                tau_both_low=tau_both_low,
                prefer_gemma_state_trace=prefer_gemma_state_trace,
                prefer_clean_sympy=prefer_clean_sympy,
            )

        family_cal[fname] = {
            "val_domains": spec["val_domains"],
            "test_domains": spec["test_domains"],
            "full_escalation_ref": full_ref,
            "calibrated_operating_point": chosen,
        }
        for td in spec["test_domains"]:
            domain_to_tau[td] = float(chosen["tau_conf"])
            domain_to_tau_direct[td] = float(chosen["tau_direct"])

    return {
        "validation_overlap_audit": val_qwen.get("overlap_audit", {}),
        "delta_arb": float(chosen_delta_arb),
        "tau_both_low": float(tau_both_low),
        "prefer_gemma_on_pure_state_trace": prefer_gemma_state_trace,
        "pure_state_trace_val_audit": {
            "n_disagreements": st_n,
            "qwen_acc": st_q_acc,
            "gemma_acc": st_g_acc,
            "diff_arb_acc": st_arb_acc,
            "enabled": prefer_gemma_state_trace,
        },
        "prefer_clean_sympy_on_conflict": prefer_clean_sympy,
        "clean_sympy_val_audit": {
            "n_disagreements": clean_n,
            "clean_acc": clean_acc,
            "enabled": prefer_clean_sympy,
        },
        "delta_arb_sweep": delta_sweep,
        "families": family_cal,
        "locked_domain_tau_conf": domain_to_tau,
        "locked_domain_tau_direct": domain_to_tau_direct,
    }
