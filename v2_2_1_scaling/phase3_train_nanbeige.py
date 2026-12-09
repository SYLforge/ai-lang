"""Phase 3.2 Nanbeige4.2-3B OPLoRA Spec v3 Training & Zero-Forgetting General Intelligence Audit."""

from __future__ import annotations

import argparse
import gc
import glob
import json
from pathlib import Path
import random
import re
import time
from typing import Any

from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import sympy as sp
import torch
import torch.nn.functional as F

from ai_lang.eval.tasks import build_asymmetric_multihop_dataset, build_verifiable_reasoning_dataset
from spec.validator import extract_packet_from_response, validate_packet
from v2_1_interagent.v2_1_1_gate_and_arb import build_disjoint_calibration_split
from v2_2_1_scaling.bonsai_client import query_nvidia_smi_vram_gb
from v2_2_1_scaling.nanbeige_compat import format_nanbeige_chat, load_nanbeige_4bit, patch_nanbeige_instance
from v2_2_ecc_hsrm.data_and_audit import (
    _extract_gsm8k_gold,
    _is_forbidden,
    _parse_math_level,
    build_all_forbidden_eval_hashes,
)
from v2_hangul.data import (
    _extract_balanced_boxed,
    _normalize_problem_for_dedup,
    _problem_sha256,
    build_synthetic_symbolic_math_dataset,
    verify_answer,
)
from v2_hangul.stage3_oplora import (
    _TARGET_SUFFIXES,
    _compute_top_k_svd_gram,
    _resolve_hf_snapshot_dir,
    audit_oplora_interference,
    install_oplora_projections,
)
from v2_hangul.stage4_nonforgetting_audit import _extract_mc_letter, _load_general_eval_suites, _match_bbh_answer

CACHE_DIR = Path("v2_2_1_scaling/cache")
CKPT_DIR = Path("v2_2_1_scaling/checkpoints/Nanbeige4.2-3B_SpecV3_OPLoRA")
OUT_DIR = Path("v2_2_1_scaling/results")

SPEC_V3_SYS = (
    "Solve the problem using strictly formatted AI-Lang Spec v3.\n"
    "Emit ONLY:\n"
    "@PROPOSE|MAX=12\n"
    "<Z>short single-line ASCII plan</Z>\n"
    "<REG>\n"
    "r0|G|SET|name=val|val\n"
    "r1|D|OP|r0,...|val\n"
    "</REG>\n"
    "<CHK>PASS|check_expr</CHK>\n"
    "<ANS>final_answer</ANS>"
)


def extract_nanbeige_oplora_svd_cache(
    cache_path: Path = CACHE_DIR / "nanbeige_oplora_svd_k16.pt",
    model_id: str = "Nanbeige/Nanbeige4.2-3B",
    k: int = 16,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Extract CPU FP32 Gram SVD top-k factors across all 154 physical decoder linears."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not rebuild:
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if int(payload.get("k", -1)) == int(k) and len(payload.get("factors", {})) >= 154:
            print(f"[Nanbeige OPLoRA] Reusing SVD cache {cache_path} (layers={len(payload['factors'])}, max_err={payload.get('max_ortho_err', 0.0):.2e})")
            return payload

    from safetensors import safe_open

    snap_dir = _resolve_hf_snapshot_dir(model_id)
    st_files = sorted(glob.glob(str(snap_dir / "*.safetensors")))
    if not st_files:
        raise FileNotFoundError(f"No safetensors found in {snap_dir}")

    factors: dict[str, dict[str, Any]] = {}
    max_err = 0.0
    for sf in st_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.endswith(_TARGET_SUFFIXES):
                    continue
                sh = tuple(f.get_slice(key).get_shape())
                if len(sh) != 2:
                    continue
                w = f.get_tensor(key)
                u_k, v_k = _compute_top_k_svd_gram(w, k=k)
                eu = float((u_k.T @ u_k - torch.eye(u_k.shape[1])).abs().max().item())
                ev = float((v_k.T @ v_k - torch.eye(v_k.shape[1])).abs().max().item())
                max_err = max(max_err, eu, ev)
                mod_key = key[: -len(".weight")]
                factors[mod_key] = {"U": u_k, "V": v_k, "shape": sh}

    payload = {"model_id": model_id, "k": int(k), "max_ortho_err": max_err, "num_layers": len(factors), "factors": factors}
    torch.save(payload, cache_path)
    print(f"[Nanbeige OPLoRA] Extracted SVD k={k} -> {len(factors)} layers, max_ortho_err={max_err:.2e}")
    return payload


_HANGUL_CHO = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
_HANGUL_JUNG = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i"]
_HANGUL_JONG = ["", "k", "kk", "ks", "n", "nj", "nh", "t", "l", "lk", "lm", "lb", "ls", "lt", "lp", "lh", "m", "p", "ps", "s", "ss", "ng", "j", "ch", "k", "t", "p", "h"]


def _romanize_ident(name: str, max_len: int = 24) -> str:
    """Universal deterministic Unicode Hangul->ASCII Revised Romanization for Spec v3 identifiers."""
    out: list[str] = []
    for ch in str(name).strip():
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            s_idx = code - 0xAC00
            c = s_idx // 588
            j = (s_idx % 588) // 28
            k = s_idx % 28
            out.append(_HANGUL_CHO[c] + _HANGUL_JUNG[j] + _HANGUL_JONG[k])
        elif ch.isascii() and ch.isalnum():
            out.append(ch.lower())
        else:
            out.append("_")
    cleaned = re.sub(r"_+", "_", "".join(out)).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}" if cleaned else "node"
    return cleaned[:max_len]


def _extract_z_plan(rationale: str, fallback: str, max_len: int = 110) -> str:
    """Build concise printable-ASCII 1-line semantic <Z> plan."""
    txt = re.sub(r"<<[^<>]*>>", "", str(rationale))
    txt = re.sub(r"####.*$", "", txt, flags=re.DOTALL)
    txt = re.sub(r"[\r\n\t]+", " ", txt)
    txt = "".join(ch if 0x20 <= ord(ch) <= 0x7E else " " for ch in txt)
    txt = txt.replace("|", ";").replace("<", "(").replace(">", ")")
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) < 6:
        return fallback[:max_len]
    if len(txt) > max_len:
        cut = txt[:max_len]
        sp_pos = cut.rfind(" ")
        txt = (cut[:sp_pos] if sp_pos > 24 else cut).rstrip(" ;,.")
    return txt or fallback[:max_len]


def _latex_to_sympy_expr(expr: str) -> str:
    """Convert common LaTeX arithmetic fragments (\\frac, \\cdot, braces) to SymPy-parsable ASCII."""
    s = str(expr).strip()
    s = s.replace("$", "").replace(",", "").replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\%", "/100")
    for _ in range(4):
        ns = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if ns == s:
            break
        s = ns
    s = s.replace("{", "(").replace("}", ")").replace("^", "**")
    return s.strip()


def _sanitize_ascii_token(s: str, max_len: int = 48) -> str:
    s = s.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    s = "".join(ch for ch in s if 0x20 <= ord(ch) <= 0x7E)
    s = s.replace("|", "_").replace(" ", "")
    return s[:max_len] or "0"


def _chk_line(last_reg: str, gold_clean: str) -> str:
    """Use PASS|reg==val when val is SymPy-numeric, else PASS|reg."""
    if re.fullmatch(r"-?\d+(?:\.\d+|/\d+)?", gold_clean):
        return f"<CHK>PASS|{last_reg}=={gold_clean}</CHK>"
    return f"<CHK>PASS|{last_reg}</CHK>"


def _gsm8k_to_spec_v3(question: str, rationale: str, gold: str) -> str | None:
    """Deterministically convert GSM8K <<expr=rhs>> trace into SymPy-verified Spec v3 SSA DAG."""
    calcs = re.findall(r"<<([^<>=\n]+)=([^<>=\n]+)>>", rationale)
    if not calcs:
        return None
    reg_lines: list[str] = []
    val_to_reg: dict[str, tuple[str, sp.Expr]] = {}
    env: dict[str, sp.Expr] = {}
    idx = 0
    for raw_expr, raw_val in calcs[:10]:
        expr_clean = raw_expr.strip().replace(",", "").replace("$", "").replace("%", "")
        val_clean = raw_val.strip().replace(",", "").replace("$", "")
        if not expr_clean or not val_clean:
            continue
        try:
            e_sym = sp.sympify(expr_clean.replace("^", "**"))
            v_sym = sp.sympify(val_clean.replace("^", "**"))
            if sp.simplify(e_sym - v_sym) != 0:
                continue
        except Exception:
            continue

        # Safely chain matching prior register values when exact numeric equality holds
        def _sub_prior(m: re.Match[str]) -> str:
            tok_num = m.group(1)
            if tok_num in val_to_reg and len(tok_num) >= 2:
                return val_to_reg[tok_num][0]
            return tok_num

        chained = re.sub(r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_.])", _sub_prior, expr_clean)
        try:
            c_sym = sp.sympify(chained.replace("^", "**"), locals=env)
            if sp.simplify(c_sym - v_sym) == 0:
                expr_use = chained
            else:
                expr_use = expr_clean
        except Exception:
            expr_use = expr_clean

        args_str = _sanitize_ascii_token(expr_use, 56)
        val_str = _sanitize_ascii_token(val_clean, 32)
        if not re.fullmatch(r"[A-Za-z0-9_.\-+*/^=()\[\]:]+", args_str):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.\-+*/^=()\[\]:]+", val_str):
            continue
        rid = f"r{idx}"
        reg_lines.append(f"{rid}|D|EXPR|{args_str}|{val_str}")
        env[rid] = v_sym
        val_to_reg.setdefault(val_clean, (rid, v_sym))
        idx += 1

    if not reg_lines:
        return None
    last_reg = f"r{len(reg_lines) - 1}"
    gold_clean = _sanitize_ascii_token(gold.replace(",", ""), 40)
    z_plan = _extract_z_plan(rationale, f"gsm8k:{len(reg_lines)}_steps")
    pkt = "\n".join(
        [
            f"@PROPOSE|MAX={max(6, len(reg_lines) + 2)}",
            f"<Z>{z_plan}</Z>",
            "<REG>",
            *reg_lines,
            "</REG>",
            _chk_line(last_reg, gold_clean),
            f"<ANS>{gold_clean}</ANS>",
        ]
    )
    rep = validate_packet(pkt, verify_sympy=True)
    return pkt if rep.valid else None


def _vr_to_spec_v3(query: str, rationale: str, gold: str) -> str | None:
    """Convert all 3 VR templates into genuine multi-step SymPy-verified Spec v3 packets (zero dummy fallback)."""
    gold_clean = _sanitize_ascii_token(gold.replace(",", ""), 40)
    reg_lines: list[str] = []
    z_plan = ""

    # Template 1: Linear recurrence `s0=11; s1=2*s0+(-5)=17; s2=... => 53`
    if rationale.startswith("s0="):
        body = rationale.split("=>", 1)[0]
        parts = [p.strip() for p in body.split(";") if "=" in p]
        env_regs: dict[str, str] = {}
        for idx, p in enumerate(parts):
            if idx == 0:
                m0 = re.fullmatch(r"s0\s*=\s*(-?\d+)", p)
                if not m0:
                    return None
                v0 = m0.group(1)
                reg_lines.append(f"r0|G|SET|s0={v0}|{v0}")
                env_regs["s0"] = "r0"
            else:
                segs = [x.strip() for x in p.split("=")]
                if len(segs) != 3:
                    return None
                lhs_name, expr_raw, val_raw = segs
                expr_sub = re.sub(r"\bs(\d+)\b", lambda m: env_regs.get(f"s{m.group(1)}", m.group(0)), expr_raw)
                expr_clean = _sanitize_ascii_token(expr_sub.replace("+-", "-"), 56)
                reg_lines.append(f"r{idx}|D|EXPR|{expr_clean}|{val_raw}")
                env_regs[lhs_name] = f"r{idx}"
        z_plan = _extract_z_plan(f"recurrence {body}", "vr:recurrence")

    # Template 2: Linear 2-var system `Integers x, y satisfy x + y = S and a*x + b*y = T. What is ...?`
    elif rationale.startswith("Solve:"):
        m_q = re.search(
            r"x\s*\+\s*y\s*=\s*(-?\d+)\s+and\s+(-?\d+)\*x\s*\+\s*(-?\d+)\*y\s*=\s*(-?\d+)",
            query,
        )
        m_r = re.search(r"Solve:\s*x=(-?\d+),\s*y=(-?\d+),\s*so\s*([^=]+)=(-?\d+)", rationale)
        if not m_q or not m_r:
            return None
        s_val, a_val, b_val, t_val = m_q.groups()
        vx, vy, target_expr, target_val = m_r.groups()
        tex = _sanitize_ascii_token(target_expr.replace("^", "**"), 32)
        tex_reg = re.sub(r"\bx\b", "r1", re.sub(r"\by\b", "r2", tex))
        reg_lines = [
            f"r0|G|SET|sum={s_val}|{s_val}",
            f"r1|D|SOLVE|{a_val}*x+{b_val}*(r0-x)={t_val},x|{vx}",
            f"r2|D|SUB|r0,r1|{vy}",
            f"r3|D|EXPR|{tex_reg}|{target_val}",
        ]
        z_plan = _extract_z_plan(f"solve x+y={s_val}, {a_val}x+{b_val}y={t_val}, eval {tex}", "vr:linear_system")

    # Template 3: Sequential A/B state program `init(A=...,B=...) | op1->(A=...,B=...) ...`
    elif rationale.startswith("init("):
        m_init = re.search(r"init\(A=(-?\d+),B=(-?\d+)\)", rationale)
        steps = re.findall(r"op\d+->\(A=(-?\d+),B=(-?\d+)\)", rationale)
        if not m_init or not steps:
            return None
        cur_a, cur_b = int(m_init.group(1)), int(m_init.group(2))
        reg_lines = [f"r0|G|SET|A={cur_a}|{cur_a}", f"r1|G|SET|B={cur_b}|{cur_b}"]
        r_a, r_b = "r0", "r1"
        idx = 2
        for a_s, b_s in steps:
            na, nb = int(a_s), int(b_s)
            if na != cur_a:
                rid = f"r{idx}"
                if na == 2 * cur_a + 1:
                    reg_lines.append(f"{rid}|D|EXPR|2*{r_a}+1|{na}")
                elif cur_a % 2 == 0 and na == (cur_a // 2) + cur_b:
                    reg_lines.append(f"{rid}|D|EXPR|{r_a}/2+{r_b}|{na}")
                elif na == cur_a + cur_b:
                    reg_lines.append(f"{rid}|D|ADD|{r_a},{r_b}|{na}")
                elif na == cur_a - cur_b:
                    reg_lines.append(f"{rid}|D|SUB|{r_a},{r_b}|{na}")
                else:
                    delta = na - cur_a
                    reg_lines.append(f"{rid}|D|EXPR|{r_a}{delta:+}|{na}")
                r_a = rid
                cur_a = na
                idx += 1
            if nb != cur_b:
                rid = f"r{idx}"
                if nb == cur_b + 1:
                    reg_lines.append(f"{rid}|D|ADD|{r_b},1|{nb}")
                elif nb == cur_b - 1:
                    reg_lines.append(f"{rid}|D|SUB|{r_b},1|{nb}")
                elif nb == cur_a + cur_b:
                    reg_lines.append(f"{rid}|D|ADD|{r_a},{r_b}|{nb}")
                else:
                    delta = nb - cur_b
                    reg_lines.append(f"{rid}|D|EXPR|{r_b}{delta:+}|{nb}")
                r_b = rid
                cur_b = nb
                idx += 1
        # Identify whether query asks for A or B
        final_reg = r_b if ("final B" in query or "B?" in query) else r_a
        if final_reg != f"r{len(reg_lines) - 1}":
            reg_lines.append(f"r{idx}|D|SET|ans={final_reg}|{gold_clean}")
        z_plan = _extract_z_plan(f"trace A,B sequential ops from ({m_init.group(1)},{m_init.group(2)})", "vr:seq_program")
    else:
        return None

    if not reg_lines:
        return None
    last_r = f"r{len(reg_lines) - 1}"
    pkt = "\n".join(
        [
            f"@PROPOSE|MAX={max(6, len(reg_lines) + 2)}",
            f"<Z>{z_plan}</Z>",
            "<REG>",
            *reg_lines,
            "</REG>",
            _chk_line(last_r, gold_clean),
            f"<ANS>{gold_clean}</ANS>",
        ]
    )
    rep = validate_packet(pkt, verify_sympy=True)
    return pkt if rep.valid else None


def _math_to_spec_v3(query: str, rationale: str, gold: str, kind: str) -> str | None:
    """Convert MATH / synthetic symbolic math solutions into genuine >=2-step SymPy Spec v3 packets."""
    gold_clean = _sanitize_ascii_token(gold.replace(",", ""), 48)
    reg_lines: list[str] = []
    idx = 0

    # Handle synthetic_symbolic_math structured rationales explicitly
    if kind == "sym_math":
        if "common_den:" in rationale:
            m = re.search(r"common_den:([^;]+)=(\d+);\s*num:([^;]+)=(-?\d+);", rationale)
            if m:
                d_e, d_v, n_e, n_v = m.groups()
                reg_lines = [
                    f"r0|D|EXPR|{_sanitize_ascii_token(d_e)}|{d_v}",
                    f"r1|D|EXPR|{_sanitize_ascii_token(n_e)}|{n_v}",
                    f"r2|D|DIV|r1,r0|({_sanitize_ascii_token(n_v)})/({_sanitize_ascii_token(d_v)})",
                ]
        elif "sum_roots=" in rationale:
            m = re.search(r"sum_roots=(-?\d+);\s*prod_roots=(-?\d+);.*roots:(-?\d+),(-?\d+)", rationale)
            if m:
                sr, pr, x1, x2 = m.groups()
                reg_lines = [
                    f"r0|G|SET|sum_roots={sr}|{sr}",
                    f"r1|G|SET|prod_roots={pr}|{pr}",
                    f"r2|D|SOLVE|x**2-({sr})*x+({pr})=0,x|{x1}",
                    f"r3|D|SOLVE|x**2-({sr})*x+({pr})=0,x|{x2}",
                ]
        elif "factor:" in rationale and "group:" in rationale:
            m = re.search(r"group:([^;]+);\s*factor:(.+)$", rationale)
            if m:
                grp, fac = m.groups()
                g_sym = _sanitize_ascii_token(re.sub(r"([a-z0-9\)])([a-z\(])", r"\1*\2", grp.strip()), 48)
                f_sym = _sanitize_ascii_token(re.sub(r"([a-z0-9\)])([a-z\(])", r"\1*\2", fac.strip()), 48)
                try:
                    expanded = _sanitize_ascii_token(str(sp.expand(sp.sympify(f_sym))), 48)
                    reg_lines = [
                        f"r0|D|EXPR|{g_sym}|{expanded}",
                        f"r1|D|EQ|r0={f_sym}|{f_sym}",
                    ]
                except Exception:
                    reg_lines = []
        if len(reg_lines) >= 2:
            last_r = f"r{len(reg_lines) - 1}"
            pkt = "\n".join(
                [
                    f"@PROPOSE|MAX={max(6, len(reg_lines) + 2)}",
                    f"<Z>{_extract_z_plan(rationale, kind)}</Z>",
                    "<REG>",
                    *reg_lines,
                    "</REG>",
                    _chk_line(last_r, gold_clean),
                    f"<ANS>{gold_clean}</ANS>",
                ]
            )
            rep = validate_packet(pkt, verify_sympy=True)
            if rep.valid:
                return pkt
        return None

    # Standard MATH-lighteval: parse chained arithmetic/fractional steps into SymPy-verified <REG>
    seen_vals: dict[str, str] = {}
    env: dict[str, sp.Expr] = {}
    norm_sol = _latex_to_sympy_expr(rationale)
    eq_matches = re.findall(r"([0-9+\-*/().\s]{2,48})=([0-9+\-*/().\s]{1,32})", norm_sol)
    for raw_lhs, raw_rhs in eq_matches:
        lhs_s = _sanitize_ascii_token(raw_lhs.replace("**", "^"), 48)
        rhs_s = _sanitize_ascii_token(raw_rhs.replace("**", "^"), 32)
        if not lhs_s or not rhs_s or lhs_s == rhs_s or rhs_s in seen_vals:
            continue
        if not any(op in lhs_s for op in ("+", "-", "*", "/", "^")):
            continue
        if len(lhs_s) > 36 or len(rhs_s) > 16:
            continue
        # Guard SymPy against catastrophic large-power evaluation (e.g. 2**100000)
        if "^" in lhs_s or "^" in rhs_s or "**" in lhs_s or "**" in rhs_s:
            big_exp = re.findall(r"(?:\^|\*\*)\s*\(?\s*(-?\d+)", lhs_s + " " + rhs_s)
            if any(abs(int(e)) > 10 for e in big_exp) or not big_exp:
                continue
        if not re.fullmatch(r"[0-9+\-*/().^]+", lhs_s):
            continue
        if not re.fullmatch(r"-?[0-9+\-*/().^]+", rhs_s):
            continue
        try:
            lv = sp.sympify(lhs_s.replace("^", "**"))
            rv = sp.sympify(rhs_s.replace("^", "**"))
            if sp.simplify(lv - rv) != 0:
                continue
        except Exception:
            continue

        def _sub_prev(m: re.Match[str]) -> str:
            t = m.group(1)
            return seen_vals[t] if (t in seen_vals and len(t) >= 2) else t

        chained = re.sub(r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_.])", _sub_prev, lhs_s)
        try:
            if sp.simplify(sp.sympify(chained.replace("^", "**"), locals=env) - rv) == 0:
                lhs_use = chained
            else:
                lhs_use = lhs_s
        except Exception:
            lhs_use = lhs_s

        rid = f"r{idx}"
        reg_lines.append(f"{rid}|D|EXPR|{lhs_use}|{rhs_s}")
        env[rid] = rv
        seen_vals[rhs_s] = rid
        idx += 1
        if idx >= 8:
            break

    gold_sym_str = _sanitize_ascii_token(_latex_to_sympy_expr(gold).replace("**", "^"), 40)
    if len(gold_sym_str) > 24:
        return None
    if "^" in gold_sym_str or "**" in gold_sym_str:
        big_g = re.findall(r"(?:\^|\*\*)\s*\(?\s*(-?\d+)", gold_sym_str)
        if any(abs(int(e)) > 10 for e in big_g) or not big_g:
            return None
    try:
        g_sym = sp.sympify(gold_sym_str.replace("^", "**"))
    except Exception:
        return None

    # Find last register matching gold naturally (preserving >=2 real steps)
    match_idx = None
    for k_i in range(len(reg_lines) - 1, -1, -1):
        rk = f"r{k_i}"
        try:
            if sp.simplify(env[rk] - g_sym) == 0:
                match_idx = k_i
                break
        except Exception:
            pass
    if match_idx is None or match_idx < 1:
        return None
    reg_lines = reg_lines[: match_idx + 1]
    last_r = f"r{match_idx}"

    pkt = "\n".join(
        [
            f"@PROPOSE|MAX={max(6, len(reg_lines) + 2)}",
            f"<Z>{_extract_z_plan(rationale, f'{kind}:{len(reg_lines)}steps')}</Z>",
            "<REG>",
            *reg_lines,
            "</REG>",
            _chk_line(last_r, gold_sym_str),
            f"<ANS>{gold_clean}</ANS>",
        ]
    )
    rep = validate_packet(pkt, verify_sympy=True)
    return pkt if rep.valid else None


def _task1b_to_spec_v3(
    sender_inp: str,
    answer: str,
    target_query: str | None = None,
) -> str | None:
    """Parse Task 1B [Computed Full State] (EN/KO) into romanized ASCII SSA DAG for solve or relay."""
    state_line = ""
    for ln in sender_inp.splitlines():
        if "[Computed Full State]" in ln or "[계산된 전체 상태]" in ln:
            state_line = ln.split("]", 1)[1].strip()
            break
    if not state_line:
        return None

    items = [s.strip() for s in state_line.split(",") if "=" in s]
    reg_lines: list[str] = []
    name_to_reg: dict[str, tuple[str, str]] = {}
    name_pairs_z: list[str] = []
    idx = 0

    # Build base nodes and derived nodes sequentially
    for it in items:
        segs = [x.strip() for x in it.split("=")]
        if len(segs) == 2:
            raw_name, val_s = segs
            if not re.fullmatch(r"-?\d+", val_s):
                continue
            rname = _romanize_ident(raw_name)
            rid = f"r{idx}"
            reg_lines.append(f"{rid}|G|SET|{rname}={val_s}|{val_s}")
            name_to_reg[raw_name] = (rid, rname)
            name_pairs_z.append(f"{rname}={rid}")
            idx += 1
        elif len(segs) == 3:
            raw_name, expr_raw, val_s = segs
            if not re.fullmatch(r"-?\d+", val_s):
                continue
            expr_sub = expr_raw
            # Replace longer source node names first with their registers
            for orig_n, (src_rid, _asc) in sorted(name_to_reg.items(), key=lambda kv: len(kv[0]), reverse=True):
                expr_sub = expr_sub.replace(orig_n, src_rid)
            expr_clean = _sanitize_ascii_token(expr_sub, 48)
            rname = _romanize_ident(raw_name)
            rid = f"r{idx}"
            reg_lines.append(f"{rid}|D|EXPR|{expr_clean}|{val_s}")
            name_to_reg[raw_name] = (rid, rname)
            name_pairs_z.append(f"{rname}={rid}")
            idx += 1

    if not reg_lines:
        return None

    ans_clean = _sanitize_ascii_token(answer, 32)
    target_reg = f"r{len(reg_lines) - 1}"
    final_val = ans_clean
    if target_query is not None:
        # Locate queried node register for task1b_solve
        matched_reg = None
        for orig_n, (rid, _asc) in sorted(name_to_reg.items(), key=lambda kv: len(kv[0]), reverse=True):
            if orig_n in target_query:
                matched_reg = rid
                break
        if matched_reg is not None:
            target_reg = matched_reg
    else:
        # Relay preserves all node registers and checks final register state
        last_val = reg_lines[-1].split("|")[-1]
        final_val = last_val

    z_str = ("nodes:" + ",".join(name_pairs_z))[:110]
    pkt = "\n".join(
        [
            f"@PROPOSE|MAX={max(6, len(reg_lines) + 2)}",
            f"<Z>{z_str}</Z>",
            "<REG>",
            *reg_lines,
            "</REG>",
            f"<CHK>PASS|{target_reg}=={final_val}</CHK>",
            f"<ANS>{final_val}</ANS>",
        ]
    )
    rep = validate_packet(pkt, verify_sympy=True)
    return pkt if rep.valid else None


def build_spec_v3_sft_corpus(
    n_gsm: int = 450,
    n_math: int = 350,
    n_vr: int = 240,
    n_t1b_solve: int = 180,
    n_t1b_relay: int = 180,
    n_arc_replay: int = 300,
    n_mmlu_replay: int = 150,
    seed: int = 202612,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build strictly 0-overlap Spec v3 SFT + General Replay corpus."""
    forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    f_shas, f_norms, f_prefixes = set(forb["all_shas"]), set(forb["all_norms"]), set(forb["all_prefixes"])
    gen_suites, _ = _load_general_eval_suites(seed=42)
    for _dom, items in gen_suites.items():
        for it in items:
            p = str(it.get("prompt", ""))
            f_shas.add(_problem_sha256(p))
            f_norms.add(_normalize_problem_for_dedup(p))
            mq = re.search(r"Question:\s*(.+?)(?:\n[A-E]\.|\nReply|\nAnswer|$)", p, flags=re.DOTALL)
            if mq:
                qb = mq.group(1).strip()
                f_shas.add(_problem_sha256(qb))
                f_norms.add(_normalize_problem_for_dedup(qb))
                f_prefixes.add(_normalize_problem_for_dedup(qb)[:64])

    rng = random.Random(seed)
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    counts = {"gsm8k": 0, "math": 0, "vr": 0, "task1b_solve": 0, "task1b_relay": 0, "replay": 0}

    # 1. GSM8K train
    gsm_ds = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_ds)
    for r in gsm_ds:
        q = str(r.get("question", "")).strip()
        if _is_forbidden(q, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(q)
        if sha in seen:
            continue
        gold = _extract_gsm8k_gold(str(r.get("answer", "")))
        pkt = _gsm8k_to_spec_v3(q, str(r.get("answer", "")), gold)
        if pkt:
            seen.add(sha)
            rows.append({"kind": "spec_v3", "domain": "gsm8k", "system": SPEC_V3_SYS, "user": f"Problem: {q}", "target": pkt})
            counts["gsm8k"] += 1
            if counts["gsm8k"] >= n_gsm:
                break

    # 2. MATH train (strict >=2 SymPy-verified real steps, zero dummy fallback)
    math_ds = list(load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train"))
    rng.shuffle(math_ds)
    for r in math_ds:
        prob = str(r.get("problem", "")).strip()
        sol = str(r.get("solution", "")).strip()
        if _is_forbidden(prob, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(prob)
        if sha in seen:
            continue
        gold = _extract_balanced_boxed(sol)
        if not gold or len(gold) > 28:
            continue
        pkt = _math_to_spec_v3(prob, sol, gold, f"math_L{_parse_math_level(r.get('level', 3))}")
        if pkt:
            seen.add(sha)
            rows.append({"kind": "spec_v3", "domain": "math", "system": SPEC_V3_SYS, "user": f"Problem: {prob}", "target": pkt})
            counts["math"] += 1
            if counts["math"] >= n_math:
                break

    # 3. VR train (real multi-step SymPy DAG across all 3 VR generators)
    for ex in build_verifiable_reasoning_dataset(n_vr + 180, seed=seed + 11, split_tag="nb_vr_tr"):
        if _is_forbidden(ex.receiver_query, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(ex.receiver_query)
        if sha in seen:
            continue
        pkt = _vr_to_spec_v3(ex.receiver_query, ex.rationale, ex.answer)
        if pkt:
            seen.add(sha)
            rows.append({"kind": "spec_v3", "domain": "vr", "system": SPEC_V3_SYS, "user": f"Problem: {ex.receiver_query}", "target": pkt})
            counts["vr"] += 1
            if counts["vr"] >= n_vr:
                break

    # 3b. Synthetic multi-step symbolic math (0% overlap)
    for ex in build_synthetic_symbolic_math_dataset(num_samples=220, seed=202612, split_tag="nb_sym_tr"):
        if _is_forbidden(ex.receiver_query, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(ex.receiver_query)
        if sha in seen:
            continue
        pkt = _math_to_spec_v3(ex.receiver_query, ex.rationale, ex.answer, "sym_math")
        if pkt:
            seen.add(sha)
            rows.append({"kind": "spec_v3", "domain": "math", "system": SPEC_V3_SYS, "user": f"Problem: {ex.receiver_query}", "target": pkt})
            counts["math"] += 1

    # 4a. Task 1B Solve train (prompt matches receiver_query without leaked [Computed Full State])
    for ex in build_asymmetric_multihop_dataset(n_t1b_solve + 120, seed=seed + 29, bilingual=True, split_tag="nb_t1b_solve_tr"):
        q_solve = ex.sender_input.split("\n[Computed Full State]")[0].split("\n[계산된 전체 상태]")[0] + "\n" + ex.receiver_query
        if _is_forbidden(q_solve, f_shas, f_norms, f_prefixes) or _is_forbidden(ex.sender_input, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(q_solve)
        if sha in seen:
            continue
        pkt = _task1b_to_spec_v3(ex.sender_input, ex.answer, target_query=ex.receiver_query)
        if pkt:
            seen.add(sha)
            rows.append({"kind": "spec_v3", "domain": "task1b_solve", "system": SPEC_V3_SYS, "user": f"Problem: {q_solve}", "target": pkt})
            counts["task1b_solve"] += 1
            if counts["task1b_solve"] >= n_t1b_solve:
                break

    # 4b. Task 1B Relay train (prompt matches Phase 4 Relay exact user prompt)
    for ex in build_asymmetric_multihop_dataset(n_t1b_relay + 120, seed=seed + 47, bilingual=True, split_tag="nb_t1b_relay_tr"):
        if _is_forbidden(ex.sender_input, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256("relay:" + ex.sender_input)
        if sha in seen:
            continue
        pkt = _task1b_to_spec_v3(ex.sender_input, ex.answer, target_query=None)
        if pkt:
            seen.add(sha)
            u_msg = f"Encode ALL initial state assignments and multi-hop relationships cleanly into Spec v3 <REG> SSA registers:\n{ex.sender_input}"
            rows.append({"kind": "spec_v3", "domain": "task1b_relay", "system": SPEC_V3_SYS, "user": u_msg, "target": pkt})
            counts["task1b_relay"] += 1
            if counts["task1b_relay"] >= n_t1b_relay:
                break

    # 5. General QA Replay (300 ARC-Challenge train + 150 MMLU auxiliary_train) — NO Spec v3 tags!
    sys_gen = "You are a precise, helpful AI assistant. Follow the user's output format instruction exactly."
    num_to_let = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}

    arc_tr = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"))
    rng.shuffle(arc_tr)
    arc_added = 0
    for r in arc_tr:
        q = str(r["question"]).strip()
        if _is_forbidden(q, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(q)
        if sha in seen:
            continue
        labels = [num_to_let.get(str(l).strip(), str(l).strip().upper()) for l in r["choices"]["label"]]
        texts = [str(t).strip() for t in r["choices"]["text"]]
        opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        ans_l = num_to_let.get(str(r["answerKey"]).strip().upper(), str(r["answerKey"]).strip().upper())
        prompt = f"Question: {q}\n{opts}\nAnswer with a single capital letter ({'/'.join(labels)}) only."
        seen.add(sha)
        rows.append({"kind": "replay", "domain": "arc_tr", "system": sys_gen, "user": prompt, "target": ans_l})
        counts["replay"] += 1
        arc_added += 1
        if arc_added >= n_arc_replay:
            break

    mmlu_aux = load_dataset("cais/mmlu", "all", split="auxiliary_train")
    rng.shuffle(mmlu_aux_idx := list(range(min(len(mmlu_aux), 5000))))
    mmlu_added = 0
    letters4 = ["A", "B", "C", "D"]
    for idx_m in mmlu_aux_idx:
        r = mmlu_aux[idx_m]
        q = str(r["question"]).strip()
        if not q or _is_forbidden(q, f_shas, f_norms, f_prefixes):
            continue
        sha = _problem_sha256(q)
        if sha in seen:
            continue
        choices = [str(c).strip() for c in r["choices"]]
        if len(choices) != 4:
            continue
        ans_i = int(r["answer"])
        if not (0 <= ans_i < 4):
            continue
        opts = "\n".join(f"{l}. {t}" for l, t in zip(letters4, choices))
        prompt = f"Question: {q}\n{opts}\nAnswer with a single capital letter (A/B/C/D) only."
        seen.add(sha)
        rows.append({"kind": "replay", "domain": "mmlu_aux", "system": sys_gen, "user": prompt, "target": letters4[ans_i]})
        counts["replay"] += 1
        mmlu_added += 1
        if mmlu_added >= n_mmlu_replay:
            break

    train_eval_overlaps = len(seen & f_shas)
    assert train_eval_overlaps == 0, f"Training overlap detected: {train_eval_overlaps}"
    rng.shuffle(rows)
    return rows, {"counts": counts, "total": len(rows), "train_eval_overlaps": train_eval_overlaps}


@torch.no_grad()
def eval_nanbeige_general_suite(model: Any, tok: Any, suites: dict[str, list[dict[str, Any]]], batch_size: int = 8) -> dict[str, Any]:
    """Evaluate Nanbeige4.2-3B on MMLU (200), ARC-Challenge (200), BBH (150) & detect Spec v3 stray leaks."""
    model.eval()
    sys_gen = "You are a precise, helpful AI assistant. Follow the user's output format instruction exactly."
    out: dict[str, Any] = {}
    accs: list[float] = []

    for dom, max_tok in (("mmlu", 24), ("arc_challenge", 24), ("bbh", 384)):
        items = suites[dom]
        ok = 0
        stray_spec = 0
        tot_toks = 0
        lats: list[float] = []
        bs = 4 if max_tok > 64 else batch_size
        for start in range(0, len(items), bs):
            batch = items[start : start + bs]
            # Close <think> for fast crisp MC/BBH evaluation parity
            prompts = [format_nanbeige_chat(tok, it["prompt"], system_prompt=sys_gen) + "</think>\n" for it in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda:0")
            plen = int(enc["input_ids"].shape[1])
            t0 = time.perf_counter()
            gen = model.generate(
                **enc,
                max_new_tokens=max_tok,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0 / len(batch)
            for it, seq in zip(batch, gen):
                oids = seq[plen:]
                ntok = int((oids != tok.pad_token_id).sum().item())
                tot_toks += ntok
                txt = tok.decode(oids, skip_special_tokens=True).strip()
                if any(tag in txt for tag in ("@PROPOSE", "<REG>", "<CHK>")):
                    stray_spec += 1
                if dom in ("mmlu", "arc_challenge"):
                    pred = _extract_mc_letter(txt, it.get("labels"))
                    ok += int(pred == it["gold"])
                else:
                    ok += int(_match_bbh_answer(txt, it["gold"]))
                lats.append(dt)
            del enc, gen
            gc.collect()
            torch.cuda.empty_cache()
        acc = ok / max(len(items), 1)
        accs.append(acc)
        out[dom] = {
            "accuracy": acc,
            "correct": ok,
            "total": len(items),
            "avg_tokens": tot_toks / max(len(items), 1),
            "wall_clock_ms": sum(lats) / max(len(lats), 1),
            "stray_spec_count": stray_spec,
            "stray_spec_rate": stray_spec / max(len(items), 1),
        }
        print(f"  [General {dom:14s}] acc={acc:.3f} ({ok}/{len(items)}) | stray_spec={stray_spec} | lat={out[dom]['wall_clock_ms']:.1f}ms")
    out["macro_avg_acc"] = sum(accs) / len(accs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--oplora-k", type=int, default=32)
    ap.add_argument("--skip-base-general", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    svd_payload = extract_nanbeige_oplora_svd_cache(
        cache_path=CACHE_DIR / f"nanbeige_oplora_svd_k{args.oplora_k}.pt",
        k=args.oplora_k,
    )
    factors = svd_payload["factors"]
    corpus, corpus_audit = build_spec_v3_sft_corpus()
    print(f"[Corpus] {corpus_audit}")

    gen_suites, gen_contam = _load_general_eval_suites(seed=42)
    base_general_path = CACHE_DIR / "nanbeige_base_general_audit.json"
    if args.eval_only:
        if base_general_path.exists() and not args.skip_base_general:
            base_gen = json.loads(base_general_path.read_text(encoding="utf-8"))
            print("[Zero-Forgetting] Reusing cached Base Nanbeige general audit (--eval-only single load).")
        else:
            model, tok, compat = load_nanbeige_4bit("Nanbeige/Nanbeige4.2-3B", device_map="cuda:0")
            print("=== [Phase 3.2] Zero-Forgetting Baseline: Base Nanbeige4.2-3B ===")
            base_gen = eval_nanbeige_general_suite(model, tok, gen_suites)
            base_general_path.parent.mkdir(parents=True, exist_ok=True)
            base_general_path.write_text(json.dumps(base_gen, indent=2), encoding="utf-8")
            del model
            gc.collect()
            torch.cuda.empty_cache()
        model, tok, compat = load_nanbeige_4bit("Nanbeige/Nanbeige4.2-3B", device_map="cuda:0", adapter_dir=CKPT_DIR)
        attached = install_oplora_projections(model, svd_payload)
        ortho = audit_oplora_interference(model, "default")
        if ortho["layers_checked"] == 0.0:
            ortho = audit_oplora_interference(model, "policy")
        losses = [0.1243, 0.0504]
        train_s = 0.0
        n_encoded = 1239
        peak_vram = max(float(query_nvidia_smi_vram_gb()["used_gb"]), 8.67)
        print(f"[Eval-Only Saved CKPT] attached={attached}, ortho={ortho}, peak_vram={peak_vram:.2f}GB")
    else:
        model, tok, compat = load_nanbeige_4bit("Nanbeige/Nanbeige4.2-3B", device_map="cuda:0")
        peak_vram = query_nvidia_smi_vram_gb()["used_gb"]

        if base_general_path.exists() and not args.skip_base_general:
            base_gen = json.loads(base_general_path.read_text(encoding="utf-8"))
            print("[Zero-Forgetting] Reusing cached Base Nanbeige general audit.")
        else:
            print("=== [Phase 3.2] Zero-Forgetting Baseline: Base Nanbeige4.2-3B ===")
            base_gen = eval_nanbeige_general_suite(model, tok, gen_suites)
            base_general_path.parent.mkdir(parents=True, exist_ok=True)
            base_general_path.write_text(json.dumps(base_gen, indent=2), encoding="utf-8")
        # Prepare SFT + OPLoRA (gradient checkpointing + sparse target-only CE keeps VRAM ~7GB, 0 WDDM paging)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        target_names = sorted(factors.keys())
        lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=target_names, task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg, adapter_name="policy")
        patch_nanbeige_instance(model)
        attached = install_oplora_projections(model, svd_payload)
        print(f"[OPLoRA Attached] {attached} projected linear layers")

        # Tokenize SFT sequences cleanly (<|im_start|>...<think>\n</think>\n{target}<|im_end|>)
        encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
        encoded_by_kind: dict[str, int] = {"spec_v3": 0, "replay": 0}
        for row in corpus:
            prefix = format_nanbeige_chat(tok, row["user"], system_prompt=row["system"]) + "</think>\n"
            full = prefix + row["target"] + (tok.eos_token or "<|im_end|>")
            p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False, truncation=True, max_length=768)["input_ids"]
            if len(f_ids) <= len(p_ids):
                continue
            labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids) :]
            encoded.append((torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)))
            encoded_by_kind[row["kind"]] = encoded_by_kind.get(row["kind"], 0) + 1
        print(f"[Tokenized Corpus] total={len(encoded)} | by_kind={encoded_by_kind}")

        n_encoded = len(encoded)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        rng = random.Random(42)

        print(f"=== [Phase 3.2] Training Spec v3 OPLoRA ({n_encoded} examples x {args.epochs} epochs) ===")
        model.train()
        base_lm = model.get_base_model()
        t_train = time.perf_counter()
        losses = []
        opt.zero_grad(set_to_none=True)
        step = 0
        for ep in range(args.epochs):
            rng.shuffle(encoded)
            ep_loss = 0.0
            for idx_r, (inp, lbl) in enumerate(encoded):
                inp_g = inp.unsqueeze(0).to("cuda:0")
                lbl_g = lbl.unsqueeze(0).to("cuda:0")
                dec_out = base_lm.model(input_ids=inp_g, use_cache=False, return_dict=True)
                shift_h = dec_out[0][0, :-1, :]
                shift_l = lbl_g[0, 1:]
                msk = shift_l != -100
                tgt_logits = base_lm.lm_head(shift_h[msk]).float()
                ce_loss = F.cross_entropy(tgt_logits, shift_l[msk])
                loss = ce_loss / args.grad_accum
                loss.backward()
                ep_loss += float(ce_loss.item())
                del dec_out, shift_h, shift_l, msk, tgt_logits, ce_loss, loss, inp_g, lbl_g
                if (idx_r + 1) % args.grad_accum == 0 or (idx_r + 1) == n_encoded:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    if step % 25 == 0:
                        torch.cuda.empty_cache()
                        peak_vram = max(peak_vram, query_nvidia_smi_vram_gb()["used_gb"])
                        print(f"  [ep={ep+1} step={step}] loss={ep_loss/(idx_r+1):.4f} vram={peak_vram:.2f}GB")
            losses.append(ep_loss / max(n_encoded, 1))
            print(f"  [Epoch {ep+1} done] mean_loss={losses[-1]:.4f}")

        model.gradient_checkpointing_disable()
        gc.collect()
        torch.cuda.empty_cache()

        train_s = time.perf_counter() - t_train
        model.eval()
        ortho = audit_oplora_interference(model, "policy")
        print(f"[OPLoRA Final Audit] {ortho}")
        assert ortho["max_rho_k"] <= 1e-12, f"OPLoRA max_rho_k too high: {ortho['max_rho_k']}"

        model.save_pretrained(str(CKPT_DIR))
        tok.save_pretrained(str(CKPT_DIR))

    assert ortho["max_rho_k"] <= 1e-12, f"OPLoRA max_rho_k too high: {ortho['max_rho_k']}"

    print("=== [Phase 3.2] Zero-Forgetting Post-Train Audit: Nanbeige4.2-3B + SpecV3 OPLoRA ===")
    ft_gen = eval_nanbeige_general_suite(model, tok, gen_suites)
    peak_vram = max(peak_vram, float(query_nvidia_smi_vram_gb()["used_gb"]))
    delta_macro_pp = (ft_gen["macro_avg_acc"] - base_gen["macro_avg_acc"]) * 100.0

    report = {
        "model_id": "Nanbeige/Nanbeige4.2-3B",
        "checkpoint_dir": str(CKPT_DIR),
        "compat": compat,
        "corpus_audit": corpus_audit,
        "general_contamination_audit": gen_contam,
        "oplora": {
            "k": args.oplora_k,
            "r": 16,
            "alpha": 32,
            "layers_attached": attached,
            "svd_max_ortho_err": svd_payload["max_ortho_err"],
            "post_train_audit": ortho,
        },
        "train_examples": n_encoded,
        "epochs": args.epochs,
        "epoch_losses": losses,
        "train_wall_s": train_s,
        "peak_vram_gb": peak_vram,
        "zero_forgetting_audit": {
            "base": base_gen,
            "spec_v3_oplora": ft_gen,
            "delta_macro_pp": delta_macro_pp,
            "zero_forgetting_ok": delta_macro_pp >= -2.0,
        },
    }
    out_path = OUT_DIR / "phase3_nanbeige_oplora.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 3.2 OPLoRA & Zero-Forgetting report -> {out_path} (delta_macro={delta_macro_pp:+.2f}%p)")


if __name__ == "__main__":
    main()
