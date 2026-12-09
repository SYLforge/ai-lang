"""Phase 3.4 Constrained Decoding (+FC/+VC) vs Unconstrained Ablation on Disjoint Val (N=190)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch

from spec.validator import (
    SpecV3ConstrainedLogitsProcessor,
    build_repair_envelope,
    extract_packet_from_response,
    select_truncation_index,
    validate_packet,
)
from v2_1_interagent.v2_1_1_gate_and_arb import build_disjoint_calibration_split
from v2_2_1_scaling.bonsai_client import LlamaServerManager, query_nvidia_smi_vram_gb, resolve_gguf_path
from v2_2_1_scaling.nanbeige_compat import format_nanbeige_chat, load_nanbeige_4bit
from v2_2_1_scaling.phase3_nl_baselines import _select_bonsai_model
from v2_2_1_scaling.phase3_train_nanbeige import SPEC_V3_SYS
from v2_hangul.data import verify_answer

CKPT_ADAPTER_DIR = Path("v2_2_1_scaling/checkpoints/Nanbeige4.2-3B_SpecV3_OPLoRA")
OUT_DIR = Path("v2_2_1_scaling/results")
SPEC_DIR = Path("spec")


def build_bonsai_repair_prompt(problem: str, repair_env: str) -> list[dict[str, str]]:
    sys_msg = (
        "You are an AI-Lang Spec v3 Zero-Shot solver & repair engine.\n"
        "Solve the CURRENT problem cleanly (ignore any numbers outside the current problem) and emit ONLY a valid Spec v3 packet:\n"
        "@PROPOSE|MAX=12\n"
        "<Z>concise 1-line plan</Z>\n"
        "<REG>\n"
        "r0|G|SET|var=<number>|<number>\n"
        "r1|D|EXPR|<arithmetic_expr_using_r0>|<computed_value>\n"
        "</REG>\n"
        "<CHK>PASS|r1</CHK>\n"
        "<ANS><final_answer_for_current_problem></ANS>\n"
        "Rules:\n"
        "- Keep <think> concise (derive math once, do NOT debate op names).\n"
        "- Use SET for givens and EXPR (or ADD/SUB/MUL/DIV/SOLVE) for ALL derived formulas/percentages/fractions.\n"
        "- Pure 1-byte ASCII only, sequential r0,r1,..., NO spaces around '|' or ',', valid SymPy equality on D lines.\n"
        "- If a Verified Truncated Prefix is provided, continue sequentially from its registers or fix any mistake cleanly."
    )
    user_msg = f"Problem:\n{problem}\n\nVerified Truncated Prefix:\n{repair_env}"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


@torch.no_grad()
def _eval_nanbeige_val(
    model: Any,
    tok: Any,
    val_items: list[Any],
    constrained: bool,
    batch_size: int = 4,
    max_new_tokens: int = 320,
) -> dict[str, Any]:
    correct = 0
    valid_cnt = 0
    sympy_checked = 0
    sympy_passed = 0
    wall_list: list[float] = []
    tok_list: list[int] = []
    flagged_items: list[tuple[Any, str]] = []

    for start in range(0, len(val_items), batch_size):
        batch = val_items[start : start + batch_size]
        prompts = [format_nanbeige_chat(tok, f"Problem: {ex.receiver_query}", system_prompt=SPEC_V3_SYS) + "</think>\n" for ex in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
        plen = int(enc["input_ids"].shape[1])

        procs = [SpecV3ConstrainedLogitsProcessor(tok, prompt_len=plen)] if constrained else None
        t0 = time.perf_counter()
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            logits_processor=procs,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / len(batch)

        for b_i, ex in enumerate(batch):
            gen_ids = gen[b_i, plen:].tolist()
            while gen_ids and gen_ids[-1] == tok.pad_token_id and tok.pad_token_id != tok.eos_token_id:
                gen_ids.pop()
            tok_list.append(len(gen_ids))
            wall_list.append(dt)
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            pkt_txt = extract_packet_from_response(txt)
            rep = validate_packet(pkt_txt, verify_sympy=True)
            valid_cnt += int(rep.valid)
            sympy_checked += rep.sympy_checked
            sympy_passed += rep.sympy_passed
            ans = rep.packet.answer if rep.packet else ""
            ok = bool(verify_answer(ans or txt, ex.answer, ex.task_type))
            correct += int(ok)
            if (not rep.valid) or (not ok) or (rep.earliest_h_reg is not None):
                if rep.packet is not None:
                    cut = select_truncation_index(rep.packet, rep)
                    env_txt = build_repair_envelope(rep.packet, cut)
                else:
                    env_txt = "@REPAIR@r0|MAX=12\n<Z>parse_fail_clean_restart</Z>\n<REG>"
                flagged_items.append((ex, env_txt))

    n = max(len(val_items), 1)
    return {
        "summary": {
            "n": len(val_items),
            "accuracy": correct / n,
            "spec_v3_valid_rate": valid_cnt / n,
            "broken_rate": 1.0 - (valid_cnt / n),
            "sympy_d_valid_rate": sympy_passed / max(sympy_checked, 1),
            "avg_tokens": sum(tok_list) / n,
            "avg_wall_ms": sum(wall_list) / n,
        },
        "flagged_items": flagged_items,
    }


def _eval_bonsai_repair_subset(
    srv: LlamaServerManager,
    flagged: list[tuple[Any, str]],
    grammar: str | None,
) -> dict[str, Any]:
    correct = 0
    valid_cnt = 0
    sympy_checked = 0
    sympy_passed = 0
    toks: list[int] = []
    speeds: list[float] = []
    walls: list[float] = []

    for ex, env_txt in flagged:
        msgs = build_bonsai_repair_prompt(ex.receiver_query, env_txt)
        resp = srv.chat(
            msgs,
            max_tokens=1536,
            reasoning_effort="medium",
            temperature=0.0,
            grammar=grammar,
            timeout_s=180.0,
        )
        pkt_txt = extract_packet_from_response(resp.text)
        rep = validate_packet(pkt_txt, verify_sympy=True)
        valid_cnt += int(rep.valid)
        sympy_checked += rep.sympy_checked
        sympy_passed += rep.sympy_passed
        ans = rep.packet.answer if rep.packet else (resp.content or resp.text)
        correct += int(bool(verify_answer(ans, ex.answer, ex.task_type)))
        toks.append(resp.completion_tokens)
        speeds.append(resp.decode_tok_s)
        walls.append(resp.wall_ms)

    n = max(len(flagged), 1)
    return {
        "n": len(flagged),
        "accuracy": correct / n,
        "spec_v3_valid_rate": valid_cnt / n,
        "broken_rate": 1.0 - (valid_cnt / n),
        "sympy_d_valid_rate": sympy_passed / max(sympy_checked, 1),
        "avg_tokens": sum(toks) / n,
        "avg_decode_tok_s": sum(speeds) / n,
        "avg_wall_ms": sum(walls) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--ctx-size", type=int, default=2560)
    ap.add_argument("--max-repair-items", type=int, default=45)
    ap.add_argument("--reuse-nanbeige", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "phase3_constrained_ablation.json"
    val_suites, _ = build_disjoint_calibration_split(seed=20261)
    val_items = val_suites["gsm8k"] + val_suites["math500"] + val_suites["vr"] + val_suites["task1b_solve"]

    if args.reuse_nanbeige and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        nb_unconst_sum = prev["nanbeige_unconstrained"]
        nb_const_sum = prev["nanbeige_constrained_fcvc"]
        nb_vram = float(prev.get("peak_vram_nanbeige_gb", 0.0))
        s1_val_cache = Path("v2_2_1_scaling/cache/phase4_s1_val.json")
        val_s1 = json.loads(s1_val_cache.read_text(encoding="utf-8"))
        val_by_id = {ex.example_id: ex for ex in val_items}
        flagged_pool = [
            (val_by_id[row["example_id"]], row["repair_envelope"])
            for row in val_s1
            if (not row["all_verified_gd"] or not row["s1_correct"]) and row["example_id"] in val_by_id
        ][: args.max_repair_items]
        print(f"=== [Phase 3.4] Reused Nanbeige Val ({len(flagged_pool)} flagged from phase4_s1_val.json) ===", flush=True)
    else:
        print("=== [Phase 3.4] Nanbeige4.2-3B + OPLoRA: Unconstrained vs +FC/+VC on Disjoint Val (190) ===")
        model, tok, _ = load_nanbeige_4bit("Nanbeige/Nanbeige4.2-3B", device_map="cuda:0", adapter_dir=CKPT_ADAPTER_DIR)
        nb_unconst = _eval_nanbeige_val(model, tok, val_items, constrained=False, batch_size=args.batch_size)
        nb_const = _eval_nanbeige_val(model, tok, val_items, constrained=True, batch_size=args.batch_size)
        nb_vram = query_nvidia_smi_vram_gb()["used_gb"]
        del model
        gc.collect()
        torch.cuda.empty_cache()

        nb_unconst_sum = nb_unconst["summary"]
        nb_const_sum = nb_const["summary"]
        print("[Nanbeige Unconstrained]", nb_unconst_sum)
        print("[Nanbeige +FC/+VC]      ", nb_const_sum)
        flagged_pool = nb_const["flagged_items"][: args.max_repair_items]

    repo_id, gguf_file, use_mtp = _select_bonsai_model()
    gguf_path = resolve_gguf_path(repo_id, gguf_file)
    gbnf_think = (SPEC_DIR / "ai_lang_think.gbnf").read_text(encoding="utf-8")

    print(f"=== [Phase 3.4] Ternary-Bonsai-27B Zero-Shot Repair ({len(flagged_pool)} flagged): Unconstrained vs +FC/+VC GBNF ===")
    with LlamaServerManager(gguf_path, ctx_size=args.ctx_size, use_mtp=use_mtp, kv_cache_type="q8_0") as srv:
        b_unconst = _eval_bonsai_repair_subset(srv, flagged_pool, grammar=None)
        b_const = _eval_bonsai_repair_subset(srv, flagged_pool, grammar=gbnf_think)
        b_vram = query_nvidia_smi_vram_gb()["used_gb"]

    print("[Bonsai Unconstrained]", b_unconst)
    print("[Bonsai +FC/+VC GBNF] ", b_const)

    report = {
        "val_total": len(val_items),
        "nanbeige_unconstrained": nb_unconst_sum,
        "nanbeige_constrained_fcvc": nb_const_sum,
        "nanbeige_broken_rate_reduction_pp": (nb_unconst_sum["broken_rate"] - nb_const_sum["broken_rate"]) * 100.0,
        "nanbeige_acc_delta_pp": (nb_const_sum["accuracy"] - nb_unconst_sum["accuracy"]) * 100.0,
        "bonsai_unconstrained": b_unconst,
        "bonsai_constrained_fcvc": b_const,
        "bonsai_broken_rate_reduction_pp": (b_unconst["broken_rate"] - b_const["broken_rate"]) * 100.0,
        "bonsai_acc_delta_pp": (b_const["accuracy"] - b_unconst["accuracy"]) * 100.0,
        "peak_vram_nanbeige_gb": nb_vram,
        "peak_vram_bonsai_gb": b_vram,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 3.4 Constrained Decoding Ablation -> {out_path}")


if __name__ == "__main__":
    main()
