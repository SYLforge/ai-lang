"""Phase 2 Co-Resident Smoke Test: Nanbeige4.2-3B (4-bit NF4 + OPLoRA) + Ternary-Bonsai-27B (llama-server MTP) on 16GB RTX 5080."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

from peft import LoraConfig, get_peft_model
import torch

from spec.validator import extract_packet_from_response, validate_packet
from v2_1_interagent.v2_1_1_gate_and_arb import build_disjoint_calibration_split
from v2_2_1_scaling.bonsai_client import LlamaServerManager, query_nvidia_smi_vram_gb, resolve_gguf_path
from v2_2_1_scaling.nanbeige_compat import format_nanbeige_chat, load_nanbeige_4bit
from v2_hangul.data import verify_answer
from v2_hangul.stage3_oplora import _compute_top_k_svd_gram, audit_oplora_interference, install_oplora_projections

OUT_DIR = Path("v2_2_1_scaling/results")
SPEC_DIR = Path("spec")


def _build_quick_dummy_svd_cache(model: torch.nn.Module, k: int = 16, max_layers: int = 6) -> dict[str, dict[str, Any]]:
    """Fast CPU SVD cache over first N linear layers for OPLoRA smoke backward check."""
    factors: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if len(factors) >= max_layers:
            break
        if isinstance(mod, torch.nn.Linear) and any(
            name.endswith(s) for s in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        ):
            w = mod.weight
            # Dequantize 4-bit weights cleanly if needed for smoke check
            try:
                import bitsandbytes.functional as bnb_F

                if hasattr(w, "quant_state") and w.quant_state is not None:
                    w_fp = bnb_F.dequantize_4bit(w.data, w.quant_state).float().cpu()
                else:
                    w_fp = w.detach().float().cpu()
            except Exception:
                w_fp = w.detach().float().cpu()
            u_k, v_k = _compute_top_k_svd_gram(w_fp, k=k)
            factors[name] = {"U": u_k, "V": v_k, "shape": tuple(w_fp.shape)}
    return factors


def _eval_bonsai_val50(
    gguf_path: str,
    val_items: list[Any],
    use_mtp: bool,
    ctx_size: int = 8192,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    correct = 0
    toks: list[int] = []
    speeds: list[float] = []
    wall_list: list[float] = []
    per_dom: dict[str, list[int]] = {}
    vram_peak = 0.0

    with LlamaServerManager(gguf_path, ctx_size=ctx_size, use_mtp=use_mtp, kv_cache_type="q8_0") as srv:
        vram_peak = max(vram_peak, query_nvidia_smi_vram_gb()["used_gb"])
        for i, ex in enumerate(val_items):
            resp = srv.chat(
                [
                    {"role": "system", "content": "You are a helpful math assistant. End your final answer inside \\boxed{...}."},
                    {"role": "user", "content": ex.receiver_query},
                ],
                max_tokens=max_tokens,
                reasoning_effort="medium",
                temperature=0.0,
            )
            ok = bool(verify_answer(resp.content or resp.text, ex.answer, ex.task_type))
            correct += int(ok)
            toks.append(resp.completion_tokens)
            speeds.append(resp.decode_tok_s)
            wall_list.append(resp.wall_ms)
            per_dom.setdefault(ex.task_type, []).append(int(ok))
            if (i + 1) % 10 == 0:
                vram_peak = max(vram_peak, query_nvidia_smi_vram_gb()["used_gb"])
                print(f"  [Val50 {i+1}/{len(val_items)}] acc={correct/(i+1):.1%} tok/s={sum(speeds)/len(speeds):.1f} vram={vram_peak:.2f}GB")

    return {
        "n": len(val_items),
        "accuracy": correct / max(len(val_items), 1),
        "per_domain": {k: sum(v) / len(v) for k, v in per_dom.items()},
        "avg_completion_tokens": sum(toks) / max(len(toks), 1),
        "avg_decode_tok_s": sum(speeds) / max(len(speeds), 1),
        "avg_wall_ms": sum(wall_list) / max(len(wall_list), 1),
        "peak_vram_gb": vram_peak,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--vram-limit-gb", type=float, default=13.5)
    ap.add_argument("--compare-bonsai2", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gguf_25 = resolve_gguf_path("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
    gbnf_strict = (SPEC_DIR / "ai_lang.gbnf").read_text(encoding="utf-8")
    gbnf_think = (SPEC_DIR / "ai_lang_think.gbnf").read_text(encoding="utf-8")

    val_suites, _ = build_disjoint_calibration_split(seed=20261)
    smoke_10 = val_suites["gsm8k"][:10]

    report: dict[str, Any] = {
        "gguf_bonsai_25": gguf_25,
        "vram_limit_gb": args.vram_limit_gb,
    }

    print("=== [Phase 2] Launching Co-Resident Bonsai-2.5-27B (PTQ1_0-mtp) ===")
    with LlamaServerManager(gguf_25, ctx_size=args.ctx_size, use_mtp=True, kv_cache_type="q8_0") as srv:
        vram_bonsai_only = query_nvidia_smi_vram_gb()
        print(f"[VRAM Bonsai-2.5 only] used={vram_bonsai_only['used_gb']:.2f} GB")

        # Test GBNF constrained decoding in 3 modes
        gbnf_prompt = (
            "Emit ONLY a valid AI-Lang Spec v3 packet solving: A box has 6 pens at $3 each plus $4 shipping. Find total.\n"
            "Format:\n@PROPOSE|MAX=8\n<Z>plan</Z>\n<REG>\nr0|G|SET|x=6|6\n...\n</REG>\n<CHK>PASS|expr</CHK>\n<ANS>val</ANS>"
        )
        gbnf_tests: dict[str, Any] = {}
        for mode_name, eff, gram in [
            ("none_strict_gbnf", "none", gbnf_strict),
            ("medium_think_gbnf", "medium", gbnf_think),
            ("medium_strict_gbnf", "medium", gbnf_strict),
        ]:
            try:
                r = srv.chat(
                    [{"role": "user", "content": gbnf_prompt}],
                    max_tokens=512,
                    reasoning_effort=eff,
                    temperature=0.0,
                    grammar=gram,
                    timeout_s=60.0,
                )
                pkt_txt = extract_packet_from_response(r.text)
                val_rep = validate_packet(pkt_txt)
                gbnf_tests[mode_name] = {
                    "ok": True,
                    "valid_spec_v3": val_rep.valid,
                    "errors": val_rep.errors,
                    "tok_s": r.decode_tok_s,
                    "tokens": r.completion_tokens,
                    "wall_ms": r.wall_ms,
                    "answer": val_rep.packet.answer if val_rep.packet else None,
                    "sample": pkt_txt[:300],
                }
            except Exception as exc:
                gbnf_tests[mode_name] = {"ok": False, "error": str(exc)}
            print(f"[GBNF {mode_name}]", gbnf_tests[mode_name])

        report["bonsai_only_vram"] = vram_bonsai_only
        report["gbnf_tests"] = gbnf_tests

        # Load Nanbeige4.2-3B CO-RESIDENT on the SAME GPU (0-ms swap!)
        print("=== [Phase 2] Loading Co-Resident Nanbeige4.2-3B (4-bit NF4) ===")
        t0 = time.perf_counter()
        model, tok, compat_info = load_nanbeige_4bit("Nanbeige/Nanbeige4.2-3B", device_map="cuda:0")
        load_ms = (time.perf_counter() - t0) * 1000.0
        vram_coresident_idle = query_nvidia_smi_vram_gb()
        print(f"[Nanbeige compat] {compat_info} | load={load_ms:.0f}ms")
        print(f"[VRAM Co-Resident idle] used={vram_coresident_idle['used_gb']:.2f} GB")

        # 10-sample Nanbeige inference
        prompts = [
            format_nanbeige_chat(tok, f"Solve step by step and end with \\boxed{{...}}.\nQuestion: {ex.receiver_query}")
            for ex in smoke_10
        ]
        nb_correct = 0
        nb_toks: list[int] = []
        t_gen = time.perf_counter()
        vram_peak = vram_coresident_idle["used_gb"]
        for bs_start in range(0, len(prompts), 2):
            batch_p = prompts[bs_start : bs_start + 2]
            enc = tok(batch_p, return_tensors="pt", padding=True).to("cuda:0")
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=768,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            vram_peak = max(vram_peak, query_nvidia_smi_vram_gb()["used_gb"])
            in_len = int(enc["input_ids"].shape[1])
            for j in range(len(batch_p)):
                gen_ids = out[j, in_len:]
                nb_toks.append(int((gen_ids != tok.pad_token_id).sum().item()))
                txt = tok.decode(gen_ids, skip_special_tokens=True)
                ok = bool(verify_answer(txt, smoke_10[bs_start + j].answer, "gsm8k"))
                nb_correct += int(ok)
            del enc, out
            torch.cuda.empty_cache()
        nb_ms = (time.perf_counter() - t_gen) * 1000.0
        vram_after_infer = query_nvidia_smi_vram_gb()["used_gb"]
        print(f"[VRAM after Nanbeige 10-sample infer] current={vram_after_infer:.2f} GB, peak={vram_peak:.2f} GB")

        # Ping Bonsai while Nanbeige stays loaded (true co-resident 0-ms ping!)
        ping = srv.chat(
            [{"role": "user", "content": gbnf_prompt}],
            max_tokens=384,
            reasoning_effort="none",
            temperature=0.0,
            grammar=gbnf_strict,
        )
        vram_peak = max(vram_peak, query_nvidia_smi_vram_gb()["used_gb"])

        # Attach OPLoRA + verify backward while Bonsai stays loaded!
        gc.collect()
        torch.cuda.empty_cache()
        factors = _build_quick_dummy_svd_cache(model, k=16, max_layers=6)
        svd_payload = {"k": 16, "factors": factors}
        lcfg = LoraConfig(r=16, lora_alpha=32, target_modules=list(factors.keys()))
        peft_m = get_peft_model(model, lcfg, adapter_name="policy")
        n_attached = install_oplora_projections(peft_m, svd_payload)
        batch_ids = tok("Question: 6*3+4=?\nAnswer:", return_tensors="pt").to("cuda:0")
        peft_m.train()
        out_tr = peft_m(**batch_ids, labels=batch_ids["input_ids"])
        out_tr.loss.backward()
        grad_ok = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in peft_m.parameters() if p.requires_grad)
        ortho = audit_oplora_interference(peft_m, "policy")
        vram_peak = max(vram_peak, query_nvidia_smi_vram_gb()["used_gb"])

        print(f"[Co-Resident 10-Sample + OPLoRA Backward] nb_acc={nb_correct}/10 | grad_ok={grad_ok} | ortho={ortho} | PEAK_VRAM={vram_peak:.2f} GB")
        assert vram_peak <= args.vram_limit_gb, f"Peak VRAM {vram_peak:.2f} GB > limit {args.vram_limit_gb:.2f} GB!"

        report["coresident"] = {
            "compat_info": compat_info,
            "nanbeige_load_ms": load_ms,
            "idle_vram_gb": vram_coresident_idle["used_gb"],
            "peak_coresident_vram_gb": vram_peak,
            "vram_budget_ok": vram_peak <= args.vram_limit_gb,
            "nanbeige_10_acc": nb_correct / 10.0,
            "nanbeige_10_avg_toks": sum(nb_toks) / len(nb_toks),
            "nanbeige_10_wall_ms": nb_ms,
            "bonsai_coresident_ping_tok_s": ping.decode_tok_s,
            "oplora_smoke_layers": n_attached,
            "oplora_backward_grad_ok": grad_ok,
            "oplora_ortho_audit": ortho,
        }

        del peft_m, model
        gc.collect()
        torch.cuda.empty_cache()

    # Optional Bonus: Bonsai-2.5 vs Bonsai-2 head-to-head on 50 Disjoint Val math items
    if args.compare_bonsai2:
        val50 = val_suites["gsm8k"][:25] + val_suites["math500"][:25]
        print("=== [Bonus] Benchmarking Bonsai-2.5-27B vs Bonsai-2-27B on Disjoint Val 50 ===")
        res_25 = _eval_bonsai_val50(gguf_25, val50, use_mtp=True, ctx_size=args.ctx_size)
        gguf_20 = resolve_gguf_path("prism-ml/Ternary-Bonsai-2-27B-gguf", "Ternary-Bonsai-2-27B-PTQ1_0.gguf")
        res_20 = _eval_bonsai_val50(gguf_20, val50, use_mtp=False, ctx_size=args.ctx_size)
        winner = "Ternary-Bonsai-2-27B" if res_20["accuracy"] > res_25["accuracy"] else "Ternary-Bonsai-2.5-27B"
        report["bonsai_val50_comparison"] = {
            "bonsai_2_5": res_25,
            "bonsai_2_0": res_20,
            "winner": winner,
        }
        print(f"[Val50 Winner] {winner} (2.5={res_25['accuracy']:.1%}, 2.0={res_20['accuracy']:.1%})")

    out_path = OUT_DIR / "phase2_coresident_smoke.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 2 report -> {out_path}")


if __name__ == "__main__":
    main()
