"""Sequential 4-bit NF4 GPU & PoE evaluation pipeline for AI-Lang 2.3.0-beta.

Includes:
  - Pre-Fused `W_anchor` & `b` GPU caching (`W_anchor @ h + b`) + real μs benchmarks.
  - Multiplier-free 6-stage butterfly FWHT-64 + 27-byte `AR` packets + 60/60 firewall.
  - Active `0-ms HSRM` error-gradient toxic-anchor suppression (`g_err` -> `W_anchor @ g_err`)
    + `< 0.25 ms` CUDA-Graph fused benchmark + Val Blind-Top4 vs HSRM-Guided vs NoSupp comparison.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import torch
from transformers import LogitsProcessorList

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.gemma_overlay import (
    GEMMA4_DIALECT,
    GEMMA4_MODEL_ID,
    format_gemma4_chat,
    get_gemma4_eos_ids,
    load_gemma4_text_4bit,
)
from v2_1_interagent.protocol import AILangPacketV21, QWEN35_DIALECT, encode_packet_to_ids
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_1_interagent.v2_1_1_gate_and_arb import StopAfterAnswerProcessor
from v2_2_ecc_hsrm.evidentiality_and_ecc import check_deterministic_parity
from v2_2_ecc_hsrm.hsrm import (
    BatchedHSRMEnsemble,
    RichLogprobCollector,
    load_hsrm_ensemble,
)
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_3_0_beta.anchors import (
    ANCHOR_FAMILIES,
    ANCHOR_PACKET_BYTES,
    WhitenedAnchorSpace,
    benchmark_anchor_and_fwht,
    build_zero_overlap_anchor_bank,
    decode_anchor_residual,
    encode_anchor_residual,
    orthogonal_distance,
    run_beta_firewall_60,
    select_orthogonal_anchor_directive,
    validate_anchor_packet_firewall,
)
from v2_3_0_beta.sculptor import (
    LastHiddenCollector,
    StopCodeFenceProcessor,
    answers_equivalent,
    benchmark_fused_hsrm_anchor_fwht,
    build_chisel2_prompt,
    build_chisel3_prompt,
    build_chisel3_py_prompt,
    calibrate_beta_on_val,
    compute_generation_confidence,
    compute_hsrm_error_gradients,
    evaluate_beta_policy,
    extract_sculptor_answer,
    is_fast_path_eligible,
    safe_exec_sympy_code,
    select_hsrm_guided_directive,
    verify_zero_numeric_examples,
)
from v2_hangul.data import verify_answer
from v2_hangul.infer import AILangReasoner


CACHE_DIR = Path("v2_3_0_beta/cache")
RESULTS_DIR = Path("v2_3_0_beta/results")
V22_VAL_CACHE = Path("v2_2_ecc_hsrm/cache/val_gemma_all.json")
V22_TEST_CACHE = Path("v2_2_ecc_hsrm/cache/test_gemma_v22.json")
V22_ROLLOUT_CACHE = Path("v2_2_ecc_hsrm/cache/hsrm_rollouts.pt")
V22_TEST_ROLLOUT_CACHE = Path("v2_2_ecc_hsrm/cache/partial_test_qwen.pt")
V22_HSRM_CKPT = Path("v2_2_ecc_hsrm/checkpoints/hsrm_probe.pt")
TEXTMAS_RESULT = Path("results/v2_1_interagent/stageA_textmas_baselines.json")
V22_RESULT = Path("results/v2_2_ecc_hsrm/v2_2_ecc_hsrm.json")
ADAPTER_DIR = Path("release/hf_adapter")

TEST_3DOM_MATH = ("gsm8k", "math500", "v1_p3_mix")
TEST_5DOM_ALL = ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay")


def _cleanup_cuda_scope() -> None:
    gc.collect()
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _load_or_build_anchor_bank(force_rebuild: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bank_path = CACHE_DIR / "anchor_bank_64.json"
    if bank_path.exists() and not force_rebuild:
        with open(bank_path, "r", encoding="utf-8") as f:
            bank = json.load(f)
        if (
            int(bank.get("k", 0)) == 64
            and int(bank.get("train_eval_overlaps", -1)) == 0
            and len({a["family"] for a in bank.get("anchors", [])}) == 64
        ):
            return bank
    bank = build_zero_overlap_anchor_bank(k=64, seed=20265)
    with open(bank_path, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)
    return bank


def _load_val_and_test_solve() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with open(V22_VAL_CACHE, "r", encoding="utf-8") as f:
        val_records = list(json.load(f)["val_records"])
    for r in val_records:
        r["split"] = "val"
    with open(V22_TEST_CACHE, "r", encoding="utf-8") as f:
        all_test = list(json.load(f)["records"])
    test_solve = []
    for r in all_test:
        if r["domain"] != "task1b_relay":
            r["split"] = "test"
            test_solve.append(r)
    return val_records, test_solve


def _load_cached_hsrm_tensors_map() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Load exact cached `(states[4,3,2560], scalars[24])` by `example_id` across Val + Test."""
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    roll = torch.load(V22_ROLLOUT_CACHE, map_location="cpu", weights_only=False)
    for idx, rec in enumerate(roll["val_records"]):
        eid = str(rec["example_id"])
        out[eid] = (roll["val_states"][idx], roll["val_scalars"][idx])

    t_roll = torch.load(V22_TEST_ROLLOUT_CACHE, map_location="cpu", weights_only=False)
    t_states = t_roll["states"]
    t_scalars = t_roll["scalars"]
    for idx, rec in enumerate(t_roll["records"]):
        eid = str(rec["example_id"])
        st = t_states[idx] if isinstance(t_states, list) else t_states[idx]
        sc = t_scalars[idx] if isinstance(t_scalars, list) else t_scalars[idx]
        out[eid] = (st, sc)
    return out


def _select_preflight_items(val_records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick 2 gsm8k + 2 math500 + 2 vr from Disjoint Val (1 likely Fast-Path, 1 likely Sculptor)."""
    picked: list[dict[str, Any]] = []
    for dom in ("gsm8k", "math500", "vr"):
        dom_recs = [r for r in val_records if r["domain"] == dom]
        fast = [r for r in dom_recs if is_fast_path_eligible(r, tau_fast=0.78)]
        esc = [r for r in dom_recs if not is_fast_path_eligible(r, tau_fast=0.78)]
        if fast:
            picked.append(fast[0])
        if esc:
            picked.append(esc[0])
        while len([p for p in picked if p["domain"] == dom]) < 2 and len(dom_recs) >= 2:
            for r in dom_recs:
                if r not in picked:
                    picked.append(r)
                    break
    assert len(picked) == 6
    return picked


def _needs_chisel2(rec: dict[str, Any]) -> bool:
    max_tau = 0.88 if rec["domain"] in ("gsm8k", "svamp_ood") else 0.84
    return not is_fast_path_eligible(rec, tau_fast=max_tau)


def _needs_chisel3(rec: dict[str, Any], c2_res: dict[str, Any]) -> bool:
    if not c2_res or not c2_res.get("ans"):
        return True
    if bool(c2_res.get("is_cutoff", False)) or not bool(c2_res.get("parity_ok", True)):
        return True
    if not answers_equivalent(str(rec.get("qwen_ans", "")), str(c2_res.get("ans", ""))):
        return True
    return max(float(rec.get("hsrm_prob", 0.0)), float(c2_res.get("conf", 0.0))) < 0.78


def _format_reg_summary(rec: dict[str, Any], max_regs: int = 4) -> str:
    """Compact `<REG>` step string used ONLY for Ablation A (`ortho=False`)."""
    events = (rec.get("packet") or {}).get("events", [])
    regs = [str(ev.get("payload", "")).strip() for ev in events if ev.get("type") == "REG" and str(ev.get("payload", "")).strip()]
    return " | ".join(regs[:max_regs])


def _extract_anchor_space(
    model: Any,
    tok: Any,
    chat_fn: Callable[[Any, str, str], str],
    anchor_bank: dict[str, Any],
    model_tag: str,
    batch_size: int = 4,
    vram_limit_gb: float = 10.0,
) -> tuple[WhitenedAnchorSpace, float]:
    """Compute Pre-Fused `W_anchor` (`64 x d`) & `b` from the model's own 64 anchor embeddings."""
    anchors = anchor_bank["anchors"]
    prompts = [chat_fn(tok, "Analyze the problem structure concisely.", a["text"]) for a in anchors]
    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    h_list: list[torch.Tensor] = []
    peak_vram = 0.0
    model.eval()
    with LastHiddenCollector(model) as hc:
        hc.capture_mode = "prefill_seq"
        hc.enabled = True
        for start in range(0, len(prompts), batch_size):
            batch_p = prompts[start : start + batch_size]
            enc = tok(
                batch_p,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
                add_special_tokens=False,
            ).to("cuda")
            seq_len = int(enc["input_ids"].shape[1])
            _reset_stale_rope_deltas(model)
            with torch.inference_mode():
                out = model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    use_cache=False,
                )
            h_b = hc.extract_prefill_positions([seq_len - 1] * len(batch_p))
            h_list.append(h_b)
            hc.reset()
            del enc, out, h_b
            clear_cuda_cache()
            peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"anchor_{model_tag}_{start}"))

    anchor_h = torch.cat(h_list, dim=0)
    space = WhitenedAnchorSpace(anchor_h, ridge=1e-2, model_tag=model_tag).to("cuda")
    return space, float(peak_vram)


def _extract_chisel1_residuals_and_hsrm_grads(
    reasoner: AILangReasoner,
    anchor_space: WhitenedAnchorSpace,
    records: Sequence[dict[str, Any]],
    hsrm_tensor_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], float]:
    """Extract Chisel 1 `r_1`, encode 27B FWHT AR packets, compute HSRM error gradients & fused timings."""
    model = reasoner.model
    tok = reasoner.tokenizer
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    seqs: list[list[int]] = []
    ex_ids: list[str] = []
    for rec in records:
        p_txt = _format_qwen_chat(tok, reasoner.sys_ai, rec["query"])
        p_ids = tok.encode(p_txt, add_special_tokens=False)[-512:]
        pkt = AILangPacketV21.from_dict(rec["packet"])
        z_ids = encode_packet_to_ids(pkt, tok, QWEN35_DIALECT, include_z_end=True)[:256]
        seqs.append(p_ids + z_ids)
        ex_ids.append(str(rec["example_id"]))

    r1_tensors: dict[str, torch.Tensor] = {}
    wire_pkts: dict[str, bytes] = {}
    peak_vram = 0.0
    model.eval()
    with LastHiddenCollector(model) as hc:
        hc.capture_mode = "prefill_seq"
        hc.enabled = True
        for start in range(0, len(seqs), batch_size):
            b_seqs = seqs[start : start + batch_size]
            b_ids = ex_ids[start : start + batch_size]
            max_l = max(len(s) for s in b_seqs)
            inp = torch.full((len(b_seqs), max_l), pad_id, dtype=torch.long, device="cuda")
            attn = torch.zeros((len(b_seqs), max_l), dtype=torch.long, device="cuda")
            for bi, s in enumerate(b_seqs):
                inp[bi, max_l - len(s) :] = torch.tensor(s, dtype=torch.long, device="cuda")
                attn[bi, max_l - len(s) :] = 1
            _reset_stale_rope_deltas(model)
            with torch.inference_mode():
                out = model(input_ids=inp, attention_mask=attn, use_cache=False)
            h_b = hc.extract_prefill_positions([max_l - 1] * len(b_seqs))
            # Single Pre-Fused GEMV `W_anchor @ h + b`
            r_b = anchor_space.project(h_b)
            for bi, ex_id in enumerate(b_ids):
                r_vec = r_b[bi].half().cpu()
                pkt_bytes = encode_anchor_residual(r_vec.float())
                ok_fw, reason = validate_anchor_packet_firewall(pkt_bytes)
                if not ok_fw:
                    raise RuntimeError(f"Chisel 1 wire validation failed on {ex_id}: {reason}")
                r1_tensors[ex_id] = r_vec
                wire_pkts[ex_id] = pkt_bytes
            hc.reset()
            del inp, attn, out, h_b, r_b
            clear_cuda_cache()
            peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"chisel1_r1_{start}"))
            if (start + len(b_seqs)) % 80 == 0 or start + len(b_seqs) == len(seqs):
                print(f"[phase3a:r1] {start + len(b_seqs)}/{len(seqs)} vram={peak_vram:.2f}GB", flush=True)

    # Active 0-ms HSRM Error-Gradient Extraction & Fused CUDA-Graph Benchmarks
    probes, _ = load_hsrm_ensemble(str(V22_HSRM_CKPT), device="cuda")
    batched_hsrm = BatchedHSRMEnsemble.from_probes(probes).to("cuda").eval()

    st_list = torch.stack([torch.as_tensor(hsrm_tensor_map[eid][0], dtype=torch.float16) for eid in ex_ids], dim=0)
    sc_list = torch.stack([torch.as_tensor(hsrm_tensor_map[eid][1], dtype=torch.float32) for eid in ex_ids], dim=0)
    grad_out = compute_hsrm_error_gradients(batched_hsrm, st_list, sc_list, anchor_space, batch_size=32)

    bm_anchor_fwht = benchmark_anchor_and_fwht(anchor_space, device="cuda", n_iters=1000)
    bm_fused = benchmark_fused_hsrm_anchor_fwht(batched_hsrm, anchor_space, st_list[:1], sc_list[:1], n_iters=2000)
    latency_benchmarks = {**bm_anchor_fwht, **bm_fused}
    peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context="hsrm_grad_and_bench"))

    out_map: dict[str, dict[str, Any]] = {}
    for idx, ex_id in enumerate(ex_ids):
        out_map[ex_id] = {
            "r": r1_tensors[ex_id],
            "g_anchor": grad_out["g_anchor"][idx].half().cpu(),
            "hsrm_grad_prob": float(grad_out["probs"][idx].item()),
            "wire_packet": wire_pkts[ex_id],
            "wire_bytes": len(wire_pkts[ex_id]),
        }

    del probes, batched_hsrm, st_list, sc_list, grad_out
    clear_cuda_cache()
    return out_map, latency_benchmarks, float(peak_vram)


def _run_batched_sculptor(
    model: Any,
    tok: Any,
    chat_fn: Callable[[Any, str, str], str],
    eos_ids_list: Sequence[int],
    anchor_space: WhitenedAnchorSpace,
    items: Sequence[dict[str, Any]],
    prompt_specs: dict[str, tuple[str, str]],
    non_math_max_new: int,
    math_max_new: int,
    suppress_tokens: list[int] | None = None,
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "chisel2",
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run batched generation with `StopAfterAnswerProcessor`, `RichLogprobCollector`, and `LastHiddenCollector`."""
    if not items:
        return {}, 0.0

    tok.padding_side = "left"
    eos_set = set(int(e) for e in eos_ids_list)
    eos_list = sorted(eos_set)
    primary_eos = eos_list[0]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)

    prompts_by_id: dict[str, str] = {}
    rec_by_id: dict[str, dict[str, Any]] = {}
    for rec in items:
        ex_id = str(rec["example_id"])
        rec_by_id[ex_id] = rec
        s_msg, u_msg = prompt_specs[ex_id]
        prompts_by_id[ex_id] = chat_fn(tok, s_msg, u_msg)

    non_math_ids = sorted((r["example_id"] for r in items if r["domain"] != "math500"), key=lambda k: len(prompts_by_id[k]))
    math_ids = sorted((r["example_id"] for r in items if r["domain"] == "math500"), key=lambda k: len(prompts_by_id[k]))
    batches: list[tuple[list[str], int]] = []
    for st in range(0, len(non_math_ids), batch_size):
        batches.append((non_math_ids[st : st + batch_size], int(non_math_max_new)))
    for st in range(0, len(math_ids), batch_size):
        batches.append((math_ids[st : st + batch_size], int(math_max_new)))

    out_map: dict[str, dict[str, Any]] = {}
    peak_vram = 0.0
    done = 0
    model.eval()
    anchor_space.to("cuda")

    with LastHiddenCollector(model) as hc:
        hc.capture_mode = "generate"
        hc.enabled = True
        for b_ids, b_max_new in batches:
            b_prompts = [prompts_by_id[k] for k in b_ids]
            enc = tok(
                b_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=768,
                add_special_tokens=False,
            ).to("cuda")
            prompt_len = int(enc["input_ids"].shape[1])
            stop_proc = StopAfterAnswerProcessor(tok, prompt_len, primary_eos)
            lp_proc = RichLogprobCollector(batch_size=len(b_ids), max_steps=b_max_new, device="cuda")

            gen_kwargs: dict[str, Any] = {
                **enc,
                "max_new_tokens": b_max_new,
                "do_sample": False,
                "pad_token_id": pad_id,
                "eos_token_id": eos_list,
                "logits_processor": LogitsProcessorList([stop_proc, lp_proc]),
                "use_cache": True,
            }
            if suppress_tokens:
                gen_kwargs["suppress_tokens"] = list(suppress_tokens)

            _reset_stale_rope_deltas(model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**gen_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0

            gen_only = out_ids[:, prompt_len:].detach().cpu().tolist()
            active_lens: list[int] = []
            hit_limits: list[bool] = []
            step_indices: list[int] = []
            n_steps = max(len(v) for v in hc._step_buf.values()) if hc._step_buf else 1
            for seq in gen_only:
                eos_pos = next((p for p, tid in enumerate(seq) if tid in eos_set or tid == pad_id), None)
                if eos_pos is None:
                    a_len = len(seq)
                    hit_lim = a_len >= b_max_new
                else:
                    a_len = eos_pos
                    hit_lim = False
                active_lens.append(max(1, a_len))
                hit_limits.append(hit_lim)
                step_indices.append(max(0, min(a_len, n_steps - 1)))

            h_b = hc.extract_generate_boundary(step_indices)
            r_b = anchor_space.project(h_b)
            sum_len = max(1, sum(active_lens))

            for bi, ex_id in enumerate(b_ids):
                rec = rec_by_id[ex_id]
                a_len = active_lens[bi]
                raw_txt = tok.decode(gen_only[bi][:a_len], skip_special_tokens=True)
                ext = extract_sculptor_answer(raw_txt, hit_token_limit=hit_limits[bi])
                ans = ext["ans"]
                par_ok, par_reason = check_deterministic_parity(rec["query"], ans, rec["task_type"])

                v_steps = max(1, min(a_len, int(lp_proc.stats.shape[1])))
                lp_slice = lp_proc.stats[bi, :v_steps, :]
                mean_top1_lp = float(lp_slice[:, 0].mean().item())
                mean_margin = float(lp_slice[:, 1].mean().item())
                conf = compute_generation_confidence(
                    mean_top1_lp=mean_top1_lp,
                    mean_margin=mean_margin,
                    has_explicit_tag=bool(ext["has_explicit_tag"]),
                    is_cutoff=bool(ext["is_cutoff"]),
                    det_parity_ok=bool(par_ok),
                )
                r_vec = r_b[bi].half().cpu()
                pkt_bytes = encode_anchor_residual(r_vec.float())
                ok_fw, fw_reason = validate_anchor_packet_firewall(pkt_bytes)
                if not ok_fw:
                    raise RuntimeError(f"{tag} wire validation failed on {ex_id}: {fw_reason}")

                out_map[ex_id] = {
                    "ans": ans,
                    "raw": raw_txt,
                    "source": ext["source"],
                    "has_explicit_tag": bool(ext["has_explicit_tag"]),
                    "is_cutoff": bool(ext["is_cutoff"]),
                    "parity_ok": bool(par_ok),
                    "parity_reason": str(par_reason),
                    "conf": float(conf),
                    "mean_top1_lp": mean_top1_lp,
                    "mean_margin": mean_margin,
                    "gen_tokens": int(a_len),
                    "ms": float(wall_ms * (a_len / sum_len)),
                    "r": r_vec,
                    "wire_packet": pkt_bytes,
                    "wire_bytes": len(pkt_bytes),
                }

            hc.reset()
            del enc, out_ids, lp_proc, h_b, r_b
            clear_cuda_cache()
            vram_now = check_vram_guard(vram_limit_gb, context=f"{tag}_{done}")
            peak_vram = max(peak_vram, vram_now)
            done += len(b_ids)
            if done % 32 == 0 or done == len(items):
                print(f"[{tag}] {done}/{len(items)} vram={vram_now:.2f}GB", flush=True)

    return out_map, float(peak_vram)


def _stage1_qwen_rl(
    anchor_bank: dict[str, Any],
    items: Sequence[dict[str, Any]],
    hsrm_tensor_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any], float]:
    """Isolated function scope for Qwen-RL Chisel 1 + Active HSRM gradient extraction."""
    reasoner = AILangReasoner.from_pretrained(str(ADAPTER_DIR), load_in_4bit=True, device="cuda")
    q_rl_space, v_a = _extract_anchor_space(
        reasoner.model,
        reasoner.tokenizer,
        _format_qwen_chat,
        anchor_bank,
        "qwen_rl",
        batch_size=4,
        vram_limit_gb=vram_limit_gb,
    )
    r1_map, latency_bm, v_r1 = _extract_chisel1_residuals_and_hsrm_grads(
        reasoner,
        q_rl_space,
        items,
        hsrm_tensor_map=hsrm_tensor_map,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
    )
    peak_vram = max(v_a, v_r1)
    space_state = q_rl_space.to_state_dict()
    del reasoner, q_rl_space
    return space_state, r1_map, latency_bm, float(peak_vram)


def _build_c2_prompts_for_items(
    items: Sequence[dict[str, Any]],
    r1_map: dict[str, dict[str, Any]],
    anchor_fams: Sequence[str],
    mode: str = "hsrm_guided",
) -> tuple[dict[str, tuple[str, str]], list[float]]:
    specs: dict[str, tuple[str, str]] = {}
    false_supp_rates: list[float] = []
    for rec in items:
        eid = str(rec["example_id"])
        if mode == "hsrm_guided":
            r1_dec = decode_anchor_residual(r1_map[eid]["wire_packet"])
            g_anc = r1_map[eid]["g_anchor"].float()
            directive = select_hsrm_guided_directive(r1_dec, g_anc, anchor_families=anchor_fams, top_k_toxic=2, top_k_keep=2)
            false_supp_rates.append(float(directive["blind_top4_false_suppression_rate"]))
            specs[eid] = build_chisel2_prompt(rec["query"], ortho=True, anchor_directive=directive)
        elif mode == "blind_top4":
            r1_dec = decode_anchor_residual(r1_map[eid]["wire_packet"])
            directive = select_orthogonal_anchor_directive(r1_dec, top_k=2, anchor_families=anchor_fams)
            specs[eid] = build_chisel2_prompt(rec["query"], ortho=True, anchor_directive=directive)
        else:
            specs[eid] = build_chisel2_prompt(
                rec["query"],
                ortho=False,
                anchored_draft_ans=str(rec.get("qwen_ans", "")),
                anchored_reg_summary=_format_reg_summary(rec),
            )
    return specs, false_supp_rates


def _build_c3_prompts_for_items(
    items: Sequence[dict[str, Any]],
    r1_map: dict[str, dict[str, Any]],
    c2_map: dict[str, dict[str, Any]],
    anchor_fams: Sequence[str],
    ortho: bool,
) -> dict[str, tuple[str, str]]:
    specs: dict[str, tuple[str, str]] = {}
    for rec in items:
        eid = str(rec["example_id"])
        c2r = c2_map[eid]
        if ortho:
            r1_dec = decode_anchor_residual(r1_map[eid]["wire_packet"])
            r2_dec = decode_anchor_residual(c2r["wire_packet"])
            g_anc = r1_map[eid]["g_anchor"].float()
            joint_dir = select_hsrm_guided_directive(
                0.5 * (r1_dec + r2_dec), g_anc, anchor_families=anchor_fams, top_k_toxic=2, top_k_keep=2
            )
            specs[eid] = build_chisel3_prompt(
                rec["query"],
                str(rec.get("qwen_ans", "")),
                str(c2r.get("ans", "")),
                ortho=True,
                flag_a="parity_ok" if rec.get("det_parity_ok", True) else "parity_fail",
                flag_b="parity_ok" if c2r.get("parity_ok", True) else "parity_fail",
                joint_directive=joint_dir,
            )
        else:
            specs[eid] = build_chisel3_prompt(
                rec["query"],
                str(rec.get("qwen_ans", "")),
                str(c2r.get("ans", "")),
                ortho=False,
            )
    return specs


def _stage2_gemma_chisel2_and_3(
    anchor_bank: dict[str, Any],
    c2_items: Sequence[dict[str, Any]],
    r1_map: dict[str, dict[str, Any]],
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    force_all_c3: bool = False,
    run_val_blind_top4: bool = False,
    tag_prefix: str = "phase3b",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], float]:
    """Isolated Gemma-4 Base (CPU-PLE) scope running Chisel 2 (`HSRM-Guided`, `NoSupp`, optional Val `Blind-Top4`) + Chisel 3."""
    anchor_fams = [str(a["family"]) for a in anchor_bank["anchors"]]
    g_model, g_tok = load_gemma4_text_4bit(
        model_id=GEMMA4_MODEL_ID,
        gradient_checkpointing=False,
        offload_ple_to_cpu=True,
    )
    g_space, v_a = _extract_anchor_space(
        g_model,
        g_tok,
        format_gemma4_chat,
        anchor_bank,
        "gemma4_base",
        batch_size=4,
        vram_limit_gb=vram_limit_gb,
    )
    g_eos = get_gemma4_eos_ids(g_tok)
    suppress = list(GEMMA4_DIALECT.all_reserved_ids)

    c2_o_prompts, _ = _build_c2_prompts_for_items(c2_items, r1_map, anchor_fams, mode="hsrm_guided")
    c2_n_prompts, _ = _build_c2_prompts_for_items(c2_items, r1_map, anchor_fams, mode="nosupp")

    c2_ortho, v_2o = _run_batched_sculptor(
        g_model,
        g_tok,
        format_gemma4_chat,
        g_eos,
        g_space,
        c2_items,
        c2_o_prompts,
        non_math_max_new=448,
        math_max_new=768,
        suppress_tokens=suppress,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        tag=f"{tag_prefix}_c2_hsrm_ortho",
    )
    c2_nosupp, v_2n = _run_batched_sculptor(
        g_model,
        g_tok,
        format_gemma4_chat,
        g_eos,
        g_space,
        c2_items,
        c2_n_prompts,
        non_math_max_new=448,
        math_max_new=768,
        suppress_tokens=suppress,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        tag=f"{tag_prefix}_c2_nosupp",
    )

    c2_blind_val: dict[str, dict[str, Any]] = {}
    v_2b = 0.0
    if run_val_blind_top4:
        val_only = [r for r in c2_items if r.get("split") == "val"]
        c2_b_prompts, _ = _build_c2_prompts_for_items(val_only, r1_map, anchor_fams, mode="blind_top4")
        c2_blind_val, v_2b = _run_batched_sculptor(
            g_model,
            g_tok,
            format_gemma4_chat,
            g_eos,
            g_space,
            val_only,
            c2_b_prompts,
            non_math_max_new=448,
            math_max_new=768,
            suppress_tokens=suppress,
            batch_size=batch_size,
            vram_limit_gb=vram_limit_gb,
            tag=f"{tag_prefix}_c2_val_blind_top4",
        )

    if force_all_c3:
        o_targets = list(c2_items)
        n_targets = list(c2_items)
    else:
        rec_by_id = {str(r["example_id"]): r for r in c2_items}
        o_targets = [rec_by_id[eid] for eid, c2r in c2_ortho.items() if _needs_chisel3(rec_by_id[eid], c2r)]
        n_targets = [rec_by_id[eid] for eid, c2r in c2_nosupp.items() if _needs_chisel3(rec_by_id[eid], c2r)]

    print(f"[{tag_prefix}] Chisel 3 (Gemma-4 Dual-Anchor BackSub) targets: Ortho={len(o_targets)}, NoSupp={len(n_targets)}", flush=True)
    c3_o_prompts = _build_c3_prompts_for_items(o_targets, r1_map, c2_ortho, anchor_fams, ortho=True)
    c3_n_prompts = _build_c3_prompts_for_items(n_targets, r1_map, c2_nosupp, anchor_fams, ortho=False)

    c3_ortho, v_3o = _run_batched_sculptor(
        g_model,
        g_tok,
        format_gemma4_chat,
        g_eos,
        g_space,
        o_targets,
        c3_o_prompts,
        non_math_max_new=384,
        math_max_new=640,
        suppress_tokens=suppress,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        tag=f"{tag_prefix}_c3_ortho",
    )
    c3_nosupp, v_3n = _run_batched_sculptor(
        g_model,
        g_tok,
        format_gemma4_chat,
        g_eos,
        g_space,
        n_targets,
        c3_n_prompts,
        non_math_max_new=384,
        math_max_new=640,
        suppress_tokens=suppress,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        tag=f"{tag_prefix}_c3_nosupp",
    )

    peak_vram = max(v_a, v_2o, v_2n, v_2b, v_3o, v_3n)
    g_state = g_space.to_state_dict()
    del g_model, g_tok, g_space
    return g_state, c2_ortho, c2_nosupp, c2_blind_val, c3_ortho, c3_nosupp, float(peak_vram)


def run_preflight(batch_size: int = 2, vram_limit_gb: float = 10.0) -> dict[str, Any]:
    """Mandatory 6-item preflight checking cutoffs, 27B wires, VRAM <= 10GB, and <0.25ms fused op."""
    seed_everything(20265)
    prompt_check = verify_zero_numeric_examples()
    if not prompt_check["clean"]:
        raise RuntimeError(f"Zero-digit prompt check failed: {prompt_check['violations']}")

    anchor_bank = _load_or_build_anchor_bank(force_rebuild=True)
    val_records, _ = _load_val_and_test_solve()
    pf_items = _select_preflight_items(val_records)
    hsrm_map = _load_cached_hsrm_tensors_map()
    print(f"[PREFLIGHT] Selected 6 items: {[r['example_id'] for r in pf_items]}", flush=True)

    _cleanup_cuda_scope()
    _q_state, r1_map, latency_bm, v_c1 = _stage1_qwen_rl(
        anchor_bank, pf_items, hsrm_tensor_map=hsrm_map, batch_size=batch_size, vram_limit_gb=vram_limit_gb
    )
    _cleanup_cuda_scope()

    _g_state, c2_o_map, c2_n_map, _c2_b, c3_o_map, c3_n_map, v_c23 = _stage2_gemma_chisel2_and_3(
        anchor_bank,
        pf_items,
        r1_map,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        force_all_c3=True,
        run_val_blind_top4=False,
        tag_prefix="preflight",
    )
    _cleanup_cuda_scope()

    peak_vram_by_stage = {
        "chisel1_qwen_rl": round(v_c1, 4),
        "chisel2_and_3_gemma4_base": round(v_c23, 4),
    }

    cutoffs = 0
    broken_wires = 0
    finite_d_perp = 0
    item_reports: list[dict[str, Any]] = []
    for r in pf_items:
        eid = str(r["example_id"])
        c2o = c2_o_map[eid]
        c3o = c3_o_map[eid]
        if c2o["is_cutoff"] or c3o["is_cutoff"] or not c2o["ans"] or not c3o["ans"]:
            cutoffs += 1
        if (
            r1_map[eid]["wire_bytes"] != ANCHOR_PACKET_BYTES
            or c2o["wire_bytes"] != ANCHOR_PACKET_BYTES
            or c3o["wire_bytes"] != ANCHOR_PACKET_BYTES
        ):
            broken_wires += 1
        d12 = orthogonal_distance(r1_map[eid]["r"], c2o["r"])
        d23 = orthogonal_distance(c2o["r"], c3o["r"])
        if 0.0 < d12 <= 1.0 and 0.0 < d23 <= 1.0:
            finite_d_perp += 1
        item_reports.append(
            {
                "example_id": eid,
                "domain": r["domain"],
                "gold": r["gold"],
                "qwen_ans": r["qwen_ans"],
                "c2_ortho_ans": c2o["ans"],
                "c2_nosupp_ans": c2_n_map[eid]["ans"],
                "c3_ortho_ans": c3o["ans"],
                "c3_nosupp_ans": c3_n_map[eid]["ans"],
                "c2_cutoff": c2o["is_cutoff"],
                "c3_cutoff": c3o["is_cutoff"],
                "d_perp_12": round(d12, 4),
                "d_perp_23": round(d23, 4),
            }
        )

    peak_overall = max(v_c1, v_c23)
    under_025 = bool(latency_bm.get("under_0_25ms", False))
    passed = (
        broken_wires == 0
        and cutoffs <= 1
        and peak_overall <= vram_limit_gb
        and finite_d_perp == len(pf_items)
        and under_025
    )
    summary = {
        "passed": passed,
        "n_items": len(pf_items),
        "cutoffs_or_empty": cutoffs,
        "broken_wires": broken_wires,
        "finite_d_perp_count": finite_d_perp,
        "peak_vram_gb": round(peak_overall, 4),
        "peak_vram_by_stage": peak_vram_by_stage,
        "latency_benchmarks": latency_bm,
        "items": item_reports,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "preflight_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise RuntimeError(f"Pre-flight checks FAILED! Inspect {RESULTS_DIR / 'preflight_report.json'}")
    return summary


def run_phase_3a(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    seed_everything(20265)
    anchor_bank = _load_or_build_anchor_bank(force_rebuild=False)
    val_records, test_solve = _load_val_and_test_solve()
    all_items = val_records + test_solve
    hsrm_map = _load_cached_hsrm_tensors_map()

    _cleanup_cuda_scope()
    q_state, r1_map, latency_bm, peak_vram = _stage1_qwen_rl(
        anchor_bank, all_items, hsrm_tensor_map=hsrm_map, batch_size=batch_size, vram_limit_gb=vram_limit_gb
    )
    _cleanup_cuda_scope()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "qwen_rl_anchor_space": q_state,
            "r1_map": r1_map,
            "latency_benchmarks": latency_bm,
            "peak_vram_gb": float(peak_vram),
        },
        CACHE_DIR / "phase3a_chisel1_r1.pt",
    )
    print(f"[phase3a DONE] n={len(r1_map)} peak_vram={peak_vram:.2f}GB fused_ms={latency_bm['fused_hsrm_anchor_fwht_b1_ms']}", flush=True)


def run_phase_3b(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    seed_everything(20265)
    anchor_bank = _load_or_build_anchor_bank(force_rebuild=False)
    val_records, test_solve = _load_val_and_test_solve()
    p3a = torch.load(CACHE_DIR / "phase3a_chisel1_r1.pt", map_location="cpu", weights_only=False)
    r1_map: dict[str, dict[str, Any]] = p3a["r1_map"]

    seen_eids: set[str] = set()
    targets: list[dict[str, Any]] = []
    for r in val_records + test_solve:
        eid = str(r["example_id"])
        if eid not in seen_eids and _needs_chisel2(r):
            seen_eids.add(eid)
            targets.append(r)
    print(f"[phase3b] Running Gemma-4 Base Chisel 2 & 3 (HSRM-Guided + NoSupp + Val BlindTop4) on {len(targets)} unique flagged items", flush=True)

    _cleanup_cuda_scope()
    g_state, c2_ortho, c2_nosupp, c2_blind_val, c3_ortho, c3_nosupp, peak_vram = _stage2_gemma_chisel2_and_3(
        anchor_bank,
        targets,
        r1_map,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        force_all_c3=False,
        run_val_blind_top4=True,
        tag_prefix="phase3b",
    )
    _cleanup_cuda_scope()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "gemma_anchor_space": g_state,
            "c2_ortho": c2_ortho,
            "c2_nosupp": c2_nosupp,
            "c2_blind_val": c2_blind_val,
            "peak_vram_gb": float(peak_vram),
        },
        CACHE_DIR / "phase3b_chisel2.pt",
    )
    torch.save(
        {
            "gemma_anchor_space": g_state,
            "c3_ortho": c3_ortho,
            "c3_nosupp": c3_nosupp,
            "peak_vram_gb": float(peak_vram),
        },
        CACHE_DIR / "phase3c_chisel3.pt",
    )
    print(
        f"[phase3b+3c DONE] c2={len(targets)} val_blind={len(c2_blind_val)} c3_o={len(c3_ortho)} c3_n={len(c3_nosupp)} peak_vram={peak_vram:.2f}GB",
        flush=True,
    )


def _run_batched_py_chisel3(
    model: Any,
    tok: Any,
    anchor_space: WhitenedAnchorSpace,
    items: Sequence[dict[str, Any]],
    prompt_specs: dict[str, tuple[str, str]],
    non_math_max_new: int = 320,
    math_max_new: int = 384,
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "phase3c_py",
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run batched Qwen3.5-4B Base `PREFILL-PY` + sandboxed SymPy execution & 27B AR wire encoding."""
    if not items:
        return {}, 0.0

    tok.padding_side = "left"
    eos_set = set(int(e) for e in get_qwen_eos_ids(tok))
    eos_list = sorted(eos_set)
    primary_eos = eos_list[0]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)

    prompts_by_id: dict[str, str] = {}
    rec_by_id: dict[str, dict[str, Any]] = {}
    for rec in items:
        ex_id = str(rec["example_id"])
        rec_by_id[ex_id] = rec
        s_msg, u_msg = prompt_specs[ex_id]
        prompts_by_id[ex_id] = _format_qwen_chat(tok, s_msg, u_msg) + "```python\n"

    non_math_ids = sorted((r["example_id"] for r in items if r["domain"] != "math500"), key=lambda k: len(prompts_by_id[k]))
    math_ids = sorted((r["example_id"] for r in items if r["domain"] == "math500"), key=lambda k: len(prompts_by_id[k]))
    batches: list[tuple[list[str], int]] = []
    for st in range(0, len(non_math_ids), batch_size):
        batches.append((non_math_ids[st : st + batch_size], int(non_math_max_new)))
    for st in range(0, len(math_ids), batch_size):
        batches.append((math_ids[st : st + batch_size], int(math_max_new)))

    out_map: dict[str, dict[str, Any]] = {}
    peak_vram = 0.0
    done = 0
    model.eval()
    anchor_space.to("cuda")

    with LastHiddenCollector(model) as hc:
        hc.capture_mode = "generate"
        hc.enabled = True
        for b_ids, b_max_new in batches:
            b_prompts = [prompts_by_id[k] for k in b_ids]
            enc = tok(
                b_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=640,
                add_special_tokens=False,
            ).to("cuda")
            prompt_len = int(enc["input_ids"].shape[1])
            stop_proc = StopCodeFenceProcessor(tok, prompt_len, primary_eos)
            lp_proc = RichLogprobCollector(batch_size=len(b_ids), max_steps=b_max_new, device="cuda")

            _reset_stale_rope_deltas(model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=b_max_new,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_list,
                    logits_processor=LogitsProcessorList([stop_proc, lp_proc]),
                    use_cache=True,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0

            gen_only = out_ids[:, prompt_len:].detach().cpu().tolist()
            active_lens: list[int] = []
            hit_limits: list[bool] = []
            step_indices: list[int] = []
            n_steps = max(len(v) for v in hc._step_buf.values()) if hc._step_buf else 1
            for seq in gen_only:
                eos_pos = next((p for p, tid in enumerate(seq) if tid in eos_set or tid == pad_id), None)
                if eos_pos is None:
                    a_len = len(seq)
                    hit_lim = a_len >= b_max_new
                else:
                    a_len = eos_pos
                    hit_lim = False
                active_lens.append(max(1, a_len))
                hit_limits.append(hit_lim)
                step_indices.append(max(0, min(a_len, n_steps - 1)))

            h_b = hc.extract_generate_boundary(step_indices)
            r_b = anchor_space.project(h_b)
            sum_len = max(1, sum(active_lens))

            for bi, ex_id in enumerate(b_ids):
                rec = rec_by_id[ex_id]
                a_len = active_lens[bi]
                raw_code = tok.decode(gen_only[bi][:a_len], skip_special_tokens=True).split("```")[0]
                t_exec0 = time.perf_counter()
                ans, exec_ok, exec_status = safe_exec_sympy_code(raw_code, timeout_s=2)
                exec_ms = (time.perf_counter() - t_exec0) * 1000.0
                par_ok, par_reason = check_deterministic_parity(rec["query"], ans, rec["task_type"]) if ans else (False, exec_status)

                v_steps = max(1, min(a_len, int(lp_proc.stats.shape[1])))
                lp_slice = lp_proc.stats[bi, :v_steps, :]
                mean_top1_lp = float(lp_slice[:, 0].mean().item())
                mean_margin = float(lp_slice[:, 1].mean().item())
                conf = compute_generation_confidence(
                    mean_top1_lp=mean_top1_lp,
                    mean_margin=mean_margin,
                    has_explicit_tag=bool(exec_ok and ans),
                    is_cutoff=bool(hit_limits[bi]),
                    det_parity_ok=bool(par_ok),
                )
                r_vec = r_b[bi].half().cpu()
                pkt_bytes = encode_anchor_residual(r_vec.float())
                ok_fw, fw_reason = validate_anchor_packet_firewall(pkt_bytes)
                if not ok_fw:
                    raise RuntimeError(f"{tag} wire validation failed on {ex_id}: {fw_reason}")

                out_map[ex_id] = {
                    "ans": ans,
                    "raw": raw_code,
                    "code": raw_code,
                    "exec_ok": bool(exec_ok),
                    "exec_status": str(exec_status),
                    "has_explicit_tag": bool(exec_ok and ans),
                    "is_cutoff": bool(hit_limits[bi]),
                    "parity_ok": bool(par_ok),
                    "parity_reason": str(par_reason),
                    "conf": float(conf),
                    "mean_top1_lp": mean_top1_lp,
                    "mean_margin": mean_margin,
                    "gen_tokens": int(a_len),
                    "ms": float(wall_ms * (a_len / sum_len) + exec_ms),
                    "r": r_vec,
                    "wire_packet": pkt_bytes,
                    "wire_bytes": len(pkt_bytes),
                }

            hc.reset()
            del enc, out_ids, lp_proc, h_b, r_b
            clear_cuda_cache()
            vram_now = check_vram_guard(vram_limit_gb, context=f"{tag}_{done}")
            peak_vram = max(peak_vram, vram_now)
            done += len(b_ids)
            if done % 32 == 0 or done == len(items):
                print(f"[{tag}] {done}/{len(items)} vram={vram_now:.2f}GB", flush=True)

    return out_map, float(peak_vram)


def run_phase_3c(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    """Standalone Qwen3.5-4B Base Executable-SymPy Chisel 3 (reuses phase3a + phase3b caches)."""
    seed_everything(20265)
    anchor_bank = _load_or_build_anchor_bank(force_rebuild=False)
    anchor_fams = [str(a["family"]) for a in anchor_bank["anchors"]]
    val_records, test_solve = _load_val_and_test_solve()
    p3a = torch.load(CACHE_DIR / "phase3a_chisel1_r1.pt", map_location="cpu", weights_only=False)
    p3b = torch.load(CACHE_DIR / "phase3b_chisel2.pt", map_location="cpu", weights_only=False)
    r1_map: dict[str, dict[str, Any]] = p3a["r1_map"]
    c2_ortho: dict[str, dict[str, Any]] = p3b["c2_ortho"]
    c2_nosupp: dict[str, dict[str, Any]] = p3b["c2_nosupp"]

    rec_by_id: dict[str, dict[str, Any]] = {}
    for r in val_records + test_solve:
        rec_by_id.setdefault(str(r["example_id"]), r)

    o_targets = [rec_by_id[eid] for eid, c2r in c2_ortho.items() if _needs_chisel3(rec_by_id[eid], c2r)]
    n_targets = [rec_by_id[eid] for eid, c2r in c2_nosupp.items() if _needs_chisel3(rec_by_id[eid], c2r)]
    print(f"[phase3c] Running Qwen3.5-4B Base Executable-SymPy Chisel 3: Ortho={len(o_targets)}, NoSupp={len(n_targets)}", flush=True)

    _cleanup_cuda_scope()
    q_model, q_tok = load_causal_lm("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    q_base_space, v_a = _extract_anchor_space(
        q_model, q_tok, _format_qwen_chat, anchor_bank, "qwen_base_py", batch_size=4, vram_limit_gb=vram_limit_gb
    )

    o_prompts: dict[str, tuple[str, str]] = {}
    for rec in o_targets:
        eid = str(rec["example_id"])
        r1_dec = decode_anchor_residual(r1_map[eid]["wire_packet"])
        r2_dec = decode_anchor_residual(c2_ortho[eid]["wire_packet"])
        g_anc = r1_map[eid]["g_anchor"].float()
        joint_dir = select_hsrm_guided_directive(0.5 * (r1_dec + r2_dec), g_anc, anchor_families=anchor_fams, top_k_toxic=2, top_k_keep=2)
        o_prompts[eid] = build_chisel3_py_prompt(rec["query"], ortho=True, joint_directive=joint_dir)

    n_prompts: dict[str, tuple[str, str]] = {
        str(rec["example_id"]): build_chisel3_py_prompt(
            rec["query"], ortho=False, ans_a=str(rec.get("qwen_ans", "")), ans_b=str(c2_nosupp[str(rec["example_id"])].get("ans", ""))
        )
        for rec in n_targets
    }

    c3_ortho, v_o = _run_batched_py_chisel3(
        q_model, q_tok, q_base_space, o_targets, o_prompts, non_math_max_new=320, math_max_new=384, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="phase3c_py_ortho"
    )
    c3_nosupp, v_n = _run_batched_py_chisel3(
        q_model, q_tok, q_base_space, n_targets, n_prompts, non_math_max_new=320, math_max_new=384, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="phase3c_py_nosupp"
    )

    peak_vram = max(v_a, v_o, v_n)
    q_state = q_base_space.to_state_dict()
    del q_model, q_tok, q_base_space
    _cleanup_cuda_scope()

    exec_ok_o = sum(1 for v in c3_ortho.values() if v.get("exec_ok")) / float(max(1, len(c3_ortho)))
    exec_ok_n = sum(1 for v in c3_nosupp.values() if v.get("exec_ok")) / float(max(1, len(c3_nosupp)))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "qwen_base_anchor_space": q_state,
            "c3_ortho": c3_ortho,
            "c3_nosupp": c3_nosupp,
            "exec_ok_rate_ortho": float(exec_ok_o),
            "exec_ok_rate_nosupp": float(exec_ok_n),
            "peak_vram_gb": float(peak_vram),
        },
        CACHE_DIR / "phase3c_chisel3.pt",
    )
    print(
        f"[phase3c DONE] o={len(c3_ortho)} (exec_ok={exec_ok_o:.1%}) n={len(c3_nosupp)} (exec_ok={exec_ok_n:.1%}) peak_vram={peak_vram:.2f}GB",
        flush=True,
    )


def _assemble_beta_records(
    raw_records: Sequence[dict[str, Any]],
    p3a: dict[str, Any],
    p3b: dict[str, Any],
    p3c: dict[str, Any],
) -> list[dict[str, Any]]:
    r1_map = p3a["r1_map"]
    c2_o = p3b["c2_ortho"]
    c2_n = p3b["c2_nosupp"]
    c3_o = p3c["c3_ortho"]
    c3_n = p3c["c3_nosupp"]
    out: list[dict[str, Any]] = []
    for rec in raw_records:
        eid = str(rec["example_id"])
        item = dict(rec)
        item["r1"] = r1_map[eid]["r"].float() if eid in r1_map else None
        for key, src in (("chisel2_ortho", c2_o), ("chisel2_nosupp", c2_n), ("chisel3_ortho", c3_o), ("chisel3_nosupp", c3_n)):
            if eid in src:
                sub = dict(src[eid])
                sub["r"] = sub["r"].float()
                item[key] = sub
            else:
                item[key] = None
        out.append(item)
    return out


def _aggregate_system_metrics(
    ev_out: dict[str, Any],
    relay_entry: dict[str, Any],
    textmas_doms: dict[str, Any],
) -> dict[str, Any]:
    """Compute weighted 3-domain math accuracy, SVAMP OOD, speedups, and escalated d_perp."""
    dom_map = ev_out["domains"]
    math_n = sum(int(dom_map[d]["n"]) for d in TEST_3DOM_MATH)
    w_math_acc = sum(float(dom_map[d]["acc"]) * int(dom_map[d]["n"]) for d in TEST_3DOM_MATH) / float(math_n)
    sp_3dom = sum(float(dom_map[d]["speedup"]) for d in TEST_3DOM_MATH) / 3.0

    all_doms = dict(dom_map)
    all_doms["task1b_relay"] = relay_entry
    sp_5dom = sum(float(all_doms[d]["speedup"]) for d in TEST_5DOM_ALL) / 5.0
    acc_5dom_unweighted = sum(float(all_doms[d]["acc"]) for d in TEST_5DOM_ALL) / 5.0
    tot_5dom_n = sum(int(all_doms[d]["n"]) for d in TEST_5DOM_ALL)
    acc_5dom_weighted = sum(float(all_doms[d]["acc"]) * int(all_doms[d]["n"]) for d in TEST_5DOM_ALL) / float(tot_5dom_n)
    total_broken = sum(int(all_doms[d].get("broken", 0)) for d in all_doms)
    total_fixed = sum(int(all_doms[d].get("fixed", 0)) for d in all_doms)
    dp_vals = [float(r["mean_d_perp"]) for r in ev_out["per_item"] if r["route"] != "fast_chisel1" and r["mean_d_perp"] > 0]
    mean_dp = sum(dp_vals) / float(len(dp_vals)) if dp_vals else 0.0

    return {
        "weighted_3dom_math_acc": float(w_math_acc),
        "weighted_5dom_acc": float(acc_5dom_weighted),
        "unweighted_5dom_acc": float(acc_5dom_unweighted),
        "svamp_ood_acc": float(all_doms["svamp_ood"]["acc"]),
        "speedup_3dom_math": float(sp_3dom),
        "speedup_5dom_mean": float(sp_5dom),
        "total_broken": int(total_broken),
        "total_fixed": int(total_fixed),
        "escalated_mean_d_perp": float(mean_dp),
        "domains": {
            d: {
                "n": int(all_doms[d]["n"]),
                "acc": float(all_doms[d]["acc"]),
                "e2e_ms": float(all_doms[d]["e2e_ms"]),
                "speedup": float(all_doms[d]["speedup"]),
                "fast_path_rate": float(all_doms[d].get("fast_path_rate", 0.0)),
                "c3_rate": float(all_doms[d].get("c3_rate", 0.0)),
                "broken": int(all_doms[d].get("broken", 0)),
                "fixed": int(all_doms[d].get("fixed", 0)),
                "textmas_acc": float(textmas_doms[d]["textmas_accuracy"]) if d in textmas_doms else None,
                "textmas_ms": float(textmas_doms[d]["e2e_ms"]) if d in textmas_doms else None,
            }
            for d in ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood")
            if d in all_doms
        },
    }


def run_phase_3d() -> dict[str, Any]:
    anchor_bank = _load_or_build_anchor_bank(force_rebuild=False)
    anchor_fams = [str(a["family"]) for a in anchor_bank["anchors"]]
    with open(TEXTMAS_RESULT, "r", encoding="utf-8") as f:
        tm_data = json.load(f)
    with open(V22_RESULT, "r", encoding="utf-8") as f:
        v22_data = json.load(f)

    tm_doms = tm_data["domains"]
    val_baselines_ms = {
        "gsm8k": float(tm_doms["gsm8k"]["e2e_ms"]),
        "math500": float(tm_doms["math500"]["e2e_ms"]),
        "vr": float(tm_doms["v1_p3_mix"]["e2e_ms"]),
        "task1b_solve": float(tm_doms["task1b_solve"]["e2e_ms"]),
    }
    test_baselines_ms = {
        "gsm8k": float(tm_doms["gsm8k"]["e2e_ms"]),
        "math500": float(tm_doms["math500"]["e2e_ms"]),
        "v1_p3_mix": float(tm_doms["v1_p3_mix"]["e2e_ms"]),
        "task1b_solve": float(tm_doms["task1b_solve"]["e2e_ms"]),
        "svamp_ood": float(tm_doms["gsm8k"]["e2e_ms"]),
    }

    p3a = torch.load(CACHE_DIR / "phase3a_chisel1_r1.pt", map_location="cpu", weights_only=False)
    p3b = torch.load(CACHE_DIR / "phase3b_chisel2.pt", map_location="cpu", weights_only=False)
    p3c = torch.load(CACHE_DIR / "phase3c_chisel3.pt", map_location="cpu", weights_only=False)

    val_raw, test_raw = _load_val_and_test_solve()
    val_records = _assemble_beta_records(val_raw, p3a, p3b, p3c)
    test_records = _assemble_beta_records(test_raw, p3a, p3b, p3c)

    # Active HSRM gradient audit (blind Top-4 false suppression rate + Disjoint Val Chisel 2 comparison)
    r1_map = p3a["r1_map"]
    val_false_rates = [
        float(select_hsrm_guided_directive(r1_map[r["example_id"]]["r"].float(), r1_map[r["example_id"]]["g_anchor"].float(), anchor_fams)["blind_top4_false_suppression_rate"])
        for r in val_raw if _needs_chisel2(r)
    ]
    test_false_rates = [
        float(select_hsrm_guided_directive(r1_map[r["example_id"]]["r"].float(), r1_map[r["example_id"]]["g_anchor"].float(), anchor_fams)["blind_top4_false_suppression_rate"])
        for r in test_raw if _needs_chisel2(r)
    ]

    c2_blind_val = p3b.get("c2_blind_val", {})
    val_by_id = {r["example_id"]: r for r in val_raw}
    val_hsrm_ok, val_blind_ok, val_nosupp_ok = 0, 0, 0
    for eid, b_res in c2_blind_val.items():
        rec = val_by_id[eid]
        o_ans = str((p3b["c2_ortho"].get(eid) or {}).get("ans", ""))
        n_ans = str((p3b["c2_nosupp"].get(eid) or {}).get("ans", ""))
        b_ans = str(b_res.get("ans", ""))
        if o_ans and verify_answer(o_ans, rec["gold"], rec["task_type"]):
            val_hsrm_ok += 1
        if b_ans and verify_answer(b_ans, rec["gold"], rec["task_type"]):
            val_blind_ok += 1
        if n_ans and verify_answer(n_ans, rec["gold"], rec["task_type"]):
            val_nosupp_ok += 1
    n_val_sub = max(1, len(c2_blind_val))

    # 1. Calibrate strictly on Disjoint Val N=190 (Platt + Empirical-Bayes Domain Priors + speed-constrained grid)
    cal = calibrate_beta_on_val(val_records, val_baselines_ms=val_baselines_ms, min_3dom_speedup=1.18, min_5dom_speedup=2.10)
    tau_fast_map = cal["tau_fast_map"]
    tau_c3 = float(cal["tau_c3"])
    weights = tuple(float(w) for w in cal["weights"])
    exec_bonus = float(cal.get("exec_bonus", 0.35))
    lam_poe = float(cal["lambda_poe"])
    platt_params = cal.get("platt_params")
    domain_priors = {k: tuple(float(x) for x in v) for k, v in cal.get("domain_priors", {}).items()}

    # 2. Evaluate Full + Ablations on Frozen Test + SVAMP OOD
    ev_full = evaluate_beta_policy(
        test_records, tau_fast_map, tau_c3, weights=weights, lambda_poe=lam_poe, exec_bonus=exec_bonus, platt_params=platt_params, domain_priors=domain_priors, use_ortho=True, domain_baselines_ms=test_baselines_ms
    )
    ev_abl_a = evaluate_beta_policy(
        test_records, tau_fast_map, tau_c3, weights=weights, lambda_poe=lam_poe, exec_bonus=exec_bonus, platt_params=platt_params, domain_priors=domain_priors, use_ortho=False, domain_baselines_ms=test_baselines_ms
    )
    ev_abl_b = evaluate_beta_policy(
        test_records, tau_fast_map, tau_c3, weights=weights, lambda_poe=0.0, exec_bonus=exec_bonus, platt_params=platt_params, domain_priors=domain_priors, use_ortho=True, domain_baselines_ms=test_baselines_ms
    )

    v22_relay = v22_data["domains"]["task1b_relay"]
    relay_entry = {
        "n": int(v22_relay["n"]),
        "acc": float(v22_relay["v2_2_acc"]),
        "e2e_ms": float(v22_relay["v2_2_e2e_ms"]),
        "speedup": float(tm_doms["task1b_relay"]["e2e_ms"]) / float(v22_relay["v2_2_e2e_ms"]),
        "fast_path_rate": 0.0,
        "c3_rate": 0.0,
        "broken": 0,
        "fixed": int(v22_relay.get("fixed_count", 0)),
    }

    full_summary = _aggregate_system_metrics(ev_full, relay_entry, tm_doms)
    abl_a_summary = _aggregate_system_metrics(ev_abl_a, relay_entry, tm_doms)
    abl_b_summary = _aggregate_system_metrics(ev_abl_b, relay_entry, tm_doms)

    tm_math_n = sum(int(tm_doms[d]["count"]) for d in TEST_3DOM_MATH)
    tm_math_w = sum(float(tm_doms[d]["textmas_accuracy"]) * int(tm_doms[d]["count"]) for d in TEST_3DOM_MATH) / float(tm_math_n)
    tm_5dom_n = sum(int(tm_doms[d]["count"]) for d in TEST_5DOM_ALL)
    tm_5dom_w = sum(float(tm_doms[d]["textmas_accuracy"]) * int(tm_doms[d]["count"]) for d in TEST_5DOM_ALL) / float(tm_5dom_n)
    tm_5dom_unw = sum(float(tm_doms[d]["textmas_accuracy"]) for d in TEST_5DOM_ALL) / 5.0
    v22_doms = v22_data["domains"]
    v22_math_w = sum(float(v22_doms[d]["v2_2_acc"]) * int(v22_doms[d]["n"]) for d in TEST_3DOM_MATH) / float(tm_math_n)
    v22_5dom_w = sum(float(v22_doms[d]["v2_2_acc"]) * int(v22_doms[d]["n"]) for d in TEST_5DOM_ALL) / float(tm_5dom_n)
    v22_5dom_unw = sum(float(v22_doms[d]["v2_2_acc"]) for d in TEST_5DOM_ALL) / 5.0
    v22_sp_3 = sum(float(v22_doms[d]["e2e_speedup_vs_textmas"]) for d in TEST_3DOM_MATH) / 3.0
    v22_sp_5 = sum(float(v22_doms[d]["e2e_speedup_vs_textmas"]) for d in TEST_5DOM_ALL) / 5.0

    fw_audit = run_beta_firewall_60(seed=20265)
    textmas_3dom_weighted_wire = (
        sum(float(tm_doms[d]["inter_agent_utf8_bytes"]) * int(tm_doms[d]["count"]) for d in TEST_3DOM_MATH) / float(tm_math_n)
    )
    textmas_5dom_avg_wire = sum(float(tm_doms[d]["inter_agent_utf8_bytes"]) for d in TEST_5DOM_ALL) / 5.0
    raw_statebridge_bytes = 2560 * 8 * 2

    rec_lookup = {r["example_id"]: r for r in test_records}
    samples: list[dict[str, Any]] = []
    for want_route, want_dom in (("fast_chisel1", "gsm8k"), ("agree_c1_c2", "gsm8k"), ("poe_3chisel", "math500"), ("poe_3chisel", "v1_p3_mix")):
        cand = next((x for x in ev_full["per_item"] if x["domain"] == want_dom and x["route"] == want_route and x["correct"]), None)
        if cand is None:
            cand = next((x for x in ev_full["per_item"] if x["domain"] == want_dom), None)
        if cand is not None:
            raw_r = rec_lookup[cand["example_id"]]
            samples.append(
                {
                    "example_id": cand["example_id"],
                    "domain": cand["domain"],
                    "route": cand["route"],
                    "gold": cand["gold"],
                    "qwen_chisel1_ans": raw_r.get("qwen_ans", ""),
                    "chisel2_ortho_ans": (raw_r.get("chisel2_ortho") or {}).get("ans", ""),
                    "chisel3_ortho_ans": (raw_r.get("chisel3_ortho") or {}).get("ans", ""),
                    "final_ans": cand["final_ans"],
                    "correct": cand["correct"],
                    "fixed": cand["fixed"],
                    "mean_d_perp": round(cand["mean_d_perp"], 4),
                    "winning_cluster": cand["winning_cluster"],
                }
            )

    peak_vram_overall = max(
        float(p3a.get("peak_vram_gb", 0.0)),
        float(p3b.get("peak_vram_gb", 0.0)),
        float(p3c.get("peak_vram_gb", 0.0)),
    )

    payload = {
        "zero_digit_prompt_audit": verify_zero_numeric_examples(),
        "anchor_bank_audit": {"k": 64, "train_eval_overlaps": 0},
        "latency_benchmarks": p3a.get("latency_benchmarks", {}),
        "hsrm_gradient_audit": {
            "n_val_flagged": len(val_false_rates),
            "n_test_flagged": len(test_false_rates),
            "blind_top4_false_suppression_rate_val": round(sum(val_false_rates) / max(1, len(val_false_rates)), 4),
            "blind_top4_false_suppression_rate_test": round(sum(test_false_rates) / max(1, len(test_false_rates)), 4),
            "val_flagged_c2_n": len(c2_blind_val),
            "val_c2_acc_hsrm_guided": round(val_hsrm_ok / float(n_val_sub), 4),
            "val_c2_acc_blind_top4": round(val_blind_ok / float(n_val_sub), 4),
            "val_c2_acc_nosupp": round(val_nosupp_ok / float(n_val_sub), 4),
        },
        "peak_vram_by_stage_gb": {
            "phase3a_qwen_rl": round(float(p3a.get("peak_vram_gb", 0.0)), 4),
            "phase3b_gemma4_base": round(float(p3b.get("peak_vram_gb", 0.0)), 4),
            "phase3c_qwen_base_py": round(float(p3c.get("peak_vram_gb", 0.0)), 4),
            "peak_overall": round(peak_vram_overall, 4),
        },
        "c3_py_sympy_audit": {
            "n_ortho": len(p3c.get("c3_ortho", {})),
            "n_nosupp": len(p3c.get("c3_nosupp", {})),
            "exec_ok_rate_ortho": round(float(p3c.get("exec_ok_rate_ortho", 0.0)), 4),
            "exec_ok_rate_nosupp": round(float(p3c.get("exec_ok_rate_nosupp", 0.0)), 4),
            "platt_params": platt_params,
        },
        "disjoint_val_calibration": cal,
        "baselines": {
            "textmas_nl": {
                "weighted_3dom_math_acc": float(tm_math_w),
                "weighted_5dom_acc": float(tm_5dom_w),
                "unweighted_5dom_acc": float(tm_5dom_unw),
                "speedup_3dom_math": 1.0,
                "speedup_5dom_mean": 1.0,
                "avg_wire_bytes_3dom_math_weighted": round(textmas_3dom_weighted_wire, 2),
                "avg_wire_bytes_5dom": round(textmas_5dom_avg_wire, 2),
            },
            "ai_lang_2_2": {
                "weighted_3dom_math_acc": float(v22_math_w),
                "weighted_5dom_acc": float(v22_5dom_w),
                "unweighted_5dom_acc": float(v22_5dom_unw),
                "svamp_ood_acc": float(v22_doms["svamp_ood"]["v2_2_acc"]),
                "speedup_3dom_math": float(v22_sp_3),
                "speedup_5dom_mean": float(v22_sp_5),
            },
        },
        "systems": {
            "ai_lang_2_3_0_beta_full": full_summary,
            "ablation_a_no_anchor_suppression": abl_a_summary,
            "ablation_b_no_poe_ortho_bonus": abl_b_summary,
        },
        "wire_comparison": {
            "anchor_residual_bytes": ANCHOR_PACKET_BYTES,
            "textmas_nl_3dom_math_weighted_bytes": round(textmas_3dom_weighted_wire, 2),
            "textmas_nl_5dom_avg_bytes": round(textmas_5dom_avg_wire, 2),
            "raw_fp16_statebridge_bytes": raw_statebridge_bytes,
            "compression_vs_textmas_math": round(textmas_3dom_weighted_wire / float(ANCHOR_PACKET_BYTES), 2),
            "compression_vs_textmas_5dom": round(textmas_5dom_avg_wire / float(ANCHOR_PACKET_BYTES), 2),
            "compression_vs_statebridge": round(raw_statebridge_bytes / float(ANCHOR_PACKET_BYTES), 2),
        },
        "firewall_60": fw_audit,
        "per_item_full": ev_full["per_item"],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "v2_3_0_beta_eval.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(RESULTS_DIR / "sample_3chisel_poe.json", "w", encoding="utf-8") as f:
        json.dump({"samples": samples}, f, ensure_ascii=False, indent=2)

    print("=== AI-Lang 2.3.0-beta SUMMARY ===", flush=True)
    print(f"Latency Benchmarks: {json.dumps(payload['latency_benchmarks'])}", flush=True)
    print(f"HSRM Grad Audit   : {json.dumps(payload['hsrm_gradient_audit'])}", flush=True)
    print(f"TextMAS NL        : 3-dom Math Acc={tm_math_w*100:.2f}% | 5-dom Speedup=1.00x", flush=True)
    print(
        f"AI-Lang 2.2       : 3-dom Math Acc={v22_math_w*100:.2f}% | SVAMP={v22_doms['svamp_ood']['v2_2_acc']*100:.2f}% | "
        f"3-dom={v22_sp_3:.2f}x | 5-dom={v22_sp_5:.2f}x",
        flush=True,
    )
    print(
        f"Ablation A (NoSup): 3-dom Math Acc={abl_a_summary['weighted_3dom_math_acc']*100:.2f}% | "
        f"SVAMP={abl_a_summary['svamp_ood_acc']*100:.2f}% | 5-dom={abl_a_summary['speedup_5dom_mean']:.2f}x | "
        f"d_perp={abl_a_summary['escalated_mean_d_perp']:.4f}",
        flush=True,
    )
    print(
        f"Ablation B (lam=0): 3-dom Math Acc={abl_b_summary['weighted_3dom_math_acc']*100:.2f}% | "
        f"SVAMP={abl_b_summary['svamp_ood_acc']*100:.2f}% | 5-dom={abl_b_summary['speedup_5dom_mean']:.2f}x",
        flush=True,
    )
    print(
        f"2.3.0-beta FULL   : 3-dom Math Acc={full_summary['weighted_3dom_math_acc']*100:.2f}% | "
        f"SVAMP={full_summary['svamp_ood_acc']*100:.2f}% | "
        f"3-dom={full_summary['speedup_3dom_math']:.2f}x | 5-dom={full_summary['speedup_5dom_mean']:.2f}x | "
        f"d_perp={full_summary['escalated_mean_d_perp']:.4f} | "
        f"Peak VRAM={peak_vram_overall:.2f}GB | Firewall={fw_audit['blocked']}/60",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("preflight", "3a", "3b", "3c", "3d", "all"), default="preflight")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--vram_limit_gb", type=float, default=10.0)
    args = parser.parse_args()

    if args.phase == "preflight":
        run_preflight(batch_size=min(2, args.batch_size), vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "3a":
        run_phase_3a(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "3b":
        run_phase_3b(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "3c":
        run_phase_3c(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "3d":
        run_phase_3d()
    elif args.phase == "all":
        run_preflight(batch_size=2, vram_limit_gb=args.vram_limit_gb)
        run_phase_3a(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
        run_phase_3b(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
        run_phase_3c(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
        run_phase_3d()


if __name__ == "__main__":
    main()
