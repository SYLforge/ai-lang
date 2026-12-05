"""Collect 0%-overlap Qwen3.5-4B hidden-state rollouts and train 5-fold 0-ms HSRMProbe."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from transformers import LogitsProcessorList

from ai_lang.eval.tasks import CommExample
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.protocol import AILangPacketV21, QWEN35_DIALECT, decode_ids_to_packet, packet_bit_and_byte_stats
from v2_1_interagent.v2_1_1_gate_and_arb import StopAfterAnswerProcessor, clean_answer_text
from v2_2_ecc_hsrm.data_and_audit import build_all_forbidden_eval_hashes, build_hsrm_train_pool
from v2_2_ecc_hsrm.evidentiality_and_ecc import (
    check_deterministic_parity,
    tag_packet_evidentiality,
)
from v2_2_ecc_hsrm.hsrm import (
    DEFAULT_HSRM_LAYERS,
    SCALAR_FEATURE_DIM,
    RichLogprobCollector,
    ZeroOverheadHSRMCollector,
    benchmark_hsrm_latency_ms,
    compute_roc_auc,
    extract_scalar_features,
    load_hsrm_ensemble,
    score_hsrm_ensemble,
    train_hsrm_5fold_cv,
)
from v2_hangul.data import verify_answer
from v2_hangul.infer import (
    AILangReasoner,
    SelectiveJamoLoopBreaker,
    predict_goldilocks_budget,
    split_z_and_answer,
)


CACHE_DIR = Path("v2_2_ecc_hsrm/cache")
CKPT_DIR = Path("v2_2_ecc_hsrm/checkpoints")
RESULTS_DIR = Path("results/v2_2_ecc_hsrm")


def get_qwen_eos_ids(tok: Any) -> set[int]:
    ids: set[int] = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s)
        if tid is not None and int(tid) >= 0:
            ids.add(int(tid))
    return ids


def run_qwen_rollouts_with_hsrm(
    reasoner: AILangReasoner,
    examples: list[CommExample],
    domain_labels: list[str],
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "rollout",
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Run bucketed greedy AI-Lang Qwen3.5-4B generation with 0-extra-forward HSRM hidden-state capture."""
    tok = reasoner.tokenizer
    tok.padding_side = "left"
    eos_ids = get_qwen_eos_ids(tok)
    primary_eos = int(tok.eos_token_id if tok.eos_token_id is not None else next(iter(eos_ids)))
    eos_list = sorted(eos_ids)

    math_budgets = reasoner.ai_cfg.get("goldilocks_math_budgets")
    max_reg_tokens = int(reasoner.ai_cfg.get("max_reg_tokens", 48))

    n_total = len(examples)
    all_prompts: list[str] = []
    all_budgets: list[int] = []
    for ex, dom in zip(examples, domain_labels):
        sender_txt = ex.sender_input if dom == "task1b_relay" else ex.receiver_query
        p = reasoner._format_chat(sender_txt, reasoner.sys_ai)
        all_prompts.append(p)
        if dom == "task1b_relay":
            all_budgets.append(68)
        elif ex.task_type == "task1b_solve" or dom == "task1b_solve":
            all_budgets.append(128)
        else:
            _, b_tok, _ = predict_goldilocks_budget(sender_txt, tok, math_budgets=math_budgets)
            all_budgets.append(max(96, min(288, int(b_tok))))

    # Bucket indices by (budget, prompt char len) for ~1.8x faster padded generation, then scatter back
    sorted_indices = sorted(range(n_total), key=lambda i: (all_budgets[i], len(all_prompts[i])))

    states_slots: list[torch.Tensor | None] = [None] * n_total
    scalars_slots: list[list[float] | None] = [None] * n_total
    labels_slots: list[int] = [0] * n_total
    records_slots: list[dict[str, Any] | None] = [None] * n_total

    done_count = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        for idx_k, st_k, sc_k, lb_k, rec_k in zip(
            ck["done_indices"], ck["states"], ck["scalars"], ck["labels"], ck["records"]
        ):
            states_slots[idx_k] = st_k
            scalars_slots[idx_k] = sc_k
            labels_slots[idx_k] = int(lb_k)
            records_slots[idx_k] = rec_k
            done_count += 1
        print(f"[{tag}] Resumed {done_count}/{n_total} from {checkpoint_path}", flush=True)

    pending_indices = [i for i in sorted_indices if records_slots[i] is None]
    peak_vram_gb = 0.0
    reasoner.model.eval()

    for start in range(0, len(pending_indices), batch_size):
        b_indices = pending_indices[start : start + batch_size]
        batch = [examples[i] for i in b_indices]
        batch_doms = [domain_labels[i] for i in b_indices]
        prompts = [all_prompts[i] for i in b_indices]
        max_new = max(all_budgets[i] for i in b_indices)

        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        prompt_len = int(enc["input_ids"].shape[1])

        collector = ZeroOverheadHSRMCollector(
            reasoner.model,
            batch_size=len(batch),
            max_steps=max_new + 4,
            layer_indices=DEFAULT_HSRM_LAYERS,
            device="cuda",
        )
        rich_lp = RichLogprobCollector(batch_size=len(batch), max_steps=max_new + 4, device="cuda")
        jamo_breaker = SelectiveJamoLoopBreaker(
            prompt_len=prompt_len,
            start_id=reasoner.start_id,
            jamo_base_id=reasoner.jamo_base_id,
            codebook_size=reasoner.codebook_size,
            id_z_end=reasoner.id_z_end,
            id_reg=reasoner.id_reg,
            max_reg_tokens=max_reg_tokens,
        )
        stop_proc = StopAfterAnswerProcessor(tok, prompt_len, primary_eos)
        procs = LogitsProcessorList([rich_lp, jamo_breaker, stop_proc])

        _reset_stale_rope_deltas(reasoner.model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode(), collector:
            out = reasoner.model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=reasoner.pad_id,
                eos_token_id=eos_list,
                logits_processor=procs,
                use_cache=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_ms = (time.perf_counter() - t0) * 1000.0

        eff_lens = []
        raw_seqs = []
        for b in range(len(batch)):
            seq = [int(t) for t in out[b, prompt_len:].tolist()]
            eff = len(seq)
            for idx, tid in enumerate(seq):
                if tid in eos_ids:
                    eff = idx + 1
                    break
            eff_lens.append(eff)
            raw_seqs.append(seq[:eff])

        sum_eff = max(1, sum(eff_lens))

        for b, (orig_i, ex, dom) in enumerate(zip(b_indices, batch, batch_doms)):
            gen_ids = raw_seqs[b]
            eff_len = eff_lens[b]
            qwen_ms = batch_ms * (eff_len / sum_eff)

            z_ids, raw_ans = split_z_and_answer(gen_ids, tok, reasoner.id_z_start, reasoner.id_z_end)
            ans_clean = clean_answer_text(raw_ans)
            pkt = decode_ids_to_packet(z_ids, tok, QWEN35_DIALECT, sender_model="qwen3_5")
            pkt_stats = packet_bit_and_byte_stats(pkt, z_ids, tok)
            evid = tag_packet_evidentiality(pkt, ex.receiver_query, ans_str=ans_clean)
            det_ok, det_reason = check_deterministic_parity(ex.receiver_query, ans_clean, ex.task_type)

            st_b = collector.extract_sample_states(
                b,
                gen_ids=gen_ids,
                id_z_end=reasoner.id_z_end,
                eos_ids=eos_ids,
            ).cpu()
            ans_tok_count = max(0, eff_len - len(z_ids))
            sc_b = extract_scalar_features(
                rich_lp.stats[b],
                gen_ids=gen_ids,
                id_z_end=reasoner.id_z_end,
                eos_ids=eos_ids,
                z_tok_count=len(z_ids),
                ans_tok_count=ans_tok_count,
                n_steps=len(pkt.reg_payloads()),
                sympy_ok=evid.sympy_ok,
                sympy_fail=evid.sympy_fail,
                answer_consistency=evid.answer_consistency,
                has_z_end=pkt.has_valid_delimiters,
                has_empty_ans=(not bool(ans_clean)),
                sample_states=st_b,
                n_hyp=evid.n_hyp,
                det_parity_ok=det_ok,
            )
            correct = 1 if verify_answer(ans_clean, ex.answer, ex.task_type) else 0

            states_slots[orig_i] = st_b
            scalars_slots[orig_i] = sc_b
            labels_slots[orig_i] = correct
            records_slots[orig_i] = {
                "example_id": ex.example_id,
                "domain": dom,
                "task_type": ex.task_type,
                "query": ex.receiver_query,
                "gold": ex.answer,
                "qwen_ans": ans_clean,
                "qwen_raw_ans": raw_ans,
                "qwen_correct": bool(correct),
                "qwen_ms": float(qwen_ms),
                "z_tokens": len(z_ids),
                "ans_tokens": ans_tok_count,
                "total_gen_tokens": eff_len,
                "wire_bytes": int(pkt_stats["packed_wire_bytes"]),
                "wire_utf8_bytes": int(pkt_stats["wire_utf8_bytes"]),
                "wire_tokens": int(pkt_stats["sender_z_tokens"]),
                "is_pure_state_trace": bool(evid.is_pure_state_trace),
                "packet": pkt.to_dict(),
                "evidentiality": {
                    "earliest_hyp_idx": evid.earliest_hyp_idx,
                    "truncate_keep_len": evid.truncate_keep_len,
                    "n_giv": evid.n_giv,
                    "n_der": evid.n_der,
                    "n_hyp": evid.n_hyp,
                    "sympy_ok": evid.sympy_ok,
                    "sympy_fail": evid.sympy_fail,
                    "answer_consistency": evid.answer_consistency,
                    "tagged_steps": [asdict(st) for st in evid.tagged_steps],
                },
                "det_parity_ok": bool(det_ok),
                "det_parity_reason": det_reason,
                "scalar_mean_ans_lp": float(sc_b[0]),
                "scalar_min_ans_margin": float(sc_b[4]),
            }
            done_count += 1

        vram_now = check_vram_guard(vram_limit_gb, context=f"{tag}_b{start}")
        peak_vram_gb = max(peak_vram_gb, vram_now)
        if ((start // batch_size) % 10 == 0) or (start + len(batch) >= len(pending_indices)):
            done_labels = [labels_slots[i] for i in range(n_total) if records_slots[i] is not None]
            acc_so_far = sum(done_labels) / max(1, len(done_labels))
            print(
                f"[{tag}] {done_count}/{n_total} "
                f"acc={acc_so_far * 100:.1f}% vram={vram_now:.2f}GB",
                flush=True,
            )

        if checkpoint_path is not None and (
            ((start // batch_size) > 0 and ((start // batch_size) % 30 == 0))
            or (start + len(batch) >= len(pending_indices))
        ):
            done_idxs = [i for i in range(n_total) if records_slots[i] is not None]
            torch.save(
                {
                    "done_indices": done_idxs,
                    "states": [states_slots[i] for i in done_idxs],
                    "scalars": [scalars_slots[i] for i in done_idxs],
                    "labels": [labels_slots[i] for i in done_idxs],
                    "records": [records_slots[i] for i in done_idxs],
                },
                checkpoint_path,
            )

    return {
        "states": torch.stack([s for s in states_slots if s is not None], dim=0),
        "scalars": torch.tensor([s for s in scalars_slots if s is not None], dtype=torch.float32),
        "labels": torch.tensor(labels_slots, dtype=torch.long),
        "domains": list(domain_labels),
        "records": [r for r in records_slots if r is not None],
        "peak_vram_gb": float(peak_vram_gb),
    }


def phase_collect(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_items, train_audit = build_hsrm_train_pool(n_gsm=500, n_math=500, n_vr=200, seed=314159)
    forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    val_suites = forb["val_suites"]

    val_items: list[CommExample] = []
    val_domains: list[str] = []
    for dom in ("gsm8k", "math500", "vr", "task1b_solve"):
        for ex in val_suites[dom]:
            val_items.append(ex)
            val_domains.append(dom)

    train_domains = [
        "gsm8k" if ex.task_type == "gsm8k" else ("math500" if ex.task_type in ("math_train", "math500") else "vr")
        for ex in train_items
    ]

    print(
        f"[Phase 1 Collect] Zero-leakage verified: train={len(train_items)}, val={len(val_items)}, "
        f"train_eval_overlaps={train_audit['train_eval_overlaps']}, val_test_overlaps={train_audit['val_test_overlaps']}",
        flush=True,
    )

    reasoner = AILangReasoner.from_pretrained("release/hf_adapter", load_in_4bit=True, device="cuda")
    vram_load = check_vram_guard(vram_limit_gb, context="qwen_loaded")

    tr_out = run_qwen_rollouts_with_hsrm(
        reasoner,
        train_items,
        train_domains,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        tag="hsrm_train",
        checkpoint_path=CACHE_DIR / "partial_hsrm_train.pt",
    )
    va_out = run_qwen_rollouts_with_hsrm(
        reasoner,
        val_items,
        val_domains,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        tag="hsrm_val",
        checkpoint_path=CACHE_DIR / "partial_hsrm_val.pt",
    )

    peak_vram = max(vram_load, tr_out["peak_vram_gb"], va_out["peak_vram_gb"])
    del reasoner
    clear_cuda_cache()

    payload = {
        "train_states": tr_out["states"],
        "train_scalars": tr_out["scalars"],
        "train_labels": tr_out["labels"],
        "train_domains": tr_out["domains"],
        "train_records": tr_out["records"],
        "val_states": va_out["states"],
        "val_scalars": va_out["scalars"],
        "val_labels": va_out["labels"],
        "val_domains": va_out["domains"],
        "val_records": va_out["records"],
        "audit": train_audit,
        "peak_vram_gb": float(peak_vram),
    }
    torch.save(payload, CACHE_DIR / "hsrm_rollouts.pt")
    print(f"[Phase 1 Collect] Saved {CACHE_DIR / 'hsrm_rollouts.pt'} (peak VRAM {peak_vram:.2f} GB)", flush=True)


def phase_train(seed: int = 2026) -> dict[str, Any]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = torch.load(CACHE_DIR / "hsrm_rollouts.pt", map_location="cpu", weights_only=False)
    tr_st = data["train_states"]
    tr_sc = data["train_scalars"]
    tr_y = data["train_labels"]
    tr_dom = data["train_domains"]
    va_st = data["val_states"]
    va_sc = data["val_scalars"]
    va_y = data["val_labels"]
    va_dom = data["val_domains"]

    results_by_mode: dict[str, Any] = {}
    full_res = None

    for mode in ("scalar_only", "hidden_only", "full"):
        res = train_hsrm_5fold_cv(
            tr_st,
            tr_sc,
            tr_y,
            tr_dom,
            va_st,
            va_sc,
            va_y,
            va_dom,
            mode=mode,  # type: ignore[arg-type]
            n_folds=5,
            seed=seed,
            device="cuda",
        )
        results_by_mode[mode] = {
            "param_count": res.param_count,
            "cv_oof_auroc": res.cv_oof_auroc,
            "cv_gsm_oof_auroc": res.cv_gsm_oof_auroc,
            "val_auroc_overall": res.val_auroc_overall,
            "val_auroc_gsm8k": res.val_auroc_gsm8k,
            "val_auroc_math500": res.val_auroc_math500,
            "val_auroc_vr": res.val_auroc_vr,
            "val_ece": res.val_ece,
        }
        print(
            f"[HSRM mode={mode}] params={res.param_count:,} "
            f"Val GSM8K AUROC={res.val_auroc_gsm8k:.4f} Overall={res.val_auroc_overall:.4f} "
            f"MATH={res.val_auroc_math500:.4f} VR={res.val_auroc_vr:.4f} ECE={res.val_ece:.4f}",
            flush=True,
        )
        if mode == "full":
            full_res = res

    assert full_res is not None
    ckpt_path = CKPT_DIR / "hsrm_probe.pt"
    torch.save(
        {
            "mode": "full",
            "hidden_size": int(tr_st.shape[-1]),
            "num_layers": int(tr_st.shape[2]),
            "proj_dim": full_res.proj_dim,
            "scalar_dim": SCALAR_FEATURE_DIM,
            "layer_indices": list(DEFAULT_HSRM_LAYERS),
            "param_count": full_res.param_count,
            "state_dicts": full_res.ensemble_state_dicts,
        },
        ckpt_path,
    )

    probes, _ = load_hsrm_ensemble(str(ckpt_path), device="cuda")
    infer_ms = benchmark_hsrm_latency_ms(
        probes,
        hidden_size=int(tr_st.shape[-1]),
        num_layers=int(tr_st.shape[2]),
        device="cuda",
        batch_size=1,
    )
    infer_ms_b8 = benchmark_hsrm_latency_ms(
        probes,
        hidden_size=int(tr_st.shape[-1]),
        num_layers=int(tr_st.shape[2]),
        device="cuda",
        batch_size=8,
    )

    # Compare against raw scalar mean_ans_logprob baseline on Disjoint Val GSM8K
    gsm_mask = np.array([d == "gsm8k" for d in va_dom])
    raw_lp_gsm = va_sc[gsm_mask, 0].numpy()
    raw_y_gsm = va_y[gsm_mask].numpy()
    raw_lp_auroc_gsm = compute_roc_auc(raw_y_gsm, raw_lp_gsm)

    # Verify loaded ensemble matches val_auroc_gsm8k
    loaded_val_probs = score_hsrm_ensemble(probes, va_st, va_sc, device="cuda")
    loaded_gsm_auc = compute_roc_auc(raw_y_gsm, loaded_val_probs[gsm_mask])

    report = {
        "audit": data["audit"],
        "train_accuracy": {
            "overall": float(tr_y.float().mean().item()),
            "gsm8k": float(tr_y[np.array([d == "gsm8k" for d in tr_dom])].float().mean().item()),
            "math_train": float(tr_y[np.array([d == "math500" for d in tr_dom])].float().mean().item()),
            "vr_train": float(tr_y[np.array([d == "vr" for d in tr_dom])].float().mean().item()),
        },
        "val_accuracy_qwen_solo": {
            "overall": float(va_y.float().mean().item()),
            "gsm8k": float(va_y[gsm_mask].float().mean().item()),
            "math500": float(va_y[np.array([d == "math500" for d in va_dom])].float().mean().item()),
            "vr": float(va_y[np.array([d == "vr" for d in va_dom])].float().mean().item()),
            "task1b_solve": float(va_y[np.array([d == "task1b_solve" for d in va_dom])].float().mean().item()),
        },
        "ablation_modes": results_by_mode,
        "baselines": {
            "raw_mean_ans_logprob_val_gsm8k_auroc": float(raw_lp_auroc_gsm),
            "v2_1_1_gsm8k_gate_auroc": 0.756,
        },
        "deployed_probe": {
            "checkpoint": str(ckpt_path),
            "param_count": full_res.param_count,
            "ensemble_total_params": int(full_res.param_count * len(full_res.ensemble_state_dicts)),
            "param_limit_ok": bool(full_res.param_count < 1_000_000),
            "infer_ms_per_sample": float(infer_ms),
            "infer_ms_batch8_per_sample": float(infer_ms_b8),
            "latency_limit_ok": bool(infer_ms < 0.5),
            "loaded_val_gsm8k_auroc": float(loaded_gsm_auc),
            "auroc_target_ge_0_85_ok": bool(loaded_gsm_auc >= 0.85),
        },
        "peak_vram_gb": float(data["peak_vram_gb"]),
    }
    report_path = RESULTS_DIR / "hsrm_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[Phase 1 Train] Saved {report_path} | infer_ms={infer_ms:.4f}ms | "
        f"Raw-Logprob Val GSM8K AUROC={raw_lp_auroc_gsm:.4f} -> HSRM Val GSM8K AUROC={loaded_gsm_auc:.4f}",
        flush=True,
    )
    return report


def phase_bench() -> dict[str, Any]:
    """Re-benchmark existing hsrm_probe.pt with CUDA Graph acceleration and verify AUROC parity."""
    ckpt_path = CKPT_DIR / "hsrm_probe.pt"
    report_path = RESULTS_DIR / "hsrm_training_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    data = torch.load(CACHE_DIR / "hsrm_rollouts.pt", map_location="cpu", weights_only=False)

    va_st = data["val_states"]
    va_sc = data["val_scalars"]
    va_y = data["val_labels"]
    va_dom = data["val_domains"]

    probes, ckpt = load_hsrm_ensemble(str(ckpt_path), device="cuda")
    infer_ms = benchmark_hsrm_latency_ms(
        probes,
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        device="cuda",
        batch_size=1,
    )
    infer_ms_b8 = benchmark_hsrm_latency_ms(
        probes,
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        device="cuda",
        batch_size=8,
    )
    gsm_mask = np.array([d == "gsm8k" for d in va_dom])
    loaded_val_probs = score_hsrm_ensemble(probes, va_st, va_sc, device="cuda")
    loaded_gsm_auc = compute_roc_auc(va_y[gsm_mask].numpy(), loaded_val_probs[gsm_mask])

    report["deployed_probe"]["infer_ms_per_sample"] = float(infer_ms)
    report["deployed_probe"]["infer_ms_batch8_per_sample"] = float(infer_ms_b8)
    report["deployed_probe"]["latency_limit_ok"] = bool(infer_ms < 0.5)
    report["deployed_probe"]["loaded_val_gsm8k_auroc"] = float(loaded_gsm_auc)
    report["deployed_probe"]["auroc_target_ge_0_85_ok"] = bool(loaded_gsm_auc >= 0.85)

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[Phase 1 Bench] infer_ms(B=1)={infer_ms:.4f}ms infer_ms(B=8)={infer_ms_b8:.4f}ms | "
        f"loaded_val_gsm8k_auroc={loaded_gsm_auc:.4f} | latency_ok={infer_ms < 0.5}",
        flush=True,
    )
    return report


def phase_refresh_train(seed: int = 2026) -> dict[str, Any]:
    """Re-tag Evidentiality on cached hsrm_rollouts.pt and re-run 5-fold HSRM training + bench."""
    roll_path = CACHE_DIR / "hsrm_rollouts.pt"
    data = torch.load(roll_path, map_location="cpu", weights_only=False)

    for rec_key, sc_key in (("train_records", "train_scalars"), ("val_records", "val_scalars")):
        recs = data[rec_key]
        sc = data[sc_key]
        for idx, r in enumerate(recs):
            pkt = AILangPacketV21.from_dict(r["packet"])
            evid = tag_packet_evidentiality(pkt, r["query"], ans_str=r["qwen_ans"])
            n_st = len(pkt.reg_payloads())
            tot_sym = max(1, evid.sympy_ok + evid.sympy_fail)
            r["is_pure_state_trace"] = bool(evid.is_pure_state_trace)
            r["sympy_fail"] = int(evid.sympy_fail)
            r["evidentiality"] = {
                "earliest_hyp_idx": evid.earliest_hyp_idx,
                "truncate_keep_len": evid.truncate_keep_len,
                "n_giv": evid.n_giv,
                "n_der": evid.n_der,
                "n_hyp": evid.n_hyp,
                "sympy_ok": evid.sympy_ok,
                "sympy_fail": evid.sympy_fail,
                "answer_consistency": evid.answer_consistency,
                "tagged_steps": [asdict(st) for st in evid.tagged_steps],
            }
            sc[idx, 15] = float(evid.sympy_ok / tot_sym) if (evid.sympy_ok + evid.sympy_fail) > 0 else 0.0
            sc[idx, 16] = float(evid.sympy_fail / tot_sym) if (evid.sympy_ok + evid.sympy_fail) > 0 else 0.0
            sc[idx, 17] = float(evid.answer_consistency)
            sc[idx, 22] = float(evid.n_hyp / max(1, n_st)) if n_st > 0 else 1.0
    torch.save(data, roll_path)
    print(f"[Phase 1 Refresh] Re-tagged Evidentiality on {roll_path}", flush=True)
    report = phase_train(seed=seed)
    return phase_bench()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI-Lang 2.2 0-ms HSRM probe")
    parser.add_argument("--phase", choices=["collect", "train", "bench", "refresh_train", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vram-limit-gb", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    seed_everything(args.seed)
    if args.phase in ("collect", "all"):
        phase_collect(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    if args.phase in ("train", "all"):
        phase_train(seed=args.seed)
    if args.phase == "bench":
        phase_bench()
    if args.phase == "refresh_train":
        phase_refresh_train(seed=args.seed)


if __name__ == "__main__":
    main()
