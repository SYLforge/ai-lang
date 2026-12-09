"""Pillar B: Native BF16 Vision-Pruned Qwen3.5-4B OPLoRA Training, Offline BF16 Merge, Parity Audit & Fresh HSRM."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

from peft import get_peft_model
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from ai_lang.models.backbone import _reset_stale_rope_deltas, make_text_lora_config
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.hsrm import DEFAULT_HSRM_LAYERS, benchmark_hsrm_latency_ms, load_hsrm_ensemble, train_hsrm_5fold_cv
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_4_0_declarative.build_corpus import _dict_to_example, _read_jsonl
from v2_4_0_declarative.declarative_format import SYS_DECL_SOLVE, parse_declarative_trace
from v2_4_0_declarative.train_declarative_oplora import (
    QWEN_MODEL_ID,
    QWEN_SVD_CACHE,
    _load_frozen_base_qwen_general,
    _tokenize_sft_rows,
    _train_oplora_loop,
    load_val_190,
)
from v2_4_0_final.merge_oplora import _assert_no_expandable_segments, _cleanup_cuda, _copy_model_metadata_files, _resolve_snapshot_dir, compute_orthogonal_lora_deltas
from v2_4_0_release.build_corpus_release import DATA_DIR
from v2_4_0_release.release_inference import load_qwen_bf16_text_only, run_qwen_3tier_with_hsrm_release
from v2_hangul.data import verify_answer
from v2_hangul.stage3_oplora import audit_oplora_interference, install_oplora_projections
from v2_hangul.stage4_nonforgetting_audit import _load_general_eval_suites, evaluate_general_suite


ROOT_DIR = Path(__file__).resolve().parent
CKPT_DIR = ROOT_DIR / "checkpoints"
MERGED_DIR = ROOT_DIR / "merged_models"
QWEN_CKPT_DIR = CKPT_DIR / "qwen_release_oplora"
QWEN_MERGED_DIR = MERGED_DIR / "qwen_release_bf16"
HSRM_CKPT_PATH = CKPT_DIR / "hsrm_release.pt"
PARITY_AUDIT_PATH = ROOT_DIR / "merge_parity_audit.json"
FINAL_PARITY_REF = Path("v2_4_0_final/merge_parity_audit.json")
TRAIN_STATS_PATH = ROOT_DIR / "qwen_train_stats.json"


@torch.no_grad()
def _eval_preflight_6_qwen(model: Any, tok: Any, tag: str) -> dict[str, Any]:
    _, _, val_suites = load_val_190()
    pre_items = val_suites["gsm8k"][:2] + val_suites["math500"][:2] + val_suites["vr"][:2]
    eos_list = sorted(get_qwen_eos_ids(tok))
    eos_set = set(int(x) for x in eos_list)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = eos_list[0]
    pad_id = int(tok.pad_token_id)

    prompts = [_format_qwen_chat(tok, SYS_DECL_SOLVE, ex.receiver_query) for ex in pre_items]
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
    plen = int(enc["input_ids"].shape[1])
    _reset_stale_rope_deltas(model)
    out = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_list, use_cache=True)
    peak_vram = check_vram_guard(10.0, context=f"preflight_{tag}")

    corrupt = 0
    ok = 0
    for bi, ex in enumerate(pre_items):
        seq = []
        for tid in out[bi, plen:].tolist():
            if int(tid) in eos_set or int(tid) == pad_id:
                break
            seq.append(int(tid))
        txt = tok.decode(seq, skip_special_tokens=True).strip()
        if "kdw" in txt.lower() or len(set(txt)) < 4:
            corrupt += 1
        tr = parse_declarative_trace(txt)
        ok += int(bool(tr.answer and verify_answer(tr.answer, ex.answer, ex.task_type)))
    del enc, out
    clear_cuda_cache()
    assert corrupt == 0, f"Pre-Flight 6 corrupted on {tag}: {corrupt}/6"
    return {"correct": ok, "total": len(pre_items), "corrupt": corrupt, "peak_vram_gb": round(peak_vram, 4)}


@torch.no_grad()
def _eval_val_qwen_solo(model: Any, tok: Any, batch_size: int = 8, tag: str = "rel_val") -> dict[str, Any]:
    val_items, val_doms, _ = load_val_190()
    solve_pairs = [(ex, d) for ex, d in zip(val_items, val_doms) if d != "task1b_relay"]
    eos_list = sorted(get_qwen_eos_ids(tok))
    eos_set = set(int(x) for x in eos_list)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = eos_list[0]
    pad_id = int(tok.pad_token_id)

    prompts = [_format_qwen_chat(tok, SYS_DECL_SOLVE, ex.receiver_query) for ex, _ in solve_pairs]
    suite_groups: dict[str, list[int]] = {}
    for idx, (_, d) in enumerate(solve_pairs):
        suite_groups.setdefault(d, []).append(idx)
    batches: list[list[int]] = []
    for idxs in suite_groups.values():
        idxs_s = sorted(idxs, key=lambda i: len(prompts[i]))
        for st in range(0, len(idxs_s), batch_size):
            batches.append(idxs_s[st : st + batch_size])

    recs: list[dict[str, Any] | None] = [None] * len(solve_pairs)
    peak_vram = 0.0
    model.eval()
    for b_no, b_idxs in enumerate(batches):
        enc = tok([prompts[i] for i in b_idxs], return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(model)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_list, use_cache=True)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0
        seqs = []
        for bi in range(len(b_idxs)):
            seq = []
            for tid in out[bi, plen:].tolist():
                if int(tid) in eos_set or int(tid) == pad_id:
                    break
                seq.append(int(tid))
            seqs.append(seq)
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))
        for bi, orig_i in enumerate(b_idxs):
            ex, dom = solve_pairs[orig_i]
            seq = seqs[bi]
            txt = tok.decode(seq, skip_special_tokens=True).strip()
            tr = parse_declarative_trace(txt)
            ok = bool(tr.answer and verify_answer(tr.answer, ex.answer, ex.task_type))
            recs[orig_i] = {"domain": dom, "correct": ok, "tokens": len(seq), "ms": float(b_ms * (max(1, len(seq)) / float(sum_l)))}
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(10.0, context=f"{tag}_{b_no}"))

    per_dom = {}
    for d in ("gsm8k", "math500", "vr", "task1b_solve"):
        sub = [r for r in recs if r is not None and r["domain"] == d]
        per_dom[d] = round(sum(1 for r in sub if r["correct"]) / float(max(1, len(sub))), 4)
    m3 = [r for r in recs if r is not None and r["domain"] != "task1b_solve"]
    acc_3dom = sum(1 for r in m3 if r["correct"]) / float(max(1, len(m3)))
    return {
        "per_domain": per_dom,
        "val_3dom_acc": round(acc_3dom, 6),
        "val_4solve_acc": round(sum(1 for r in recs if r is not None and r["correct"]) / float(max(1, len(recs))), 6),
        "peak_vram_gb": round(peak_vram, 4),
    }


def train_qwen_bf16_oplora(seed: int = 202677, epochs: int = 2, lr: float = 8e-5) -> dict[str, Any]:
    """Train vision-pruned Qwen3.5-4B in native BF16 with 128-layer OPLoRA + shared 450 replay."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    QWEN_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    # Pre-Flight 6 on Base Qwen BF16
    base_chk, tok_chk = load_qwen_bf16_text_only(QWEN_MODEL_ID, gradient_checkpointing=False)
    pf_base = _eval_preflight_6_qwen(base_chk, tok_chk, "base_bf16")
    del base_chk
    _cleanup_cuda()

    rows = _read_jsonl(DATA_DIR / "qwen_release_train.jsonl")
    model, tok = load_qwen_bf16_text_only(QWEN_MODEL_ID, gradient_checkpointing=True)
    lcfg = make_text_lora_config(model, r=16, alpha=32, dropout=0.05)
    model = get_peft_model(model, lcfg, adapter_name="policy")
    svd_cache = torch.load(QWEN_SVD_CACHE, map_location="cpu", weights_only=True)
    n_att = install_oplora_projections(model, svd_cache, adapter_names=("policy",))
    assert n_att == 128, f"Expected 128 OPLoRA layers, got {n_att}"

    encoded, drop_len, drop_rep = _tokenize_sft_rows(rows, tok, "qwen", max_seq_len=768)
    n_rep_ok = sum(1 for _, _, r in encoded if str(r.get("kind", "")) == "replay")
    assert n_rep_ok == 450, f"Replay dropped! {n_rep_ok}/450 (drop_rep={drop_rep})"

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    tr_stats = _train_oplora_loop(
        model,
        encoded,
        pad_id=pad_id,
        model_kind="qwen",
        epochs=epochs,
        lr=lr,
        batch_size=1,
        grad_accum=16,
        seed=seed,
        vram_limit_gb=13.5,
    )
    oplora_audit = audit_oplora_interference(model, adapter_name="policy")
    assert oplora_audit["max_rho_k"] <= 1e-12, f"OPLoRA interference violated: {oplora_audit}"

    # Fold OPLoRA orthogonal projections in memory and measure exact unmerged Val baseline
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.save_pretrained(str(QWEN_CKPT_DIR))
    tok.save_pretrained(str(QWEN_CKPT_DIR))

    with torch.no_grad():
        for mod in model.modules():
            if hasattr(mod, "_oplora_U") and hasattr(mod, "_oplora_V") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                if "policy" in mod.lora_A:
                    u_k = mod._oplora_U.float()
                    v_k = mod._oplora_V.float()
                    la = mod.lora_A["policy"]
                    lb = mod.lora_B["policy"]
                    a_f = la.weight.detach().float()
                    b_f = lb.weight.detach().float()
                    la.weight.copy_((a_f - (a_f @ v_k) @ v_k.T).to(dtype=la.weight.dtype))
                    lb.weight.copy_((b_f - u_k @ (u_k.T @ b_f)).to(dtype=lb.weight.dtype))
                    if hasattr(mod, "lora_variant"):
                        mod.lora_variant.pop("policy", None)
    clear_cuda_cache()
    unmerged_bf16_val = _eval_val_qwen_solo(model, tok, batch_size=8, tag="unm_bf16_val")

    del model
    _cleanup_cuda()

    out = {
        "preflight6_base_bf16": pf_base,
        "oplora_layers": n_att,
        "oplora_final_audit": oplora_audit,
        "drop_len": drop_len,
        "replay_kept": n_rep_ok,
        "train_stats": tr_stats,
        "unmerged_bf16_val": unmerged_bf16_val,
    }
    TRAIN_STATS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[BF16 OPLoRA Train DONE] max_rho_k={oplora_audit['max_rho_k']:.2e}, unmerged Val={unmerged_bf16_val['val_3dom_acc']*100:.2f}%", flush=True)
    return out


def merge_and_audit_qwen_bf16(force: bool = True) -> dict[str, Any]:
    """Streaming exact BF16 offline merge (`W_bf16 + dW_orth`) + Val parity & MMLU/ARC-C/BBH non-forgetting."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    seed_everything(202677)

    snap_dir = _resolve_snapshot_dir(QWEN_MODEL_ID)
    deltas, ortho_audit = compute_orthogonal_lora_deltas(QWEN_CKPT_DIR, QWEN_SVD_CACHE)
    assert ortho_audit["layers_merged"] == 128, f"Expected 128 layers, got {ortho_audit['layers_merged']}"

    QWEN_MERGED_DIR.mkdir(parents=True, exist_ok=True)
    _copy_model_metadata_files(snap_dir, QWEN_MERGED_DIR, skip_names=set())

    shards = sorted(snap_dir.glob("*.safetensors"))
    matched = 0
    for shard_path in shards:
        shard_dict: dict[str, torch.Tensor] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k in deltas:
                    dw = deltas.pop(k)
                    assert tuple(t.shape) == tuple(dw.shape), f"Shape mismatch {k}"
                    shard_dict[k] = (t.float() + dw).to(dtype=t.dtype)
                    del dw
                    matched += 1
                else:
                    shard_dict[k] = t
        save_file(shard_dict, str(QWEN_MERGED_DIR / shard_path.name), metadata={"format": "pt"})
        del shard_dict
        gc.collect()

    assert matched == ortho_audit["layers_merged"] and len(deltas) == 0
    q_meta = {"model_id": QWEN_MODEL_ID, "dtype": "bfloat16", "shards": [s.name for s in shards], **ortho_audit}
    (QWEN_MERGED_DIR / "merge_meta.json").write_text(json.dumps(q_meta, indent=2), encoding="utf-8")

    # Audit merged BF16 Qwen (vision pruned <= 10.0 GB)
    m_qm, tok_qm = load_qwen_bf16_text_only(str(QWEN_MERGED_DIR), gradient_checkpointing=False)
    pf6 = _eval_preflight_6_qwen(m_qm, tok_qm, "merged_bf16")
    val_solo = _eval_val_qwen_solo(m_qm, tok_qm, batch_size=8, tag="merged_bf16_val")

    suites, _ = _load_general_eval_suites(seed=42)
    gen_res = evaluate_general_suite(m_qm, tok_qm, suites, batch_size=16, suppress_z=False)
    base_q_gen = _load_frozen_base_qwen_general()
    q_gen_drop_pp = (base_q_gen["macro_avg_acc"] - gen_res["macro_avg_acc"]) * 100.0
    del m_qm
    _cleanup_cuda()

    tr_stats = json.loads(TRAIN_STATS_PATH.read_text(encoding="utf-8"))
    unm_acc = float(tr_stats["unmerged_bf16_val"]["val_3dom_acc"])
    drop_pp = (unm_acc - float(val_solo["val_3dom_acc"])) * 100.0

    final_ref = json.loads(FINAL_PARITY_REF.read_text(encoding="utf-8"))
    audit_out = {
        "qwen": {
            "merge_meta": q_meta,
            "dtype_mode": "bfloat16",
            "preflight6": pf6,
            "unmerged_bf16_val": tr_stats["unmerged_bf16_val"],
            "merged_bf16_val": val_solo,
            "val_3dom_drop_pp": round(drop_pp, 3),
            "parity_ok": bool(drop_pp <= 0.5),
            "general_eval": gen_res,
            "base_general_macro": base_q_gen["macro_avg_acc"],
            "general_macro_drop_pp": round(q_gen_drop_pp, 3),
            "nonforgetting_ok": bool(q_gen_drop_pp <= 1.5),
            "vram_ok": bool(val_solo["peak_vram_gb"] <= 10.0 and pf6["peak_vram_gb"] <= 10.0),
        },
        "gemma_reused_from_v240_final": final_ref["gemma"],
    }
    PARITY_AUDIT_PATH.write_text(json.dumps(audit_out, indent=2), encoding="utf-8")
    print(json.dumps({"val_3dom_acc": val_solo["val_3dom_acc"], "drop_pp": drop_pp, "gen_drop_pp": q_gen_drop_pp, "vram": val_solo["peak_vram_gb"]}, indent=2), flush=True)
    return audit_out


def train_hsrm_release(seed: int = 202677) -> dict[str, Any]:
    """Train fresh 5-fold CV `0-ms HSRM` strictly on Disjoint Pool B (N=600) for BF16 Merged Qwen."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    pool_b = [_dict_to_example(r) for r in _read_jsonl(DATA_DIR / "pool_b_hsrm.jsonl")]
    pool_b_doms = ["vr" if ex.task_type == "vr" else ("math500" if ex.task_type == "math_train" else ex.task_type) for ex in pool_b]

    val_items, val_doms, _ = load_val_190()
    solve_val = [(ex, d) for ex, d in zip(val_items, val_doms) if d != "task1b_relay"]
    sv_exs = [x[0] for x in solve_val]
    sv_doms = [x[1] for x in solve_val]

    m_qm, tok_qm = load_qwen_bf16_text_only(str(QWEN_MERGED_DIR), gradient_checkpointing=False)
    tr_col = run_qwen_3tier_with_hsrm_release(m_qm, tok_qm, pool_b, pool_b_doms, hsrm_ckpt_path=None, batch_size=8, tag="rel_hsrm_pb")
    va_col = run_qwen_3tier_with_hsrm_release(m_qm, tok_qm, sv_exs, sv_doms, hsrm_ckpt_path=None, batch_size=8, tag="rel_hsrm_va")
    del m_qm
    _cleanup_cuda()

    cv_res = train_hsrm_5fold_cv(
        train_states=tr_col["states"],
        train_scalars=tr_col["scalars"],
        train_labels=tr_col["labels"],
        train_domains=pool_b_doms,
        val_states=va_col["states"],
        val_scalars=va_col["scalars"],
        val_labels=va_col["labels"],
        val_domains=sv_doms,
        mode="full",
        n_folds=5,
        seed=seed,
        device="cuda",
    )
    torch.save(
        {
            "state_dicts": cv_res.ensemble_state_dicts,
            "hidden_size": int(tr_col["states"].shape[-1]),
            "num_layers": int(tr_col["states"].shape[2]),
            "proj_dim": int(cv_res.proj_dim),
            "scalar_dim": int(tr_col["scalars"].shape[-1]),
            "mode": cv_res.mode,
            "cv_oof_auroc": float(cv_res.cv_oof_auroc),
            "cv_gsm_oof_auroc": float(cv_res.cv_gsm_oof_auroc),
            "val_auroc_overall": float(cv_res.val_auroc_overall),
            "val_auroc_gsm8k": float(cv_res.val_auroc_gsm8k),
            "val_auroc_math500": float(cv_res.val_auroc_math500),
            "val_auroc_vr": float(cv_res.val_auroc_vr),
            "val_ece": float(cv_res.val_ece),
            "param_count": int(cv_res.param_count),
        },
        HSRM_CKPT_PATH,
    )
    probes, _ = load_hsrm_ensemble(str(HSRM_CKPT_PATH), device="cuda")
    b1_ms = benchmark_hsrm_latency_ms(
        probes, hidden_size=2560, num_layers=len(DEFAULT_HSRM_LAYERS), device="cuda", n_iters=200, batch_size=1
    )
    del probes
    _cleanup_cuda()

    out = {
        "pool_b_acc": round(float(tr_col["labels"].float().mean().item()), 4),
        "cv_oof_auroc": round(float(cv_res.cv_oof_auroc), 4),
        "val_auroc_overall": round(float(cv_res.val_auroc_overall), 4),
        "cuda_graph_b1_ms": b1_ms,
        "peak_vram_gb": max(float(tr_col["peak_vram_gb"]), float(va_col["peak_vram_gb"])),
    }
    print(f"[HSRM Release DONE] {json.dumps(out)}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BF16 OPLoRA, Merge, Parity Audit & Fresh HSRM")
    parser.add_argument("--stage", choices=("train", "merge-audit", "hsrm", "all"), default="all")
    args = parser.parse_args()

    if args.stage in ("train", "all"):
        train_qwen_bf16_oplora()
    if args.stage in ("merge-audit", "all"):
        merge_and_audit_qwen_bf16()
    if args.stage in ("hsrm", "all"):
        train_hsrm_release()


if __name__ == "__main__":
    main()
