"""Step 1: Offline Streaming OPLoRA Merge (`Qwen3.5-4B` 128L + `Gemma-4 GPU-PLE` 258L) & Parity/Non-Forgetting Audit."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.gemma_overlay import (
    GEMMA4_MODEL_ID,
    format_gemma4_chat,
    get_gemma4_eos_ids,
    load_gemma4_text_4bit,
)
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_4_0_declarative.declarative_format import SYS_DECL_SOLVE, parse_declarative_trace
from v2_4_0_declarative.general_eval_native import evaluate_model_general_native
from v2_4_0_declarative.train_declarative_oplora import (
    BASE_GEMMA_GENERAL_CACHE,
    GEMMA_CKPT_DIR,
    GEMMA_SVD_CACHE,
    QWEN_CKPT_DIR,
    QWEN_MODEL_ID,
    QWEN_SVD_CACHE,
    _load_frozen_base_qwen_general,
    load_val_190,
)
from v2_hangul.data import CommExample, verify_answer
from v2_hangul.stage4_nonforgetting_audit import _load_general_eval_suites, evaluate_general_suite


ROOT_DIR = Path(__file__).resolve().parent
MERGED_DIR = ROOT_DIR / "merged_models"
QWEN_MERGED_DIR = MERGED_DIR / "qwen_merged_bf16"
GEMMA_MERGED_DIR = MERGED_DIR / "gemma_merged_bf16"
PARITY_AUDIT_PATH = ROOT_DIR / "merge_parity_audit.json"
DECL_SOLO_GATE_PATH = Path("v2_4_0_declarative/results/phase2_solo_gate.json")


def _assert_no_expandable_segments() -> None:
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" in conf.lower():
        raise RuntimeError(f"FORBIDDEN env var active: PYTORCH_CUDA_ALLOC_CONF={conf}")


def _cleanup_cuda() -> None:
    gc.collect()
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def load_merged_qwen(load_in_4bit: bool = True) -> tuple[Any, Any]:
    """Load offline-merged Qwen3.5-4B (`nf4` or `bf16`), pruning unused vision/audio towers."""
    model, tok = load_causal_lm(str(QWEN_MERGED_DIR), dtype=torch.bfloat16, load_in_4bit=load_in_4bit, gradient_checkpointing=False)
    inner = getattr(model, "model", model)
    for attr in ("visual", "vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(inner, attr):
            setattr(inner, attr, None)
    clear_cuda_cache()
    return model, tok


def compute_orthogonal_lora_deltas(
    adapter_dir: Path,
    svd_cache_path: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Fold OPLoRA `(U_k, V_k)` orthogonality into `(A_orth, B_orth)` and compute exact float32 `delta_W` map."""
    policy_dir = adapter_dir / "policy" if (adapter_dir / "policy").is_dir() else adapter_dir
    cfg = json.loads((policy_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / float(max(1, r))

    svd_raw = torch.load(svd_cache_path, map_location="cpu", weights_only=True)
    factors = svd_raw["factors"] if isinstance(svd_raw, dict) and "factors" in svd_raw else svd_raw

    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(policy_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if not (k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight")):
                continue
            # Strip PEFT wrapper prefix `base_model.model.` and `.lora_{A,B}.weight`
            clean = k[len("base_model.model.") :] if k.startswith("base_model.model.") else k
            if clean.endswith(".lora_A.weight"):
                layer_name = clean[: -len(".lora_A.weight")]
                lora_pairs.setdefault(layer_name, {})["A"] = f.get_tensor(k)
            else:
                layer_name = clean[: -len(".lora_B.weight")]
                lora_pairs.setdefault(layer_name, {})["B"] = f.get_tensor(k)

    deltas: dict[str, torch.Tensor] = {}
    max_rho_k = 0.0
    mean_rho_vals: list[float] = []
    max_one_sided = 0.0
    ple_modified = 0

    for layer_name, pair in sorted(lora_pairs.items()):
        if "per_layer" in layer_name.lower():
            ple_modified += 1
        assert layer_name in factors, f"Missing OPLoRA SVD factor for {layer_name}"
        fac = factors[layer_name]
        u_k = fac["U"].float()
        v_k = fac["V"].float()
        a_f = pair["A"].float()
        b_f = pair["B"].float()

        # Exact OPLoRA projection matching stage3_oplora.folded_oplora_eval
        a_orth = a_f - (a_f @ v_k) @ v_k.T
        b_orth = b_f - u_k @ (u_k.T @ b_f)
        dw = (scale * (b_orth @ a_orth)).contiguous()

        # Exact orthogonality audit matching audit_oplora_interference: ||U_k^T dW V_k||_F / ||dW||_F
        dw_norm = float(torch.linalg.norm(dw).item())
        if dw_norm > 1e-12:
            bi_proj = (u_k.T @ b_orth) @ (a_orth @ v_k) * scale
            rho_k = float(torch.linalg.norm(bi_proj).item()) / dw_norm
            left_leak = float(torch.linalg.norm(u_k.T @ dw).item()) / dw_norm
            right_leak = float(torch.linalg.norm(dw @ v_k).item()) / dw_norm
            max_one_sided = max(max_one_sided, left_leak, right_leak)
        else:
            rho_k = 0.0
        max_rho_k = max(max_rho_k, rho_k)
        mean_rho_vals.append(rho_k)

        deltas[f"{layer_name}.weight"] = dw

    assert ple_modified == 0, f"PLE weights must remain untouched! Found {ple_modified}"
    assert max_rho_k <= 1e-12, f"OPLoRA orthogonality violated during offline merge: max_rho_k={max_rho_k:.3e}"
    audit = {
        "layers_merged": len(deltas),
        "ple_modified_count": ple_modified,
        "max_rho_k": max_rho_k,
        "mean_rho_k": float(sum(mean_rho_vals) / max(1, len(mean_rho_vals))),
        "max_one_sided_orth_leak": max_one_sided,
        "lora_r": r,
        "lora_alpha": alpha,
    }
    return deltas, audit


def _resolve_snapshot_dir(repo_id: str) -> Path:
    return Path(hf_hub_download(repo_id, "config.json", local_files_only=True)).parent


def _copy_model_metadata_files(snap_dir: Path, dst_dir: Path, skip_names: set[str]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in snap_dir.iterdir():
        if src.is_file() and src.name not in skip_names and not src.name.endswith(".safetensors"):
            dst = dst_dir / src.name
            if dst.exists():
                os.chmod(dst, 0o644)
                dst.unlink()
            shutil.copy2(src, dst)
            os.chmod(dst, 0o644)


def merge_qwen_streaming(force: bool = False) -> dict[str, Any]:
    """Stream-merge Qwen3.5-4B 128 OPLoRA layers shard-by-shard into `bf16` safetensors."""
    if (QWEN_MERGED_DIR / "merge_meta.json").exists() and not force:
        return json.loads((QWEN_MERGED_DIR / "merge_meta.json").read_text(encoding="utf-8"))

    snap_dir = _resolve_snapshot_dir(QWEN_MODEL_ID)
    deltas, ortho_audit = compute_orthogonal_lora_deltas(QWEN_CKPT_DIR, QWEN_SVD_CACHE)
    assert ortho_audit["layers_merged"] == 128, f"Expected 128 Qwen layers, got {ortho_audit['layers_merged']}"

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
                    dw = deltas[k]
                    assert tuple(t.shape) == tuple(dw.shape), f"Shape mismatch {k}: {t.shape} vs {dw.shape}"
                    shard_dict[k] = (t.float() + dw).to(dtype=t.dtype)
                    matched += 1
                else:
                    shard_dict[k] = t
        save_file(shard_dict, str(QWEN_MERGED_DIR / shard_path.name), metadata={"format": "pt"})
        del shard_dict
        gc.collect()

    assert matched == len(deltas), f"Unmatched Qwen LoRA weights! matched={matched} vs expected={len(deltas)}"
    meta = {"model_id": QWEN_MODEL_ID, "shards": [s.name for s in shards], **ortho_audit}
    (QWEN_MERGED_DIR / "merge_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del deltas
    gc.collect()
    return meta


def merge_gemma_streaming(force: bool = False) -> dict[str, Any]:
    """Stream-merge Gemma-4-E4B 258 OPLoRA layers into 4 contiguous ~3.8 GB shards (`<5 GB` RAM)."""
    if (GEMMA_MERGED_DIR / "merge_meta.json").exists() and not force:
        return json.loads((GEMMA_MERGED_DIR / "merge_meta.json").read_text(encoding="utf-8"))

    snap_dir = _resolve_snapshot_dir(GEMMA4_MODEL_ID)
    deltas, ortho_audit = compute_orthogonal_lora_deltas(GEMMA_CKPT_DIR, GEMMA_SVD_CACHE)
    assert ortho_audit["layers_merged"] == 258, f"Expected 258 Gemma layers, got {ortho_audit['layers_merged']}"

    GEMMA_MERGED_DIR.mkdir(parents=True, exist_ok=True)
    _copy_model_metadata_files(snap_dir, GEMMA_MERGED_DIR, skip_names={"model.safetensors.index.json"})

    src_st = snap_dir / "model.safetensors"
    with safe_open(str(src_st), framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        # Measure tensor sizes via header slices without loading tensor buffers into RAM
        key_sizes: list[tuple[str, int]] = []
        total_bytes = 0
        for k in all_keys:
            sl = f.get_slice(k)
            shape = sl.get_shape()
            dt_str = str(sl.get_dtype()).upper()
            el_sz = 4 if "32" in dt_str else (1 if "8" in dt_str else 2)
            nb = el_sz
            for d in shape:
                nb *= int(d)
            key_sizes.append((k, nb))
            total_bytes += nb

    # Partition into small shards (~1.5 GB each) so WSL2 15 GiB RAM never OOMs during save_file()
    max_shard_bytes = 1_500_000_000
    groups: list[list[str]] = [[]]
    cur_bytes = 0
    for k, nb in key_sizes:
        if groups[-1] and (cur_bytes + nb > max_shard_bytes):
            groups.append([])
            cur_bytes = 0
        groups[-1].append(k)
        cur_bytes += nb

    weight_map: dict[str, str] = {}
    matched = 0
    n_shards = len(groups)
    shard_names: list[str] = []

    for s_idx, g_keys in enumerate(groups, start=1):
        sh_name = f"model-{s_idx:05d}-of-{n_shards:05d}.safetensors"
        shard_names.append(sh_name)
        shard_dict: dict[str, torch.Tensor] = {}
        with safe_open(str(src_st), framework="pt", device="cpu") as f:
            for k in g_keys:
                t = f.get_tensor(k)
                if k in deltas:
                    dw = deltas.pop(k)
                    assert tuple(t.shape) == tuple(dw.shape), f"Shape mismatch {k}: {t.shape} vs {dw.shape}"
                    shard_dict[k] = (t.float() + dw).to(dtype=t.dtype)
                    del dw
                    matched += 1
                else:
                    shard_dict[k] = t
                weight_map[k] = sh_name
        save_file(shard_dict, str(GEMMA_MERGED_DIR / sh_name), metadata={"format": "pt"})
        del shard_dict
        gc.collect()

    assert matched == ortho_audit["layers_merged"] and len(deltas) == 0, (
        f"Unmatched Gemma LoRA weights! matched={matched}, expected={ortho_audit['layers_merged']}, leftover={len(deltas)}"
    )
    index_obj = {
        "metadata": {"total_size": int(total_bytes)},
        "weight_map": weight_map,
    }
    (GEMMA_MERGED_DIR / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    meta = {"model_id": GEMMA4_MODEL_ID, "shards": shard_names, "total_bytes": int(total_bytes), **ortho_audit}
    (GEMMA_MERGED_DIR / "merge_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del deltas
    gc.collect()
    return meta


@torch.no_grad()
def _eval_preflight_6(model: Any, tok: Any, is_gemma: bool, tag: str) -> dict[str, Any]:
    _, _, val_suites = load_val_190()
    pre_items = val_suites["gsm8k"][:2] + val_suites["math500"][:2] + val_suites["vr"][:2]
    fmt_fn = format_gemma4_chat if is_gemma else _format_qwen_chat
    eos_list = get_gemma4_eos_ids(tok) if is_gemma else sorted(get_qwen_eos_ids(tok))
    eos_set = set(int(x) for x in eos_list)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = eos_list[0]
    pad_id = int(tok.pad_token_id)

    prompts = [fmt_fn(tok, SYS_DECL_SOLVE, ex.receiver_query) for ex in pre_items]
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
    plen = int(enc["input_ids"].shape[1])
    _reset_stale_rope_deltas(model)
    torch.cuda.synchronize()
    out = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_list, use_cache=True)
    torch.cuda.synchronize()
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
    return {"correct": ok, "total": len(pre_items), "corrupt": corrupt, "peak_vram_gb": round(peak_vram, 4)}


@torch.no_grad()
def _eval_val_solo(
    model: Any,
    tok: Any,
    is_gemma: bool,
    batch_size: int,
    tag: str,
) -> dict[str, Any]:
    val_items, val_doms, _ = load_val_190()
    solve_pairs = [(ex, d) for ex, d in zip(val_items, val_doms) if d != "task1b_relay"]
    fmt_fn = format_gemma4_chat if is_gemma else _format_qwen_chat
    eos_list = get_gemma4_eos_ids(tok) if is_gemma else sorted(get_qwen_eos_ids(tok))
    eos_set = set(int(x) for x in eos_list)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = eos_list[0]
    pad_id = int(tok.pad_token_id)

    prompts = [fmt_fn(tok, SYS_DECL_SOLVE, ex.receiver_query) for ex, _ in solve_pairs]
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
            recs[orig_i] = {
                "domain": dom,
                "correct": ok,
                "tokens": len(seq),
                "ms": float(b_ms * (max(1, len(seq)) / float(sum_l))),
            }
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(10.0, context=f"{tag}_{b_no}"))

    per_dom: dict[str, float] = {}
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


def run_merge_parity_audit(force_merge: bool = False) -> dict[str, Any]:
    """Run offline streaming OPLoRA merge + Pre-Flight 6 + Val parity + MMLU/ARC-C/BBH audit."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    seed_everything(202640)

    q_meta = merge_qwen_streaming(force=force_merge)
    g_meta = merge_gemma_streaming(force=force_merge)
    decl_ref = json.loads(DECL_SOLO_GATE_PATH.read_text(encoding="utf-8"))
    unm_q = decl_ref["qwen_val_solo_acc"]
    unm_q_3dom = (unm_q["gsm8k"] * 60 + unm_q["math500"] * 60 + unm_q["vr"] * 40) / 160.0
    old_q_recs = json.loads(Path("v2_4_0_declarative/cache/val_qwen_solo.json").read_text(encoding="utf-8"))
    old_q_3 = [r for r in old_q_recs if r.get("domain") != "task1b_solve"]
    unm_q_per_suite_3dom = sum(1 for r in old_q_3 if r.get("qwen_ok")) / float(max(1, len(old_q_3)))
    unm_g = decl_ref["gemma_val_solo_acc"]
    unm_g_3dom = (unm_g["gsm8k"] * 60 + unm_g["math500"] * 60 + unm_g["vr"] * 40) / 160.0

    suites, _ = _load_general_eval_suites(seed=42)
    base_q_gen = _load_frozen_base_qwen_general()
    base_g_gen = json.loads(BASE_GEMMA_GENERAL_CACHE.read_text(encoding="utf-8"))

    # 1. Test Merged Qwen NF4
    m_q_nf4, tok_q = load_merged_qwen(load_in_4bit=True)
    q_nf4_pf6 = _eval_preflight_6(m_q_nf4, tok_q, is_gemma=False, tag="merged_qwen_nf4_pf6")
    assert q_nf4_pf6["corrupt"] == 0, f"Pre-Flight 6 corruption on merged Qwen NF4: {q_nf4_pf6}"
    q_nf4_val = _eval_val_solo(m_q_nf4, tok_q, is_gemma=False, batch_size=8, tag="merged_qwen_nf4_val")
    nf4_drop_pp = (unm_q_3dom - q_nf4_val["val_3dom_acc"]) * 100.0
    print(f"[MergeAudit] Merged Qwen NF4 Val={q_nf4_val['val_3dom_acc']*100:.2f}% (drop={nf4_drop_pp:.2f}%p, VRAM={q_nf4_val['peak_vram_gb']:.2f}GB)", flush=True)

    chosen_q_mode = "nf4"
    chosen_q_val = q_nf4_val
    chosen_q_pf6 = q_nf4_pf6
    q_bf16_val = None
    q_bf16_pf6 = None

    q_gen_model = None
    if nf4_drop_pp > 0.5:
        print(f"[MergeAudit] Merged Qwen NF4 dropped {nf4_drop_pp:.2f}%p (>0.5%p); unloading NF4 & testing BF16 fallback...", flush=True)
        del m_q_nf4
        _cleanup_cuda()
        m_q_bf16, tok_q = load_merged_qwen(load_in_4bit=False)
        q_bf16_pf6 = _eval_preflight_6(m_q_bf16, tok_q, is_gemma=False, tag="merged_qwen_bf16_pf6")
        assert q_bf16_pf6["corrupt"] == 0, f"Pre-Flight 6 corruption on merged Qwen BF16: {q_bf16_pf6}"
        q_bf16_val = _eval_val_solo(m_q_bf16, tok_q, is_gemma=False, batch_size=8, tag="merged_qwen_bf16_val")
        bf16_drop_pp = (unm_q_3dom - q_bf16_val["val_3dom_acc"]) * 100.0
        print(f"[MergeAudit] Merged Qwen BF16 Val={q_bf16_val['val_3dom_acc']*100:.2f}% (drop={bf16_drop_pp:.2f}%p, VRAM={q_bf16_val['peak_vram_gb']:.2f}GB)", flush=True)
        if q_bf16_val["val_3dom_acc"] > q_nf4_val["val_3dom_acc"] + 1e-4:
            chosen_q_mode = "bf16"
            chosen_q_val = q_bf16_val
            chosen_q_pf6 = q_bf16_pf6
            q_gen_model = m_q_bf16
            del m_q_bf16
        else:
            del m_q_bf16
            _cleanup_cuda()
            q_gen_model, tok_q = load_merged_qwen(load_in_4bit=True)
    else:
        q_gen_model = m_q_nf4
        del m_q_nf4

    q_gen_res = evaluate_general_suite(q_gen_model, tok_q, suites, batch_size=16, suppress_z=False)
    q_gen_drop_pp = (base_q_gen["macro_avg_acc"] - q_gen_res["macro_avg_acc"]) * 100.0
    del q_gen_model
    _cleanup_cuda()

    # 2. Test Merged Gemma GPU-PLE NF4 (offload_ple_to_cpu=False)
    m_g_nf4, tok_g = load_gemma4_text_4bit(model_id=str(GEMMA_MERGED_DIR), gradient_checkpointing=False, offload_ple_to_cpu=False)
    g_pf6 = _eval_preflight_6(m_g_nf4, tok_g, is_gemma=True, tag="merged_gemma_pf6")
    assert g_pf6["corrupt"] == 0, f"Pre-Flight 6 corruption on merged Gemma: {g_pf6}"
    g_val = _eval_val_solo(m_g_nf4, tok_g, is_gemma=True, batch_size=6, tag="merged_gemma_val")
    g_drop_pp = (unm_g_3dom - g_val["val_3dom_acc"]) * 100.0
    g_gen_res = evaluate_model_general_native(m_g_nf4, tok_g, is_gemma=True, suites=suites, batch_size=8)
    g_gen_drop_pp = (base_g_gen["macro_avg_acc"] - g_gen_res["macro_avg_acc"]) * 100.0
    del m_g_nf4
    _cleanup_cuda()

    audit_out = {
        "qwen": {
            "merge_meta": q_meta,
            "chosen_dtype_mode": chosen_q_mode,
            "preflight6_nf4": q_nf4_pf6,
            "preflight6_bf16": q_bf16_pf6,
            "unmerged_val_3dom_acc": round(unm_q_3dom, 6),
            "merged_nf4_val": q_nf4_val,
            "merged_bf16_val": q_bf16_val,
            "chosen_val": chosen_q_val,
            "val_3dom_drop_pp": round((unm_q_3dom - chosen_q_val["val_3dom_acc"]) * 100.0, 3),
            "unmerged_per_suite_val_3dom_acc": round(unm_q_per_suite_3dom, 6),
            "val_3dom_drop_vs_per_suite_pp": round((unm_q_per_suite_3dom - chosen_q_val["val_3dom_acc"]) * 100.0, 3),
            "parity_ok_per_suite": bool(((unm_q_per_suite_3dom - chosen_q_val["val_3dom_acc"]) * 100.0) <= 0.5),
            "general_eval": q_gen_res,
            "base_general_macro": base_q_gen["macro_avg_acc"],
            "general_macro_drop_pp": round(q_gen_drop_pp, 3),
            "nonforgetting_ok": bool(q_gen_drop_pp <= 1.5),
            "vram_ok": bool(chosen_q_val["peak_vram_gb"] <= 10.0 and chosen_q_pf6["peak_vram_gb"] <= 10.0),
        },
        "gemma": {
            "merge_meta": g_meta,
            "preflight6": g_pf6,
            "unmerged_val_3dom_acc": round(unm_g_3dom, 6),
            "merged_val": g_val,
            "val_3dom_drop_pp": round(g_drop_pp, 3),
            "general_eval": g_gen_res,
            "base_general_macro": base_g_gen["macro_avg_acc"],
            "general_macro_drop_pp": round(g_gen_drop_pp, 3),
            "nonforgetting_ok": bool(g_gen_drop_pp <= 1.5),
            "vram_ok": bool(g_val["peak_vram_gb"] <= 10.0 and g_pf6["peak_vram_gb"] <= 10.0),
        },
    }
    PARITY_AUDIT_PATH.write_text(json.dumps(audit_out, indent=2), encoding="utf-8")
    print(json.dumps(audit_out, indent=2), flush=True)
    return audit_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline OPLoRA Merge and Parity/Non-Forgetting Audit")
    parser.add_argument("--stage", choices=("merge", "audit", "all"), default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.stage in ("merge",):
        print(json.dumps({"qwen": merge_qwen_streaming(force=args.force), "gemma": merge_gemma_streaming(force=args.force)}, indent=2))
    elif args.stage in ("audit", "all"):
        run_merge_parity_audit(force_merge=args.force)


if __name__ == "__main__":
    main()
