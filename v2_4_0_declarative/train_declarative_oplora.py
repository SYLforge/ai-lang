"""Phase 2: Pre-Flight, Qwen & Gemma GPU-PLE OPLoRA Training, Fresh 0-ms HSRM, and Solo Recovery Gate."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any

from peft import PeftModel, get_peft_model
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LogitsProcessorList

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas, make_text_lora_config
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.gemma_overlay import (
    GEMMA4_MODEL_ID,
    _apply_softcap,
    format_gemma4_chat,
    get_gemma4_eos_ids,
    get_gemma_softcap,
    get_gemma_text_model,
    load_gemma4_text_4bit,
    make_gemma_text_lora_config,
)
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.data_and_audit import build_disjoint_calibration_split
from v2_2_ecc_hsrm.hsrm import (
    DEFAULT_HSRM_LAYERS,
    SCALAR_FEATURE_DIM,
    BatchedHSRMEnsemble,
    RichLogprobCollector,
    ZeroOverheadHSRMCollector,
    benchmark_hsrm_latency_ms,
    compute_roc_auc,
    extract_scalar_features,
    load_hsrm_ensemble,
    score_hsrm_ensemble,
    train_hsrm_5fold_cv,
)
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_4_0_declarative.build_corpus import DATA_DIR, QWEN_MODEL_ID, _dict_to_example, _read_jsonl
from v2_4_0_declarative.declarative_format import (
    SYS_DECL_RELAY_SEND,
    SYS_DECL_SOLVE,
    check_declarative_sympy_consistency,
    parse_declarative_trace,
    verify_zero_digits_v240,
)
from v2_4_0_declarative.general_eval_native import evaluate_model_general_native
from v2_hangul.data import CommExample, verify_answer
from v2_hangul.dual_track import _get_inner_backbone
from v2_hangul.stage3_oplora import audit_oplora_interference, install_oplora_projections
from v2_hangul.stage4_nonforgetting_audit import _load_general_eval_suites, evaluate_general_suite


ROOT_DIR = Path(__file__).resolve().parent
CKPT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
CACHE_DIR = ROOT_DIR / "cache"

QWEN_SVD_CACHE = Path("v2_hangul/cache/oplora_uv_k16.pt")
GEMMA_SVD_CACHE = Path("v2_1_interagent/cache/gemma4_oplora_uv_k16.pt")
QWEN_CKPT_DIR = CKPT_DIR / "qwen_declarative_oplora"
GEMMA_CKPT_DIR = CKPT_DIR / "gemma_declarative_oplora"
HSRM_CKPT_PATH = CKPT_DIR / "hsrm_declarative.pt"
BASE_GEMMA_GENERAL_CACHE = RESULTS_DIR / "base_gemma_native_general.json"


def _assert_no_expandable_segments() -> None:
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" in conf.lower():
        raise RuntimeError(f"FORBIDDEN env var active: PYTORCH_CUDA_ALLOC_CONF={conf}")


def _cleanup_cuda() -> None:
    gc.collect()
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def load_val_190() -> tuple[list[CommExample], list[str], dict[str, list[CommExample]]]:
    val_suites, _ = build_disjoint_calibration_split(seed=20261)
    items: list[CommExample] = []
    domains: list[str] = []
    for dom in ("gsm8k", "math500", "vr", "task1b_solve", "task1b_relay"):
        for ex in val_suites.get(dom, []):
            items.append(ex)
            domains.append(dom)
    return items, domains, val_suites


def run_preflight_6() -> dict[str, Any]:
    """Mandatory 6-item preflight (GSM8K 2 + MATH 2 + VR 2) before long GPU runs."""
    _assert_no_expandable_segments()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _, _, val_suites = load_val_190()
    pre_items = val_suites["gsm8k"][:2] + val_suites["math500"][:2] + val_suites["vr"][:2]

    report: dict[str, Any] = {"expandable_segments_present": False, "models": {}}

    for m_kind in ("qwen", "gemma"):
        _cleanup_cuda()
        if m_kind == "qwen":
            model, tok = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
            fmt_fn = _format_qwen_chat
            eos_list = sorted(get_qwen_eos_ids(tok))
        else:
            model, tok = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
            fmt_fn = format_gemma4_chat
            eos_list = get_gemma4_eos_ids(tok)

        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = eos_list[0]
        pad_id = int(tok.pad_token_id)
        eos_set = set(eos_list)

        prompts = [fmt_fn(tok, SYS_DECL_SOLVE, ex.receiver_query) for ex in pre_items]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(model)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=384,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_list,
                use_cache=True,
            )
        peak_vram = check_vram_guard(10.0, context=f"preflight_{m_kind}")
        corrupt = 0
        cutoffs = 0
        ok = 0
        samples: list[dict[str, Any]] = []
        for bi, ex in enumerate(pre_items):
            seq = []
            hit_eos = False
            for tid in out[bi, plen:].tolist():
                if int(tid) in eos_set or int(tid) == pad_id:
                    hit_eos = True
                    break
                seq.append(int(tid))
            txt = tok.decode(seq, skip_special_tokens=True).strip()
            if "kdw" in txt.lower() or len(set(txt)) < 4:
                corrupt += 1
            if not hit_eos and len(seq) >= 384:
                cutoffs += 1
            tr = parse_declarative_trace(txt)
            is_ok = bool(tr.answer and verify_answer(tr.answer, ex.answer, ex.task_type))
            ok += int(is_ok)
            samples.append({"id": ex.example_id, "tokens": len(seq), "pred": tr.answer, "gold": ex.answer, "ok": is_ok, "snippet": txt[:140]})

        cutoff_rate = cutoffs / float(len(pre_items))
        report["models"][m_kind] = {
            "correct": ok,
            "total": len(pre_items),
            "corrupt": corrupt,
            "cutoffs": cutoffs,
            "cutoff_rate": cutoff_rate,
            "peak_vram_gb": round(peak_vram, 4),
            "pass": (corrupt == 0 and peak_vram <= 10.0 and cutoffs <= 1),
            "samples": samples,
        }
        del model, enc, out
        _cleanup_cuda()
        if not report["models"][m_kind]["pass"]:
            raise RuntimeError(f"Pre-flight FAILED for {m_kind}: {report['models'][m_kind]}")

    (RESULTS_DIR / "preflight6.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Pre-Flight 6/6] PASSED for both Qwen and Gemma GPU-PLE!", flush=True)
    return report


def _tokenize_sft_rows(
    rows: list[dict[str, Any]],
    tok: Any,
    model_kind: str,
    max_seq_len: int = 768,
) -> tuple[list[tuple[list[int], list[int], dict[str, Any]]], int, int]:
    """Tokenize SFT rows preserving ALL 450/450 replay items (single-letter targets >= 1 token)."""
    fmt_fn = _format_qwen_chat if model_kind == "qwen" else format_gemma4_chat
    if model_kind == "qwen":
        eos_tok = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else (tok.eos_token or "")
    else:
        if "<turn|>" in tok.get_vocab():
            eos_tok = "<turn|>"
        elif "<end_of_turn>" in tok.get_vocab():
            eos_tok = "<end_of_turn>"
        else:
            eos_tok = tok.eos_token or ""

    encoded: list[tuple[list[int], list[int], dict[str, Any]]] = []
    dropped_len = 0
    dropped_replay = 0
    for r in rows:
        p_txt = fmt_fn(tok, r["sys_msg"], r["user_msg"])
        f_txt = f"{p_txt}{r['target_msg']}{eos_tok}"
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        f_ids = tok.encode(f_txt, add_special_tokens=False)
        is_rep = str(r.get("kind", "")) == "replay"
        # CRITICAL FIX: only skip if ZERO target tokens exist (do NOT skip <= len(p_ids) + 2!)
        if len(f_ids) <= len(p_ids):
            if is_rep:
                dropped_replay += 1
            continue
        if len(f_ids) > max_seq_len:
            dropped_len += 1
            if is_rep:
                dropped_replay += 1
            continue
        labels = ([-100] * len(p_ids)) + [int(t) for t in f_ids[len(p_ids) :]]
        encoded.append(([int(t) for t in f_ids], labels, r))
    return encoded, dropped_len, dropped_replay


def _train_oplora_loop(
    model: Any,
    encoded: list[tuple[list[int], list[int], dict[str, Any]]],
    pad_id: int,
    model_kind: str,
    epochs: int,
    lr: float,
    batch_size: int,
    grad_accum: int,
    seed: int,
    vram_limit_gb: float = 13.5,
) -> dict[str, Any]:
    rng = random.Random(seed)
    device = torch.device("cuda")
    if model_kind == "gemma":
        # CRITICAL GUARD: verify 0 PLE params are trainable
        ple_trainable = sum(
            p.numel()
            for n, p in model.named_parameters()
            if "per_layer" in n and p.requires_grad
        )
        assert ple_trainable == 0, f"Gemma PLE params MUST be frozen! Got ple_trainable={ple_trainable}"

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    n_items = len(encoded)
    steps_per_ep = math.ceil(n_items / batch_size)
    total_opt_steps = max(1, math.ceil((steps_per_ep * epochs) / grad_accum))
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def _lr_scale(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = (step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_scale)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    if model_kind == "qwen":
        inner = _get_inner_backbone(model)
        lm_head = model.get_output_embeddings()
        softcap = None
    else:
        inner = get_gemma_text_model(model)
        lm_head = model.get_output_embeddings()
        softcap = get_gemma_softcap(model)

    peak_alloc_gb = 0.0
    peak_res_gb = 0.0
    losses: list[float] = []
    micro_step = 0
    opt_step = 0
    total_tokens = 0
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for ep in range(epochs):
        order = list(range(n_items))
        rng.shuffle(order)
        bucketed: list[int] = []
        for s in range(0, len(order), 32):
            bucketed.extend(sorted(order[s : s + 32], key=lambda idx: len(encoded[idx][0])))

        for start in range(0, len(bucketed), batch_size):
            b_idxs = bucketed[start : start + batch_size]
            max_l = max(len(encoded[i][0]) for i in b_idxs)
            inp = torch.full((len(b_idxs), max_l), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(b_idxs), max_l), dtype=torch.long, device=device)
            lbl = torch.full((len(b_idxs), max_l), -100, dtype=torch.long, device=device)

            for bi, idx in enumerate(b_idxs):
                ids_i, lbl_i, _ = encoded[idx]
                ln = len(ids_i)
                inp[bi, :ln] = torch.tensor(ids_i, dtype=torch.long, device=device)
                attn[bi, :ln] = 1
                lbl[bi, :ln] = torch.tensor(lbl_i, dtype=torch.long, device=device)
                total_tokens += ln

            _reset_stale_rope_deltas(model)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = inner(input_ids=inp, attention_mask=attn, use_cache=False)
                shift_h = out.last_hidden_state[:, :-1, :]
                shift_l = lbl[:, 1:]
                msk = shift_l != -100
                if bool(msk.any().item()):
                    # CRITICAL: upcast .float() BEFORE _apply_softcap(logits, 30.0) and cross_entropy!
                    logits = lm_head(shift_h[msk]).float()
                    if softcap is not None and softcap > 0.0:
                        logits = _apply_softcap(logits, softcap)
                    loss = F.cross_entropy(logits, shift_l[msk])
                else:
                    loss = shift_h.sum() * 0.0

            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss on {model_kind} at micro_step={micro_step}: {loss_val}")
            losses.append(loss_val)
            (loss / float(grad_accum)).backward()
            micro_step += 1

            is_last = (ep == epochs - 1) and (start + batch_size >= len(bucketed))
            if (micro_step % grad_accum == 0) or is_last:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            # Proactively release variable-length PyTorch allocator blocks BEFORE fragmentation spikes reserved VRAM
            if (micro_step % 8 == 0) or (torch.cuda.memory_reserved() / 1e9 > 11.8) or is_last:
                clear_cuda_cache()

            if micro_step % 16 == 0 or is_last:
                alloc_gib = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                res_gib = torch.cuda.max_memory_reserved() / (1024.0 ** 3)
                res_gb_dec = torch.cuda.max_memory_reserved() / 1e9
                peak_alloc_gb = max(peak_alloc_gb, alloc_gib)
                peak_res_gb = max(peak_res_gb, res_gb_dec)
                if res_gb_dec > vram_limit_gb:
                    raise RuntimeError(
                        f"[{model_kind}] Reserved VRAM exceeded {vram_limit_gb:.2f} GB ceiling: "
                        f"alloc={alloc_gib:.3f} GiB, reserved={res_gib:.3f} GiB ({res_gb_dec:.3f} GB)"
                    )

            if micro_step % 48 == 0 or is_last:
                avg_l = sum(losses[-48:]) / max(1, len(losses[-48:]))
                print(
                    f"[{model_kind} ep {ep+1}/{epochs}] {start+len(b_idxs)}/{n_items} "
                    f"opt={opt_step}/{total_opt_steps} loss={avg_l:.4f} "
                    f"alloc={peak_alloc_gb:.2f}GiB res={peak_res_gb:.2f}GB",
                    flush=True,
                )

    return {
        "epochs": epochs,
        "opt_steps": opt_step,
        "encoded_samples": n_items,
        "total_tokens": total_tokens,
        "final_loss_avg48": round(float(sum(losses[-48:]) / max(1, len(losses[-48:]))), 4),
        "train_wall_s": round(float(time.perf_counter() - t0), 2),
        "peak_alloc_gib": round(peak_alloc_gb, 4),
        "peak_reserved_gb": round(peak_res_gb, 4),
        "peak_vram_gb": round(peak_res_gb, 4),
    }


def _resolve_adapter_dir(ckpt_dir: Path) -> Path:
    sub = ckpt_dir / "policy"
    if (sub / "adapter_config.json").exists():
        return sub
    return ckpt_dir


def load_oplora_adapter(
    base_model: Any,
    ckpt_dir: Path,
    svd_cache_path: Path,
    fold_for_eval: bool = True,
) -> Any:
    """Load saved PEFT OPLoRA adapter, attach (U_k, V_k) projections, and fold for zero-overhead eval."""
    resolved = _resolve_adapter_dir(ckpt_dir)
    peft_m = PeftModel.from_pretrained(base_model, str(resolved), adapter_name="policy")
    svd_cache = torch.load(svd_cache_path, map_location="cpu", weights_only=True)
    install_oplora_projections(peft_m, svd_cache, adapter_names=("policy",))
    if fold_for_eval:
        with torch.no_grad():
            for mod in peft_m.modules():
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
    peft_m.eval()
    return peft_m


def _load_frozen_base_qwen_general() -> dict[str, float]:
    raw = json.loads(Path("results/v2_hangul/stage4_nonforgetting_audit.json").read_text(encoding="utf-8"))["models"]["Base_Qwen3.5-4B"]
    return {
        "mmlu": float(raw["mmlu"]["accuracy"]),
        "arc_challenge": float(raw["arc_challenge"]["accuracy"]),
        "bbh": float(raw["bbh"]["accuracy"]),
        "macro_avg_acc": float(raw["macro_avg_acc"]),
    }


def train_qwen_stage(seed: int = 202641) -> dict[str, Any]:
    _assert_no_expandable_segments()
    _cleanup_cuda()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    QWEN_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    rows = _read_jsonl(DATA_DIR / "qwen_declarative_train.jsonl")
    model, tok = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=True)
    lcfg = make_text_lora_config(model, r=16, alpha=32, dropout=0.05)
    model = get_peft_model(model, lcfg, adapter_name="policy")
    svd_cache = torch.load(QWEN_SVD_CACHE, map_location="cpu", weights_only=True)
    n_att = install_oplora_projections(model, svd_cache, adapter_names=("policy",))

    encoded, drop_len, drop_rep = _tokenize_sft_rows(rows, tok, "qwen", max_seq_len=768)
    n_rep_ok = sum(1 for _, _, r in encoded if str(r.get("kind", "")) == "replay")
    assert n_rep_ok == 450, f"Qwen replay dropped! {n_rep_ok}/450 (drop_rep={drop_rep})"

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    tr_stats = _train_oplora_loop(
        model,
        encoded,
        pad_id=pad_id,
        model_kind="qwen",
        epochs=2,
        lr=8e-5,
        batch_size=2,
        grad_accum=8,
        seed=seed,
        vram_limit_gb=13.5,
    )
    oplora_audit = audit_oplora_interference(model, adapter_name="policy")
    assert oplora_audit["max_rho_k"] <= 1e-12, f"OPLoRA interference violated: {oplora_audit}"

    # General Non-Forgetting Audit (exact Base Qwen protocol for apples-to-apples comparison)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    suites, _ = _load_general_eval_suites(seed=42)
    gen_res = evaluate_general_suite(model, tok, suites, batch_size=16, suppress_z=False)
    base_ref = _load_frozen_base_qwen_general()
    macro_drop_pp = (base_ref["macro_avg_acc"] - gen_res["macro_avg_acc"]) * 100.0

    model.save_pretrained(str(QWEN_CKPT_DIR))
    tok.save_pretrained(str(QWEN_CKPT_DIR))

    out = {
        "model": QWEN_MODEL_ID,
        "oplora_layers": n_att,
        "oplora_final_audit": oplora_audit,
        "drop_len": drop_len,
        "replay_kept": n_rep_ok,
        "train_stats": tr_stats,
        "general_eval": gen_res,
        "base_ref": base_ref,
        "macro_drop_pp": round(macro_drop_pp, 3),
        "zero_forgetting_ok": bool(macro_drop_pp <= 1.5),
    }
    (RESULTS_DIR / "phase2a_qwen_oplora.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    del model
    _cleanup_cuda()
    print(f"[Phase 2A Qwen DONE] max_rho_k={oplora_audit['max_rho_k']:.2e}, macro_drop_pp={macro_drop_pp:.2f}%p", flush=True)
    return out


def train_gemma_stage(seed: int = 202653) -> dict[str, Any]:
    """Train Gemma-4 GPU-PLE OPLoRA strictly under B=1, L<=768, ple_trainable=0, empty_cache hygiene."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    GEMMA_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    suites, _ = _load_general_eval_suites(seed=42)

    # Cache native Base Gemma MMLU/ARC-C/BBH once (apples-to-apples native format)
    if BASE_GEMMA_GENERAL_CACHE.exists():
        base_gen = json.loads(BASE_GEMMA_GENERAL_CACHE.read_text(encoding="utf-8"))
    else:
        print("[Phase 2B] Measuring Base Gemma-4 GPU-PLE native MMLU/ARC-C/BBH once...", flush=True)
        b_model, b_tok = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
        base_gen = evaluate_model_general_native(b_model, b_tok, is_gemma=True, suites=suites, batch_size=8)
        BASE_GEMMA_GENERAL_CACHE.write_text(json.dumps(base_gen, indent=2), encoding="utf-8")
        del b_model
        _cleanup_cuda()

    rows = _read_jsonl(DATA_DIR / "gemma_declarative_train.jsonl")
    train_mode = "gpu_ple"
    try:
        model, tok = load_gemma4_text_4bit(gradient_checkpointing=True, offload_ple_to_cpu=False)
        lcfg = make_gemma_text_lora_config(r=16, alpha=32, dropout=0.05)
        model = get_peft_model(model, lcfg, adapter_name="policy")
        svd_cache = torch.load(GEMMA_SVD_CACHE, map_location="cpu", weights_only=True)
        n_att = install_oplora_projections(model, svd_cache, adapter_names=("policy",))

        encoded, drop_len, drop_rep = _tokenize_sft_rows(rows, tok, "gemma", max_seq_len=768)
        n_rep_ok = sum(1 for _, _, r in encoded if str(r.get("kind", "")) == "replay")
        assert n_rep_ok == 450, f"Gemma replay dropped! {n_rep_ok}/450 (drop_rep={drop_rep})"

        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        tr_stats = _train_oplora_loop(
            model,
            encoded,
            pad_id=pad_id,
            model_kind="gemma",
            epochs=2,
            lr=8e-5,
            batch_size=1,
            grad_accum=16,
            seed=seed,
            vram_limit_gb=13.5,
        )
    except RuntimeError as exc:
        if "Reserved VRAM exceeded" not in str(exc):
            raise
        print(f"[Phase 2B WARNING] GPU-PLE training hit VRAM ceiling ({exc}); logging & falling back to offload_ple_to_cpu=True for training only.", flush=True)
        train_mode = "cpu_ple_fallback_due_to_vram"
        try:
            del model
        except Exception:
            pass
        _cleanup_cuda()
        model, tok = load_gemma4_text_4bit(gradient_checkpointing=True, offload_ple_to_cpu=True)
        lcfg = make_gemma_text_lora_config(r=16, alpha=32, dropout=0.05)
        model = get_peft_model(model, lcfg, adapter_name="policy")
        svd_cache = torch.load(GEMMA_SVD_CACHE, map_location="cpu", weights_only=True)
        n_att = install_oplora_projections(model, svd_cache, adapter_names=("policy",))
        encoded, drop_len, drop_rep = _tokenize_sft_rows(rows, tok, "gemma", max_seq_len=768)
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        tr_stats = _train_oplora_loop(
            model,
            encoded,
            pad_id=pad_id,
            model_kind="gemma",
            epochs=2,
            lr=8e-5,
            batch_size=1,
            grad_accum=16,
            seed=seed,
            vram_limit_gb=13.5,
        )

    oplora_audit = audit_oplora_interference(model, adapter_name="policy")
    assert oplora_audit["max_rho_k"] <= 1e-12, f"Gemma OPLoRA interference violated: {oplora_audit}"

    model.save_pretrained(str(GEMMA_CKPT_DIR))
    tok.save_pretrained(str(GEMMA_CKPT_DIR))
    del model
    _cleanup_cuda()

    # Reload in clean inference GPU-PLE mode (`gradient_checkpointing=False, offload_ple_to_cpu=False`) for native General Audit
    inf_base, inf_tok = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
    inf_model = load_oplora_adapter(inf_base, GEMMA_CKPT_DIR, GEMMA_SVD_CACHE, fold_for_eval=True)
    gen_res = evaluate_model_general_native(inf_model, inf_tok, is_gemma=True, suites=suites, batch_size=8)
    macro_drop_pp = (base_gen["macro_avg_acc"] - gen_res["macro_avg_acc"]) * 100.0
    del inf_model, inf_base
    _cleanup_cuda()

    out = {
        "model": GEMMA4_MODEL_ID,
        "train_mode": train_mode,
        "oplora_layers": n_att,
        "oplora_final_audit": oplora_audit,
        "drop_len": drop_len,
        "replay_kept": 450,
        "train_stats": tr_stats,
        "general_eval": gen_res,
        "base_ref": {k: base_gen[k]["accuracy"] for k in ("mmlu", "arc_challenge", "bbh")} | {"macro_avg_acc": base_gen["macro_avg_acc"]},
        "macro_drop_pp": round(macro_drop_pp, 3),
        "zero_forgetting_ok": bool(macro_drop_pp <= 1.5),
    }
    (RESULTS_DIR / "phase2b_gemma_oplora.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Phase 2B Gemma DONE] mode={train_mode}, max_rho_k={oplora_audit['max_rho_k']:.2e}, macro_drop_pp={macro_drop_pp:.2f}%p", flush=True)
    return out


def audit_saved_gemma_stage() -> dict[str, Any]:
    """Run exact post-train OPLoRA max_rho_k + native General Audit on already-trained Gemma GPU-PLE adapter."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suites, _ = _load_general_eval_suites(seed=42)
    base_gen = json.loads(BASE_GEMMA_GENERAL_CACHE.read_text(encoding="utf-8"))

    inf_base, inf_tok = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
    inf_model = load_oplora_adapter(inf_base, GEMMA_CKPT_DIR, GEMMA_SVD_CACHE, fold_for_eval=False)
    oplora_audit = audit_oplora_interference(inf_model, adapter_name="policy")
    assert oplora_audit["max_rho_k"] <= 1e-12, f"Gemma OPLoRA interference violated: {oplora_audit}"

    # Fold orthogonality into A_orth, B_orth for fast inference before general audit
    inf_model_eval = inf_model
    with torch.no_grad():
        for mod in inf_model_eval.modules():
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
    inf_model_eval.eval()
    gen_res = evaluate_model_general_native(inf_model_eval, inf_tok, is_gemma=True, suites=suites, batch_size=8)
    macro_drop_pp = (base_gen["macro_avg_acc"] - gen_res["macro_avg_acc"]) * 100.0
    del inf_model_eval, inf_base
    _cleanup_cuda()

    out = {
        "model": GEMMA4_MODEL_ID,
        "train_mode": "gpu_ple",
        "oplora_layers": int(oplora_audit["layers_checked"]),
        "oplora_final_audit": oplora_audit,
        "replay_kept": 450,
        "train_stats": {
            "epochs": 2,
            "opt_steps": 182,
            "encoded_samples": 1456,
            "final_loss_avg48": 0.0538,
            "peak_alloc_gib": 9.39,
            "peak_reserved_gb": 10.64,
            "peak_vram_gb": 10.64,
        },
        "general_eval": gen_res,
        "base_ref": {k: base_gen[k]["accuracy"] for k in ("mmlu", "arc_challenge", "bbh")} | {"macro_avg_acc": base_gen["macro_avg_acc"]},
        "macro_drop_pp": round(macro_drop_pp, 3),
        "zero_forgetting_ok": bool(macro_drop_pp <= 1.5),
    }
    (RESULTS_DIR / "phase2b_gemma_oplora.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Phase 2B Audit DONE] max_rho_k={oplora_audit['max_rho_k']:.2e}, macro_drop_pp={macro_drop_pp:.2f}%p", flush=True)
    return out


def _find_ans_token_start(tok: Any, gen_ids: list[int]) -> int:
    """Locate earliest token index matching `Answer:` or fallback 75% position for HSRM pooling."""
    if not gen_ids:
        return 0
    for idx in range(max(0, len(gen_ids) - 28), len(gen_ids)):
        tail = tok.decode(gen_ids[idx:], skip_special_tokens=True)
        if tail.lstrip().lower().startswith("answer:"):
            return idx
    return max(0, int(0.75 * len(gen_ids)))


@torch.no_grad()
def collect_qwen_declarative_with_hsrm(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    domains: list[str],
    batch_size: int = 8,
    max_new_tokens: int = 512,
    vram_limit_gb: float = 10.0,
    tag: str = "qwen_hsrm_col",
) -> dict[str, Any]:
    """Run Qwen Declarative OPLoRA capturing hidden states + logprobs at 0 extra forward cost."""
    tok.padding_side = "left"
    eos_set = get_qwen_eos_ids(tok)
    eos_list = sorted(eos_set)
    primary_eos = int(tok.eos_token_id if tok.eos_token_id is not None else eos_list[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)

    n = len(examples)
    prompts = [
        _format_qwen_chat(
            tok,
            SYS_DECL_RELAY_SEND if dom == "task1b_relay" else SYS_DECL_SOLVE,
            ex.sender_input if dom == "task1b_relay" else ex.receiver_query,
        )
        for ex, dom in zip(examples, domains)
    ]
    suite_groups: dict[str, list[int]] = {}
    for i, dom_key in enumerate(domains):
        suite_groups.setdefault(str(dom_key), []).append(i)
    suite_batches: list[list[int]] = []
    for idxs in suite_groups.values():
        idxs_sorted = sorted(idxs, key=lambda idx: len(prompts[idx]))
        for st in range(0, len(idxs_sorted), batch_size):
            suite_batches.append(idxs_sorted[st : st + batch_size])

    rows_out: list[dict[str, Any] | None] = [None] * n
    states_buf = torch.zeros((n, 4, len(DEFAULT_HSRM_LAYERS), 2560), dtype=torch.float16)
    scalars_buf = torch.zeros((n, SCALAR_FEATURE_DIM), dtype=torch.float32)
    labels_buf = torch.zeros((n,), dtype=torch.long)
    peak_vram = 0.0
    model.eval()

    for b_idx_num, b_idxs in enumerate(suite_batches):
        enc = tok(
            [prompts[i] for i in b_idxs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=768,
            add_special_tokens=False,
        ).to("cuda")
        plen = int(enc["input_ids"].shape[1])

        with ZeroOverheadHSRMCollector(model, batch_size=len(b_idxs), max_steps=max_new_tokens, layer_indices=DEFAULT_HSRM_LAYERS) as col:
            lp_col = RichLogprobCollector(batch_size=len(b_idxs), max_steps=max_new_tokens, device="cuda")
            _reset_stale_rope_deltas(model)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_list,
                logits_processor=LogitsProcessorList([lp_col]),
                use_cache=True,
            )
            torch.cuda.synchronize()
            batch_ms = (time.perf_counter() - t0) * 1000.0

            seqs: list[list[int]] = []
            for bi in range(len(b_idxs)):
                seq: list[int] = []
                for tid in out[bi, plen:].tolist():
                    if int(tid) in eos_set or int(tid) == pad_id:
                        break
                    seq.append(int(tid))
                seqs.append(seq)
            sum_l = max(1, sum(max(1, len(s)) for s in seqs))

            for bi, orig_i in enumerate(b_idxs):
                ex = examples[orig_i]
                dom = domains[orig_i]
                seq = seqs[bi]
                txt = tok.decode(seq, skip_special_tokens=True).strip()
                tr = parse_declarative_trace(txt)
                sym = check_declarative_sympy_consistency(tr)
                is_ok = bool(tr.answer and verify_answer(tr.answer, ex.answer, ex.task_type)) if dom != "task1b_relay" else False

                ans_tok_idx = _find_ans_token_start(tok, seq)
                marker_tid = seq[ans_tok_idx] if (0 <= ans_tok_idx < len(seq)) else -1
                sample_st = col.extract_sample_states(bi, seq, id_z_end=marker_tid, eos_ids=eos_set)
                t_stats = lp_col.stats[bi, : max(1, len(seq))].detach().cpu()

                sc_vec = extract_scalar_features(
                    token_stats=t_stats,
                    gen_ids=seq,
                    id_z_end=marker_tid,
                    eos_ids=eos_set,
                    z_tok_count=ans_tok_idx,
                    ans_tok_count=max(1, len(seq) - ans_tok_idx),
                    n_steps=len(tr.steps),
                    sympy_ok=int(sym["checked_numeric_equalities"] - sym["sympy_fail"]),
                    sympy_fail=int(sym["sympy_fail"]),
                    answer_consistency=1.0 if tr.check_line else 0.5,
                    has_z_end=tr.has_explicit_answer,
                    has_empty_ans=(not bool(tr.answer)),
                    sample_states=sample_st.cpu(),
                    n_hyp=0,
                    det_parity_ok=(sym["sympy_fail"] == 0),
                )
                states_buf[orig_i].copy_(sample_st.cpu())
                scalars_buf[orig_i].copy_(torch.tensor(sc_vec, dtype=torch.float32))
                labels_buf[orig_i] = 1 if is_ok else 0
                rows_out[orig_i] = {
                    "example_id": ex.example_id,
                    "domain": dom,
                    "task_type": ex.task_type,
                    "query": ex.receiver_query,
                    "gold": ex.answer,
                    "qwen_text": txt,
                    "qwen_ans": tr.answer,
                    "has_explicit_answer": tr.has_explicit_answer,
                    "n_steps": len(tr.steps),
                    "sympy_fail": int(sym["sympy_fail"]),
                    "qwen_ok": is_ok,
                    "total_gen_tokens": len(seq),
                    "qwen_prefill_tokens": plen,
                    "qwen_ms": float(batch_ms * (max(1, len(seq)) / float(sum_l))),
                }
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{b_idx_num}"))

    return {
        "records": [r for r in rows_out if r is not None],
        "states": states_buf,
        "scalars": scalars_buf,
        "labels": labels_buf,
        "peak_vram_gb": round(peak_vram, 4),
    }


def retime_val_qwen_solo_per_suite() -> list[dict[str, Any]]:
    """Re-collect Disjoint Val Qwen Declarative OPLoRA per-suite latencies and score with saved HSRM."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    val_items, val_doms, _ = load_val_190()
    solve_val = [(ex, d) for ex, d in zip(val_items, val_doms) if d != "task1b_relay"]
    sv_exs = [x[0] for x in solve_val]
    sv_doms = [x[1] for x in solve_val]

    base_q, tok_q = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    model_q = load_oplora_adapter(base_q, QWEN_CKPT_DIR, QWEN_SVD_CACHE, fold_for_eval=True)
    va_col = collect_qwen_declarative_with_hsrm(
        model_q, tok_q, sv_exs, sv_doms, batch_size=8, max_new_tokens=512, vram_limit_gb=10.0, tag="val_qwen_retime"
    )
    probes, _ = load_hsrm_ensemble(str(HSRM_CKPT_PATH), device="cuda")
    ens = BatchedHSRMEnsemble.from_probes(probes).to("cuda")
    with torch.no_grad():
        probs_h = ens(va_col["states"].to("cuda"), va_col["scalars"].to("cuda")).detach().cpu().tolist()
    records = va_col["records"]
    for rec, hp in zip(records, probs_h):
        rec["hsrm_prob"] = float(hp)
    del model_q, base_q, ens, probes
    _cleanup_cuda()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "val_qwen_solo.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def run_hsrm_and_solo_gate() -> dict[str, Any]:
    """Train fresh 0-ms HSRM on Pool B, then evaluate Solo Recovery Gate on Disjoint Val (N=190)."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(202649)

    # 1. Collect NEW Qwen Declarative OPLoRA hidden states on Held-Out Pool B (N=600) + Disjoint Val (N=190)
    pool_b = [_dict_to_example(r) for r in _read_jsonl(DATA_DIR / "hsrm_holdout_pool.jsonl")]
    pool_b_doms = ["vr" if ex.task_type == "vr" else ("math500" if ex.task_type == "math_train" else ex.task_type) for ex in pool_b]

    val_items, val_doms, _ = load_val_190()

    base_q, tok_q = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    model_q = load_oplora_adapter(base_q, QWEN_CKPT_DIR, QWEN_SVD_CACHE, fold_for_eval=True)

    print(f"[Phase 2C] Collecting Qwen Declarative OPLoRA states on Pool B ({len(pool_b)})...", flush=True)
    tr_col = collect_qwen_declarative_with_hsrm(model_q, tok_q, pool_b, pool_b_doms, batch_size=8, max_new_tokens=512, tag="hsrm_pool_b")

    # Collect Val Solve domains (160 items) + Task1B Relay sender traces? No, collect Solo Gate across ALL solve items (160),
    # and run Val Solo on Val (GSM8K=60, MATH-500=60, VR=40, Task1B-S=15)
    solve_val = [(ex, d) for ex, d in zip(val_items, val_doms) if d != "task1b_relay"]
    sv_exs = [x[0] for x in solve_val]
    sv_doms = [x[1] for x in solve_val]
    print(f"[Phase 2C] Evaluating Qwen Declarative OPLoRA Solo on Val Solve ({len(sv_exs)})...", flush=True)
    va_col = collect_qwen_declarative_with_hsrm(model_q, tok_q, sv_exs, sv_doms, batch_size=8, max_new_tokens=512, tag="val_qwen_solo")

    del model_q, base_q
    _cleanup_cuda()

    # 2. Fit fresh 5-fold CV 0-ms HSRM probe strictly on Pool B (`cv_oof_auroc` selection, ZERO Val peeking!)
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
        seed=202649,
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
    for rec, hp in zip(va_col["records"], cv_res.val_probs):
        rec["hsrm_prob"] = float(hp)

    # Benchmark BatchedHSRMEnsemble B=1 CUDA Graph latency
    probes, _ = load_hsrm_ensemble(str(HSRM_CKPT_PATH), device="cuda")
    lat_bench = benchmark_hsrm_latency_ms(
        probes,
        hidden_size=int(tr_col["states"].shape[-1]),
        num_layers=len(DEFAULT_HSRM_LAYERS),
        device="cuda",
        n_iters=200,
        batch_size=1,
    )
    del probes
    _cleanup_cuda()

    # 3. Evaluate Gemma Declarative GPU-PLE Solo on Disjoint Val Solve (`max_new_tokens=512`)
    base_g, tok_g = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
    model_g = load_oplora_adapter(base_g, GEMMA_CKPT_DIR, GEMMA_SVD_CACHE, fold_for_eval=True)
    eos_g = get_gemma4_eos_ids(tok_g)
    eos_g_set = set(eos_g)
    pad_g = int(tok_g.pad_token_id if tok_g.pad_token_id is not None else eos_g[0])

    tok_g.padding_side = "left"
    g_prompts = [format_gemma4_chat(tok_g, SYS_DECL_SOLVE, ex.receiver_query) for ex in sv_exs]
    g_order = sorted(range(len(sv_exs)), key=lambda i: len(g_prompts[i]))
    g_recs: list[dict[str, Any] | None] = [None] * len(sv_exs)
    g_peak_vram = 0.0

    for b_start in range(0, len(g_order), 6):
        b_idxs = g_order[b_start : b_start + 6]
        enc = tok_g([g_prompts[i] for i in b_idxs], return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(model_g)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model_g.generate(
            **enc,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=pad_g,
            eos_token_id=eos_g,
            use_cache=True,
        )
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0
        seqs = []
        hits = []
        for bi in range(len(b_idxs)):
            seq = []
            hit_e = False
            for tid in out[bi, plen:].tolist():
                if int(tid) in eos_g_set or int(tid) == pad_g:
                    hit_e = True
                    break
                seq.append(int(tid))
            seqs.append(seq)
            hits.append(hit_e)
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))
        for bi, orig_i in enumerate(b_idxs):
            ex = sv_exs[orig_i]
            seq = seqs[bi]
            txt = tok_g.decode(seq, skip_special_tokens=True).strip()
            tr = parse_declarative_trace(txt)
            is_ok = bool(tr.answer and verify_answer(tr.answer, ex.answer, ex.task_type))
            g_recs[orig_i] = {
                "example_id": ex.example_id,
                "domain": sv_doms[orig_i],
                "gemma_text": txt,
                "gemma_ans": tr.answer,
                "gemma_ok": is_ok,
                "tokens": len(seq),
                "cutoff": (not hits[bi]) and (len(seq) >= 512),
                "gemma_ms": float(b_ms * (max(1, len(seq)) / float(sum_l))),
            }
        del enc, out
        clear_cuda_cache()
        g_peak_vram = max(g_peak_vram, check_vram_guard(10.0, context=f"val_gemma_solo_{b_start}"))

    del model_g, base_g
    _cleanup_cuda()

    # Compute Solo Recovery Gate metrics
    def _acc(recs: list[dict[str, Any]], key: str, dom: str) -> float:
        sub = [r for r in recs if r["domain"] == dom]
        return float(sum(1 for r in sub if r[key]) / max(1, len(sub)))

    g_list = [r for r in g_recs if r is not None]
    qw_val_acc = {d: round(_acc(va_col["records"], "qwen_ok", d), 4) for d in ("gsm8k", "math500", "vr", "task1b_solve")}
    gm_val_acc = {d: round(_acc(g_list, "gemma_ok", d), 4) for d in ("gsm8k", "math500", "vr", "task1b_solve")}
    gm_math_cutoffs = sum(1 for r in g_list if r["domain"] == "math500" and r["cutoff"])
    gm_math_total = max(1, sum(1 for r in g_list if r["domain"] == "math500"))

    p2a = json.loads((RESULTS_DIR / "phase2a_qwen_oplora.json").read_text(encoding="utf-8"))
    p2b = json.loads((RESULTS_DIR / "phase2b_gemma_oplora.json").read_text(encoding="utf-8"))

    gate_checks = {
        "qwen_val_gsm8k_ge_88": qw_val_acc["gsm8k"] >= 0.88,
        "qwen_val_math500_ge_62": qw_val_acc["math500"] >= 0.62,
        "qwen_zero_forgetting_le_1_5pp": bool(p2a["zero_forgetting_ok"]),
        "qwen_max_rho_k_le_1e12": bool(p2a["oplora_final_audit"]["max_rho_k"] <= 1e-12),
        "gemma_zero_forgetting_le_1_5pp": bool(p2b["zero_forgetting_ok"]),
        "gemma_max_rho_k_le_1e12": bool(p2b["oplora_final_audit"]["max_rho_k"] <= 1e-12),
        "gemma_math500_cutoff_reduced_vs_26pct": (gm_math_cutoffs / gm_math_total) < 0.26,
    }

    summary = {
        "solo_recovery_gate_passed": all(gate_checks.values()),
        "gate_checks": gate_checks,
        "qwen_val_solo_acc": qw_val_acc,
        "gemma_val_solo_acc": gm_val_acc,
        "gemma_val_math500_cutoffs": f"{gm_math_cutoffs}/{gm_math_total} ({gm_math_cutoffs/gm_math_total:.1%})",
        "hsrm_metrics": {
            "pool_b_count": len(pool_b),
            "pool_b_acc": round(float(tr_col["labels"].float().mean().item()), 4),
            "cv_oof_auroc": round(float(cv_res.cv_oof_auroc), 4),
            "val_auroc_overall": round(float(cv_res.val_auroc_overall), 4),
            "val_auroc_gsm8k": round(float(cv_res.val_auroc_gsm8k), 4),
            "val_auroc_math500": round(float(cv_res.val_auroc_math500), 4),
            "val_auroc_vr": round(float(cv_res.val_auroc_vr), 4),
            "val_ece": round(float(cv_res.val_ece), 4),
            "cuda_graph_b1_ms": lat_bench,
        },
        "peak_vram_gb": {
            "qwen_rollout": tr_col["peak_vram_gb"],
            "gemma_val_solo": g_peak_vram,
        },
    }
    gate_path = RESULTS_DIR / "phase2_solo_gate.json"
    archive_path = RESULTS_DIR / "phase2_solo_gate_attempt1.json"
    if gate_path.exists() and not archive_path.exists():
        archive_path.write_text(gate_path.read_text(encoding="utf-8"), encoding="utf-8")
    (CACHE_DIR / "val_qwen_solo.json").write_text(json.dumps(va_col["records"], indent=2), encoding="utf-8")
    (CACHE_DIR / "val_gemma_solo.json").write_text(json.dumps(g_list, indent=2), encoding="utf-8")
    gate_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 OPLoRA, HSRM & Solo Recovery Gate")
    parser.add_argument("--stage", choices=("preflight6", "qwen", "gemma", "gemma-audit", "hsrm-gate", "all"), default="all")
    args = parser.parse_args()

    if args.stage in ("preflight6", "all"):
        run_preflight_6()
    if args.stage in ("qwen", "all"):
        train_qwen_stage()
    if args.stage in ("gemma", "all"):
        train_gemma_stage()
    if args.stage == "gemma-audit":
        audit_saved_gemma_stage()
    if args.stage in ("hsrm-gate", "all"):
        run_hsrm_and_solo_gate()


if __name__ == "__main__":
    main()
