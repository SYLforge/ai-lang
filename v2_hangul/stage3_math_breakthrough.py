"""Stage 3: Breaking the Single-Pass Math Reasoning Ceiling with AI-Lang 3.0.

Combines 4 mathematical & architectural breakthroughs on Qwen/Qwen3.5-4B:
  A. OPLoRA (Orthogonal Subspace Projected LoRA, k=16 CPU SVD) protecting pre-trained EN-1024 circuits.
  B. Factorized Compositional Hangul Jamo (Op(16) x Role(8) = 24 dense atoms, >= 50% utilization)
     + consistent single-manifold / damped fixed-point refinement (FPRM, zero token-level drift).
  C. OPSD (On-Policy Reverse-KL Self-Distillation) with M=50 periodic teacher adapter sync + FP32 LM Head.
  D. EP-GRPO + CISPO + Deterministic SymPy NS-PRM intermediate equation verification.

Usage:
    python -u -m v2_hangul.stage3_math_breakthrough \
        --output results/v2_hangul/stage3_math_breakthrough.json \
        --svd-cache v2_hangul/cache/oplora_uv_k16.pt \
        --comp-cache v2_hangul/cache/s3_teacher_compressed.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from peft import get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import LogitsProcessorList

from ai_lang.models import (
    get_text_hidden_size,
    load_causal_lm,
    make_text_lora_config,
)
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_hangul.data import (
    CommExample,
    DualTrackStep,
    _problem_sha256,
    build_synthetic_symbolic_math_dataset,
    build_task1b_solve_dataset,
    build_verifiable_reasoning_dataset,
    extract_cot_steps_and_pivots,
    get_frozen_eval_suites,
    load_gsm8k_subset,
    load_math_train_deduped,
    verify_answer,
)
from v2_hangul.dual_track import (
    ID_REG,
    ID_Z_END,
    ID_Z_START,
    DualTrackEmbedWrapper,
    DualTrackLMHeadWrapper,
    _get_inner_backbone,
    compute_sparse_causal_loss,
    install_dual_track_overlay,
    intervene_z_tokens,
    split_generated_z_and_answer,
)
from v2_hangul.metrics import (
    compute_efficiency_metrics,
    estimate_train_tflops,
    run_four_way_causal_audit,
)
from v2_hangul.stage3_compositional_jamo import (
    COMP_ATOM_COUNT,
    CompositionalJamoCompressor,
    CompositionalSelectiveRepetitionProcessor,
    bits_for_compositional_dual_track,
    compute_compositional_vocab_audit,
    extract_compositional_atoms_and_syllables,
)
from v2_hangul.stage3_expand_cache import _example_problem_sha256, build_or_load_s3_compressed_cache
from v2_hangul.stage3_fprm import FPRMDampedRefiner, attach_fprm_hook, fprm_config
from v2_hangul.stage3_oplora import (
    audit_oplora_interference,
    extract_oplora_svd_cache,
    folded_oplora_eval,
    install_oplora_projections,
)
from v2_hangul.stage3_rl_losses import (
    compute_chunked_fp32_logprobs_and_entropy,
    compute_chunked_fp32_reverse_kl_and_ce,
    compute_ep_grpo_cispo_loss,
    extract_generated_hidden,
)
from v2_hangul.stage3_sympy_prm import verify_reg_equations_sympy

_SYS_S3 = (
    "Think using AI-Lang 3.0 (<Z_START> Compositional Op+Role Jamo + <REG> exact algebraic steps <Z_END>), "
    "then output 'Answer: <final>'."
)


def _format_chat(tok: Any, sys_msg: str, user_msg: str) -> str:
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _format_teacher_prompt(ex: CommExample, c_teacher: str) -> str:
    return f"[Reference Solution]\n{c_teacher.strip()}\n\n{ex.receiver_query}"


def _build_pass1_step_hiddens(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    device: torch.device,
    step_map: dict[str, list[DualTrackStep]] | None = None,
) -> tuple[list[list[DualTrackStep]], list[torch.Tensor], int]:
    steps_per_ex = [
        (
            step_map[ex.example_id]
            if (step_map is not None and step_map.get(ex.example_id))
            else extract_cot_steps_and_pivots(ex, include_check_step=False)
        )
        for ex in examples
    ]
    ids_batch: list[list[int]] = []
    pos_per_ex: list[list[int]] = []
    tot_tokens = 0

    for ex, steps in zip(examples, steps_per_ex):
        cur_ids = tok.encode(_format_chat(tok, _SYS_S3, ex.receiver_query), add_special_tokens=False)[:384]
        step_positions: list[int] = []
        for st in steps:
            seg_ids = tok.encode(f" {st.concept_text}", add_special_tokens=False)[:28]
            if not seg_ids:
                seg_ids = [tok.eos_token_id]
            cur_ids.extend(seg_ids)
            step_positions.append(len(cur_ids) - 1)
        ids_batch.append(cur_ids)
        pos_per_ex.append(step_positions)
        tot_tokens += len(cur_ids)

    max_l = max(len(x) for x in ids_batch)
    inp = torch.full((len(examples), max_l), tok.pad_token_id, dtype=torch.long, device=device)
    msk = torch.zeros((len(examples), max_l), dtype=torch.long, device=device)
    for bi, seq in enumerate(ids_batch):
        inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        msk[bi, : len(seq)] = 1

    with torch.no_grad():
        _reset_stale_rope_deltas(model)
        inner = _get_inner_backbone(model)
        out = inner(input_ids=inp, attention_mask=msk, use_cache=False)
        last_h = out.last_hidden_state

    h_list = [
        last_h[bi, torch.tensor(pos_l, dtype=torch.long, device=device), :].detach()
        for bi, pos_l in enumerate(pos_per_ex)
    ]
    return steps_per_ex, h_list, tot_tokens


def _snapshot_policy_to_cpu(
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
) -> dict[str, Any]:
    lora_cpu = {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if ".policy." in n and "lora_" in n
    }
    return {
        "lora": lora_cpu,
        "jamo_embed": emb_wrap.jamo_embed.weight.detach().cpu().clone(),
        "jamo_head": head_wrap.jamo_head.weight.detach().cpu().clone(),
    }


def _sync_cpu_snapshot_to_adapter(
    model: Any,
    snap: dict[str, Any],
    target_adapter: str = "teacher",
    requires_grad: bool = False,
) -> None:
    lora_cpu: dict[str, torch.Tensor] = snap["lora"]
    for n, p in model.named_parameters():
        marker = f".{target_adapter}."
        if marker in n:
            pol_n = n.replace(marker, ".policy.")
            if pol_n in lora_cpu:
                p.data.copy_(lora_cpu[pol_n].to(device=p.device, dtype=p.dtype))
            p.requires_grad_(requires_grad)


def _count_phase3a_tokens(
    tok: Any,
    sft_pool: list[CommExample],
    step_map: dict[str, list[DualTrackStep]],
    teacher_text_map: dict[str, str],
    sft_epochs: int,
    seed: int,
) -> int:
    """Recompute exact Phase 3A SFT token budget deterministically on CPU."""
    rng_priv = random.Random(seed + 7)
    single_epoch_tot = 0
    for ex in sft_pool:
        steps = step_map.get(ex.example_id) or extract_cot_steps_and_pivots(ex, include_check_step=False)
        x_ids = tok.encode(_format_chat(tok, _SYS_S3, ex.receiver_query), add_special_tokens=False)[:384]
        p1_len = len(x_ids)
        z_len = 2  # ID_Z_START, ID_Z_END
        for st in steps:
            seg = tok.encode(f" {st.concept_text}", add_special_tokens=False)[:28]
            p1_len += len(seg) if seg else 1
            z_len += 2
            if st.exact_pivot.strip():
                piv = tok.encode(f" {st.exact_pivot.strip()}", add_special_tokens=False)[:36]
                if piv:
                    z_len += 1 + len(piv)
        y_len = len(tok.encode(f"Answer: {ex.answer}{tok.eos_token}", add_special_tokens=False))
        single_epoch_tot += p1_len + (len(x_ids) + z_len + y_len)
    tot = 0
    for _ep in range(sft_epochs):
        # Match per-epoch Pass 3 privileged conditioning draw count
        priv_extra = 0
        for ex in sft_pool:
            if rng_priv.random() < 0.25 and ex.example_id in teacher_text_map:
                p3_len = len(
                    tok.encode(
                        _format_chat(tok, _SYS_S3, _format_teacher_prompt(ex, teacher_text_map[ex.example_id])),
                        add_special_tokens=False,
                    )[:512]
                )
            else:
                p3_len = len(tok.encode(_format_chat(tok, _SYS_S3, ex.receiver_query), add_special_tokens=False)[:384])
            steps = step_map.get(ex.example_id) or extract_cot_steps_and_pivots(ex, include_check_step=False)
            z_len = 2
            for st in steps:
                z_len += 2
                if st.exact_pivot.strip():
                    piv = tok.encode(f" {st.exact_pivot.strip()}", add_special_tokens=False)[:36]
                    if piv:
                        z_len += 1 + len(piv)
            y_len = len(tok.encode(f"Answer: {ex.answer}{tok.eos_token}", add_special_tokens=False))
            priv_extra += p3_len + z_len + y_len
        tot += single_epoch_tot + priv_extra
    return tot


def _load_stage3_ckpt(
    ckpt_dir: Path,
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    compressor: CompositionalJamoCompressor,
    fprm_block: FPRMDampedRefiner,
    device: torch.device,
) -> dict[str, Any]:
    adapter_file = ckpt_dir / "lora" / "policy" / "adapter_model.safetensors"
    if not adapter_file.exists():
        adapter_file = ckpt_dir / "lora" / "adapter_model.safetensors"
    state_files = sorted(ckpt_dir.glob("stage3_*.pt"))
    if not adapter_file.exists() or not state_files:
        raise FileNotFoundError(f"Incomplete Stage 3 checkpoint in {ckpt_dir}")
    adapter_sd = load_file(str(adapter_file), device="cpu")
    load_res = set_peft_model_state_dict(model, adapter_sd, adapter_name="policy")
    assert not load_res.unexpected_keys, f"Unexpected keys loading {adapter_file}: {load_res.unexpected_keys[:5]}"
    missing_lora = [k for k in load_res.missing_keys if "lora_" in k and ".policy." in k]
    assert not missing_lora, f"Missing policy LoRA keys loading {adapter_file}: {missing_lora[:5]}"
    extra = torch.load(state_files[0], map_location=device, weights_only=False)
    emb_wrap.jamo_embed.load_state_dict(extra["jamo_embed"])
    head_wrap.jamo_head.load_state_dict(extra["jamo_head"])
    compressor.load_state_dict(extra["compressor"])
    fprm_block.load_state_dict(extra["fprm"])
    return extra


@torch.no_grad()
def eval_stage3_domain(
    model: Any,
    tok: Any,
    compressor: CompositionalJamoCompressor,
    fprm_block: FPRMDampedRefiner,
    examples: list[CommExample],
    k_steps: int,
    train_tflops: float,
    step_map: dict[str, list[DualTrackStep]] | None = None,
    pat_acc: float | None = None,
    run_causal_audit: bool = True,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate Stage 3 AI-Lang 3.0 single-pass inference + 4-way causal & compositional audits.

    Uses `folded_oplora_eval` + temporary BF16 LM head cast for apples-to-apples speed parity
    with Stage 0/2/2.5 baselines while keeping FP32 head intact during RL/OPSD training.
    """
    model.eval()
    compressor.eval()
    fprm_block.eval()
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    out_head = model.get_output_embeddings()
    saved_head_dtypes: tuple[torch.dtype, torch.dtype] | None = None
    if isinstance(out_head, DualTrackLMHeadWrapper):
        saved_head_dtypes = (out_head.base_head.weight.dtype, out_head.jamo_head.weight.dtype)
        if saved_head_dtypes[0] != torch.bfloat16:
            out_head.base_head.to(dtype=torch.bfloat16)
        if saved_head_dtypes[1] != torch.bfloat16:
            out_head.jamo_head.to(dtype=torch.bfloat16)

    correct_flags: list[bool] = []
    tok_counts: list[int] = []
    bits_list: list[float] = []
    lats: list[float] = []
    z_blocks: list[list[int]] = []
    all_atoms: list[int] = []
    all_syllables: list[int] = []
    sym_eq_tot = 0
    sym_ok_tot = 0

    try:
        with folded_oplora_eval(model, "policy"):
            with fprm_config(fprm_block, k_steps=k_steps, active=(k_steps > 0)):
                for start in range(0, len(examples), batch_size):
                    batch = examples[start : start + batch_size]
                    prompts = [_format_chat(tok, _SYS_S3, ex.receiver_query) for ex in batch]
                    enc = tok(
                        prompts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=448,
                        add_special_tokens=False,
                    ).to(device)
                    plen = enc["input_ids"].shape[1]
                    lp = LogitsProcessorList(
                        [CompositionalSelectiveRepetitionProcessor(prompt_len=plen, jamo_penalty=1.05, max_reg_tokens=36)]
                    )
                    _reset_stale_rope_deltas(model)
                    t0 = time.perf_counter()
                    gen = model.generate(
                        **enc,
                        max_new_tokens=224,
                        do_sample=False,
                        repetition_penalty=1.0,
                        logits_processor=lp,
                        pad_token_id=pad_id,
                        eos_token_id=tok.eos_token_id,
                    )
                    torch.cuda.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

                    for ex, seq in zip(batch, gen):
                        out_ids = []
                        for tid in seq[plen:].tolist():
                            if tid in (pad_id, tok.eos_token_id):
                                break
                            out_ids.append(int(tid))
                        z_ids, _, ans_txt = split_generated_z_and_answer(out_ids, tok)
                        atoms, syls = extract_compositional_atoms_and_syllables(z_ids)
                        z_blocks.append(z_ids if z_ids else [ID_Z_START, ID_Z_END])
                        all_atoms.extend(atoms)
                        all_syllables.extend(syls)
                        correct_flags.append(verify_answer(ans_txt, ex.answer, ex.task_type))
                        tok_counts.append(len(out_ids))
                        bits_list.append(bits_for_compositional_dual_track(out_ids, tok))
                        lats.append(dt_ms)
                        s_res = verify_reg_equations_sympy(z_ids, tok, timeout_s=0.10)
                        sym_eq_tot += s_res.n_eq
                        sym_ok_tot += s_res.n_ok

            lat_chunks: list[torch.Tensor] = []
            with fprm_config(fprm_block, k_steps=k_steps, active=(k_steps > 0)):
                for start in range(0, min(len(examples), 48), 8):
                    sub = examples[start : start + 8]
                    _, h_list, _ = _build_pass1_step_hiddens(model, tok, sub, device, step_map=step_map)
                    flat_h = torch.cat(h_list, dim=0)
                    lat_chunks.append(compressor.proj(flat_h.float()).detach().cpu())
            hidden_vecs = torch.cat(lat_chunks, dim=0) if lat_chunks else None

            audit_dict: dict[str, Any] | None = None
            if run_causal_audit:
                @torch.no_grad()
                def _audit_fn(mode: str) -> float:
                    if mode == "clean":
                        return float(sum(correct_flags)) / float(max(1, len(examples)))
                    mod_z = intervene_z_tokens(z_blocks, mode, seed=42)  # type: ignore[arg-type]
                    ok = 0
                    with fprm_config(fprm_block, k_steps=k_steps, active=(k_steps > 0)):
                        for start in range(0, len(examples), 8):
                            batch = examples[start : start + 8]
                            b_z = mod_z[start : start + 8]
                            seq_ids = [
                                tok.encode(_format_chat(tok, _SYS_S3, ex.receiver_query), add_special_tokens=False) + z
                                for ex, z in zip(batch, b_z)
                            ]
                            max_l = max(len(x) for x in seq_ids)
                            inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
                            msk = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
                            for bi, s in enumerate(seq_ids):
                                inp[bi, -len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                                msk[bi, -len(s) :] = 1
                            _reset_stale_rope_deltas(model)
                            gen_kw: dict[str, Any] = {
                                "input_ids": inp,
                                "attention_mask": msk,
                                "max_new_tokens": 36,
                                "do_sample": False,
                                "repetition_penalty": 1.0,
                                "pad_token_id": pad_id,
                                "eos_token_id": tok.eos_token_id,
                            }
                            if mode == "ablation":
                                gen_kw["suppress_tokens"] = list(range(ID_Z_START, ID_Z_START + 4 + COMP_ATOM_COUNT))
                            rgen = model.generate(**gen_kw)
                            for ex, rseq in zip(batch, rgen):
                                pred = tok.decode(rseq[max_l:], skip_special_tokens=True).strip()
                                ok += int(verify_answer(pred, ex.answer, ex.task_type))
                    return float(ok) / float(max(1, len(examples)))

                audit_dict = run_four_way_causal_audit(_audit_fn, pat_acc=pat_acc).to_dict()
    finally:
        if saved_head_dtypes is not None and isinstance(out_head, DualTrackLMHeadWrapper):
            if out_head.base_head.weight.dtype != saved_head_dtypes[0]:
                out_head.base_head.to(dtype=saved_head_dtypes[0])
            if out_head.jamo_head.weight.dtype != saved_head_dtypes[1]:
                out_head.jamo_head.to(dtype=saved_head_dtypes[1])
            for p in out_head.base_head.parameters():
                p.requires_grad_(False)

    eff = compute_efficiency_metrics(correct_flags, tok_counts, bits_list, lats, pat_acc=pat_acc)
    eff["train_tflops"] = train_tflops
    eff["verifier_calls"] = len(examples)
    eff["fprm_k_steps"] = k_steps
    eff["sympy_step_pass_rate"] = float(sym_ok_tot) / float(max(1, sym_eq_tot)) if sym_eq_tot else 1.0
    eff["sympy_eqs_checked"] = sym_eq_tot
    eff["causal_audit"] = audit_dict
    eff["geometry_vocab_audit"] = compute_compositional_vocab_audit(
        all_atoms, all_syllables, hidden_vecs=hidden_vecs
    )
    eff["top_atom_counts"] = Counter(all_atoms).most_common(24)
    eff["top_syllable_counts"] = Counter(all_syllables).most_common(25)
    return eff


def _assemble_stage3_pools(
    comp_cache: dict[str, Any],
    seed: int = 101,
) -> tuple[
    list[CommExample],
    list[CommExample],
    list[CommExample],
    dict[str, list[DualTrackStep]],
    dict[str, str],
    dict[str, Any],
]:
    """Assemble strictly disjoint SFT, OPSD, and EP-GRPO pools with 0% MATH-500 contamination."""
    gsm_all = load_gsm8k_subset("train", max_samples=2100, seed=seed)
    math_all, contam_audit = load_math_train_deduped(max_samples=1650, seed=seed, max_sol_chars=1500)
    assert contam_audit["final_overlap_count"] == 0, "MATH-500 contamination detected!"

    t1b_all = build_task1b_solve_dataset(360, seed=seed, bilingual=True, split_tag="v3_mhs")
    vr_raw = build_verifiable_reasoning_dataset(520, seed=seed, split_tag="v3_vr")
    vr_all: list[CommExample] = []
    vr_seen: set[str] = set()
    for ex in vr_raw:
        sh = _example_problem_sha256(ex)
        if sh not in vr_seen:
            vr_seen.add(sh)
            vr_all.append(ex)
    sym_sft = build_synthetic_symbolic_math_dataset(150, seed=seed, split_tag="v3_sym")

    step_map: dict[str, list[DualTrackStep]] = {}
    teacher_text_map: dict[str, str] = {}

    def _steps_to_teacher_text(steps: list[DualTrackStep], answer: str) -> str:
        lines = [s.exact_pivot if s.exact_pivot.strip() else s.concept_text for s in steps]
        return "\n".join(lines) + f"\nAnswer: {answer}"

    # GSM8K split: 100%-verified 1,600 SFT + 200 verified OPSD + 288 remaining disjoint RL
    gsm_cache = comp_cache.get("gsm8k", {})
    gsm_verified: list[CommExample] = []
    gsm_rem: list[CommExample] = []
    for ex in gsm_all:
        rec = gsm_cache.get(ex.example_id)
        if rec and rec.get("verified") and rec.get("steps"):
            st = [DualTrackStep(s["concept_text"], s["exact_pivot"]) for s in rec["steps"]]
            step_map[ex.example_id] = st
            teacher_text_map[ex.example_id] = _steps_to_teacher_text(st, ex.answer)
            gsm_verified.append(ex)
        else:
            gsm_rem.append(ex)

    gsm_sft = gsm_verified[:1600]
    gsm_opsd = gsm_verified[1600:1800]
    gsm_rl = (gsm_verified[1800:] + gsm_rem)[:288]

    # Deduped MATH split: 900 verified SFT + 200 verified OPSD + 256 remaining clean RL
    math_cache = comp_cache.get("math_train", {})
    math_verified: list[CommExample] = []
    for ex in math_all:
        rec = math_cache.get(ex.example_id)
        if rec and rec.get("verified") and 2 <= len(rec.get("steps", [])) <= 7:
            st = [DualTrackStep(s["concept_text"], s["exact_pivot"]) for s in rec["steps"]]
            step_map[ex.example_id] = st
            teacher_text_map[ex.example_id] = _steps_to_teacher_text(st, ex.answer)
            math_verified.append(ex)

    math_sft = math_verified[:900]
    math_opsd = math_verified[900:1100]
    used_math_ids = {ex.example_id for ex in (math_sft + math_opsd)}
    rem_math = [ex for ex in math_all if ex.example_id not in used_math_ids]
    math_rl = rem_math[:256]

    t1b_sft, t1b_opsd, t1b_rl = t1b_all[:240], t1b_all[240:272], t1b_all[272:304]
    vr_sft, vr_opsd, vr_rl = vr_all[:230], vr_all[230:278], vr_all[278:342]
    for ex in t1b_sft + t1b_opsd + vr_sft + vr_opsd + sym_sft:
        st = extract_cot_steps_and_pivots(ex, include_check_step=False)
        step_map[ex.example_id] = st
        teacher_text_map[ex.example_id] = _steps_to_teacher_text(st, ex.answer)

    sft_pool = gsm_sft + math_sft + t1b_sft + vr_sft + sym_sft
    opsd_pool = gsm_opsd + math_opsd + vr_opsd + t1b_opsd
    rl_pool = gsm_rl + math_rl + vr_rl + t1b_rl

    # Pairwise SHA-256 disjointness + MATH-500 contamination check
    m500_test = get_frozen_eval_suites()["math500"]
    m500_shas = {_example_problem_sha256(ex) for ex in m500_test}
    sft_shas = {_example_problem_sha256(ex) for ex in sft_pool}
    opsd_shas = {_example_problem_sha256(ex) for ex in opsd_pool}
    rl_shas = {_example_problem_sha256(ex) for ex in rl_pool}

    assert len(sft_shas & m500_shas) == 0, "MATH-500 leak in SFT!"
    assert len(opsd_shas & m500_shas) == 0, "MATH-500 leak in OPSD!"
    assert len(rl_shas & m500_shas) == 0, "MATH-500 leak in RL!"
    assert len(sft_shas & opsd_shas) == 0, "SFT/OPSD overlap!"
    assert len(sft_shas & rl_shas) == 0, "SFT/RL overlap!"
    assert len(opsd_shas & rl_shas) == 0, "OPSD/RL overlap!"

    rng = random.Random(42)
    rng.shuffle(sft_pool)
    rng.shuffle(opsd_pool)
    rng.shuffle(rl_pool)

    split_meta = {
        "contamination_audit": contam_audit,
        "sft_total": len(sft_pool),
        "sft_breakdown": {
            "gsm8k": len(gsm_sft),
            "math_train_verified": len(math_sft),
            "task1b_solve": len(t1b_sft),
            "vr": len(vr_sft),
            "synthetic_math": len(sym_sft),
        },
        "opsd_total": len(opsd_pool),
        "opsd_breakdown": {
            "gsm8k": len(gsm_opsd),
            "math_train_verified": len(math_opsd),
            "vr": len(vr_opsd),
            "task1b_solve": len(t1b_opsd),
        },
        "rl_total": len(rl_pool),
        "rl_breakdown": {
            "gsm8k": len(gsm_rl),
            "math_train_clean": len(math_rl),
            "vr": len(vr_rl),
            "task1b_solve": len(t1b_rl),
        },
        "pairwise_disjoint_verified": True,
    }
    return sft_pool, opsd_pool, rl_pool, step_map, teacher_text_map, split_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Lang 2.0 Stage 3 Breakthrough Pipeline")
    parser.add_argument("--output", type=str, default="results/v2_hangul/stage3_math_breakthrough.json")
    parser.add_argument("--svd-cache", type=str, default="v2_hangul/cache/oplora_uv_k16.pt")
    parser.add_argument("--comp-cache", type=str, default="v2_hangul/cache/s3_teacher_compressed.json")
    parser.add_argument("--stage0", type=str, default="results/v2_hangul/stage0_language_map.json")
    parser.add_argument("--fairness", type=str, default="results/v2_hangul/stage2_5_ko_en_fairness.json")
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--opsd-sync-interval", type=int, default=50)
    parser.add_argument("--rl-prompts-per-phase", type=int, default=320)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--vram-limit-gb", type=float, default=14.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-3a", type=str, default=None, help="Path to Phase 3A checkpoint dir to skip SFT.")
    parser.add_argument("--resume-3c1", type=str, default=None, help="Path to Phase 3C-1 checkpoint dir to resume at Phase 3C-2.")
    parser.add_argument("--skip-phase3c2", action="store_true", help="Skip Phase 3C-2 and proceed directly to final eval.")
    args = parser.parse_args()

    seed_everything(args.seed)
    clear_cuda_cache()

    svd_cache = extract_oplora_svd_cache(Path(args.svd_cache), model_id="Qwen/Qwen3.5-4B", k=16)
    comp_cache = build_or_load_s3_compressed_cache(Path(args.comp_cache), seed=101)
    sft_pool, opsd_pool, rl_pool, step_map, teacher_text_map, split_meta = _assemble_stage3_pools(
        comp_cache, seed=101
    )
    eval_suites = get_frozen_eval_suites()

    print(
        f"Stage 3 Pools | SFT={split_meta['sft_total']} | OPSD={split_meta['opsd_total']} (M={args.opsd_sync_interval}) | "
        f"EP-GRPO+CISPO={split_meta['rl_total']} x G={args.group_size} | MATH-500 Overlaps=0"
    )

    model, tok = load_causal_lm(
        "Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=True
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = make_text_lora_config(model, r=32, alpha=64)
    model = get_peft_model(model, lora_cfg, adapter_name="policy")
    attached_oplora = install_oplora_projections(model, svd_cache, adapter_names=("policy",))
    init_oplora_audit = audit_oplora_interference(model, "policy")
    assert init_oplora_audit["max_rho_k"] < 1e-5, f"OPLoRA init violation: {init_oplora_audit}"

    dim = get_text_hidden_size(model)
    emb_wrap, head_wrap = install_dual_track_overlay(model, codebook_size=COMP_ATOM_COUNT)
    compressor = CompositionalJamoCompressor(hidden_size=dim, bottleneck_dim=128).to(
        device="cuda", dtype=torch.float32
    )
    n_layers = len(attach_fprm_hook.__globals__["get_decoder_layers"](model))
    fprm_block = FPRMDampedRefiner(hidden_size=dim, ffn_mult=1.0, eta=0.5).to(
        device="cuda", dtype=torch.float32
    )
    fprm_handle = attach_fprm_hook(model, fprm_block, layer_idx=n_layers // 2)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    overlay_params = list(emb_wrap.jamo_embed.parameters()) + list(head_wrap.jamo_head.parameters())
    comp_params = list(compressor.parameters())
    fprm_params = list(fprm_block.parameters())
    all_sft_params = comp_params + overlay_params + lora_params + fprm_params
    n_active = sum(p.numel() for p in all_sft_params)

    opt_sft = bnb.optim.AdamW8bit(
        [
            {"params": comp_params, "lr": 1.0e-3},
            {"params": overlay_params, "lr": 8.0e-4},
            {"params": lora_params, "lr": 1.8e-4},
            {"params": fprm_params, "lr": 2.0e-4},
        ],
        weight_decay=0.01,
    )

    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    total_tokens = 0
    verifier_calls = 0

    # --- Phase 3A: OPLoRA + Compositional Jamo Bottleneck SFT ---
    batch_size = 4
    grad_accum = 4
    est_steps = max(1, args.sft_epochs * (((len(sft_pool) + batch_size - 1) // batch_size + grad_accum - 1) // grad_accum))
    warmup_s = max(1, int(0.05 * est_steps))

    def _lr_lam(step: int) -> float:
        if step < warmup_s:
            return float(step + 1) / float(warmup_s)
        prog = min(1.0, max(0.0, float(step - warmup_s) / float(max(1, est_steps - warmup_s))))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, lr_lambda=_lr_lam)
    rng_priv = random.Random(args.seed + 7)
    print(f"=== [Phase 3A] OPLoRA (layers={attached_oplora}) + Compositional Jamo SFT (N={len(sft_pool)}, ep={args.sft_epochs}) ===")

    def _run_sft_step(sub: list[CommExample], k_cur: int) -> None:
        nonlocal total_tokens
        with fprm_config(fprm_block, k_steps=k_cur, active=True):
            steps_per_ex, h_list, p1_toks = _build_pass1_step_hiddens(model, tok, sub, device, step_map=step_map)
            total_tokens += p1_toks
            flat_h = torch.cat(h_list, dim=0)
            comp_out = compressor(flat_h, emb_wrap.jamo_code_table())

            type_tgts = torch.tensor(
                [1 if st.exact_pivot.strip() else 0 for steps in steps_per_ex for st in steps],
                dtype=torch.long,
                device=device,
            )
            gate_loss = F.cross_entropy(comp_out.type_logits, type_tgts)

            e_z_start = emb_wrap.structural_embed(ID_Z_START).unsqueeze(0)
            e_z_end = emb_wrap.structural_embed(ID_Z_END).unsqueeze(0)
            e_reg = emb_wrap.structural_embed(ID_REG).unsqueeze(0)

            p2_embs, p2_lbls, p3_ids, p3_lbls = [], [], [], []
            offset = 0
            for ex, steps in zip(sub, steps_per_ex):
                n_s = len(steps)
                ste_op = comp_out.ste_op_embeds[offset : offset + n_s]
                ste_rl = comp_out.ste_role_embeds[offset : offset + n_s]
                op_ids = comp_out.op_token_ids[offset : offset + n_s].detach().tolist()
                rl_ids = comp_out.role_token_ids[offset : offset + n_s].detach().tolist()
                offset += n_s

                x_plain_ids = tok.encode(_format_chat(tok, _SYS_S3, ex.receiver_query), add_special_tokens=False)[:384]
                if rng_priv.random() < 0.25 and ex.example_id in teacher_text_map:
                    p3_prompt_ids = tok.encode(
                        _format_chat(tok, _SYS_S3, _format_teacher_prompt(ex, teacher_text_map[ex.example_id])),
                        add_special_tokens=False,
                    )[:512]
                else:
                    p3_prompt_ids = x_plain_ids
                y_ids = tok.encode(f"Answer: {ex.answer}{tok.eos_token}", add_special_tokens=False)

                z_parts: list[torch.Tensor] = [e_z_start]
                z_seq: list[int] = [ID_Z_START]
                for si, st in enumerate(steps):
                    z_parts.append(ste_op[si : si + 1])
                    z_parts.append(ste_rl[si : si + 1])
                    z_seq.append(int(op_ids[si]))
                    z_seq.append(int(rl_ids[si]))
                    if st.exact_pivot.strip():
                        piv_ids = tok.encode(f" {st.exact_pivot.strip()}", add_special_tokens=False)[:36]
                        if piv_ids:
                            z_parts.append(e_reg)
                            z_parts.append(emb_wrap(torch.tensor(piv_ids, dtype=torch.long, device=device)))
                            z_seq.append(ID_REG)
                            z_seq.extend(piv_ids)
                z_parts.append(e_z_end)
                z_seq.append(ID_Z_END)

                e_x = emb_wrap(torch.tensor(x_plain_ids, dtype=torch.long, device=device))
                e_y = emb_wrap(torch.tensor(y_ids, dtype=torch.long, device=device))
                p2_embs.append(torch.cat([e_x] + z_parts + [e_y], dim=0))
                p2_lbls.append(torch.tensor([-100] * (len(x_plain_ids) + len(z_seq)) + y_ids, dtype=torch.long, device=device))

                p3_full = p3_prompt_ids + z_seq + y_ids
                p3_lbl = [-100] * len(p3_prompt_ids) + z_seq + y_ids
                p3_ids.append(p3_full)
                p3_lbls.append(p3_lbl)
                total_tokens += p2_embs[-1].shape[0] + len(p3_full)

            # Pass 2 (Strict Physical Bottleneck)
            max_l2 = max(e.shape[0] for e in p2_embs)
            d_emb, dt_emb = p2_embs[0].shape[1], p2_embs[0].dtype
            pad_e = emb_wrap(torch.tensor([[pad_id]], dtype=torch.long, device=device))[0, 0]
            b_emb = pad_e.view(1, 1, d_emb).expand(len(sub), max_l2, d_emb).clone()
            b_msk = torch.zeros((len(sub), max_l2), dtype=torch.long, device=device)
            b_lbl = torch.full((len(sub), max_l2), -100, dtype=torch.long, device=device)
            for bi, (e_s, l_s) in enumerate(zip(p2_embs, p2_lbls)):
                b_emb[bi, : e_s.shape[0]] = e_s.to(dtype=dt_emb)
                b_msk[bi, : e_s.shape[0]] = 1
                b_lbl[bi, : l_s.shape[0]] = l_s
            _reset_stale_rope_deltas(model)
            ce2 = compute_sparse_causal_loss(model, emb_wrap, head_wrap, b_msk, b_lbl, inputs_embeds=b_emb)
            ((ce2 + 0.5 * comp_out.sigreg_loss + 0.3 * gate_loss) / float(grad_accum)).backward()

            # Pass 3 (Autoregressive Dual-Track)
            max_l3 = max(len(x) for x in p3_ids)
            b_ids = torch.full((len(sub), max_l3), pad_id, dtype=torch.long, device=device)
            b_msk3 = torch.zeros((len(sub), max_l3), dtype=torch.long, device=device)
            b_lbl3 = torch.full((len(sub), max_l3), -100, dtype=torch.long, device=device)
            for bi, (s, l) in enumerate(zip(p3_ids, p3_lbls)):
                b_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                b_msk3[bi, : len(s)] = 1
                b_lbl3[bi, : len(s)] = torch.tensor(l, dtype=torch.long, device=device)
            _reset_stale_rope_deltas(model)
            ce3 = compute_sparse_causal_loss(model, emb_wrap, head_wrap, b_msk3, b_lbl3, input_ids=b_ids)
            (ce3 / float(grad_accum)).backward()

    if args.resume_3a and not args.resume_3c1:
        ckpt_load_dir = Path(args.resume_3a)
        print(f"=== [Phase 3A] Resuming from checkpoint {ckpt_load_dir} ===")
        _load_stage3_ckpt(ckpt_load_dir, model, emb_wrap, head_wrap, compressor, fprm_block, device)
        total_tokens += _count_phase3a_tokens(tok, sft_pool, step_map, teacher_text_map, args.sft_epochs, args.seed)
        res_audit = audit_oplora_interference(model, "policy")
        assert res_audit["max_rho_k"] < 1e-5, f"Resumed OPLoRA violation: {res_audit}"
    elif not args.resume_3c1:
        for ep in range(args.sft_epochs):
            model.train()
            compressor.train()
            fprm_block.train()
            perm = torch.randperm(len(sft_pool)).tolist()
            opt_sft.zero_grad(set_to_none=True)
            step_cnt = 0
            for b_idx, s in enumerate(range(0, len(sft_pool), batch_size)):
                sub = [sft_pool[i] for i in perm[s : s + batch_size]]
                k_cur = 2 if (b_idx % 5 == 4) else 1
                try:
                    _run_sft_step(sub, k_cur)
                    step_cnt += 1
                except torch.cuda.OutOfMemoryError:
                    opt_sft.zero_grad(set_to_none=True)
                    clear_cuda_cache()
                    if len(sub) > 2:
                        batch_size = 2
                        grad_accum = 8
                        for s0 in range(0, len(sub), 2):
                            _run_sft_step(sub[s0 : s0 + 2], k_cur)
                            step_cnt += 1
                    else:
                        raise
                if step_cnt % grad_accum == 0 or (s + batch_size) >= len(sft_pool):
                    torch.nn.utils.clip_grad_norm_(all_sft_params, 1.0)
                    opt_sft.step()
                    sched_sft.step()
                    opt_sft.zero_grad(set_to_none=True)
            clear_cuda_cache()
            print(f"  [Phase 3A Epoch {ep+1}/{args.sft_epochs}] VRAM={check_vram_guard(args.vram_limit_gb, f's3a_ep{ep}'):.2f}GB")

        # Save Phase 3A SFT Checkpoint cleanly
        ckpt_3a_dir = Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage3_3A")
        ckpt_3a_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_3a_dir / "lora"))
        torch.save(
            {
                "jamo_embed": emb_wrap.jamo_embed.state_dict(),
                "jamo_head": head_wrap.jamo_head.state_dict(),
                "compressor": compressor.state_dict(),
                "fprm": fprm_block.state_dict(),
            },
            ckpt_3a_dir / "stage3_3a_state.pt",
        )

    tflops_sft = estimate_train_tflops(n_active, total_tokens)
    sft_before_opsd: dict[str, Any] = {}
    if not args.resume_3c1:
        for pdom in ("gsm8k", "math500", "v1_p3_mix"):
            pe = eval_stage3_domain(
                model, tok, compressor, fprm_block, eval_suites[pdom], k_steps=1,
                train_tflops=tflops_sft, step_map=step_map, run_causal_audit=False, batch_size=8,
            )
            sft_before_opsd[pdom] = {
                "accuracy": pe["accuracy"],
                "tokens_per_sample": pe["tokens_per_sample"],
                "wall_clock_ms": pe["wall_clock_ms"],
            }
            print(f"  [Phase 3A Pre-OPSD | {pdom:10s}] acc={pe['accuracy']:.3f} | tok={pe['tokens_per_sample']:.1f} | lat={pe['wall_clock_ms']:.1f}ms")
        clear_cuda_cache()

    # Cast final LM Head (base_head + jamo_head) strictly to FP32 before OPSD & RL training
    head_wrap.base_head.to(dtype=torch.float32)
    head_wrap.jamo_head.to(dtype=torch.float32)
    for p in head_wrap.base_head.parameters():
        p.requires_grad_(False)
    clear_cuda_cache()
    print(f"  [LM Head FP32 Cast Done] VRAM={check_vram_guard(args.vram_limit_gb, 'fp32_head'):.2f}GB")

    # --- Phase 3B: Stabilized OPSD On-Policy Reverse-KL Self-Distillation (M=50 periodic sync) ---
    model.add_adapter("teacher", lora_cfg)
    install_oplora_projections(model, svd_cache, adapter_names=("teacher",))
    sync_m = max(1, int(args.opsd_sync_interval))
    opsd_sync_steps: list[int] = [0]
    opsd_losses: list[float] = []
    opsd_rollout_ok = 0
    opsd_rollout_tot = 0
    opsd_skipped_trunc = 0
    opsd_opt_step = 0
    mean_rkl = 0.0
    teacher_priv_sanity_acc = 0.0
    post_opsd_eval: dict[str, Any] = {}
    opsd_rolled_back = False

    if not args.resume_3c1:
        sft_3a_snap = _snapshot_policy_to_cpu(model, emb_wrap, head_wrap)
        teacher_cpu_snap = sft_3a_snap
        _sync_cpu_snapshot_to_adapter(model, teacher_cpu_snap, target_adapter="teacher")
        tea_jamo_embed_gpu = teacher_cpu_snap["jamo_embed"].to(device=device)
        tea_jamo_head_gpu = teacher_cpu_snap["jamo_head"].to(device=device)

        # 16-example teacher conditioned sanity check (8 GSM8K + 8 MATH from opsd_pool)
        sanity_exs = [ex for ex in opsd_pool if ex.task_type == "gsm8k"][:8] + [
            ex for ex in opsd_pool if ex.task_type == "math_train"
        ][:8]
        model.set_adapter("teacher")
        model.eval()
        fprm_block.eval()
        sanity_ok = 0
        with torch.no_grad(), folded_oplora_eval(model, "teacher"), fprm_config(fprm_block, k_steps=1, active=True):
            s_prompts = [
                _format_chat(tok, _SYS_S3, _format_teacher_prompt(ex, teacher_text_map.get(ex.example_id, ex.rationale)))
                for ex in sanity_exs
            ]
            s_enc = tok(s_prompts, return_tensors="pt", padding=True, truncation=True, max_length=576, add_special_tokens=False).to(device)
            s_plen = s_enc["input_ids"].shape[1]
            s_lp = LogitsProcessorList([CompositionalSelectiveRepetitionProcessor(prompt_len=s_plen, jamo_penalty=1.05, max_reg_tokens=36)])
            _reset_stale_rope_deltas(model)
            s_gen = model.generate(
                **s_enc, max_new_tokens=224, do_sample=False, repetition_penalty=1.0,
                logits_processor=s_lp, pad_token_id=pad_id, eos_token_id=tok.eos_token_id,
            )
            for ex, seq in zip(sanity_exs, s_gen):
                oids = [int(t) for t in seq[s_plen:].tolist() if t not in (pad_id, tok.eos_token_id)]
                _, _, ans_s = split_generated_z_and_answer(oids, tok)
                sanity_ok += int(verify_answer(ans_s, ex.answer, ex.task_type))
        teacher_priv_sanity_acc = float(sanity_ok) / float(max(1, len(sanity_exs)))
        print(f"  [Phase 3B Teacher Conditioned Sanity] {sanity_ok}/{len(sanity_exs)} ({teacher_priv_sanity_acc:.3f})")

        model.set_adapter("policy")
        for n, p in model.named_parameters():
            if ".policy." in n:
                p.requires_grad_(True)
        for p in overlay_params:
            p.requires_grad_(True)
        opsd_params = lora_params + overlay_params + fprm_params
        opt_opsd = bnb.optim.AdamW8bit(opsd_params, lr=5.0e-6, weight_decay=0.01)

        print(f"\n=== [Phase 3B OPSD] Prompts={len(opsd_pool)} | Teacher Sync M={sync_m} | Stabilized Reverse-KL (lr=5e-6, FP32 Head) ===")

        for b_start in range(0, len(opsd_pool), 2):
            p_batch = opsd_pool[b_start : b_start + 2]
            prompts = [_format_chat(tok, _SYS_S3, ex.receiver_query) for ex in p_batch]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=448, add_special_tokens=False).to(device)
            p_len = enc["input_ids"].shape[1]
            lp = LogitsProcessorList([CompositionalSelectiveRepetitionProcessor(prompt_len=p_len, jamo_penalty=1.05, max_reg_tokens=36)])

            model.set_adapter("policy")
            model.eval()
            fprm_block.eval()
            with torch.no_grad(), folded_oplora_eval(model, "policy"), fprm_config(fprm_block, k_steps=1, active=True):
                _reset_stale_rope_deltas(model)
                gen = model.generate(
                    **enc,
                    max_new_tokens=224,
                    do_sample=True,
                    temperature=0.40,
                    top_p=0.95,
                    logits_processor=lp,
                    pad_token_id=pad_id,
                    eos_token_id=tok.eos_token_id,
                )

            opt_opsd.zero_grad(set_to_none=True)
            valid_items = 0
            for pk, ex in enumerate(p_batch):
                g_ids = []
                for tid in gen[pk, p_len:].tolist():
                    g_ids.append(int(tid))
                    if tid == tok.eos_token_id:
                        break
                if len(g_ids) < 2 or ID_Z_END not in g_ids:
                    opsd_skipped_trunc += 1
                    continue

                _, _, ans_txt = split_generated_z_and_answer(g_ids, tok)
                is_rollout_ok = verify_answer(ans_txt, ex.answer, ex.task_type)
                opsd_rollout_tot += 1
                opsd_rollout_ok += int(is_rollout_ok)

                pol_p = enc["input_ids"][pk][enc["attention_mask"][pk] == 1]
                c_tea = teacher_text_map.get(ex.example_id, ex.rationale)
                tea_p_list = tok.encode(_format_chat(tok, _SYS_S3, _format_teacher_prompt(ex, c_tea)), add_special_tokens=False)[:576]
                tea_p = torch.tensor(tea_p_list, dtype=torch.long, device=device)

                g_t = torch.tensor(g_ids, dtype=torch.long, device=device)
                pol_full = torch.cat([pol_p, g_t], dim=0).unsqueeze(0)
                tea_full = torch.cat([tea_p, g_t], dim=0).unsqueeze(0)
                tmask = torch.ones((1, len(g_ids)), dtype=torch.float32, device=device)
                total_tokens += int(pol_full.numel() + tea_full.numel())

                model.set_adapter("teacher")
                model.eval()
                fprm_block.eval()
                with torch.no_grad(), fprm_config(fprm_block, k_steps=1, active=True):
                    tea_h = extract_generated_hidden(
                        model, emb_wrap, tea_full, len(tea_p_list), len(g_ids), jamo_embed_override=tea_jamo_embed_gpu
                    ).detach()

                model.set_adapter("policy")
                for n, p in model.named_parameters():
                    if ".policy." in n:
                        p.requires_grad_(True)
                    elif ".teacher." in n:
                        p.requires_grad_(False)
                for p in overlay_params:
                    p.requires_grad_(True)
                model.train()
                fprm_block.train()
                with fprm_config(fprm_block, k_steps=1, active=True):
                    pol_h = extract_generated_hidden(model, emb_wrap, pol_full, int(pol_p.shape[0]), len(g_ids))
                    rkl, tok_ce = compute_chunked_fp32_reverse_kl_and_ce(
                        pol_h, tea_h, head_wrap, tea_jamo_head_gpu, g_t.unsqueeze(0), tmask, chunk_size=16
                    )
                    opsd_obj = (0.40 * rkl + 0.15 * tok_ce) if is_rollout_ok else (0.60 * rkl)
                    (opsd_obj / float(len(p_batch))).backward()
                    opsd_losses.append(float(rkl.detach().item()))
                    valid_items += 1

            if valid_items > 0:
                torch.nn.utils.clip_grad_norm_(opsd_params, 1.0)
                opt_opsd.step()
                opsd_opt_step += 1
                if opsd_opt_step % sync_m == 0:
                    teacher_cpu_snap = _snapshot_policy_to_cpu(model, emb_wrap, head_wrap)
                    _sync_cpu_snapshot_to_adapter(model, teacher_cpu_snap, target_adapter="teacher")
                    tea_jamo_embed_gpu = teacher_cpu_snap["jamo_embed"].to(device=device)
                    tea_jamo_head_gpu = teacher_cpu_snap["jamo_head"].to(device=device)
                    opsd_sync_steps.append(opsd_opt_step)

        clear_cuda_cache()
        opsd_vram = check_vram_guard(args.vram_limit_gb, "phase3b_opsd")
        mean_rkl = sum(opsd_losses) / max(1, len(opsd_losses))
        print(
            f"  [Phase 3B Done] steps={opsd_opt_step} | syncs={opsd_sync_steps} | "
            f"rollout_ok={opsd_rollout_ok}/{opsd_rollout_tot} (skip_trunc={opsd_skipped_trunc}) | "
            f"mean_rev_kl={mean_rkl:.4f} | VRAM={opsd_vram:.2f}GB"
        )

        tflops_opsd = estimate_train_tflops(n_active, total_tokens)
        for pdom in ("gsm8k", "math500", "v1_p3_mix"):
            pe = eval_stage3_domain(
                model, tok, compressor, fprm_block, eval_suites[pdom], k_steps=1,
                train_tflops=tflops_opsd, step_map=step_map, run_causal_audit=False, batch_size=8,
            )
            post_opsd_eval[pdom] = {
                "accuracy": pe["accuracy"],
                "tokens_per_sample": pe["tokens_per_sample"],
                "wall_clock_ms": pe["wall_clock_ms"],
            }
            print(f"  [Phase 3B Post-OPSD | {pdom:10s}] acc={pe['accuracy']:.3f} | tok={pe['tokens_per_sample']:.1f} | lat={pe['wall_clock_ms']:.1f}ms")

        avg_pre = sum(sft_before_opsd[d]["accuracy"] for d in ("gsm8k", "math500", "v1_p3_mix")) / 3.0
        avg_post = sum(post_opsd_eval[d]["accuracy"] for d in ("gsm8k", "math500", "v1_p3_mix")) / 3.0
        if avg_post < avg_pre - 0.015:
            print(f"  [Phase 3B Guard] avg_post={avg_post:.3f} < avg_pre={avg_pre:.3f}-0.015 -> rolling back to 3A SFT snapshot before RL.")
            _sync_cpu_snapshot_to_adapter(model, sft_3a_snap, target_adapter="policy", requires_grad=True)
            with torch.no_grad():
                emb_wrap.jamo_embed.weight.copy_(sft_3a_snap["jamo_embed"].to(device=emb_wrap.jamo_embed.weight.device, dtype=emb_wrap.jamo_embed.weight.dtype))
                head_wrap.jamo_head.weight.copy_(sft_3a_snap["jamo_head"].to(device=head_wrap.jamo_head.weight.device, dtype=head_wrap.jamo_head.weight.dtype))
            opsd_rolled_back = True
        clear_cuda_cache()

        ckpt_3b_dir = Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage3_3B")
        ckpt_3b_dir.mkdir(parents=True, exist_ok=True)
        model.set_adapter("policy")
        model.save_pretrained(str(ckpt_3b_dir / "lora"), selected_adapters=["policy"])
        torch.save(
            {
                "jamo_embed": emb_wrap.jamo_embed.state_dict(),
                "jamo_head": head_wrap.jamo_head.state_dict(),
                "compressor": compressor.state_dict(),
                "fprm": fprm_block.state_dict(),
                "total_tokens": total_tokens,
                "sft_before_opsd": sft_before_opsd,
                "post_opsd_eval": post_opsd_eval,
            },
            ckpt_3b_dir / "stage3_3b_state.pt",
        )

        # --- Phase 3C: EP-GRPO + CISPO + SymPy NS-PRM (640 prompts x G=6, rl_epochs=2) ---
        # Reuse "teacher" adapter slot as frozen reference anchor ("ref")
        ref_cpu_snap = _snapshot_policy_to_cpu(model, emb_wrap, head_wrap)
        _sync_cpu_snapshot_to_adapter(model, ref_cpu_snap, target_adapter="teacher")
    else:
        ckpt_3c1_dir = Path(args.resume_3c1)
        print(f"=== [Phase 3C-1] Resuming from checkpoint {ckpt_3c1_dir} ===")
        extra_3c1 = _load_stage3_ckpt(ckpt_3c1_dir, model, emb_wrap, head_wrap, compressor, fprm_block, device)
        ref_cpu_snap = extra_3c1["ref_cpu_snap"]
        _sync_cpu_snapshot_to_adapter(model, ref_cpu_snap, target_adapter="teacher")
        total_tokens = int(extra_3c1["total_tokens"])
        verifier_calls = int(extra_3c1["verifier_calls"])
        sft_before_opsd = extra_3c1["sft_before_opsd"]
        opsd_meta = extra_3c1["opsd_meta"]
        opsd_sync_steps = opsd_meta["sync_steps"]
        opsd_opt_step = opsd_meta["opt_steps"]
        teacher_priv_sanity_acc = opsd_meta["teacher_priv_sanity_acc"]
        opsd_rollout_ok = opsd_meta["rollout_ok"]
        opsd_rollout_tot = opsd_meta["rollout_total"]
        opsd_skipped_trunc = opsd_meta["skipped_trunc"]
        opsd_rolled_back = opsd_meta["opsd_rolled_back"]
        mean_rkl = opsd_meta["mean_reverse_kl"]
        post_opsd_eval = opsd_meta["post_opsd_eval"]
        rl_history = list(extra_3c1["rl_history"])

    model.set_adapter("policy")
    for n, p in model.named_parameters():
        if ".policy." in n:
            p.requires_grad_(True)
    for p in overlay_params:
        p.requires_grad_(True)

    rl_params = lora_params + overlay_params + fprm_params
    opt_rl = bnb.optim.AdamW8bit(rl_params, lr=1.8e-5, weight_decay=0.01)

    target_rho = 0.68
    lambda_dual = 0.25
    dual_lr = 0.03
    half_rl = min(args.rl_prompts_per_phase, len(rl_pool) // 2)
    if args.resume_3c1:
        phase_pools = [] if args.skip_phase3c2 else [(2, False, rl_pool[half_rl : half_rl * 2])]
    else:
        phase_pools = (
            [(1, True, rl_pool[:half_rl])]
            if args.skip_phase3c2
            else [(1, True, rl_pool[:half_rl]), (2, False, rl_pool[half_rl : half_rl * 2])]
        )
    if not args.resume_3c1:
        rl_history = []

    for phase_id, freeze_gates, p_pool in phase_pools:
        compressor.freeze_type_gate(freeze_gates)
        gate_state = "FROZEN" if freeze_gates else f"UNFROZEN (Dual-Ascent rho*={target_rho:.2f})"
        print(f"\n=== [Phase 3C EP-GRPO+CISPO Phase {phase_id}] Gates={gate_state} | Prompts={len(p_pool)} G={args.group_size} ===")

        p_acc, p_rho, p_atom_rho = [], [], []
        sym_eq_cnt, sym_ok_cnt, sym_to_cnt, silent_rescued_tot = 0, 0, 0, 0

        # Collect 4-prompt chunks, then execute 2 RL epochs per chunk so CISPO ratio clipping activates
        for mb_start in range(0, len(p_pool), 4):
            mb_prompts = p_pool[mb_start : mb_start + 4]
            rollout_records: list[dict[str, Any]] = []

            for b2 in range(0, len(mb_prompts), 2):
                p_batch = mb_prompts[b2 : b2 + 2]
                prompts = [_format_chat(tok, _SYS_S3, ex.receiver_query) for ex in p_batch]
                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=448, add_special_tokens=False).to(device)
                p_len = enc["input_ids"].shape[1]
                rep_ids = enc["input_ids"].repeat_interleave(args.group_size, dim=0)
                rep_msk = enc["attention_mask"].repeat_interleave(args.group_size, dim=0)
                lp = LogitsProcessorList([CompositionalSelectiveRepetitionProcessor(prompt_len=p_len, jamo_penalty=1.05, max_reg_tokens=36)])

                model.set_adapter("policy")
                model.eval()
                fprm_block.eval()
                with torch.no_grad(), folded_oplora_eval(model, "policy"), fprm_config(fprm_block, k_steps=1, active=True):
                    _reset_stale_rope_deltas(model)
                    gen = model.generate(
                        input_ids=rep_ids,
                        attention_mask=rep_msk,
                        max_new_tokens=224,
                        do_sample=True,
                        temperature=0.75,
                        top_p=0.95,
                        logits_processor=lp,
                        pad_token_id=pad_id,
                        eos_token_id=tok.eos_token_id,
                    )

                for pk, ex in enumerate(p_batch):
                    gen_k = gen[pk * args.group_size : (pk + 1) * args.group_size]
                    valid_p = enc["input_ids"][pk][enc["attention_mask"][pk] == 1]
                    trim_p = int(valid_p.shape[0])

                    acc_r, tot_r, ratios, gen_seqs, ver_spans_list = [], [], [], [], []
                    correct_gaps = []
                    for g in range(args.group_size):
                        g_ids = []
                        for tid in gen_k[g, p_len:].tolist():
                            g_ids.append(int(tid))
                            if tid == tok.eos_token_id:
                                break
                        z_ids, _, ans_txt = split_generated_z_and_answer(g_ids, tok)
                        atoms_g, _ = extract_compositional_atoms_and_syllables(z_ids)
                        is_ok = float(verify_answer(ans_txt, ex.answer, ex.task_type))
                        verifier_calls += 1
                        s_res = verify_reg_equations_sympy(g_ids, tok, timeout_s=0.10)
                        sym_eq_cnt += s_res.n_eq
                        sym_ok_cnt += s_res.n_ok
                        sym_to_cnt += s_res.n_timeout

                        rho_g = float(len(z_ids)) / float(max(1, len(g_ids)))
                        atom_rho_g = float(len(atoms_g)) / float(max(1, len(g_ids)))
                        if freeze_gates:
                            rew = is_ok + s_res.r_sym
                        else:
                            gap = max(0.0, target_rho - rho_g)
                            pen = min(0.45, lambda_dual * gap)
                            rew = is_ok * (1.0 - pen) + s_res.r_sym
                            if is_ok > 0.5:
                                correct_gaps.append(target_rho - rho_g)

                        acc_r.append(is_ok)
                        tot_r.append(rew)
                        ratios.append(rho_g)
                        gen_seqs.append(g_ids)
                        ver_spans_list.append(s_res.verified_token_spans)
                        p_acc.append(is_ok)
                        p_rho.append(rho_g)
                        p_atom_rho.append(atom_rho_g)

                    if not freeze_gates and correct_gaps:
                        mean_gap = sum(correct_gaps) / float(len(correct_gaps))
                        lambda_dual = min(2.0, max(0.0, lambda_dual + dual_lr * mean_gap))

                    gen_lens = [len(gs) for gs in gen_seqs]
                    max_g = max(gen_lens)
                    seq_full = torch.full((args.group_size, trim_p + max_g), pad_id, dtype=torch.long, device=device)
                    tok_mask = torch.zeros((args.group_size, max_g), dtype=torch.float32, device=device)
                    ver_mask = torch.zeros((args.group_size, max_g), dtype=torch.float32, device=device)
                    for g, (gs, gl, spans) in enumerate(zip(gen_seqs, gen_lens, ver_spans_list)):
                        seq_full[g, :trim_p] = valid_p
                        seq_full[g, trim_p : trim_p + gl] = torch.tensor(gs, dtype=torch.long, device=device)
                        tok_mask[g, :gl] = 1.0
                        for s_i, e_i in spans:
                            ver_mask[g, s_i : min(e_i, gl)] = 1.0
                    total_tokens += int(seq_full.numel())

                    model.set_adapter("teacher")
                    with torch.no_grad(), fprm_config(fprm_block, k_steps=1, active=True):
                        ref_lp, _ = compute_chunked_fp32_logprobs_and_entropy(
                            model, emb_wrap, head_wrap, seq_full, trim_p, max_g
                        )
                    model.set_adapter("policy")
                    with torch.no_grad(), fprm_config(fprm_block, k_steps=1, active=True):
                        old_lp, _ = compute_chunked_fp32_logprobs_and_entropy(
                            model, emb_wrap, head_wrap, seq_full, trim_p, max_g
                        )

                    rollout_records.append(
                        {
                            "seq_full": seq_full,
                            "tok_mask": tok_mask,
                            "ver_mask": ver_mask,
                            "ref_lp": ref_lp.detach(),
                            "old_lp": old_lp.detach(),
                            "rewards": torch.tensor(tot_r, dtype=torch.float32, device=device),
                            "acc_rewards": torch.tensor(acc_r, dtype=torch.float32, device=device),
                            "trim_p": trim_p,
                            "max_g": max_g,
                        }
                    )

            # 2 RL epochs per 4-prompt rollout buffer (Epoch 2 activates CISPO importance clipping)
            for _rl_ep in range(2):
                opt_rl.zero_grad(set_to_none=True)
                model.set_adapter("policy")
                for n, p in model.named_parameters():
                    if ".policy." in n:
                        p.requires_grad_(True)
                    elif ".teacher." in n:
                        p.requires_grad_(False)
                for p in overlay_params:
                    p.requires_grad_(True)
                model.train()
                fprm_block.train()

                n_rec = max(1, len(rollout_records))
                for rec in rollout_records:
                    with fprm_config(fprm_block, k_steps=1, active=True):
                        pol_lp, pol_ent = compute_chunked_fp32_logprobs_and_entropy(
                            model, emb_wrap, head_wrap, rec["seq_full"], rec["trim_p"], rec["max_g"]
                        )
                        loss_rl, st_rl = compute_ep_grpo_cispo_loss(
                            pol_lp=pol_lp,
                            old_lp=rec["old_lp"],
                            ref_lp=rec["ref_lp"],
                            entropy=pol_ent,
                            rewards=rec["rewards"],
                            acc_rewards=rec["acc_rewards"],
                            tok_mask=rec["tok_mask"],
                            verified_step_mask=rec["ver_mask"],
                            silent_scale=0.25,
                            kl_beta=0.01,
                        )
                        if _rl_ep == 0:
                            silent_rescued_tot += int(st_rl["silent_rescued"])
                        (loss_rl / float(n_rec)).backward()
                torch.nn.utils.clip_grad_norm_(rl_params, 1.0)
                opt_rl.step()

        clear_cuda_cache()
        vram_now = check_vram_guard(args.vram_limit_gb, f"stage3c_p{phase_id}")
        m_acc = sum(p_acc) / max(1, len(p_acc))
        m_rho = sum(p_rho) / max(1, len(p_rho))
        m_arho = sum(p_atom_rho) / max(1, len(p_atom_rho))
        rl_history.append(
            {
                "phase": float(phase_id),
                "rollout_accuracy": m_acc,
                "mean_latent_ratio": m_rho,
                "mean_atom_ratio": m_arho,
                "lambda_dual": float(lambda_dual),
                "sympy_eqs_checked": float(sym_eq_cnt),
                "sympy_eqs_passed": float(sym_ok_cnt),
                "sympy_timeouts": float(sym_to_cnt),
                "silent_groups_rescued": float(silent_rescued_tot),
                "peak_vram_gb": vram_now,
            }
        )
        print(
            f"  [Phase 3C-{phase_id} Done] acc={m_acc:.3f} | rho={m_rho:.3f} (atom={m_arho:.3f}) | "
            f"sym={sym_ok_cnt}/{sym_eq_cnt} (to={sym_to_cnt}) | silent_rescued={silent_rescued_tot} | VRAM={vram_now:.2f}GB"
        )
        if phase_id == 1:
            ckpt_3c1_dir = Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage3_3C1")
            ckpt_3c1_dir.mkdir(parents=True, exist_ok=True)
            model.set_adapter("policy")
            model.save_pretrained(str(ckpt_3c1_dir / "lora"), selected_adapters=["policy"])
            torch.save(
                {
                    "jamo_embed": emb_wrap.jamo_embed.state_dict(),
                    "jamo_head": head_wrap.jamo_head.state_dict(),
                    "compressor": compressor.state_dict(),
                    "fprm": fprm_block.state_dict(),
                    "ref_cpu_snap": ref_cpu_snap,
                    "total_tokens": total_tokens,
                    "verifier_calls": verifier_calls,
                    "sft_before_opsd": sft_before_opsd,
                    "opsd_meta": {
                        "sync_steps": opsd_sync_steps,
                        "opt_steps": opsd_opt_step,
                        "teacher_priv_sanity_acc": teacher_priv_sanity_acc,
                        "rollout_ok": opsd_rollout_ok,
                        "rollout_total": opsd_rollout_tot,
                        "skipped_trunc": opsd_skipped_trunc,
                        "opsd_rolled_back": opsd_rolled_back,
                        "mean_reverse_kl": mean_rkl,
                        "post_opsd_eval": post_opsd_eval,
                    },
                    "rl_history": rl_history,
                },
                ckpt_3c1_dir / "stage3_3c1_state.pt",
            )

    compressor.freeze_type_gate(False)
    model.set_adapter("policy")
    final_oplora_audit = audit_oplora_interference(model, "policy")
    assert final_oplora_audit["max_rho_k"] < 1e-5, f"Post-training OPLoRA violation: {final_oplora_audit}"
    print(f"\n[OPLoRA Final Audit] max_rho_k={final_oplora_audit['max_rho_k']:.2e} (< 1e-5 PASS)")

    ckpt_dir = Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage3")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir / "lora"))
    torch.save(
        {
            "jamo_embed": emb_wrap.jamo_embed.state_dict(),
            "jamo_head": head_wrap.jamo_head.state_dict(),
            "compressor": compressor.state_dict(),
            "fprm": fprm_block.state_dict(),
            "oplora_audit": final_oplora_audit,
        },
        ckpt_dir / "stage3_4b_state.pt",
    )

    peak_vram = check_vram_guard(args.vram_limit_gb, "stage3_final")
    peak_vram = max([peak_vram] + [float(h.get("peak_vram_gb", 0.0)) for h in rl_history])
    train_tflops = estimate_train_tflops(n_active, total_tokens)

    stage0_all: dict[str, Any] = {}
    if Path(args.stage0).exists():
        with open(args.stage0, "r", encoding="utf-8") as f:
            stage0_all = json.load(f).get("models", {})
    fair_all: dict[str, Any] = {}
    if Path(args.fairness).exists():
        with open(args.fairness, "r", encoding="utf-8") as f:
            fair_all = json.load(f).get("strategies", {})
    stage0_4b = stage0_all.get("Qwen/Qwen3.5-4B", {})
    stage0_gemma = stage0_all.get("google/gemma-4-E4B-it", {}).get("EN-CoT", {})
    pat_map = stage0_4b.get("PaT", {})
    en_map = stage0_4b.get("EN-CoT", {})
    tc_map = stage0_4b.get("Text-CoT LoRA", {})
    en1024_map = fair_all.get("EN-CoT", {})

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": "Qwen/Qwen3.5-4B + AI-Lang 3.0 Stage 3 (OPLoRA + Compositional-Jamo + OPSD + EP-GRPO/CISPO/SymPy)",
        "phase3c2_skipped": bool(args.skip_phase3c2),
        "peak_vram_gb": peak_vram,
        "contamination_audit": split_meta["contamination_audit"],
        "split_meta": split_meta,
        "oplora_init_audit": init_oplora_audit,
        "oplora_final_audit": final_oplora_audit,
        "active_params": n_active,
        "total_tokens": total_tokens,
        "train_tflops": train_tflops,
        "verifier_calls": verifier_calls,
        "sft_before_opsd": sft_before_opsd,
        "opsd_summary": {
            "sync_interval_m": sync_m,
            "sync_steps": opsd_sync_steps,
            "opt_steps": opsd_opt_step,
            "teacher_priv_sanity_acc": teacher_priv_sanity_acc,
            "rollout_ok": opsd_rollout_ok,
            "rollout_total": opsd_rollout_tot,
            "skipped_trunc": opsd_skipped_trunc,
            "opsd_rolled_back": opsd_rolled_back,
            "mean_reverse_kl": mean_rkl,
            "post_opsd_eval": post_opsd_eval,
        },
        "rl_history": rl_history,
        "domains_t1": {},
        "fprm_sweep": {},
    }

    def _flush() -> None:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    for dom in ("task1b_solve", "gsm8k", "math500", "v1_p3_mix"):
        pat_acc = pat_map.get(dom, {}).get("accuracy")
        res = eval_stage3_domain(
            model, tok, compressor, fprm_block, eval_suites[dom], k_steps=1,
            train_tflops=train_tflops, step_map=step_map, pat_acc=pat_acc,
            run_causal_audit=True, batch_size=8,
        )
        tok_s = max(1e-6, float(res["tokens_per_sample"]))
        lat_s = max(1e-6, float(res["wall_clock_ms"]))
        if dom in en_map:
            res["token_reduction_vs_en_cot"] = float(en_map[dom]["tokens_per_sample"]) / tok_s
            res["latency_speedup_vs_en_cot"] = float(en_map[dom]["wall_clock_ms"]) / lat_s
        if dom in tc_map:
            res["latency_speedup_vs_text_cot"] = float(tc_map[dom]["wall_clock_ms"]) / lat_s
        if dom in stage0_gemma:
            res["latency_speedup_vs_gemma4"] = float(stage0_gemma[dom]["wall_clock_ms"]) / lat_s
        if dom in en1024_map:
            res["latency_speedup_vs_en1024"] = float(en1024_map[dom]["wall_clock_ms"]) / lat_s
            res["token_reduction_vs_en1024"] = float(en1024_map[dom]["tokens_per_sample"]) / tok_s
        payload["domains_t1"][dom] = res
        _flush()
        ca = res["causal_audit"]
        ga = res["geometry_vocab_audit"]
        print(
            f"  [Stage 3 Single-Pass | {dom:12s}] acc={res['accuracy']:.3f} | tok={res['tokens_per_sample']:.1f} "
            f"| lat={res['wall_clock_ms']:.1f}ms | swap={ca['cross_swap_drop']:+.3f} shuf={ca['perm_shuffle_drop']:+.3f} | "
            f"atom_util={ga['codebook_utilization']:.3f} syl_util={ga['syllable_utilization']:.3f} eRank={ga['eRank']:.1f}"
        )

    # Sequence-level uniform FPRM sweep k_steps in {0, 1, 2, 4} (no mixed-depth drift)
    for k_val in (0, 1, 2, 4):
        payload["fprm_sweep"][f"k{k_val}"] = {}
        for dom in ("task1b_solve", "gsm8k", "math500"):
            if k_val == 1 and dom in payload["domains_t1"]:
                payload["fprm_sweep"][f"k{k_val}"][dom] = payload["domains_t1"][dom]
            else:
                payload["fprm_sweep"][f"k{k_val}"][dom] = eval_stage3_domain(
                    model, tok, compressor, fprm_block, eval_suites[dom], k_steps=k_val,
                    train_tflops=train_tflops, step_map=step_map, pat_acc=pat_map.get(dom, {}).get("accuracy"),
                    run_causal_audit=False, batch_size=8,
                )
        _flush()

    fprm_handle.remove()
    del model, compressor, fprm_block
    clear_cuda_cache()
    print(f"\nSaved Stage 3 results to {out_path}")


if __name__ == "__main__":
    main()
