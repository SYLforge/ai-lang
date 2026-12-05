"""AI-Lang 2.0 Stage 4: Pure k=0 OPLoRA Math+Code Training, Goldilocks Budgeting & Macro-Op Evolution.

Architecture:
  - Pure k=0 Qwen/Qwen3.5-4B (NO FPRM mid-layer recurrence, NO OPSD)
  - OPLoRA (k=16) preserving >= 99.999% orthogonal general-intelligence circuits
  - Pure machine product-space primitives: Op-Code(16) x State-Role(8) = 24 slots [248100..248123]
  - True Chunked FP32 EP-GRPO + CISPO (BF16 base_head, FP32 jamo_head, <= 9.0 GB VRAM)
  - Deterministic Verifiers: SymPy NS-PRM (math) + 2s Isolated Sandbox (MBPP code)
  - Goldilocks Dynamic Token Budget (R ~ sqrt(Q) -> easy:96, medium:160, hard:288)
  - Lossless Rollback Macro-Op Evolution (Gen 0 -> Gen 1, auto-rollback if val drop >= 0.5%p)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from peft import get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import LogitsProcessorList

from ai_lang.models import get_text_hidden_size, load_causal_lm, make_text_lora_config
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
from v2_hangul.metrics import compute_efficiency_metrics, estimate_train_tflops, run_four_way_causal_audit
from v2_hangul.stage3_compositional_jamo import (
    COMP_ATOM_COUNT,
    CompositionalJamoCompressor,
    CompositionalSelectiveRepetitionProcessor,
    bits_for_compositional_dual_track,
    compute_compositional_vocab_audit,
    extract_compositional_atoms_and_syllables,
)
from v2_hangul.stage3_expand_cache import build_or_load_s3_compressed_cache
from v2_hangul.stage3_oplora import (
    audit_oplora_interference,
    extract_oplora_svd_cache,
    folded_oplora_eval,
    install_oplora_projections,
)
from v2_hangul.stage3_sympy_prm import verify_reg_equations_sympy
from v2_hangul.stage4_chunked_rl import (
    compute_chunked_fp32_logprobs_no_grad,
    compute_true_chunked_fp32_ep_grpo_cispo_backward,
)
from v2_hangul.stage4_code_sandbox import (
    MBPPExample,
    build_or_load_s4_mbpp_cache,
    extract_python_code,
    verify_mbpp_batch_parallel,
)
from v2_hangul.stage4_goldilocks import fit_sublinear_scaling_law, predict_goldilocks_budget
from v2_hangul.stage4_macro_evolution import (
    RolloutTrace,
    compute_math_code_shared_primitives,
    cull_and_promote_macro_ops,
    mine_reusable_macro_motifs,
    rewrite_z_with_macros,
)

_SYS_S4 = (
    "[AI-Lang 4.0 Machine Mode] You are an autonomous machine reasoning engine operating with Dual-Track discrete primitives "
    "(<Z> machine op/role codes + <REG> exact symbolic math or code invariants </Z>). "
    "Emit minimal exact <REG> invariants inside <Z>...</Z>, then immediately output 'Answer: <result>' "
    "or clean Python code."
)
_SYS_GENERAL = (
    "You are a precise, helpful AI assistant. Follow the user's output format instruction exactly."
)


@dataclass
class CodeMeta:
    test_list: list[str]
    test_setup_code: str


@dataclass
class DirectReplayExample:
    user_query: str
    target_text: str


def _build_in_domain_direct_replay(sft_pool: list[CommExample], seed: int = 101) -> list[DirectReplayExample]:
    """Build 300 non-<Z> direct-mode replay examples strictly from Stage 4 SFT train pool (0% eval overlap)."""
    rng = random.Random(seed + 99)
    replay: list[DirectReplayExample] = []

    gsm_exs = [e for e in sft_pool if e.task_type == "gsm8k"][:120]
    for idx, ex in enumerate(gsm_exs):
        try:
            gold_num = float(str(ex.answer).replace(",", "").strip())
            is_int = abs(gold_num - round(gold_num)) < 1e-6
        except ValueError:
            continue
        offsets = [1, 2, -1, 3, 5, 10, -2, 4]
        distractors: list[str] = []
        for off in offsets:
            cand = gold_num + off
            if cand != gold_num:
                s_c = str(int(round(cand))) if is_int else f"{cand:.2f}"
                if s_c not in distractors:
                    distractors.append(s_c)
            if len(distractors) == 3:
                break
        gold_str = str(int(round(gold_num))) if is_int else f"{gold_num:g}"
        opts = [gold_str] + distractors
        rng.shuffle(opts)
        gold_let = chr(65 + opts.index(gold_str))
        q_clean = ex.receiver_query.replace("Give only the final numeric answer after 'Answer: '.", "").strip()
        mc_prompt = (
            f"Question: {q_clean}\n"
            + "\n".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(opts))
            + "\nAnswer with a single capital letter (A, B, C, or D) only."
        )
        replay.append(DirectReplayExample(user_query=mc_prompt, target_text=gold_let))

    vr_t1b_exs = [e for e in sft_pool if e.task_type in ("task1b_solve", "verifiable_reasoning")][:90]
    for ex in vr_t1b_exs:
        q_txt = f"{ex.receiver_query}\nRespond concisely and end with 'Answer: <final answer>'."
        rat_short = (ex.rationale or "").strip().splitlines()[0][:140]
        tgt = f"{rat_short}\nAnswer: {ex.answer}" if rat_short else f"Answer: {ex.answer}"
        replay.append(DirectReplayExample(user_query=q_txt, target_text=tgt))

    mbpp_exs = [e for e in sft_pool if e.task_type == "mbpp"][:90]
    for ex in mbpp_exs:
        replay.append(DirectReplayExample(user_query=ex.receiver_query, target_text=f"```python\n{ex.rationale.strip()}\n```"))

    rng.shuffle(replay)
    return replay


def _format_chat(tok: Any, user_txt: str, system_txt: str = _SYS_S4) -> str:
    messages = [{"role": "system", "content": system_txt}, {"role": "user", "content": user_txt}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _mbpp_to_comm(ex: MBPPExample) -> tuple[CommExample, CodeMeta]:
    ce = CommExample(
        example_id=ex.example_id,
        task_type="mbpp",
        lang="en",
        sender_input=ex.query,
        receiver_query=ex.query,
        answer=f"```python\n{ex.code.strip()}\n```",
        rationale=ex.code.strip(),
        difficulty=3,
    )
    return ce, CodeMeta(test_list=ex.test_list, test_setup_code=ex.test_setup_code)


def _assemble_stage4_pools(
    comp_cache: dict[str, Any],
    mbpp_cache_path: Path,
    seed: int = 101,
) -> tuple[
    list[CommExample],
    list[CommExample],
    list[CommExample],
    list[CommExample],
    list[CommExample],
    dict[str, list[DualTrackStep]],
    dict[str, CodeMeta],
    dict[str, Any],
]:
    """Assemble strictly disjoint SFT, Gen0 RL, Gen1 RL, Rollback Val, and MBPP Test pools."""
    gsm_all = load_gsm8k_subset("train", max_samples=2100, seed=seed)
    math_all, math_contam = load_math_train_deduped(max_samples=1650, seed=seed, max_sol_chars=1500)
    assert math_contam["final_overlap_count"] == 0, "MATH-500 contamination detected!"

    t1b_all = build_task1b_solve_dataset(350, seed=2026, bilingual=True, split_tag="s4_t1b")
    vr_all = build_verifiable_reasoning_dataset(380, seed=2026, split_tag="s4_vr")
    sym_sft = build_synthetic_symbolic_math_dataset(150, seed=2026, split_tag="s4_sym")

    mbpp_splits, mbpp_contam, mbpp_step_dict = build_or_load_s4_mbpp_cache(mbpp_cache_path, train_seed=seed, eval_seed=42)

    step_map: dict[str, list[DualTrackStep]] = {}
    code_meta: dict[str, CodeMeta] = {}

    # GSM8K splits: 1,750 SFT + 160 Gen0 + 80 Gen1 + 40 Val = 2,030 <= 2,100
    gsm_cache = comp_cache.get("gsm8k", {})
    gsm_verified: list[CommExample] = []
    gsm_rem: list[CommExample] = []
    for ex in gsm_all:
        rec = gsm_cache.get(ex.example_id)
        if rec and rec.get("verified") and 1 <= len(rec.get("steps", [])) <= 6:
            step_map[ex.example_id] = [DualTrackStep(s["concept_text"], s["exact_pivot"]) for s in rec["steps"]]
            gsm_verified.append(ex)
        else:
            step_map[ex.example_id] = extract_cot_steps_and_pivots(ex, include_check_step=False)
            gsm_rem.append(ex)
    gsm_ordered = gsm_verified + gsm_rem
    gsm_sft = gsm_ordered[:1750]
    gsm_gen0 = gsm_ordered[1750:1910]
    gsm_gen1 = gsm_ordered[1910:1990]
    gsm_val = gsm_ordered[1990:2030]

    # MATH splits: 1,100 verified SFT + 160 Gen0 + 80 Gen1 + 40 Val = 1,380 <= 1,650
    math_cache = comp_cache.get("math_train", {})
    math_verified: list[CommExample] = []
    math_rem: list[CommExample] = []
    for ex in math_all:
        rec = math_cache.get(ex.example_id)
        if rec and rec.get("verified") and 2 <= len(rec.get("steps", [])) <= 7:
            step_map[ex.example_id] = [DualTrackStep(s["concept_text"], s["exact_pivot"]) for s in rec["steps"]]
            math_verified.append(ex)
        else:
            step_map[ex.example_id] = extract_cot_steps_and_pivots(ex, include_check_step=False)
            math_rem.append(ex)
    math_sft = math_verified[:1100]
    used_m = {e.example_id for e in math_sft}
    rem_m = [e for e in math_all if e.example_id not in used_m]
    math_gen0 = rem_m[:160] + rem_m[280:320]
    math_gen1 = rem_m[160:240]
    math_val = rem_m[240:280]

    # T1B + VR + Sym
    t1b_sft, t1b_gen0, t1b_gen1 = t1b_all[:280], t1b_all[280:300], t1b_all[304:316]
    vr_sft = vr_all[:280]
    vr_gen0 = vr_all[280:316] + vr_all[334:338]
    vr_gen1 = vr_all[316:334]
    for ex in t1b_sft + t1b_gen0 + t1b_gen1 + vr_sft + vr_gen0 + vr_gen1 + sym_sft:
        step_map[ex.example_id] = extract_cot_steps_and_pivots(ex, include_check_step=False)

    # MBPP coding splits
    mbpp_sft, mbpp_gen0, mbpp_gen1, mbpp_val, mbpp_test = [], [], [], [], []
    for role_lst, dst in (
        (mbpp_splits["sft"], mbpp_sft),
        (mbpp_splits["gen0_rl"], mbpp_gen0),
        (mbpp_splits["gen1_rl"], mbpp_gen1),
        (mbpp_splits["val"], mbpp_val),
        (mbpp_splits["test"], mbpp_test),
    ):
        for mx in role_lst:
            ce, cm = _mbpp_to_comm(mx)
            dst.append(ce)
            code_meta[ce.example_id] = cm
            raw_steps = mbpp_step_dict.get(mx.example_id)
            if raw_steps:
                step_map[ce.example_id] = [DualTrackStep(s["concept_text"], s["exact_pivot"]) for s in raw_steps]

    # Add second pass on first 40 unseen MBPP gen0_rl prompts (0% overlap with sft/gen1/val/test)
    mbpp_gen0_full = list(mbpp_gen0) + list(mbpp_gen0[:40])

    sft_pool = gsm_sft + math_sft + mbpp_sft + t1b_sft + vr_sft + sym_sft
    gen0_pool = gsm_gen0 + math_gen0 + mbpp_gen0_full + vr_gen0 + t1b_gen0
    gen1_pool = gsm_gen1 + math_gen1 + mbpp_gen1 + vr_gen1 + t1b_gen1
    val_pool = gsm_val + math_val + mbpp_val

    rng = random.Random(seed)
    rng.shuffle(sft_pool)
    rng.shuffle(gen0_pool)
    rng.shuffle(gen1_pool)

    # Pairwise ID disjointness guard across all splits & frozen eval suites
    id_sets = [
        {e.example_id for e in sft_pool},
        {e.example_id for e in gen0_pool},
        {e.example_id for e in gen1_pool},
        {e.example_id for e in val_pool},
        {e.example_id for e in mbpp_test},
    ]
    for i in range(len(id_sets)):
        for j in range(i + 1, len(id_sets)):
            assert not (id_sets[i] & id_sets[j]), f"Split overlap between pool {i} and {j}"

    split_meta = {
        "math_contamination": math_contam,
        "mbpp_contamination": mbpp_contam,
        "sft_total": len(sft_pool),
        "sft_breakdown": {
            "gsm8k": len(gsm_sft),
            "math_train_verified": len(math_sft),
            "mbpp": len(mbpp_sft),
            "task1b_solve": len(t1b_sft),
            "vr": len(vr_sft),
            "synthetic_math": len(sym_sft),
        },
        "gen0_rl_unique": len({e.example_id for e in gen0_pool}),
        "gen0_rl_total": len(gen0_pool),
        "gen1_rl_total": len(gen1_pool),
        "rollback_val_total": len(val_pool),
        "mbpp_test_total": len(mbpp_test),
        "pairwise_disjoint_verified": True,
    }
    return sft_pool, gen0_pool, gen1_pool, val_pool, mbpp_test, step_map, code_meta, split_meta


def _build_pass1_step_hiddens(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    device: torch.device,
    step_map: dict[str, list[DualTrackStep]],
) -> tuple[list[list[DualTrackStep]], list[torch.Tensor], int]:
    steps_per_ex = [
        step_map.get(ex.example_id) or extract_cot_steps_and_pivots(ex, include_check_step=False)
        for ex in examples
    ]
    ids_batch: list[list[int]] = []
    pos_per_ex: list[list[int]] = []
    tot_tokens = 0
    for ex, steps in zip(examples, steps_per_ex):
        cur_ids = tok.encode(_format_chat(tok, ex.receiver_query), add_special_tokens=False)[:448]
        pos_list: list[int] = []
        for st in steps:
            seg = tok.encode(f" {st.concept_text}", add_special_tokens=False)[:32]
            if not seg:
                seg = [tok.eos_token_id]
            cur_ids.extend(seg)
            pos_list.append(len(cur_ids) - 1)
        ids_batch.append(cur_ids)
        pos_per_ex.append(pos_list)
        tot_tokens += len(cur_ids)

    max_l = max(len(x) for x in ids_batch)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    inp = torch.full((len(examples), max_l), pad_id, dtype=torch.long, device=device)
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
    compressor: CompositionalJamoCompressor,
) -> dict[str, Any]:
    lora_cpu = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if ".policy." in n and "lora_" in n}
    return {
        "lora": lora_cpu,
        "jamo_embed": emb_wrap.jamo_embed.weight.detach().cpu().clone(),
        "jamo_head": head_wrap.jamo_head.weight.detach().cpu().clone(),
        "compressor": {k: v.detach().cpu().clone() for k, v in compressor.state_dict().items()},
    }


def _restore_cpu_snapshot(
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    compressor: CompositionalJamoCompressor,
    snap: dict[str, Any],
    target_adapter: str = "policy",
    requires_grad: bool = True,
) -> None:
    lora_cpu: dict[str, torch.Tensor] = snap["lora"]
    marker = f".{target_adapter}."
    for n, p in model.named_parameters():
        if marker in n:
            pol_n = n.replace(marker, ".policy.")
            if pol_n in lora_cpu:
                p.data.copy_(lora_cpu[pol_n].to(device=p.device, dtype=p.dtype))
            p.requires_grad_(requires_grad)
    with torch.no_grad():
        if target_adapter == "policy":
            emb_wrap.jamo_embed.weight.copy_(
                snap["jamo_embed"].to(device=emb_wrap.jamo_embed.weight.device, dtype=emb_wrap.jamo_embed.weight.dtype)
            )
            head_wrap.jamo_head.weight.copy_(
                snap["jamo_head"].to(device=head_wrap.jamo_head.weight.device, dtype=head_wrap.jamo_head.weight.dtype)
            )
            compressor.load_state_dict({k: v.to(device=emb_wrap.jamo_embed.weight.device) for k, v in snap["compressor"].items()})


def _save_stage4_ckpt(
    ckpt_dir: Path,
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    compressor: CompositionalJamoCompressor,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("policy")
    model.save_pretrained(str(ckpt_dir / "lora"), selected_adapters=["policy"])
    state = {
        "jamo_embed": emb_wrap.jamo_embed.state_dict(),
        "jamo_head": head_wrap.jamo_head.state_dict(),
        "compressor": compressor.state_dict(),
    }
    if extra_meta:
        state["meta"] = extra_meta
    torch.save(state, ckpt_dir / "stage4_state.pt")


def _load_stage4_ckpt(
    ckpt_dir: Path,
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    compressor: CompositionalJamoCompressor,
    device: torch.device,
) -> dict[str, Any]:
    adapter_file = ckpt_dir / "lora" / "policy" / "adapter_model.safetensors"
    if not adapter_file.exists():
        adapter_file = ckpt_dir / "lora" / "adapter_model.safetensors"
    state_file = ckpt_dir / "stage4_state.pt"
    if not adapter_file.exists() or not state_file.exists():
        raise FileNotFoundError(f"Incomplete Stage 4 checkpoint in {ckpt_dir}")
    sd = load_file(str(adapter_file), device="cpu")
    load_res = set_peft_model_state_dict(model, sd, adapter_name="policy")
    assert not load_res.unexpected_keys, f"Unexpected keys: {load_res.unexpected_keys[:5]}"
    miss = [k for k in load_res.missing_keys if "lora_" in k and ".policy." in k]
    assert not miss, f"Missing policy keys: {miss[:5]}"
    st = torch.load(state_file, map_location=device, weights_only=False)
    emb_wrap.jamo_embed.load_state_dict(st["jamo_embed"])
    head_wrap.jamo_head.load_state_dict(st["jamo_head"])
    compressor.load_state_dict(st["compressor"])
    return st.get("meta", {})


def _verify_examples_batch(
    examples: list[CommExample],
    ans_texts: list[str],
    code_meta: dict[str, CodeMeta],
) -> tuple[list[float], list[bool]]:
    """Verify mixed Math/VR/T1B and MBPP coding outputs deterministically."""
    acc_out = [0.0] * len(examples)
    syntax_out = [False] * len(examples)
    code_indices: list[int] = []
    code_items: list[tuple[str, list[str], str]] = []

    for i, (ex, txt) in enumerate(zip(examples, ans_texts)):
        if ex.task_type == "mbpp":
            cm = code_meta[ex.example_id]
            code_indices.append(i)
            code_items.append((txt, cm.test_list, cm.test_setup_code))
        else:
            acc_out[i] = 1.0 if verify_answer(txt, ex.answer, ex.task_type) else 0.0

    if code_items:
        res_list = verify_mbpp_batch_parallel(code_items, timeout_s=2.0, max_workers=4)
        for idx, res in zip(code_indices, res_list):
            acc_out[idx] = 1.0 if res.passed else 0.0
            syntax_out[idx] = bool(res.syntax_ok)
    return acc_out, syntax_out


@torch.no_grad()
def eval_stage4_domain(
    model: Any,
    tok: Any,
    compressor: CompositionalJamoCompressor,
    examples: list[CommExample],
    code_meta: dict[str, CodeMeta],
    train_tflops: float,
    step_map: dict[str, list[DualTrackStep]],
    pat_acc: float | None = None,
    run_causal_audit: bool = True,
    collect_levels: bool = False,
) -> dict[str, Any]:
    """Evaluate Stage 4 pure k=0 inference with Goldilocks budget & optional 4-way causal audit."""
    model.eval()
    compressor.eval()
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Keep eval jamo_head temporarily BF16 for clean parity with Stage 0-3 inference latency
    head_wrap = model.get_output_embeddings()
    saved_jamo_dtype = None
    if isinstance(head_wrap, DualTrackLMHeadWrapper) and head_wrap.jamo_head.weight.dtype != torch.bfloat16:
        saved_jamo_dtype = head_wrap.jamo_head.weight.dtype
        head_wrap.jamo_head.to(dtype=torch.bfloat16)

    # Group indices by Goldilocks budget tier to eliminate cross-tier padding waste
    indexed = list(enumerate(examples))
    tier_info = [predict_goldilocks_budget(ex.receiver_query, tok) for ex in examples]
    indexed.sort(key=lambda pair: tier_info[pair[0]][1])

    correct_flags: list[bool] = [False] * len(examples)
    tok_counts: list[int] = [0] * len(examples)
    bits_list: list[float] = [0.0] * len(examples)
    lats: list[float] = [0.0] * len(examples)
    z_blocks: list[list[int]] = [[] for _ in examples]
    all_atoms: list[int] = []
    all_syllables: list[int] = []
    sym_eq_tot, sym_ok_tot = 0, 0
    code_syntax_ok_cnt, code_tot_cnt = 0, 0
    tier_counts: Counter[str] = Counter()

    try:
        with folded_oplora_eval(model, "policy"):
            # Process contiguous chunks of same max budget (batch size 8)
            pos = 0
            while pos < len(indexed):
                chunk = indexed[pos : pos + 8]
                # Keep uniform budget inside batch by splitting on tier change if needed
                first_budget = tier_info[chunk[0][0]][1]
                same_chunk = [c for c in chunk if tier_info[c[0]][1] == first_budget]
                pos += len(same_chunk)

                batch_ex = [ex for _, ex in same_chunk]
                for orig_i, _ in same_chunk:
                    tier_counts[tier_info[orig_i][0]] += 1

                prompts = [_format_chat(tok, ex.receiver_query) for ex in batch_ex]
                enc = tok(
                    prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False
                ).to(device)
                plen = enc["input_ids"].shape[1]
                lp = LogitsProcessorList(
                    [CompositionalSelectiveRepetitionProcessor(prompt_len=plen, jamo_penalty=1.05, max_reg_tokens=48)]
                )
                _reset_stale_rope_deltas(model)
                t0 = time.perf_counter()
                gen = model.generate(
                    **enc,
                    max_new_tokens=first_budget,
                    do_sample=False,
                    repetition_penalty=1.0,
                    logits_processor=lp,
                    pad_token_id=pad_id,
                    eos_token_id=tok.eos_token_id,
                )
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(same_chunk))

                b_ans_txts: list[str] = []
                b_z_list: list[list[int]] = []
                b_out_ids: list[list[int]] = []
                for seq in gen:
                    oids = []
                    for tid in seq[plen:].tolist():
                        if tid in (pad_id, tok.eos_token_id):
                            break
                        oids.append(int(tid))
                    z_ids, _, ans_txt = split_generated_z_and_answer(oids, tok)
                    b_out_ids.append(oids)
                    b_z_list.append(z_ids)
                    b_ans_txts.append(ans_txt)

                accs, syn_flags = _verify_examples_batch(batch_ex, b_ans_txts, code_meta)
                for (orig_i, ex), oids, z_ids, is_ok, syn_ok in zip(same_chunk, b_out_ids, b_z_list, accs, syn_flags):
                    atoms, syls = extract_compositional_atoms_and_syllables(z_ids)
                    z_blocks[orig_i] = z_ids if z_ids else [ID_Z_START, ID_Z_END]
                    all_atoms.extend(atoms)
                    all_syllables.extend(syls)
                    correct_flags[orig_i] = bool(is_ok > 0.5)
                    tok_counts[orig_i] = len(oids)
                    bits_list[orig_i] = bits_for_compositional_dual_track(oids, tok)
                    lats[orig_i] = dt_ms
                    if ex.task_type == "mbpp":
                        code_tot_cnt += 1
                        code_syntax_ok_cnt += int(syn_ok)
                    else:
                        s_res = verify_reg_equations_sympy(z_ids, tok, timeout_s=0.10)
                        sym_eq_tot += s_res.n_eq
                        sym_ok_tot += s_res.n_ok

            lat_chunks: list[torch.Tensor] = []
            for start in range(0, min(len(examples), 48), 8):
                sub = examples[start : start + 8]
                _, h_list, _ = _build_pass1_step_hiddens(model, tok, sub, device, step_map)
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
                    preds_all: list[str] = []
                    for start in range(0, len(examples), 8):
                        batch = examples[start : start + 8]
                        b_z = mod_z[start : start + 8]
                        seq_ids = [
                            tok.encode(_format_chat(tok, ex.receiver_query), add_special_tokens=False) + z
                            for ex, z in zip(batch, b_z)
                        ]
                        max_l = max(len(x) for x in seq_ids)
                        inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
                        msk = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
                        for bi, s in enumerate(seq_ids):
                            inp[bi, -len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                            msk[bi, -len(s) :] = 1
                        _reset_stale_rope_deltas(model)
                        is_mbpp_b = batch[0].task_type == "mbpp"
                        if is_mbpp_b:
                            rem_budgets = [
                                max(48, predict_goldilocks_budget(ex.receiver_query, tok)[1] - len(z))
                                for ex, z in zip(batch, b_z)
                            ]
                            max_ans_t = max(rem_budgets)
                        else:
                            rem_budgets = [36] * len(batch)
                            max_ans_t = 36
                        gen_kw: dict[str, Any] = {
                            "input_ids": inp,
                            "attention_mask": msk,
                            "max_new_tokens": max_ans_t,
                            "do_sample": False,
                            "repetition_penalty": 1.0,
                            "pad_token_id": pad_id,
                            "eos_token_id": tok.eos_token_id,
                        }
                        if mode == "ablation":
                            gen_kw["suppress_tokens"] = list(range(ID_Z_START, ID_Z_START + 4 + COMP_ATOM_COUNT))
                        rgen = model.generate(**gen_kw)
                        for bi, rseq in enumerate(rgen):
                            end_idx = max_l + rem_budgets[bi]
                            preds_all.append(tok.decode(rseq[max_l:end_idx], skip_special_tokens=True).strip())
                    accs_m, _ = _verify_examples_batch(examples, preds_all, code_meta)
                    return float(sum(accs_m)) / float(max(1, len(examples)))

                audit_dict = run_four_way_causal_audit(_audit_fn, pat_acc=pat_acc).to_dict()
    finally:
        if saved_jamo_dtype is not None and isinstance(head_wrap, DualTrackLMHeadWrapper):
            head_wrap.jamo_head.to(dtype=saved_jamo_dtype)

    eff = compute_efficiency_metrics(correct_flags, tok_counts, bits_list, lats, pat_acc=pat_acc)
    eff["train_tflops"] = train_tflops
    eff["verifier_calls"] = len(examples)
    vocab = compute_compositional_vocab_audit(all_atoms, all_syllables, hidden_vecs=hidden_vecs)
    atom_counter = Counter(all_atoms)
    eff["goldilocks_tier_counts"] = dict(tier_counts)
    eff["sympy_step_pass_rate"] = float(sym_ok_tot) / float(sym_eq_tot) if sym_eq_tot > 0 else None
    eff["sympy_eqs_checked"] = sym_eq_tot
    if code_tot_cnt > 0:
        eff["code_syntax_valid_rate"] = float(code_syntax_ok_cnt) / float(code_tot_cnt)
    eff["causal_audit"] = audit_dict
    eff["geometry_vocab_audit"] = vocab
    eff["atom_counts_map"] = {int(k): int(v) for k, v in atom_counter.items()}
    eff["top_atom_counts"] = atom_counter.most_common(12)

    if collect_levels:
        per_lv: dict[str, Any] = {}
        for lv in range(1, 6):
            idxs = [i for i, ex in enumerate(examples) if int(ex.difficulty) == lv]
            per_lv[str(lv)] = {
                "count": len(idxs),
                "accuracy": sum(float(correct_flags[i]) for i in idxs) / float(max(1, len(idxs))),
                "tokens_per_sample": sum(tok_counts[i] for i in idxs) / float(max(1, len(idxs))),
                "wall_clock_ms": sum(lats[i] for i in idxs) / float(max(1, len(idxs))),
            }
        eff["per_level"] = per_lv
    return eff


def _run_ep_grpo_phase(
    model: Any,
    tok: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    compressor: CompositionalJamoCompressor,
    opt_rl: Any,
    rl_params: list[Any],
    pool: list[CommExample],
    code_meta: dict[str, CodeMeta],
    group_size: int,
    freeze_gates: bool,
    target_rho: float,
    lambda_dual: float,
    dual_lr: float,
    total_tokens_ref: list[int],
    verifier_calls_ref: list[int],
    vram_limit_gb: float,
    phase_tag: str,
    dapo_filter: bool = True,
    rft_anchor_weight: float = 0.25,
    kl_beta: float = 0.025,
    temperature: float = 0.80,
    n_rl_epochs: int = 2,
    sched_rl: Any | None = None,
) -> tuple[dict[str, float], float, list[RolloutTrace]]:
    """Run one True Chunked FP32 EP-GRPO+CISPO+DAPO+RFT loop collecting all rollout traces."""
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    compressor.freeze_type_gate(freeze_gates)

    # Sort softly by (task_type=='mbpp', budget) inside blocks of 16 so paired prompts share similar lengths
    pool_ordered: list[CommExample] = []
    for blk in range(0, len(pool), 16):
        sub = list(pool[blk : blk + 16])
        sub.sort(key=lambda e: (1 if e.task_type == "mbpp" else 0, predict_goldilocks_budget(e.receiver_query, tok)[1]))
        pool_ordered.extend(sub)

    p_acc, p_rho, p_atom_rho = [], [], []
    sym_eq_cnt, sym_ok_cnt, sym_to_cnt = 0, 0, 0
    silent_rescued_tot, dapo_skipped_tot, rft_anchored_tot = 0, 0, 0
    traces: list[RolloutTrace] = []

    for mb_start in range(0, len(pool_ordered), 4):
        mb_prompts = pool_ordered[mb_start : mb_start + 4]
        rollout_records: list[dict[str, Any]] = []

        for b2 in range(0, len(mb_prompts), 2):
            p_batch = mb_prompts[b2 : b2 + 2]
            prompts = [_format_chat(tok, ex.receiver_query) for ex in p_batch]
            enc = tok(
                prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False
            ).to(device)
            p_len = enc["input_ids"].shape[1]
            rep_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
            rep_msk = enc["attention_mask"].repeat_interleave(group_size, dim=0)
            lp = LogitsProcessorList(
                [CompositionalSelectiveRepetitionProcessor(prompt_len=p_len, jamo_penalty=1.05, max_reg_tokens=48)]
            )
            max_bud = max(predict_goldilocks_budget(ex.receiver_query, tok)[1] for ex in p_batch)

            model.set_adapter("policy")
            model.eval()
            with torch.no_grad(), folded_oplora_eval(model, "policy"):
                _reset_stale_rope_deltas(model)
                gen = model.generate(
                    input_ids=rep_ids,
                    attention_mask=rep_msk,
                    max_new_tokens=max_bud,
                    do_sample=True,
                    temperature=float(temperature),
                    top_p=0.95,
                    logits_processor=lp,
                    pad_token_id=pad_id,
                    eos_token_id=tok.eos_token_id,
                )

            for pk, ex in enumerate(p_batch):
                gen_k = gen[pk * group_size : (pk + 1) * group_size]
                valid_p = enc["input_ids"][pk][enc["attention_mask"][pk] == 1]
                trim_p = int(valid_p.shape[0])
                ex_bud = predict_goldilocks_budget(ex.receiver_query, tok)[1]

                g_seqs, z_lists, ans_txts = [], [], []
                for g in range(group_size):
                    g_ids = []
                    for tid in gen_k[g, p_len:].tolist():
                        g_ids.append(int(tid))
                        if tid == tok.eos_token_id:
                            break
                    if not g_ids:
                        g_ids = [tok.eos_token_id]
                    z_ids, _, ans_txt = split_generated_z_and_answer(g_ids, tok)
                    g_seqs.append(g_ids)
                    z_lists.append(z_ids)
                    ans_txts.append(ans_txt)

                accs_k, syn_k = _verify_examples_batch([ex] * group_size, ans_txts, code_meta)
                verifier_calls_ref[0] += group_size

                tot_r, ratios, ver_spans_list, acc_eff_k = [], [], [], []
                for g_ids, z_ids, ans_txt, is_ok, syn_ok in zip(g_seqs, z_lists, ans_txts, accs_k, syn_k):
                    atoms_g, _ = extract_compositional_atoms_and_syllables(z_ids)
                    rho_g = float(len(z_ids)) / float(max(1, len(g_ids)))
                    atom_rho_g = float(len(atoms_g)) / float(max(1, len(g_ids)))

                    # Valid <Z> structure gate prevents RL from bypassing Dual-Track thinking
                    has_valid_z = (len(z_ids) >= 6) and (ID_REG in z_ids)
                    is_ok_eff = float(is_ok) if has_valid_z else 0.0

                    if ex.task_type == "mbpp":
                        spans_g: list[tuple[int, int]] = []
                        if is_ok_eff > 0.5:
                            z_txt = tok.decode(z_ids, skip_special_tokens=True) if z_ids else ""
                            m_fn = re.search(r"def\s+([A-Za-z_]\w*)", extract_python_code(ans_txt))
                            bonus = 0.10 if (m_fn and m_fn.group(1) in z_txt) else 0.0
                        elif syn_ok and has_valid_z:
                            bonus = 0.08
                        else:
                            bonus = 0.0
                    else:
                        s_res = verify_reg_equations_sympy(g_ids, tok, timeout_s=0.10)
                        sym_eq_cnt += s_res.n_eq
                        sym_ok_cnt += s_res.n_ok
                        sym_to_cnt += s_res.n_timeout
                        bonus = s_res.r_sym if has_valid_z else 0.0
                        spans_g = s_res.verified_token_spans

                    len_pen = 0.05 * max(0.0, float(len(g_ids)) / float(max(1, ex_bud)) - 0.75)
                    rew = is_ok_eff * (1.0 - len_pen) + bonus

                    tot_r.append(rew)
                    acc_eff_k.append(is_ok_eff)
                    ratios.append(rho_g)
                    ver_spans_list.append(spans_g)
                    p_acc.append(is_ok)
                    p_rho.append(rho_g)
                    p_atom_rho.append(atom_rho_g)
                    traces.append(
                        RolloutTrace(
                            example_id=ex.example_id,
                            domain=("code" if ex.task_type == "mbpp" else "math"),
                            z_ids=z_ids,
                            reward=rew,
                            is_correct=(is_ok_eff > 0.5),
                        )
                    )

                # DAPO dynamic filtering fast-skip: never push blindly DOWN on all-wrong groups
                if dapo_filter and max(acc_eff_k) < 0.5:
                    dapo_skipped_tot += 1
                    continue

                gen_lens = [len(gs) for gs in g_seqs]
                max_g = max(1, max(gen_lens))
                seq_full = torch.full((group_size, trim_p + max_g), pad_id, dtype=torch.long, device=device)
                tok_mask = torch.zeros((group_size, max_g), dtype=torch.float32, device=device)
                ver_mask = torch.zeros((group_size, max_g), dtype=torch.float32, device=device)
                for g, (gs, gl, spans) in enumerate(zip(g_seqs, gen_lens, ver_spans_list)):
                    seq_full[g, :trim_p] = valid_p
                    seq_full[g, trim_p : trim_p + gl] = torch.tensor(gs, dtype=torch.long, device=device)
                    tok_mask[g, :gl] = 1.0
                    for s_i, e_i in spans:
                        ver_mask[g, s_i : min(e_i, gl)] = 1.0
                total_tokens_ref[0] += int(seq_full.numel())

                model.set_adapter("teacher")
                ref_lp, _ = compute_chunked_fp32_logprobs_no_grad(
                    model, emb_wrap, head_wrap, seq_full, trim_p, max_g, chunk_size=16
                )
                model.set_adapter("policy")
                old_lp, _ = compute_chunked_fp32_logprobs_no_grad(
                    model, emb_wrap, head_wrap, seq_full, trim_p, max_g, chunk_size=16
                )

                rollout_records.append(
                    {
                        "seq_full": seq_full,
                        "tok_mask": tok_mask,
                        "ver_mask": ver_mask,
                        "ref_lp": ref_lp.detach(),
                        "old_lp": old_lp.detach(),
                        "rewards": torch.tensor(tot_r, dtype=torch.float32, device=device),
                        "acc_rewards": torch.tensor(acc_eff_k, dtype=torch.float32, device=device),
                        "trim_p": trim_p,
                        "max_g": max_g,
                    }
                )

        if not rollout_records:
            continue

        for _rl_ep in range(int(n_rl_epochs)):
            opt_rl.zero_grad(set_to_none=True)
            model.set_adapter("policy")
            for n, p in model.named_parameters():
                if ".policy." in n:
                    p.requires_grad_(True)
                elif ".teacher." in n:
                    p.requires_grad_(False)
            for p in emb_wrap.jamo_embed.parameters():
                p.requires_grad_(True)
            for p in head_wrap.jamo_head.parameters():
                p.requires_grad_(True)
            model.train()

            n_rec = max(1, len(rollout_records))
            used_backward = False
            for rec in rollout_records:
                st_rl = compute_true_chunked_fp32_ep_grpo_cispo_backward(
                    model=model,
                    emb_wrap=emb_wrap,
                    head_wrap=head_wrap,
                    full_ids=rec["seq_full"],
                    prompt_len=rec["trim_p"],
                    gen_len=rec["max_g"],
                    old_lp=rec["old_lp"],
                    ref_lp=rec["ref_lp"],
                    rewards=rec["rewards"],
                    acc_rewards=rec["acc_rewards"],
                    tok_mask=rec["tok_mask"],
                    verified_step_mask=rec["ver_mask"],
                    chunk_size=16,
                    loss_scale=float(n_rec),
                    silent_scale=0.25,
                    kl_beta=float(kl_beta),
                    dapo_filter=bool(dapo_filter),
                    rft_anchor_weight=float(rft_anchor_weight),
                )
                if st_rl.get("dapo_skipped", 0.0) < 0.5:
                    used_backward = True
                if _rl_ep == 0:
                    silent_rescued_tot += int(st_rl["silent_rescued"])
                    rft_anchored_tot += int(st_rl.get("rft_applied", 0.0))
            if used_backward:
                torch.nn.utils.clip_grad_norm_(rl_params, 1.0)
                opt_rl.step()
                if sched_rl is not None:
                    sched_rl.step()

    clear_cuda_cache()
    vram_now = check_vram_guard(vram_limit_gb, phase_tag)
    stats = {
        "rollout_accuracy": sum(p_acc) / float(max(1, len(p_acc))),
        "mean_latent_ratio": sum(p_rho) / float(max(1, len(p_rho))),
        "mean_atom_ratio": sum(p_atom_rho) / float(max(1, len(p_atom_rho))),
        "lambda_dual": float(lambda_dual),
        "sympy_eqs_checked": float(sym_eq_cnt),
        "sympy_eqs_passed": float(sym_ok_cnt),
        "sympy_timeouts": float(sym_to_cnt),
        "silent_groups_rescued": float(silent_rescued_tot),
        "dapo_skipped_groups": float(dapo_skipped_tot),
        "rft_anchored_groups": float(rft_anchored_tot),
        "peak_vram_gb": vram_now,
    }
    return stats, lambda_dual, traces


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Lang 2.0 Stage 4 Math+Code & Macro Evolution")
    parser.add_argument("--output", type=str, default="results/v2_hangul/stage4_general_and_macro.json")
    parser.add_argument("--svd-cache", type=str, default="v2_hangul/cache/oplora_uv_k16.pt")
    parser.add_argument("--comp-cache", type=str, default="v2_hangul/cache/s3_teacher_compressed.json")
    parser.add_argument("--mbpp-cache", type=str, default="v2_hangul/cache/s4_mbpp_compressed.json")
    parser.add_argument("--baselines-cache", type=str, default="v2_hangul/cache/s4_baselines.json")
    parser.add_argument("--stage0", type=str, default="results/v2_hangul/stage0_language_map.json")
    parser.add_argument("--fairness", type=str, default="results/v2_hangul/stage2_5_ko_en_fairness.json")
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--vram-limit-gb", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-sft", type=str, default=None)
    parser.add_argument("--resume-gen0", type=str, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    clear_cuda_cache()

    svd_cache = extract_oplora_svd_cache(Path(args.svd_cache), model_id="Qwen/Qwen3.5-4B", k=16)
    comp_cache = build_or_load_s3_compressed_cache(Path(args.comp_cache), seed=101)
    sft_pool, gen0_pool, gen1_pool, val_pool, mbpp_test, step_map, code_meta, split_meta = _assemble_stage4_pools(
        comp_cache, Path(args.mbpp_cache), seed=101
    )
    eval_suites = get_frozen_eval_suites()
    eval_suites["mbpp"] = mbpp_test  # type: ignore[index]

    print(
        f"Stage 4 Pools | SFT={split_meta['sft_total']} | Gen0_RL={split_meta['gen0_rl_total']} x G={args.group_size} | "
        f"Gen1_RL={split_meta['gen1_rl_total']} x G={args.group_size} | RollbackVal={split_meta['rollback_val_total']} | "
        f"MATH-500 Overlaps=0 | MBPP Overlaps=0"
    )

    model, tok = load_causal_lm("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = make_text_lora_config(model, r=32, alpha=64)
    model = get_peft_model(model, lora_cfg, adapter_name="policy")
    attached_oplora = install_oplora_projections(model, svd_cache, adapter_names=("policy",))
    init_oplora_audit = audit_oplora_interference(model, "policy")
    assert init_oplora_audit["max_rho_k"] < 1e-5

    dim = get_text_hidden_size(model)
    emb_wrap, head_wrap = install_dual_track_overlay(model, codebook_size=COMP_ATOM_COUNT)
    # Strict Stage 4 Memory Rule: base_head remains BF16 (saves 1.27 GB), ONLY jamo_head is FP32!
    head_wrap.jamo_head.to(dtype=torch.float32)
    compressor = CompositionalJamoCompressor(hidden_size=dim, bottleneck_dim=128).to(device="cuda", dtype=torch.float32)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    overlay_params = list(emb_wrap.jamo_embed.parameters()) + list(head_wrap.jamo_head.parameters())
    comp_params = list(compressor.parameters())
    all_sft_params = comp_params + overlay_params + lora_params
    n_active = sum(p.numel() for p in all_sft_params)

    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    total_tokens_ref = [0]
    verifier_calls_ref = [0]
    peak_vram = check_vram_guard(args.vram_limit_gb, "s4_init")

    # --- Phase 4B-1: Pure k=0 Multi-Domain SFT (Math + Code) ---
    sft_pre_rl: dict[str, Any] = {}
    if args.resume_sft and not args.resume_gen0:
        print(f"=== [Phase 4B-1] Resuming SFT from {args.resume_sft} ===")
        meta_sft = _load_stage4_ckpt(Path(args.resume_sft), model, emb_wrap, head_wrap, compressor, device)
        head_wrap.jamo_head.to(dtype=torch.float32)
        resumed_oplora = audit_oplora_interference(model, "policy")
        assert resumed_oplora["max_rho_k"] < 1e-5, f"OPLoRA resume audit violation: {resumed_oplora}"
        total_tokens_ref[0] = int(meta_sft.get("total_tokens", 0))
        sft_pre_rl = meta_sft.get("sft_pre_rl", {})
    elif not args.resume_gen0:
        batch_size, grad_accum = 4, 4
        est_steps = max(1, args.sft_epochs * (((len(sft_pool) + batch_size - 1) // batch_size + grad_accum - 1) // grad_accum))
        warmup_s = max(1, int(0.05 * est_steps))

        def _lr_lam(step: int) -> float:
            if step < warmup_s:
                return float(step + 1) / float(warmup_s)
            prog = min(1.0, max(0.0, float(step - warmup_s) / float(max(1, est_steps - warmup_s))))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        opt_sft = bnb.optim.AdamW8bit(
            [
                {"params": comp_params, "lr": 1.0e-3},
                {"params": overlay_params, "lr": 8.0e-4},
                {"params": lora_params, "lr": 1.8e-4},
            ],
            weight_decay=0.01,
        )
        sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, lr_lambda=_lr_lam)
        print(f"\n=== [Phase 4B-1] Pure k=0 OPLoRA (layers={attached_oplora}) Math+Code SFT (N={len(sft_pool)}, ep={args.sft_epochs}) ===")

        def _run_sft_step(sub: list[CommExample]) -> None:
            steps_per_ex, h_list, p1_toks = _build_pass1_step_hiddens(model, tok, sub, device, step_map)
            total_tokens_ref[0] += p1_toks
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

                x_ids = tok.encode(_format_chat(tok, ex.receiver_query), add_special_tokens=False)[:448]
                y_str = f"```python\n{ex.rationale.strip()}\n```{tok.eos_token}" if ex.task_type == "mbpp" else f"Answer: {ex.answer}{tok.eos_token}"
                y_ids = tok.encode(y_str, add_special_tokens=False)[:320]

                z_parts: list[torch.Tensor] = [e_z_start]
                z_seq: list[int] = [ID_Z_START]
                for si, st in enumerate(steps):
                    z_parts.append(ste_op[si : si + 1])
                    z_parts.append(ste_rl[si : si + 1])
                    z_seq.append(int(op_ids[si]))
                    z_seq.append(int(rl_ids[si]))
                    if st.exact_pivot.strip():
                        piv_ids = tok.encode(f" {st.exact_pivot.strip()}", add_special_tokens=False)[:48]
                        if piv_ids:
                            z_parts.append(e_reg)
                            z_parts.append(emb_wrap(torch.tensor(piv_ids, dtype=torch.long, device=device)))
                            z_seq.append(ID_REG)
                            z_seq.extend(piv_ids)
                z_parts.append(e_z_end)
                z_seq.append(ID_Z_END)

                e_x = emb_wrap(torch.tensor(x_ids, dtype=torch.long, device=device))
                e_y = emb_wrap(torch.tensor(y_ids, dtype=torch.long, device=device))
                p2_embs.append(torch.cat([e_x] + z_parts + [e_y], dim=0))
                p2_lbls.append(torch.tensor([-100] * (len(x_ids) + len(z_seq)) + y_ids, dtype=torch.long, device=device))

                p3_full = x_ids + z_seq + y_ids
                p3_lbl = [-100] * len(x_ids) + z_seq + y_ids
                p3_ids.append(p3_full)
                p3_lbls.append(p3_lbl)
                total_tokens_ref[0] += p2_embs[-1].shape[0] + len(p3_full)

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

        def _run_direct_replay_step(rep_sub: list[DirectReplayExample]) -> None:
            r_ids, r_lbls = [], []
            for rex in rep_sub:
                px = tok.encode(_format_chat(tok, rex.user_query, system_txt=_SYS_GENERAL), add_special_tokens=False)[:448]
                py = tok.encode(f"{rex.target_text}{tok.eos_token}", add_special_tokens=False)[:320]
                r_ids.append(px + py)
                r_lbls.append([-100] * len(px) + py)
                total_tokens_ref[0] += len(r_ids[-1])
            max_lr = max(len(x) for x in r_ids)
            b_idr = torch.full((len(rep_sub), max_lr), pad_id, dtype=torch.long, device=device)
            b_mskr = torch.zeros((len(rep_sub), max_lr), dtype=torch.long, device=device)
            b_lblr = torch.full((len(rep_sub), max_lr), -100, dtype=torch.long, device=device)
            for bi, (s, l) in enumerate(zip(r_ids, r_lbls)):
                b_idr[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                b_mskr[bi, : len(s)] = 1
                b_lblr[bi, : len(s)] = torch.tensor(l, dtype=torch.long, device=device)
            _reset_stale_rope_deltas(model)
            ce_r = compute_sparse_causal_loss(model, emb_wrap, head_wrap, b_mskr, b_lblr, input_ids=b_idr)
            (ce_r / float(grad_accum)).backward()

        direct_replay_pool = _build_in_domain_direct_replay(sft_pool, seed=args.seed)
        print(f"  [Mode-Gating Replay Pool] N={len(direct_replay_pool)} (100% in-domain train, 0% general eval overlap)")

        for ep in range(args.sft_epochs):
            model.train()
            compressor.train()
            perm = torch.randperm(len(sft_pool)).tolist()
            rep_perm = torch.randperm(len(direct_replay_pool)).tolist()
            rep_cursor = 0
            opt_sft.zero_grad(set_to_none=True)
            step_cnt = 0
            for b_i, s in enumerate(range(0, len(sft_pool), batch_size)):
                sub = [sft_pool[i] for i in perm[s : s + batch_size]]
                try:
                    _run_sft_step(sub)
                    step_cnt += 1
                    if b_i % 12 == 0 and direct_replay_pool:
                        r_idxs = [rep_perm[(rep_cursor + k) % len(rep_perm)] for k in range(min(batch_size, len(rep_perm)))]
                        rep_cursor += len(r_idxs)
                        _run_direct_replay_step([direct_replay_pool[ri] for ri in r_idxs])
                        step_cnt += 1
                except torch.cuda.OutOfMemoryError:
                    opt_sft.zero_grad(set_to_none=True)
                    clear_cuda_cache()
                    if len(sub) > 2:
                        batch_size = 2
                        grad_accum = 8
                        for s0 in range(0, len(sub), 2):
                            _run_sft_step(sub[s0 : s0 + 2])
                            step_cnt += 1
                    else:
                        raise
                if step_cnt % grad_accum == 0 or (s + batch_size) >= len(sft_pool):
                    torch.nn.utils.clip_grad_norm_(all_sft_params, 1.0)
                    opt_sft.step()
                    sched_sft.step()
                    opt_sft.zero_grad(set_to_none=True)
            clear_cuda_cache()
            vram_ep = check_vram_guard(args.vram_limit_gb, f"s4_sft_ep{ep}")
            peak_vram = max(peak_vram, vram_ep)
            print(f"  [Phase 4B-1 SFT Epoch {ep+1}/{args.sft_epochs}] VRAM={vram_ep:.2f}GB")

        # Save SFT checkpoint immediately after epoch loop BEFORE Pre-RL eval
        _save_stage4_ckpt(
            Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage4_SFT"),
            model, emb_wrap, head_wrap, compressor,
            extra_meta={"total_tokens": total_tokens_ref[0], "sft_pre_rl": sft_pre_rl},
        )
        tflops_sft = estimate_train_tflops(n_active, total_tokens_ref[0])
        for dom in ("gsm8k", "math500", "mbpp"):
            ev = eval_stage4_domain(
                model, tok, compressor, eval_suites[dom], code_meta, tflops_sft, step_map, run_causal_audit=False
            )
            sft_pre_rl[dom] = {"accuracy": ev["accuracy"], "tokens_per_sample": ev["tokens_per_sample"], "wall_clock_ms": ev["wall_clock_ms"]}
            print(f"  [Phase 4B-1 Pre-RL | {dom:8s}] acc={ev['accuracy']:.3f} | tok={ev['tokens_per_sample']:.1f} | lat={ev['wall_clock_ms']:.1f}ms")
        _save_stage4_ckpt(
            Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage4_SFT"),
            model, emb_wrap, head_wrap, compressor,
            extra_meta={"total_tokens": total_tokens_ref[0], "sft_pre_rl": sft_pre_rl},
        )
        clear_cuda_cache()

    # Attach frozen "teacher" slot as reference anchor for EP-GRPO+CISPO
    model.add_adapter("teacher", lora_cfg)
    install_oplora_projections(model, svd_cache, adapter_names=("teacher",))
    rl_params = lora_params + overlay_params

    # --- Phase 4B-2: Gen 0 True Chunked FP32 EP-GRPO + CISPO (480 x G=4) ---
    rl_history: list[dict[str, float]] = []
    gen0_traces: list[RolloutTrace] = []
    val_gen0: dict[str, Any] = {}

    if args.resume_gen0:
        print(f"\n=== [Phase 4B-2] Resuming Gen 0 from {args.resume_gen0} ===")
        meta_g0 = _load_stage4_ckpt(Path(args.resume_gen0), model, emb_wrap, head_wrap, compressor, device)
        head_wrap.jamo_head.to(dtype=torch.float32)
        resumed_oplora = audit_oplora_interference(model, "policy")
        assert resumed_oplora["max_rho_k"] < 1e-5, f"OPLoRA resume audit violation: {resumed_oplora}"
        total_tokens_ref[0] = int(meta_g0.get("total_tokens", 0))
        verifier_calls_ref[0] = int(meta_g0.get("verifier_calls", 0))
        sft_pre_rl = meta_g0.get("sft_pre_rl", sft_pre_rl)
        rl_history = list(meta_g0.get("rl_history", []))
        val_gen0 = meta_g0.get("val_gen0", {})
        raw_traces = meta_g0.get("gen0_traces", [])
        gen0_traces = [RolloutTrace(**t) for t in raw_traces]
    else:
        ref_snap_0 = _snapshot_policy_to_cpu(model, emb_wrap, head_wrap, compressor)
        _restore_cpu_snapshot(model, emb_wrap, head_wrap, compressor, ref_snap_0, target_adapter="teacher", requires_grad=False)
        opt_rl0 = bnb.optim.AdamW8bit(rl_params, lr=7.0e-6, weight_decay=0.01)
        total_rl0_steps = max(1, (len(gen0_pool) // 4) * 2)

        def _rl0_lam(step: int) -> float:
            prog = min(1.0, max(0.0, float(step) / float(total_rl0_steps)))
            return (2.0 / 7.0) + (5.0 / 7.0) * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_rl0 = torch.optim.lr_scheduler.LambdaLR(opt_rl0, lr_lambda=_rl0_lam)

        half_g0 = len(gen0_pool) // 2
        lambda_dual = 0.0
        for sub_id, frz, p_sub in ((1, True, gen0_pool[:half_g0]), (2, True, gen0_pool[half_g0:])):
            print(f"\n=== [Phase 4B-2 Gen 0 RL-P{sub_id}] DAPO+RFT (Gates=FROZEN) | Prompts={len(p_sub)} G={args.group_size} ===")
            st, lambda_dual, tr = _run_ep_grpo_phase(
                model, tok, emb_wrap, head_wrap, compressor, opt_rl0, rl_params,
                p_sub, code_meta, args.group_size, frz, 0.0, lambda_dual, 0.0,
                total_tokens_ref, verifier_calls_ref, args.vram_limit_gb, f"gen0_p{sub_id}",
                dapo_filter=True, rft_anchor_weight=0.25, kl_beta=0.025,
                temperature=0.80, n_rl_epochs=2, sched_rl=sched_rl0,
            )
            st["generation"] = 0.0
            st["phase"] = float(sub_id)
            rl_history.append(st)
            gen0_traces.extend(tr)
            peak_vram = max(peak_vram, float(st["peak_vram_gb"]))
            print(
                f"  [Gen 0 P{sub_id} Done] acc={st['rollout_accuracy']:.3f} | rho={st['mean_latent_ratio']:.3f} | "
                f"sym={int(st['sympy_eqs_passed'])}/{int(st['sympy_eqs_checked'])} | "
                f"dapo_skip={int(st['dapo_skipped_groups'])} rft={int(st['rft_anchored_groups'])} | VRAM={st['peak_vram_gb']:.2f}GB"
            )

        tflops_g0 = estimate_train_tflops(n_active, total_tokens_ref[0])
        val_ev0 = eval_stage4_domain(
            model, tok, compressor, val_pool, code_meta, tflops_g0, step_map, run_causal_audit=False
        )
        # Domain-specific rollback val breakdown
        val_gen0 = {"overall_acc": val_ev0["accuracy"], "tokens_per_sample": val_ev0["tokens_per_sample"], "wall_clock_ms": val_ev0["wall_clock_ms"]}
        print(f"  [Gen 0 Rollback Val (N={len(val_pool)})] overall_acc={val_gen0['overall_acc']:.3f} | tok={val_gen0['tokens_per_sample']:.1f}")
        _save_stage4_ckpt(
            Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage4_Gen0"),
            model, emb_wrap, head_wrap, compressor,
            extra_meta={
                "total_tokens": total_tokens_ref[0],
                "verifier_calls": verifier_calls_ref[0],
                "sft_pre_rl": sft_pre_rl,
                "rl_history": rl_history,
                "val_gen0": val_gen0,
                "gen0_traces": [
                    {"example_id": t.example_id, "domain": t.domain, "z_ids": t.z_ids, "reward": t.reward, "is_correct": t.is_correct}
                    for t in gen0_traces
                ],
            },
        )
        clear_cuda_cache()

    # --- Phase 4C: Gen 0 -> Gen 1 Lossless Rollback Macro-Op Evolution ---
    gen0_cpu_snap = _snapshot_policy_to_cpu(model, emb_wrap, head_wrap, compressor)
    motifs, gen0_atom_counts = mine_reusable_macro_motifs(
        gen0_traces, min_len=2, max_len=4, min_distinct_problems=2, top_k=4
    )
    macro_map, macro_meta = cull_and_promote_macro_ops(
        emb_wrap, head_wrap, gen0_atom_counts, motifs, allowed_k=(4,)
    )
    print(
        f"\n=== [Phase 4C Macro Evolution] Mined={len(motifs)} | Promoted={macro_meta['promoted_count']} "
        f"(CrossDomain={macro_meta['cross_domain_macro_count']}) | Culled={macro_meta['culled_rel_slots']} ==="
    )

    if macro_meta["promoted_count"] > 0:
        # Micro-align newly FVT-initialized Macro-Op slots over macro-rewritten verified Gen 0 traces (<REG> invariant!)
        good_traces = [t for t in gen0_traces if t.is_correct]
        random.Random(args.seed).shuffle(good_traces)
        ex_by_id = {e.example_id: e for e in gen0_pool}
        opt_ma = bnb.optim.AdamW8bit(
            [
                {"params": overlay_params, "lr": 1.5e-4},
                {"params": lora_params, "lr": 5.0e-6},
            ],
            weight_decay=0.01,
        )
        model.set_adapter("policy")
        for n, p in model.named_parameters():
            if ".policy." in n:
                p.requires_grad_(True)
        for p in overlay_params:
            p.requires_grad_(True)
        model.train()
        aligned_cnt = 0
        for s0 in range(0, min(128, len(good_traces)), 4):
            sub_tr = good_traces[s0 : s0 + 4]
            seqs, lbls = [], []
            for tr in sub_tr:
                ex = ex_by_id.get(tr.example_id)
                if ex is None:
                    continue
                x_ids = tok.encode(_format_chat(tok, ex.receiver_query), add_special_tokens=False)[:448]
                z_rw = rewrite_z_with_macros(tr.z_ids, macro_map)
                y_str = f"```python\n{ex.rationale.strip()}\n```{tok.eos_token}" if ex.task_type == "mbpp" else f"Answer: {ex.answer}{tok.eos_token}"
                y_ids = tok.encode(y_str, add_special_tokens=False)[:320]
                seqs.append(x_ids + z_rw + y_ids)
                lbls.append([-100] * len(x_ids) + z_rw + y_ids)
                total_tokens_ref[0] += len(seqs[-1])
            if not seqs:
                continue
            max_l = max(len(x) for x in seqs)
            b_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
            b_msk = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            b_lbl = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
            for bi, (sq, lb) in enumerate(zip(seqs, lbls)):
                b_ids[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
                b_msk[bi, : len(sq)] = 1
                b_lbl[bi, : len(sq)] = torch.tensor(lb, dtype=torch.long, device=device)
            opt_ma.zero_grad(set_to_none=True)
            _reset_stale_rope_deltas(model)
            ce_ma = compute_sparse_causal_loss(model, emb_wrap, head_wrap, b_msk, b_lbl, input_ids=b_ids)
            ce_ma.backward()
            torch.nn.utils.clip_grad_norm_(overlay_params + lora_params, 1.0)
            opt_ma.step()
            aligned_cnt += len(seqs)
        clear_cuda_cache()
        print(f"  [Phase 4C FVT Micro-Align] aligned_traces={aligned_cnt} (<REG> 100% invariant)")

        # Gen 1 RL (240 x G=6)
        ref_snap_1 = _snapshot_policy_to_cpu(model, emb_wrap, head_wrap, compressor)
        _restore_cpu_snapshot(model, emb_wrap, head_wrap, compressor, ref_snap_1, target_adapter="teacher", requires_grad=False)
        opt_rl1 = bnb.optim.AdamW8bit(rl_params, lr=6.0e-6, weight_decay=0.01)
        st_g1, _, _ = _run_ep_grpo_phase(
            model, tok, emb_wrap, head_wrap, compressor, opt_rl1, rl_params,
            gen1_pool, code_meta, args.group_size, True, 0.0, 0.0, 0.0,
            total_tokens_ref, verifier_calls_ref, args.vram_limit_gb, "gen1_rl",
            dapo_filter=True, rft_anchor_weight=0.20, kl_beta=0.03,
            temperature=0.80, n_rl_epochs=2,
        )
        st_g1["generation"] = 1.0
        st_g1["phase"] = 1.0
        rl_history.append(st_g1)
        peak_vram = max(peak_vram, float(st_g1["peak_vram_gb"]))
        print(
            f"  [Gen 1 RL Done] acc={st_g1['rollout_accuracy']:.3f} | rho={st_g1['mean_latent_ratio']:.3f} | "
            f"sym={int(st_g1['sympy_eqs_passed'])}/{int(st_g1['sympy_eqs_checked'])} | "
            f"dapo_skip={int(st_g1['dapo_skipped_groups'])} rft={int(st_g1['rft_anchored_groups'])} | VRAM={st_g1['peak_vram_gb']:.2f}GB"
        )

    tflops_g1 = estimate_train_tflops(n_active, total_tokens_ref[0])
    val_ev1 = eval_stage4_domain(model, tok, compressor, val_pool, code_meta, tflops_g1, step_map, run_causal_audit=False)
    val_gen1 = {"overall_acc": val_ev1["accuracy"], "tokens_per_sample": val_ev1["tokens_per_sample"], "wall_clock_ms": val_ev1["wall_clock_ms"]}
    val_delta = float(val_gen1["overall_acc"]) - float(val_gen0["overall_acc"])
    rolled_back = val_delta < -0.005
    if rolled_back:
        print(
            f"  [Phase 4C Lossless Rollback TRIGGERED] Gen1 val={val_gen1['overall_acc']:.3f} < "
            f"Gen0 val={val_gen0['overall_acc']:.3f} - 0.005 (delta={val_delta:+.3f}) -> Restoring Gen 0!"
        )
        _restore_cpu_snapshot(model, emb_wrap, head_wrap, compressor, gen0_cpu_snap, target_adapter="policy", requires_grad=False)
    else:
        print(f"  [Phase 4C Gate PASS] Gen1 val={val_gen1['overall_acc']:.3f} vs Gen0 val={val_gen0['overall_acc']:.3f} (delta={val_delta:+.3f})")

    clear_cuda_cache()
    compressor.freeze_type_gate(False)
    model.set_adapter("policy")
    final_oplora_audit = audit_oplora_interference(model, "policy")
    assert final_oplora_audit["max_rho_k"] < 1e-5, f"OPLoRA final audit violation: {final_oplora_audit}"
    print(f"\n[OPLoRA Final Audit] max_rho_k={final_oplora_audit['max_rho_k']:.2e} (< 1e-5 PASS)")

    _save_stage4_ckpt(
        Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage4_Final"),
        model, emb_wrap, head_wrap, compressor,
        extra_meta={"oplora_audit": final_oplora_audit, "rolled_back": rolled_back},
    )

    peak_vram = max(peak_vram, check_vram_guard(args.vram_limit_gb, "s4_final"))
    train_tflops = estimate_train_tflops(n_active, total_tokens_ref[0])

    # Load baselines
    stage0_all: dict[str, Any] = {}
    if Path(args.stage0).exists():
        with open(args.stage0, "r", encoding="utf-8") as f:
            stage0_all = json.load(f).get("models", {})
    fair_all: dict[str, Any] = {}
    if Path(args.fairness).exists():
        with open(args.fairness, "r", encoding="utf-8") as f:
            fair_all = json.load(f).get("strategies", {})
    s4_base: dict[str, Any] = {}
    if Path(args.baselines_cache).exists():
        with open(args.baselines_cache, "r", encoding="utf-8") as f:
            s4_base = json.load(f)

    stage0_4b = stage0_all.get("Qwen/Qwen3.5-4B", {})
    pat_map = stage0_4b.get("PaT", {})
    en_map = stage0_4b.get("EN-CoT", {})
    tc_map = stage0_4b.get("Text-CoT LoRA", {})
    en1024_map = fair_all.get("EN-CoT", {})
    mbpp_base = s4_base.get("mbpp_en_cot", {})

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": "Qwen/Qwen3.5-4B + AI-Lang 4.0 (Pure k=0 + OPLoRA + Goldilocks + Chunked-FP32 RL + Macro-Op)",
        "peak_vram_gb": peak_vram,
        "split_meta": split_meta,
        "oplora_init_audit": init_oplora_audit,
        "oplora_final_audit": final_oplora_audit,
        "active_params": n_active,
        "total_tokens": total_tokens_ref[0],
        "train_tflops": train_tflops,
        "verifier_calls": verifier_calls_ref[0],
        "sft_pre_rl": sft_pre_rl,
        "rl_history": rl_history,
        "macro_evolution": {
            "lineage": macro_meta,
            "val_gen0": val_gen0,
            "val_gen1": val_gen1,
            "val_delta": val_delta,
            "rolled_back": rolled_back,
        },
        "domains": {},
        "math500_sublinear_scaling": {},
        "math_code_shared_primitives": {},
    }

    def _flush() -> None:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    math_atom_accum: Counter[int] = Counter()
    code_atom_accum: Counter[int] = Counter()

    for dom in ("task1b_solve", "gsm8k", "math500", "v1_p3_mix", "mbpp"):
        pat_acc = pat_map.get(dom, {}).get("accuracy")
        res = eval_stage4_domain(
            model, tok, compressor, eval_suites[dom], code_meta, train_tflops, step_map,
            pat_acc=pat_acc, run_causal_audit=True, collect_levels=(dom == "math500"),
        )
        tok_s = max(1e-6, float(res["tokens_per_sample"]))
        lat_s = max(1e-6, float(res["wall_clock_ms"]))
        if dom in en_map:
            res["token_reduction_vs_en_cot"] = float(en_map[dom]["tokens_per_sample"]) / tok_s
            res["latency_speedup_vs_en_cot"] = float(en_map[dom]["wall_clock_ms"]) / lat_s
        if dom in tc_map:
            res["latency_speedup_vs_text_cot"] = float(tc_map[dom]["wall_clock_ms"]) / lat_s
        if dom in en1024_map:
            res["latency_speedup_vs_en1024"] = float(en1024_map[dom]["wall_clock_ms"]) / lat_s
            res["token_reduction_vs_en1024"] = float(en1024_map[dom]["tokens_per_sample"]) / tok_s
        if dom == "mbpp" and mbpp_base:
            res["baseline_en_cot"] = mbpp_base
            res["token_reduction_vs_en_cot"] = float(mbpp_base["tokens_per_sample"]) / tok_s
            res["latency_speedup_vs_en_cot"] = float(mbpp_base["wall_clock_ms"]) / lat_s

        amap = res.pop("atom_counts_map", {})
        if dom in ("gsm8k", "math500"):
            for k_a, v_a in amap.items():
                math_atom_accum[int(k_a)] += int(v_a)
        elif dom == "mbpp":
            for k_a, v_a in amap.items():
                code_atom_accum[int(k_a)] += int(v_a)

        payload["domains"][dom] = res
        _flush()
        ca = res["causal_audit"]
        ga = res["geometry_vocab_audit"]
        print(
            f"  [Stage 4 Final | {dom:12s}] acc={res['accuracy']:.3f} | tok={res['tokens_per_sample']:.1f} | "
            f"lat={res['wall_clock_ms']:.1f}ms | swap={ca['cross_swap_drop']:+.3f} shuf={ca['perm_shuffle_drop']:+.3f} | "
            f"util={ga['codebook_utilization']:.3f} tiers={res['goldilocks_tier_counts']}"
        )

    # Fit MATH-500 sublinear scaling law (1 - kappa) against EN-1024 per-level tokens
    m_levels = payload["domains"]["math500"].get("per_level", {})
    en_levels = s4_base.get("math500_en1024_levels", {})
    if m_levels and en_levels:
        en_t_map = {int(lv): float(en_levels[lv]["tokens_per_sample"]) for lv in en_levels if lv in m_levels}
        ai_t_map = {int(lv): float(m_levels[lv]["tokens_per_sample"]) for lv in m_levels if lv in en_levels}
        payload["math500_sublinear_scaling"] = {
            "en1024_levels": en_levels,
            "ai_lang_levels": m_levels,
            "fit": fit_sublinear_scaling_law(en_t_map, ai_t_map),
        }

    # Quantify Math-Code Shared-Leg Primitives
    payload["math_code_shared_primitives"] = compute_math_code_shared_primitives(
        dict(math_atom_accum), dict(code_atom_accum)
    )
    _flush()

    del model, compressor
    clear_cuda_cache()
    print(f"\nSaved Stage 4 results to {out_path} (Peak VRAM={peak_vram:.2f}GB)")


if __name__ == "__main__":
    main()
