"""Stage 4 Track 4A: Zero-Forgetting General Intelligence Audit & Frozen MBPP / MATH-500 L1-L5 Baselines.

Evaluates:
  - MMLU (stratified 200 across 57 subjects)
  - ARC-Challenge (200 test items)
  - BBH (150 items across 15 diverse subtasks)
comparing Base `Qwen/Qwen3.5-4B`, `Stage 3 3C1 (k=0)`, and `Stage 4 Final (k=0)`,
plus caches `Base EN-CoT` on frozen `MBPP test (100)` and `Base EN-1024` per-level (L1..L5)
on frozen `MATH-500 (100)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
from peft import get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
from safetensors.torch import load_file

from ai_lang.models import load_causal_lm, make_text_lora_config
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_hangul.data import load_gsm8k_subset, load_math500_stratified, load_math_train_deduped, verify_answer
from v2_hangul.dual_track import ID_Z_START, install_dual_track_overlay
from v2_hangul.stage3_compositional_jamo import COMP_ATOM_COUNT
from v2_hangul.stage3_oplora import extract_oplora_svd_cache, folded_oplora_eval, install_oplora_projections
from v2_hangul.stage4_code_sandbox import (
    build_or_load_s4_mbpp_cache,
    load_mbpp_disjoint_splits,
    verify_mbpp_batch_parallel,
)

_BBH_TASKS = [
    "boolean_expressions",
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "logical_deduction_five_objects",
    "movie_recommendation",
    "navigate",
    "object_counting",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "snarks",
    "sports_understanding",
]

_SYS_GENERAL = (
    "You are a precise, helpful AI assistant. Follow the user's output format instruction exactly."
)
_SYS_CODE_BASE = (
    "You are an expert Python programmer. Think briefly if needed, then provide the clean, complete Python function."
)
_SYS_MATH_BASE = (
    "Solve the math problem step by step concisely in English, and place the final answer in \\boxed{...}."
)


def _format_chat(tok: Any, system_txt: str, user_txt: str) -> str:
    messages = [{"role": "system", "content": system_txt}, {"role": "user", "content": user_txt}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _norm_sha(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8")).hexdigest()[:24]


def _load_general_eval_suites(seed: int = 42) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    from datasets import load_dataset

    # 1. MMLU (200 stratified across 57 subjects)
    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for row in mmlu_ds:
        by_subj.setdefault(str(row["subject"]), []).append(dict(row))
    rng_m = random.Random(seed)
    subjects = sorted(by_subj.keys())
    for s in subjects:
        rng_m.shuffle(by_subj[s])
    mmlu_items: list[dict[str, Any]] = []
    idx_map = {s: 0 for s in subjects}
    while len(mmlu_items) < 200:
        progressed = False
        for s in subjects:
            i = idx_map[s]
            if i < len(by_subj[s]):
                row = by_subj[s][i]
                idx_map[s] = i + 1
                ch = row["choices"]
                opts = "\n".join(f"{chr(65 + k)}. {str(ch[k]).strip()}" for k in range(len(ch)))
                gold_letter = chr(65 + int(row["answer"]))
                prompt = (
                    f"Subject: {s.replace('_', ' ')}\n"
                    f"Question: {str(row['question']).strip()}\n{opts}\n"
                    "Answer with a single capital letter (A, B, C, or D) only."
                )
                mmlu_items.append({"id": f"mmlu_{len(mmlu_items):03d}", "prompt": prompt, "gold": gold_letter, "raw_q": str(row["question"])})
                progressed = True
                if len(mmlu_items) >= 200:
                    break
        if not progressed:
            break

    # 2. ARC-Challenge (200 test samples)
    arc_ds = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    rng_a = random.Random(seed)
    rng_a.shuffle(arc_ds)
    arc_items: list[dict[str, Any]] = []
    num_to_let = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    for idx, row in enumerate(arc_ds[:200]):
        labels = [num_to_let.get(str(l).strip(), str(l).strip().upper()) for l in row["choices"]["label"]]
        texts = [str(t).strip() for t in row["choices"]["text"]]
        opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
        raw_ans = str(row["answerKey"]).strip().upper()
        gold_lbl = num_to_let.get(raw_ans, raw_ans)
        prompt = (
            f"Question: {str(row['question']).strip()}\n{opts}\n"
            f"Answer with a single capital letter ({'/'.join(labels)}) only."
        )
        arc_items.append({"id": f"arc_{idx:03d}", "prompt": prompt, "gold": gold_lbl, "labels": labels, "raw_q": str(row["question"])})

    # 3. BBH (15 subtasks x 10 = 150 items)
    bbh_items: list[dict[str, Any]] = []
    rng_b = random.Random(seed)
    for task_name in _BBH_TASKS:
        rows = list(load_dataset("lukaemon/bbh", task_name, split="test"))
        rng_b.shuffle(rows)
        for j, row in enumerate(rows[:10]):
            inp_txt = str(row["input"]).strip()
            tgt = str(row["target"]).strip()
            prompt = f"{inp_txt}\nRespond concisely and end with 'Answer: <final answer>'."
            bbh_items.append({"id": f"bbh_{task_name}_{j:02d}", "prompt": prompt, "gold": tgt, "raw_q": inp_txt})

    # Verify zero contamination against Stage 1-4 training sets
    train_shas: set[str] = set()
    for ex in load_gsm8k_subset("train", max_samples=2100, seed=101):
        train_shas.add(_norm_sha(ex.receiver_query))
    math_tr, _ = load_math_train_deduped(max_samples=1650, seed=101, max_sol_chars=1500)
    for ex in math_tr:
        train_shas.add(_norm_sha(ex.receiver_query))
    mbpp_splits, _ = load_mbpp_disjoint_splits(train_seed=101, eval_seed=42)
    for ex in mbpp_splits["sft"] + mbpp_splits["gen0_rl"] + mbpp_splits["gen1_rl"]:
        train_shas.add(_norm_sha(ex.prompt))

    eval_shas = {_norm_sha(it["raw_q"]) for it in (mmlu_items + arc_items + bbh_items)}
    overlaps = len(train_shas & eval_shas)
    assert overlaps == 0, f"General benchmark overlap detected: {overlaps}"

    contam = {
        "mmlu_count": len(mmlu_items),
        "arc_count": len(arc_items),
        "bbh_count": len(bbh_items),
        "train_overlap_count": overlaps,
        "zero_contamination": True,
    }
    return {"mmlu": mmlu_items, "arc_challenge": arc_items, "bbh": bbh_items}, contam


def _extract_mc_letter(text: str, valid_letters: list[str] | None = None) -> str:
    letters = valid_letters or ["A", "B", "C", "D", "E"]
    pat = "|".join(re.escape(l) for l in letters)
    s = text.strip()
    m0 = re.match(rf"^\(?({pat})\)?(?:[\s\.\):]|$)", s, flags=re.IGNORECASE)
    if m0:
        return m0.group(1).upper()
    m1 = re.findall(rf"(?:Answer|Choice|정답)\s*[:：]?\s*\(?({pat})\)?\b", s, flags=re.IGNORECASE)
    if m1:
        return m1[-1].upper()
    m2 = re.findall(rf"\b({pat})\b", s, flags=re.IGNORECASE)
    return m2[-1].upper() if m2 else ""


def _match_bbh_answer(pred: str, gold: str) -> bool:
    s = pred.strip()
    m = re.findall(r"(?:Answer|Final Answer)\s*[:：]\s*([^\n]+)", s, flags=re.IGNORECASE)
    cand = m[-1].strip() if m else (s.splitlines()[-1].strip() if s else "")

    def _norm(x: str) -> str:
        x = x.strip().strip(".").strip()
        if len(x) == 3 and x.startswith("(") and x.endswith(")"):
            x = x[1]
        return x.lower()

    if _norm(cand) == _norm(gold):
        return True
    # Check bare trailing letter if gold is "(A)" etc.
    if re.fullmatch(r"\([A-Za-z]\)", gold.strip()):
        let = gold.strip()[1].upper()
        if _extract_mc_letter(cand, ["A", "B", "C", "D", "E", "F", "G"]) == let:
            return True
    return False


@torch.no_grad()
def evaluate_general_suite(
    model: Any,
    tok: Any,
    suites: dict[str, list[dict[str, Any]]],
    batch_size: int = 16,
    suppress_z: bool = False,
) -> dict[str, Any]:
    """Evaluate MMLU (200), ARC-Challenge (200), BBH (150) & verify stray `<Z>` token rate."""
    model.eval()
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out: dict[str, Any] = {}
    accs: list[float] = []
    z_block_ids = list(range(ID_Z_START, ID_Z_START + 4 + COMP_ATOM_COUNT)) if suppress_z else None

    for dom, max_tok in (("mmlu", 16), ("arc_challenge", 16), ("bbh", 256)):
        items = suites[dom]
        ok = 0
        stray_z = 0
        tot_toks = 0
        lats: list[float] = []
        bs = 8 if max_tok > 32 else batch_size
        for start in range(0, len(items), bs):
            batch = items[start : start + bs]
            prompts = [_format_chat(tok, _SYS_GENERAL, it["prompt"]) for it in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False).to(device)
            plen = enc["input_ids"].shape[1]
            _reset_stale_rope_deltas(model)
            t0 = time.perf_counter()
            gen_kw: dict[str, Any] = {
                **enc,
                "max_new_tokens": max_tok,
                "do_sample": False,
                "repetition_penalty": 1.0,
                "pad_token_id": pad_id,
                "eos_token_id": tok.eos_token_id,
            }
            if z_block_ids is not None:
                gen_kw["suppress_tokens"] = z_block_ids
            gen = model.generate(**gen_kw)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0 / float(len(batch))
            for it, seq in zip(batch, gen):
                oids = [int(t) for t in seq[plen:].tolist() if t not in (pad_id, tok.eos_token_id)]
                tot_toks += len(oids)
                stray_z += sum(1 for t in oids if t >= ID_Z_START)
                txt = tok.decode([t for t in oids if t < ID_Z_START], skip_special_tokens=True).strip()
                if dom in ("mmlu", "arc_challenge"):
                    pred = _extract_mc_letter(txt, it.get("labels"))
                    ok += int(pred == it["gold"])
                else:
                    ok += int(_match_bbh_answer(txt, it["gold"]))
                lats.append(dt)
        acc = float(ok) / float(max(1, len(items)))
        accs.append(acc)
        out[dom] = {
            "accuracy": acc,
            "correct": ok,
            "total": len(items),
            "avg_tokens": float(tot_toks) / float(max(1, len(items))),
            "wall_clock_ms": sum(lats) / float(max(1, len(lats))),
            "stray_z_token_count": stray_z,
            "stray_z_token_rate": float(stray_z) / float(max(1, tot_toks)),
        }
        print(f"  [{dom:14s}] acc={acc:.3f} ({ok}/{len(items)}) | stray_z={stray_z}/{tot_toks} | lat={out[dom]['wall_clock_ms']:.1f}ms")

    out["macro_avg_acc"] = sum(accs) / float(len(accs))
    return out


@torch.no_grad()
def _build_or_load_base_baselines(
    model: Any,
    tok: Any,
    cache_path: Path,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Evaluate Base Qwen3.5-4B EN-CoT on MBPP test (100) and EN-1024 per-level on MATH-500 (100)."""
    if cache_path.exists() and not rebuild:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "mbpp_en_cot" in data and "math500_en1024_levels" in data:
            print(f"[S4 Baselines Cache] Reusing {cache_path}")
            return data

    model.eval()
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # 1. Base EN-CoT on frozen MBPP test (100)
    mbpp_splits, mbpp_audit = load_mbpp_disjoint_splits(train_seed=101, eval_seed=42, test_count=100)
    mbpp_test = mbpp_splits["test"]
    mbpp_preds: list[str] = []
    mbpp_toks: list[int] = []
    mbpp_lats: list[float] = []
    print("=== [S4 Baselines] Evaluating Base Qwen3.5-4B EN-CoT on MBPP test (100) ===")
    for start in range(0, len(mbpp_test), 8):
        batch = mbpp_test[start : start + 8]
        prompts = [_format_chat(tok, _SYS_CODE_BASE, ex.query) for ex in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False).to(device)
        plen = enc["input_ids"].shape[1]
        _reset_stale_rope_deltas(model)
        t0 = time.perf_counter()
        gen = model.generate(
            **enc, max_new_tokens=512, do_sample=False, repetition_penalty=1.0,
            pad_token_id=pad_id, eos_token_id=tok.eos_token_id,
        )
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / float(len(batch))
        for seq in gen:
            oids = [int(t) for t in seq[plen:].tolist() if t not in (pad_id, tok.eos_token_id)]
            mbpp_toks.append(len(oids))
            mbpp_preds.append(tok.decode(oids, skip_special_tokens=True))
            mbpp_lats.append(dt)

    ver = verify_mbpp_batch_parallel(
        [(p, ex.test_list, ex.test_setup_code) for p, ex in zip(mbpp_preds, mbpp_test)],
        timeout_s=2.0,
        max_workers=4,
    )
    mbpp_acc = float(sum(1 for r in ver if r.passed)) / float(max(1, len(mbpp_test)))
    mbpp_summary = {
        "accuracy": mbpp_acc,
        "passed": sum(1 for r in ver if r.passed),
        "total": len(mbpp_test),
        "tokens_per_sample": sum(mbpp_toks) / float(len(mbpp_toks)),
        "wall_clock_ms": sum(mbpp_lats) / float(len(mbpp_lats)),
        "contamination_audit": mbpp_audit,
    }
    print(f"  [Base EN-CoT | MBPP test] acc={mbpp_acc:.3f} | tok={mbpp_summary['tokens_per_sample']:.1f} | lat={mbpp_summary['wall_clock_ms']:.1f}ms")

    # 2. Base EN-1024 per-level (L1..L5) on frozen MATH-500 (100)
    m500 = load_math500_stratified(max_samples=100, seed=42)
    lv_ok: dict[int, list[float]] = {i: [] for i in range(1, 6)}
    lv_tok: dict[int, list[int]] = {i: [] for i in range(1, 6)}
    lv_lat: dict[int, list[float]] = {i: [] for i in range(1, 6)}
    print("=== [S4 Baselines] Evaluating Base Qwen3.5-4B EN-1024 on MATH-500 (100) ===")
    for start in range(0, len(m500), 8):
        batch = m500[start : start + 8]
        prompts = [_format_chat(tok, _SYS_MATH_BASE, ex.receiver_query) for ex in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False).to(device)
        plen = enc["input_ids"].shape[1]
        _reset_stale_rope_deltas(model)
        t0 = time.perf_counter()
        gen = model.generate(
            **enc, max_new_tokens=1024, do_sample=False, repetition_penalty=1.0,
            pad_token_id=pad_id, eos_token_id=tok.eos_token_id,
        )
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / float(len(batch))
        for ex, seq in zip(batch, gen):
            oids = [int(t) for t in seq[plen:].tolist() if t not in (pad_id, tok.eos_token_id)]
            txt = tok.decode(oids, skip_special_tokens=True)
            lv = int(ex.difficulty)
            lv_ok[lv].append(float(verify_answer(txt, ex.answer, "math500")))
            lv_tok[lv].append(len(oids))
            lv_lat[lv].append(dt)

    m_levels = {}
    for lv in range(1, 6):
        m_levels[str(lv)] = {
            "count": len(lv_ok[lv]),
            "accuracy": sum(lv_ok[lv]) / float(max(1, len(lv_ok[lv]))),
            "tokens_per_sample": sum(lv_tok[lv]) / float(max(1, len(lv_tok[lv]))),
            "wall_clock_ms": sum(lv_lat[lv]) / float(max(1, len(lv_lat[lv]))),
        }
    tot_acc = sum(x for xs in lv_ok.values() for x in xs) / float(len(m500))
    tot_tok = sum(x for xs in lv_tok.values() for x in xs) / float(len(m500))
    print(f"  [Base EN-1024 | MATH-500] acc={tot_acc:.3f} | tok={tot_tok:.1f} | per-level tok={[round(m_levels[str(i)]['tokens_per_sample'], 1) for i in range(1, 6)]}")

    payload = {
        "model": "Qwen/Qwen3.5-4B",
        "mbpp_en_cot": mbpp_summary,
        "math500_en1024_overall": {"accuracy": tot_acc, "tokens_per_sample": tot_tok},
        "math500_en1024_levels": m_levels,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def _load_ckpt_into_model(
    ckpt_dir: Path,
    svd_cache: dict[str, Any],
    base_model: Any,
) -> tuple[Any, Any]:
    """Attach OPLoRA k=16 + DualTrack overlay and load saved LoRA/overlay checkpoint cleanly (k=0)."""
    lora_cfg = make_text_lora_config(base_model, r=32, alpha=64)
    peft_m = get_peft_model(base_model, lora_cfg, adapter_name="policy")
    install_oplora_projections(peft_m, svd_cache, adapter_names=("policy",))
    emb_wrap, head_wrap = install_dual_track_overlay(peft_m, codebook_size=COMP_ATOM_COUNT)

    adapter_file = ckpt_dir / "lora" / "policy" / "adapter_model.safetensors"
    if not adapter_file.exists():
        adapter_file = ckpt_dir / "lora" / "adapter_model.safetensors"
    state_files = sorted(ckpt_dir.glob("stage*.pt"))
    if not adapter_file.exists() or not state_files:
        raise FileNotFoundError(f"Missing LoRA/state checkpoint in {ckpt_dir}")

    sd = load_file(str(adapter_file), device="cpu")
    load_res = set_peft_model_state_dict(peft_m, sd, adapter_name="policy")
    assert not load_res.unexpected_keys, f"Unexpected keys: {load_res.unexpected_keys[:5]}"
    miss = [k for k in load_res.missing_keys if "lora_" in k and ".policy." in k]
    assert not miss, f"Missing policy keys: {miss[:5]}"

    extra = torch.load(state_files[0], map_location="cuda", weights_only=False)
    emb_wrap.jamo_embed.load_state_dict(extra["jamo_embed"])
    head_wrap.jamo_head.load_state_dict(extra["jamo_head"])
    return peft_m, extra


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 Track 4A Zero-Forgetting Audit & Baselines")
    parser.add_argument("--output", type=str, default="results/v2_hangul/stage4_nonforgetting_audit.json")
    parser.add_argument("--svd-cache", type=str, default="v2_hangul/cache/oplora_uv_k16.pt")
    parser.add_argument("--baselines-cache", type=str, default="v2_hangul/cache/s4_baselines.json")
    parser.add_argument("--mbpp-cache", type=str, default="v2_hangul/cache/s4_mbpp_compressed.json")
    parser.add_argument("--stage3-ckpt", type=str, default="v2_hangul/checkpoints/Qwen3.5-4B_Stage3")
    parser.add_argument("--append-stage4", type=str, default=None, help="Checkpoint dir to append Stage 4 Final audit.")
    parser.add_argument("--vram-limit-gb", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    clear_cuda_cache()

    # Ensure MBPP verified SFT cache is prepared before training
    build_or_load_s4_mbpp_cache(Path(args.mbpp_cache), train_seed=101, eval_seed=args.seed)

    suites, contam = _load_general_eval_suites(seed=args.seed)
    svd_cache = extract_oplora_svd_cache(Path(args.svd_cache), model_id="Qwen/Qwen3.5-4B", k=16)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.append_stage4 and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {
            "contamination_audit": contam,
            "models": {},
            "deltas_vs_base": {},
            "peak_vram_gb": 0.0,
        }

    model, tok = load_causal_lm("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    peak_vram = check_vram_guard(args.vram_limit_gb, "s4a_load")

    if not args.append_stage4:
        # 1. Build/load Base EN-CoT MBPP & EN-1024 MATH-500 level baselines
        _build_or_load_base_baselines(model, tok, Path(args.baselines_cache))
        peak_vram = max(peak_vram, check_vram_guard(args.vram_limit_gb, "s4a_baselines"))

        # 2. Evaluate Base Qwen3.5-4B on MMLU, ARC-Challenge, BBH
        print("\n=== [Track 4A] Base Qwen/Qwen3.5-4B General Audit ===")
        payload["models"]["Base_Qwen3.5-4B"] = evaluate_general_suite(model, tok, suites)
        peak_vram = max(peak_vram, check_vram_guard(args.vram_limit_gb, "s4a_base_eval"))

        # 3. Evaluate Stage 3 3C1 (k=0, zero FPRM hook) in both Unrestricted & OPLoRA-Text modes
        s3_dir = Path(args.stage3_ckpt)
        if s3_dir.exists():
            print(f"\n=== [Track 4A] Stage 3 3C1 (k=0) General Audit ({s3_dir}) ===")
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
            peft_s3, _ = _load_ckpt_into_model(s3_dir, svd_cache, model)
            with folded_oplora_eval(peft_s3, "policy"):
                print("  --- Unrestricted Mode (detects stray <Z> format bias) ---")
                payload["models"]["Stage3_3C1_k0_unrestricted"] = evaluate_general_suite(peft_s3, tok, suites, suppress_z=False)
                print("  --- OPLoRA Text Mode (<Z> overlay suppressed; isolates weight preservation) ---")
                payload["models"]["Stage3_3C1_k0_oplora_text_mode"] = evaluate_general_suite(peft_s3, tok, suites, suppress_z=True)
            peak_vram = max(peak_vram, check_vram_guard(args.vram_limit_gb, "s4a_s3_eval"))
    else:
        s4_dir = Path(args.append_stage4)
        print(f"\n=== [Track 4A] Stage 4 Final (k=0) General Audit ({s4_dir}) ===")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        peft_s4, _ = _load_ckpt_into_model(s4_dir, svd_cache, model)
        with folded_oplora_eval(peft_s4, "policy"):
            print("  --- Unrestricted Mode (verifies mode controllability & stray <Z> = 0) ---")
            payload["models"]["Stage4_Final_k0_unrestricted"] = evaluate_general_suite(peft_s4, tok, suites, suppress_z=False)
            print("  --- OPLoRA Text Mode (<Z> overlay suppressed; isolates weight preservation) ---")
            payload["models"]["Stage4_Final_k0_oplora_text_mode"] = evaluate_general_suite(peft_s4, tok, suites, suppress_z=True)
        peak_vram = max(peak_vram, check_vram_guard(args.vram_limit_gb, "s4a_s4_eval"))

    base_m = payload["models"].get("Base_Qwen3.5-4B", {})
    for m_name, m_res in payload["models"].items():
        if m_name == "Base_Qwen3.5-4B" or not base_m:
            continue
        payload["deltas_vs_base"][m_name] = {
            "mmlu_delta": float(m_res["mmlu"]["accuracy"]) - float(base_m["mmlu"]["accuracy"]),
            "arc_delta": float(m_res["arc_challenge"]["accuracy"]) - float(base_m["arc_challenge"]["accuracy"]),
            "bbh_delta": float(m_res["bbh"]["accuracy"]) - float(base_m["bbh"]["accuracy"]),
            "macro_avg_delta": float(m_res["macro_avg_acc"]) - float(base_m["macro_avg_acc"]),
        }

    payload["peak_vram_gb"] = max(float(payload.get("peak_vram_gb", 0.0)), peak_vram)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Track 4A Non-Forgetting Audit to {out_path} (Peak VRAM={payload['peak_vram_gb']:.2f}GB)")


if __name__ == "__main__":
    main()
