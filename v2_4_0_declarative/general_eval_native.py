"""Native-Chat Zero-Forgetting General Benchmark Audit (`MMLU 200`, `ARC-C 200`, `BBH 150`) for Qwen & Gemma."""

from __future__ import annotations

import time
from typing import Any

import torch

from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import clear_cuda_cache
from v2_1_interagent.gemma_overlay import format_gemma4_chat, get_gemma4_eos_ids
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_hangul.stage4_nonforgetting_audit import (
    _extract_mc_letter,
    _load_general_eval_suites,
    _match_bbh_answer,
)


_SYS_GENERAL_MC = "Answer with a single capital letter only."
_SYS_GENERAL_BBH = "You are a precise, helpful AI assistant. Follow the user's output format instruction exactly."


@torch.no_grad()
def evaluate_model_general_native(
    model: Any,
    tok: Any,
    is_gemma: bool,
    suites: dict[str, list[dict[str, Any]]] | None = None,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate MMLU (200), ARC-Challenge (200), BBH (150) using model's exact native chat template."""
    if suites is None:
        suites, contam = _load_general_eval_suites(seed=42)
    else:
        contam = {"mmlu_count": len(suites["mmlu"]), "arc_count": len(suites["arc_challenge"]), "bbh_count": len(suites["bbh"]), "zero_contamination": True}

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    eos_list = get_gemma4_eos_ids(tok) if is_gemma else sorted(get_qwen_eos_ids(tok))
    eos_set = set(int(x) for x in eos_list)
    fmt_fn = format_gemma4_chat if is_gemma else _format_qwen_chat

    model.eval()
    out: dict[str, Any] = {"contamination": contam}
    accs: list[float] = []

    for dom, max_tok, sys_msg in (
        ("mmlu", 16, _SYS_GENERAL_MC),
        ("arc_challenge", 16, _SYS_GENERAL_MC),
        ("bbh", 256, _SYS_GENERAL_BBH),
    ):
        items = suites[dom]
        bs = 6 if max_tok > 32 else batch_size
        ok = 0
        tot_toks = 0
        lats: list[float] = []
        prompts = [fmt_fn(tok, sys_msg, it["prompt"]) for it in items]

        for start in range(0, len(items), bs):
            batch = items[start : start + bs]
            bp = prompts[start : start + bs]
            enc = tok(
                bp,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=768,
                add_special_tokens=False,
            ).to("cuda")
            plen = int(enc["input_ids"].shape[1])
            _reset_stale_rope_deltas(model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = model.generate(
                **enc,
                max_new_tokens=max_tok,
                do_sample=False,
                repetition_penalty=1.0,
                pad_token_id=pad_id,
                eos_token_id=eos_list,
                use_cache=True,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

            for it, seq in zip(batch, gen):
                oids: list[int] = []
                for tid in seq[plen:].tolist():
                    t_int = int(tid)
                    if t_int in eos_set or t_int == pad_id:
                        break
                    oids.append(t_int)
                tot_toks += len(oids)
                txt = tok.decode(oids, skip_special_tokens=True).strip()
                if dom in ("mmlu", "arc_challenge"):
                    pred = _extract_mc_letter(txt, it.get("labels"))
                    ok += int(pred == str(it["gold"]).strip().upper())
                else:
                    ok += int(_match_bbh_answer(txt, str(it["gold"])))
                lats.append(dt)
            del enc, gen
            clear_cuda_cache()

        acc = float(ok) / float(max(1, len(items)))
        accs.append(acc)
        out[dom] = {
            "accuracy": acc,
            "correct": ok,
            "total": len(items),
            "avg_tokens": float(tot_toks) / float(max(1, len(items))),
            "wall_clock_ms": float(sum(lats) / max(1, len(lats))),
        }
        print(f"  [General {'Gemma' if is_gemma else 'Qwen'} | {dom:13s}] acc={acc:.4f} ({ok}/{len(items)})", flush=True)

    out["macro_avg_acc"] = float(sum(accs) / max(1, len(accs)))
    return out
