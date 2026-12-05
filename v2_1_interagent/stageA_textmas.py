"""Stage A: Architecture-Neutral `TextMAS` Multi-Agent Baseline (Qwen3.5-4B -> Gemma-4-E4B-it).

Strictly sequential single-GPU execution:
  Phase 1 (`--phase sender`): Base Qwen/Qwen3.5-4B generates natural-language drafts/summaries -> JSON -> unload.
  Phase 2 (`--phase receiver`): Base google/gemma-4-E4B-it reads natural-language drafts, verifies/repairs, answers.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_hangul.data import get_frozen_eval_suites, verify_answer
from v2_1_interagent.gemma_overlay import (
    GEMMA4_MODEL_ID,
    format_gemma4_chat,
    get_gemma4_eos_ids,
    load_gemma4_text_4bit,
)

DOMAINS = ("task1b_relay", "task1b_solve", "gsm8k", "math500", "v1_p3_mix")

_SYS_QWEN_RELAY = (
    "You are Agent 1 in a two-agent team. Read the multi-node ledger and clearly list every node's "
    "final computed value in natural language so Agent 2 can answer any node query without seeing the ledger."
)
_SYS_QWEN_SOLVE = (
    "You are Agent 1 in a two-agent team. Solve the problem step by step concisely and clearly, "
    "ending with 'Answer: <final answer>'."
)
_SYS_GEMMA_RELAY_RECV = (
    "You are Agent 2. Using ONLY Agent 1's message and the question below, output the exact answer. "
    "End with 'Answer: <final answer>'."
)
_SYS_GEMMA_VERIFY = (
    "You are Agent 2. Briefly check Agent 1's arithmetic and logic in 2-4 concise lines without restating the problem. "
    "Confirm if correct or fix any mistake, and always end with 'Answer: <final answer>' (or \\boxed{...})."
)


def _format_qwen_chat(tok: Any, sys_txt: str, user_txt: str) -> str:
    messages = [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def run_sender_phase(
    drafts_path: Path,
    batch_size: int = 8,
    vram_limit_gb: float = 12.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Phase 1: Base Qwen/Qwen3.5-4B produces natural-language messages for TextMAS."""
    seed_everything(seed)
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    suites = get_frozen_eval_suites()
    model, tok = load_causal_lm("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = tok.pad_token_id

    drafts_out: dict[str, Any] = {
        "sender_model": "Qwen/Qwen3.5-4B (base EN-CoT)",
        "domains": {},
    }
    max_vram = 0.0

    for dom in DOMAINS:
        exs = suites[dom]
        max_new = 256 if dom == "task1b_relay" else (512 if dom == "math500" else 384)
        sys_txt = _SYS_QWEN_RELAY if dom == "task1b_relay" else _SYS_QWEN_SOLVE

        items_out: list[dict[str, Any]] = []
        tok_cnts: list[int] = []
        utf8_bytes: list[int] = []
        lats: list[float] = []
        solo_accs: list[float] = []

        for start in range(0, len(exs), batch_size):
            batch = exs[start : start + batch_size]
            raw_inputs = [ex.sender_input if dom == "task1b_relay" else ex.receiver_query for ex in batch]
            chats = [_format_qwen_chat(tok, sys_txt, inp) for inp in raw_inputs]
            enc = tok(
                chats, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False
            ).to("cuda")
            plen = int(enc["input_ids"].shape[1])
            _reset_stale_rope_deltas(model)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                repetition_penalty=1.0,
                pad_token_id=pad_id,
                eos_token_id=tok.eos_token_id,
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

            for bi, ex in enumerate(batch):
                oids: list[int] = []
                for tid in gen[bi, plen:].tolist():
                    if tid in (pad_id, tok.eos_token_id):
                        break
                    oids.append(int(tid))
                txt = tok.decode(oids, skip_special_tokens=True).strip()
                n_bytes = len(txt.encode("utf-8"))
                ok = 1.0 if verify_answer(txt, ex.answer, ex.task_type) else 0.0
                items_out.append(
                    {
                        "example_id": ex.example_id,
                        "task_type": ex.task_type,
                        "lang": ex.lang,
                        "answer": ex.answer,
                        "receiver_query": ex.receiver_query,
                        "sender_text": txt,
                        "sender_tokens": len(oids),
                        "sender_utf8_bytes": n_bytes,
                        "sender_ms": dt_ms,
                        "sender_correct": bool(ok > 0.5),
                    }
                )
                tok_cnts.append(len(oids))
                utf8_bytes.append(n_bytes)
                lats.append(dt_ms)
                solo_accs.append(ok)

        vram_now = check_vram_guard(vram_limit_gb, f"stageA_sender_{dom}")
        max_vram = max(max_vram, vram_now)
        n = max(1, len(exs))
        drafts_out["domains"][dom] = {
            "count": len(exs),
            "sender_solo_accuracy": sum(solo_accs) / float(n),
            "avg_sender_tokens": sum(tok_cnts) / float(n),
            "avg_sender_utf8_bytes": sum(utf8_bytes) / float(n),
            "avg_sender_ms": sum(lats) / float(n),
            "items": items_out,
        }
        print(
            f"[Stage A Sender][{dom}] acc={sum(solo_accs)/n:.3f} tok={sum(tok_cnts)/n:.1f} "
            f"bytes={sum(utf8_bytes)/n:.1f} lat={sum(lats)/n:.1f}ms VRAM={vram_now:.2f}GB",
            flush=True,
        )

    drafts_out["sender_peak_vram_gb"] = max_vram
    drafts_path.parent.mkdir(parents=True, exist_ok=True)
    with open(drafts_path, "w", encoding="utf-8") as f:
        json.dump(drafts_out, f, ensure_ascii=False, indent=2)

    del model, tok
    gc.collect()
    clear_cuda_cache()
    if torch.cuda.is_available():
        rem_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
        assert rem_mb < 250.0, f"Sender GPU cleanup incomplete: {rem_mb:.1f} MB still allocated"
    return drafts_out


@torch.no_grad()
def run_receiver_phase(
    drafts_path: Path,
    output_path: Path,
    batch_size: int = 8,
    vram_limit_gb: float = 12.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Phase 2: Base Gemma-4-E4B-it reads Qwen NL drafts, verifies/answers, writes TextMAS JSON."""
    seed_everything(seed)
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with open(drafts_path, "r", encoding="utf-8") as f:
        drafts = json.load(f)

    model, tok = load_gemma4_text_4bit(model_id=GEMMA4_MODEL_ID, gradient_checkpointing=False, offload_ple_to_cpu=True)
    model.eval()
    eos_ids = get_gemma4_eos_ids(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    results: dict[str, Any] = {
        "protocol": "TextMAS (Natural-Language Multi-Agent Baseline)",
        "sender_model": drafts["sender_model"],
        "receiver_model": f"{GEMMA4_MODEL_ID} (base verify+answer)",
        "sequential_single_gpu": True,
        "domains": {},
    }
    max_recv_vram = 0.0

    for dom in DOMAINS:
        dom_data = drafts["domains"][dom]
        items = dom_data["items"]
        max_new = 64 if dom == "task1b_relay" else (384 if dom == "math500" else 256)
        sys_txt = _SYS_GEMMA_RELAY_RECV if dom == "task1b_relay" else _SYS_GEMMA_VERIFY

        recv_accs: list[float] = []
        recv_toks: list[int] = []
        recv_lats: list[float] = []
        e2e_lats: list[float] = []
        tot_toks: list[int] = []

        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            chats: list[str] = []
            for it in batch:
                if dom == "task1b_relay":
                    user_txt = (
                        f"[Agent 1 Message]\n{it['sender_text']}\n\n"
                        f"{it['receiver_query']}"
                    )
                else:
                    user_txt = (
                        f"Problem:\n{it['receiver_query']}\n\n"
                        f"[Agent 1 Solution Draft]\n{it['sender_text']}\n\n"
                        "Verify every step, fix any error, and give the final answer."
                    )
                chats.append(format_gemma4_chat(tok, sys_txt, user_txt))

            enc = tok(
                chats, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False
            ).to("cuda")
            plen = int(enc["input_ids"].shape[1])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                repetition_penalty=1.0,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

            for bi, it in enumerate(batch):
                oids: list[int] = []
                for tid in gen[bi, plen:].tolist():
                    if tid in eos_ids or tid == pad_id:
                        break
                    oids.append(int(tid))
                pred_txt = tok.decode(oids, skip_special_tokens=True).strip()
                ok = 1.0 if verify_answer(pred_txt, it["answer"], it["task_type"]) else 0.0
                recv_accs.append(ok)
                recv_toks.append(len(oids))
                recv_lats.append(dt_ms)
                e2e_lats.append(float(it["sender_ms"]) + dt_ms)
                tot_toks.append(int(it["sender_tokens"]) + len(oids))

        vram_now = check_vram_guard(vram_limit_gb, f"stageA_receiver_{dom}")
        max_recv_vram = max(max_recv_vram, vram_now)
        n = max(1, len(items))
        results["domains"][dom] = {
            "count": len(items),
            "textmas_accuracy": sum(recv_accs) / float(n),
            "sender_solo_accuracy": float(dom_data["sender_solo_accuracy"]),
            "inter_agent_tokens": float(dom_data["avg_sender_tokens"]),
            "inter_agent_utf8_bytes": float(dom_data["avg_sender_utf8_bytes"]),
            "receiver_tokens": sum(recv_toks) / float(n),
            "total_tokens": sum(tot_toks) / float(n),
            "sender_ms": float(dom_data["avg_sender_ms"]),
            "receiver_ms": sum(recv_lats) / float(n),
            "e2e_ms": sum(e2e_lats) / float(n),
            "receiver_peak_vram_gb": vram_now,
        }
        print(
            f"[Stage A TextMAS][{dom}] TextMAS={sum(recv_accs)/n:.3f} (Solo={dom_data['sender_solo_accuracy']:.3f}) | "
            f"wire={dom_data['avg_sender_tokens']:.1f}t/{dom_data['avg_sender_utf8_bytes']:.0f}B | "
            f"e2e={sum(e2e_lats)/n:.1f}ms | VRAM={vram_now:.2f}GB",
            flush=True,
        )

    results["sender_peak_vram_gb"] = float(drafts.get("sender_peak_vram_gb", 0.0))
    results["receiver_peak_vram_gb"] = max_recv_vram
    results["peak_vram_gb"] = max(results["sender_peak_vram_gb"], max_recv_vram)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    del model, tok
    gc.collect()
    clear_cuda_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A: TextMAS Multi-Agent Baseline")
    parser.add_argument("--phase", choices=("sender", "receiver", "all"), default="all")
    parser.add_argument("--drafts", type=str, default="v2_1_interagent/cache/stageA_qwen_text_drafts.json")
    parser.add_argument("--output", type=str, default="results/v2_1_interagent/stageA_textmas_baselines.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vram-limit-gb", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    drafts_path = Path(args.drafts)
    out_path = Path(args.output)
    if args.phase == "sender":
        run_sender_phase(drafts_path, batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb, seed=args.seed)
    elif args.phase == "receiver":
        run_receiver_phase(drafts_path, out_path, batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb, seed=args.seed)
    else:
        # Spawn isolated subprocesses so CUDA allocator is 100% clean between Qwen and Gemma
        cmd_s = [
            sys.executable, "-m", "v2_1_interagent.stageA_textmas",
            "--phase", "sender", "--drafts", str(drafts_path),
            "--batch-size", str(args.batch_size), "--vram-limit-gb", str(args.vram_limit_gb), "--seed", str(args.seed),
        ]
        subprocess.run(cmd_s, check=True)
        cmd_r = [
            sys.executable, "-m", "v2_1_interagent.stageA_textmas",
            "--phase", "receiver", "--drafts", str(drafts_path), "--output", str(out_path),
            "--batch-size", str(args.batch_size), "--vram-limit-gb", str(args.vram_limit_gb), "--seed", str(args.seed),
        ]
        subprocess.run(cmd_r, check=True)


if __name__ == "__main__":
    main()
