"""Phase 3.3 Loop-Aware 0-ms HSRM Collector & 5-Fold CUDA Graph Probe for Nanbeige4.2-3B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from peft import PeftModel
import torch
import torch.nn as nn

from spec.validator import extract_packet_from_response, validate_packet
from v2_1_interagent.v2_1_1_gate_and_arb import build_disjoint_calibration_split
from v2_2_1_scaling.bonsai_client import query_nvidia_smi_vram_gb
from v2_2_1_scaling.nanbeige_compat import format_nanbeige_chat, get_nanbeige_decoder_layers, load_nanbeige_4bit
from v2_2_1_scaling.phase3_train_nanbeige import SPEC_V3_SYS
from v2_2_ecc_hsrm.data_and_audit import build_hsrm_train_pool
from v2_2_ecc_hsrm.evidentiality_and_ecc import check_deterministic_parity
from v2_2_ecc_hsrm.hsrm import (
    SCALAR_FEATURE_DIM,
    BatchedHSRMEnsemble,
    HSRMProbe,
    RichLogprobCollector,
    benchmark_hsrm_latency_ms,
    compute_roc_auc,
    extract_scalar_features,
    train_hsrm_5fold_cv,
)
from v2_hangul.data import verify_answer

DEFAULT_NANBEIGE_HSRM_LAYERS: tuple[int, int, int] = (10, 16, 21)
CKPT_ADAPTER_DIR = Path("v2_2_1_scaling/checkpoints/Nanbeige4.2-3B_SpecV3_OPLoRA")
HSRM_CKPT_PATH = Path("v2_2_1_scaling/checkpoints/nanbeige_hsrm_probe.pt")
CACHE_ROLLOUT_PATH = Path("v2_2_1_scaling/cache/nanbeige_hsrm_rollouts.pt")
OUT_DIR = Path("v2_2_1_scaling/results")


class LoopedHSRMCollector:
    """Loop-aware zero-overhead HSRM collector handling Nanbeige num_loops=2 once per token step."""

    def __init__(
        self,
        model: nn.Module,
        batch_size: int,
        max_steps: int,
        layer_indices: tuple[int, ...] = DEFAULT_NANBEIGE_HSRM_LAYERS,
        device: torch.device | str = "cuda",
    ) -> None:
        self.layers, self.hidden_size, self.num_loops = get_nanbeige_decoder_layers(model)
        n_phys = len(self.layers)
        self.layer_indices = tuple(int(idx if idx >= 0 else n_phys + idx) for idx in layer_indices)
        for idx in self.layer_indices:
            if not (0 <= idx < n_phys):
                raise ValueError(f"Physical layer {idx} out of range for {n_phys} Nanbeige layers")

        self.batch_size = int(batch_size)
        self.max_steps = int(max_steps)
        self.device = torch.device(device)
        self.buffer = torch.zeros(
            (self.batch_size, self.max_steps, len(self.layer_indices), self.hidden_size),
            dtype=torch.float16,
            device=self.device,
        )
        self.loop_drift = torch.zeros((self.batch_size, self.max_steps), dtype=torch.float32, device=self.device)
        self._loop0_last: torch.Tensor | None = None
        self._step = 0
        self._slot_calls = [0 for _ in self.layer_indices]
        self._handles: list[Any] = []

    def _make_hook(self, slot: int):
        is_last_slot = slot == (len(self.layer_indices) - 1)

        def hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
            hs = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(hs) or hs.ndim != 3 or hs.shape[-1] != self.hidden_size:
                return
            call_i = self._slot_calls[slot]
            self._slot_calls[slot] += 1
            loop_i = call_i % self.num_loops

            bsz = min(int(hs.shape[0]), self.batch_size)
            last_vec = hs[:bsz, -1, :].detach().to(device=self.device, dtype=torch.float16)

            if self.num_loops > 1 and is_last_slot and loop_i == 0:
                self._loop0_last = last_vec.clone()

            # Record strictly on final loop iteration (once per generated token)
            if loop_i == (self.num_loops - 1):
                if slot == 0:
                    cur_step = self._step
                    self._step += 1
                else:
                    cur_step = self._step - 1
                if 0 <= cur_step < self.max_steps:
                    self.buffer[:bsz, cur_step, slot, :].copy_(last_vec)
                    if is_last_slot and self._loop0_last is not None:
                        h0 = self._loop0_last.float()
                        h1 = last_vec.float()
                        rel = torch.linalg.vector_norm(h1 - h0, dim=-1) / torch.linalg.vector_norm(h0, dim=-1).clamp_min(1e-4)
                        self.loop_drift[:bsz, cur_step].copy_(rel)

        return hook

    def __enter__(self) -> "LoopedHSRMCollector":
        self._step = 0
        self._slot_calls = [0 for _ in self.layer_indices]
        self._loop0_last = None
        self.buffer.zero_()
        self.loop_drift.zero_()
        self._handles = [self.layers[idx].register_forward_hook(self._make_hook(slot)) for slot, idx in enumerate(self.layer_indices)]
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    def extract_sample_states(
        self,
        batch_idx: int,
        gen_ids: list[int],
        reg_end_tok_idx: int | None,
        eos_ids: set[int] | None = None,
    ) -> torch.Tensor:
        """Extract 4-anchor states (prompt_end, reg_end, answer_mean, last_token) in fp16."""
        n_steps = min(self._step, self.max_steps)
        n_layers = len(self.layer_indices)
        if n_steps <= 0:
            return torch.zeros((4, n_layers, self.hidden_size), dtype=torch.float16, device=self.device)

        eos_set = eos_ids or set()
        eff_len = len(gen_ids)
        for idx, tid in enumerate(gen_ids):
            if tid in eos_set:
                eff_len = idx + 1
                break
        max_valid_step = min(max(0, eff_len - 1), n_steps - 1)

        h_prompt = self.buffer[batch_idx, 0]
        pivot_step = min(reg_end_tok_idx + 1, max_valid_step) if reg_end_tok_idx is not None else 0
        h_pivot = self.buffer[batch_idx, pivot_step]

        ans_start = (reg_end_tok_idx + 2) if reg_end_tok_idx is not None else 1
        if ans_start <= max_valid_step:
            h_ans_mean = self.buffer[batch_idx, ans_start : max_valid_step + 1].float().mean(dim=0).to(torch.float16)
        else:
            h_ans_mean = self.buffer[batch_idx, max_valid_step]
        h_last = self.buffer[batch_idx, max_valid_step]
        return torch.stack([h_prompt, h_pivot, h_ans_mean, h_last], dim=0)


def locate_spec_reg_end_token(gen_ids: list[int], tok: Any) -> int | None:
    """Find token index inside gen_ids where '</REG>' completes (or fallback '</Z>')."""
    if not gen_ids:
        return None
    full = tok.decode(gen_ids, skip_special_tokens=False)
    for marker in ("</REG>", "</Z>"):
        pos_char = full.find(marker)
        if pos_char >= 0:
            target_char = pos_char + len(marker)
            # Binary search minimal prefix length reaching target_char
            lo, hi = 0, len(gen_ids) - 1
            best = hi
            while lo <= hi:
                mid = (lo + hi) // 2
                s = tok.decode(gen_ids[: mid + 1], skip_special_tokens=False)
                if len(s) >= target_char:
                    best = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            return best
    return None


def _build_spec_features(
    ex: Any,
    text: str,
    gen_ids: list[int],
    tok_stats: torch.Tensor,
    collector: LoopedHSRMCollector,
    batch_idx: int,
    tok: Any,
) -> tuple[torch.Tensor, list[float], str, bool, dict[str, Any]]:
    pkt_txt = extract_packet_from_response(text)
    vrep = validate_packet(pkt_txt, verify_sympy=True)
    reg_end_idx = locate_spec_reg_end_token(gen_ids, tok)
    eos_set = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()

    sample_states = collector.extract_sample_states(batch_idx, gen_ids, reg_end_idx, eos_set)
    n_steps = len(vrep.packet.regs) if vrep.packet else 0
    n_hyp = sum(1 for r in vrep.packet.regs if r.evid == "H") if vrep.packet else 0
    ans_pred = vrep.packet.answer if vrep.packet else ""
    det_ok, det_reason = check_deterministic_parity(ex.receiver_query, ans_pred, ex.task_type)

    eff_len = len(gen_ids)
    piv = reg_end_idx if reg_end_idx is not None else max(0, eff_len // 2)
    z_tok_cnt = piv + 1
    ans_tok_cnt = max(0, eff_len - z_tok_cnt)

    # Fold Spec v3 validity & mean loop convergence stability cleanly into answer_consistency [0..1]
    mean_loop_drift = float(collector.loop_drift[batch_idx, : min(eff_len, collector.max_steps)].mean().item()) if eff_len > 0 else 1.0
    spec_score = (1.0 if vrep.valid else 0.35 if vrep.packet is not None else 0.0) * (1.0 / (1.0 + 0.25 * mean_loop_drift))

    marker_id = int(gen_ids[reg_end_idx]) if (reg_end_idx is not None and 0 <= reg_end_idx < len(gen_ids)) else -999999
    # Replace z_end token lookup safely via sentinel slice: build token_stats directly aligned at z_end_pos
    sc = extract_scalar_features(
        token_stats=tok_stats,
        gen_ids=gen_ids if reg_end_idx is None else [(-1 if k != reg_end_idx else marker_id) for k in range(len(gen_ids))],
        id_z_end=marker_id,
        eos_ids=eos_set,
        z_tok_count=z_tok_cnt,
        ans_tok_count=ans_tok_cnt,
        n_steps=n_steps,
        sympy_ok=vrep.sympy_passed,
        sympy_fail=len(vrep.sympy_errors) + len(vrep.ssa_errors),
        answer_consistency=spec_score,
        has_z_end=vrep.packet is not None,
        has_empty_ans=not bool(ans_pred.strip()),
        sample_states=sample_states,
        n_hyp=n_hyp,
        det_parity_ok=det_ok and vrep.valid,
    )
    ok = bool(verify_answer(ans_pred or text, ex.answer, ex.task_type))
    meta = {
        "valid": vrep.valid,
        "sympy_checked": vrep.sympy_checked,
        "sympy_passed": vrep.sympy_passed,
        "n_hyp": n_hyp,
        "det_ok": det_ok,
        "det_reason": det_reason,
        "ans": ans_pred,
        "raw_preview": text[:400],
    }
    return sample_states.cpu(), sc, text, ok, meta


@torch.no_grad()
def collect_nanbeige_hsrm_split(
    model: Any,
    tok: Any,
    items: list[Any],
    tag: str,
    batch_size: int = 4,
    max_new_tokens: int = 320,
) -> dict[str, Any]:
    states_list: list[torch.Tensor] = []
    scalars_list: list[list[float]] = []
    labels: list[int] = []
    domains: list[str] = []
    raw_ans_lps: list[float] = []
    metas: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [format_nanbeige_chat(tok, f"Problem: {ex.receiver_query}", system_prompt=SPEC_V3_SYS) + "</think>\n" for ex in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
        plen = int(enc["input_ids"].shape[1])

        lp_col = RichLogprobCollector(batch_size=len(batch), max_steps=max_new_tokens, device="cuda:0")
        with LoopedHSRMCollector(model, batch_size=len(batch), max_steps=max_new_tokens, device="cuda:0") as hs_col:
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                logits_processor=[lp_col],
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )

        for b_idx, ex in enumerate(batch):
            gen_ids = gen[b_idx, plen:].tolist()
            # Trim padding
            while gen_ids and gen_ids[-1] == tok.pad_token_id and tok.pad_token_id != tok.eos_token_id:
                gen_ids.pop()
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            st, sc, _txt, ok, meta = _build_spec_features(ex, txt, gen_ids, lp_col.stats[b_idx], hs_col, b_idx, tok)
            states_list.append(st)
            scalars_list.append(sc)
            labels.append(int(ok))
            domains.append("vr" if ex.task_type == "verifiable_reasoning" else ex.task_type)
            raw_ans_lps.append(float(sc[0]))
            metas.append(meta)

        if (start + len(batch)) % 80 == 0 or (start + len(batch)) >= len(items):
            print(f"  [HSRM Collect {tag}] {start+len(batch)}/{len(items)} acc={sum(labels)/len(labels):.3f} ({time.perf_counter()-t0:.1f}s)")

    return {
        "states": torch.stack(states_list, dim=0),
        "scalars": torch.tensor(scalars_list, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.long),
        "domains": domains,
        "raw_ans_lps": raw_ans_lps,
        "metas": metas,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--rebuild-rollouts", action="store_true")
    ap.add_argument("--allow-low-val", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HSRM_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_items, train_audit = build_hsrm_train_pool(n_gsm=500, n_math=500, n_vr=200, seed=314159, val_seed=20261, svamp_seed=42)
    val_suites, _ = build_disjoint_calibration_split(seed=20261)
    val_items = val_suites["gsm8k"] + val_suites["math500"] + val_suites["vr"] + val_suites["task1b_solve"]

    val_cache_p = CACHE_ROLLOUT_PATH.with_name("phase3_hsrm_val190.pt")
    peak_vram = 0.0
    if CACHE_ROLLOUT_PATH.exists() and not args.rebuild_rollouts:
        pack = torch.load(CACHE_ROLLOUT_PATH, map_location="cpu", weights_only=False)
        tr_data, va_data = pack["train"], pack["val"]
        print(f"[HSRM Rollouts] Reused cache {CACHE_ROLLOUT_PATH}")
    else:
        model, tok, _ = load_nanbeige_4bit("Nanbeige/Nanbeige4.2-3B", device_map="cuda:0", adapter_dir=CKPT_ADAPTER_DIR)
        if val_cache_p.exists() and not args.rebuild_rollouts:
            va_data = torch.load(val_cache_p, map_location="cpu", weights_only=False)
            print(f"[HSRM Val190] Reused cache {val_cache_p}")
        else:
            va_data = collect_nanbeige_hsrm_split(model, tok, val_items, tag="val_190", batch_size=args.batch_size, max_new_tokens=320)
            val_cache_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(va_data, val_cache_p)

        val_acc_preview = {}
        val_valid_preview = {}
        for d in ("gsm8k", "math500", "vr", "task1b_solve"):
            idx_d = [i for i, x in enumerate(va_data["domains"]) if x == d]
            if idx_d:
                val_acc_preview[d] = float(sum(int(va_data["labels"][i].item()) for i in idx_d) / len(idx_d))
                val_valid_preview[d] = float(sum(int(va_data["metas"][i]["valid"]) for i in idx_d) / len(idx_d))
        math_idx = [i for i, x in enumerate(va_data["domains"]) if x in ("gsm8k", "math500", "vr")]
        math3_val_acc = float(sum(int(va_data["labels"][i].item()) for i in math_idx) / max(len(math_idx), 1))
        print(f"[Early Val Check] 3-Domain Math Acc={math3_val_acc:.4f} | by_dom={val_acc_preview} | valid={val_valid_preview}")

        if math3_val_acc < 0.62 and not args.allow_low_val:
            diag_samples = []
            for i in range(len(val_items)):
                if int(va_data["labels"][i].item()) == 0:
                    ex = val_items[i]
                    meta = va_data["metas"][i]
                    diag_samples.append(
                        {
                            "domain": va_data["domains"][i],
                            "example_id": ex.example_id,
                            "query": ex.receiver_query[:260],
                            "gold": ex.answer,
                            "pred_ans": meta.get("ans", ""),
                            "valid": meta.get("valid", False),
                            "raw_preview": meta.get("raw_preview", ""),
                        }
                    )
                    if len(diag_samples) >= 5:
                        break
            diag_payload = {
                "math3_val_acc": math3_val_acc,
                "val_acc_by_dom": val_acc_preview,
                "val_valid_by_dom": val_valid_preview,
                "failed_samples": diag_samples,
            }
            diag_p = OUT_DIR / "phase3_val_diag.json"
            diag_p.write_text(json.dumps(diag_payload, indent=2), encoding="utf-8")
            print(f"[EARLY ABORT code=2] math3_val_acc={math3_val_acc:.4f} < 0.62. Saved {diag_p}")
            for s in diag_samples:
                print(f"  FAIL[{s['domain']}] gold={s['gold']} valid={s['valid']} ans={s['pred_ans']} | raw={s['raw_preview']!r}")
            raise SystemExit(2)

        tr_data = collect_nanbeige_hsrm_split(model, tok, train_items, tag="train_1200", batch_size=args.batch_size, max_new_tokens=320)
        peak_vram = query_nvidia_smi_vram_gb()["used_gb"]
        CACHE_ROLLOUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"train": tr_data, "val": va_data, "peak_vram_gb": peak_vram}, CACHE_ROLLOUT_PATH)

    # Train 5-fold CV ablations on 0%-overlap train, evaluate on Disjoint Val
    ablation_modes = {}
    full_res = None
    for mode in ("scalar_only", "hidden_only", "full"):
        res = train_hsrm_5fold_cv(
            tr_data["states"],
            tr_data["scalars"],
            tr_data["labels"],
            tr_data["domains"],
            va_data["states"],
            va_data["scalars"],
            va_data["labels"],
            va_data["domains"],
            mode=mode,  # type: ignore[arg-type]
            n_folds=5,
            seed=2026,
            device="cuda",
        )
        ablation_modes[mode] = {
            "param_count": res.param_count,
            "proj_dim": res.proj_dim,
            "cv_oof_auroc": res.cv_oof_auroc,
            "cv_gsm_oof_auroc": res.cv_gsm_oof_auroc,
            "val_auroc_overall": res.val_auroc_overall,
            "val_auroc_gsm8k": res.val_auroc_gsm8k,
            "val_auroc_math500": res.val_auroc_math500,
            "val_auroc_vr": res.val_auroc_vr,
            "val_ece": res.val_ece,
        }
        print(f"  [HSRM {mode:11s}] Val Overall={res.val_auroc_overall:.4f} GSM8K={res.val_auroc_gsm8k:.4f} MATH={res.val_auroc_math500:.4f} ECE={res.val_ece:.4f}")
        if mode == "full":
            full_res = res

    assert full_res is not None
    ckpt_payload = {
        "mode": "full",
        "hidden_size": int(tr_data["states"].shape[-1]),
        "num_layers": int(tr_data["states"].shape[2]),
        "proj_dim": int(full_res.proj_dim),
        "scalar_dim": SCALAR_FEATURE_DIM,
        "layer_indices": list(DEFAULT_NANBEIGE_HSRM_LAYERS),
        "param_count": full_res.param_count,
        "state_dicts": full_res.ensemble_state_dicts,
    }
    torch.save(ckpt_payload, HSRM_CKPT_PATH)

    probes = []
    for sd in full_res.ensemble_state_dicts:
        pr = HSRMProbe(hidden_size=ckpt_payload["hidden_size"], num_layers=ckpt_payload["num_layers"], proj_dim=full_res.proj_dim, scalar_dim=SCALAR_FEATURE_DIM, mode="full").to("cuda")
        pr.load_state_dict(sd)
        pr.eval()
        probes.append(pr)

    b1_ms = benchmark_hsrm_latency_ms(probes, hidden_size=ckpt_payload["hidden_size"], num_layers=ckpt_payload["num_layers"], batch_size=1)
    b8_ms = benchmark_hsrm_latency_ms(probes, hidden_size=ckpt_payload["hidden_size"], num_layers=ckpt_payload["num_layers"], batch_size=8)

    gsm_mask = np.array([d == "gsm8k" for d in va_data["domains"]])
    raw_lp_gsm_auc = compute_roc_auc(va_data["labels"].numpy()[gsm_mask], np.array(va_data["raw_ans_lps"])[gsm_mask])

    val_acc_by_dom = {}
    for d in ("gsm8k", "math500", "vr", "task1b_solve"):
        msk = np.array([x == d for x in va_data["domains"]])
        val_acc_by_dom[d] = float(va_data["labels"].numpy()[msk].mean()) if msk.any() else 0.0

    report = {
        "audit": train_audit,
        "val_spec_v3_accuracy": val_acc_by_dom,
        "ablation_modes": ablation_modes,
        "raw_mean_ans_logprob_val_gsm8k_auroc": raw_lp_gsm_auc,
        "deployed_probe": {
            "checkpoint": str(HSRM_CKPT_PATH),
            "param_count": full_res.param_count,
            "ensemble_total_params": full_res.param_count * 5,
            "infer_ms_per_sample": b1_ms,
            "infer_ms_batch8_per_sample": b8_ms,
            "val_gsm8k_auroc": full_res.val_auroc_gsm8k,
            "val_overall_auroc": full_res.val_auroc_overall,
        },
        "peak_vram_gb": peak_vram,
    }
    out_path = OUT_DIR / "phase3_hsrm_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 3.3 HSRM report -> {out_path} (B1={b1_ms:.4f}ms)")


if __name__ == "__main__":
    main()
