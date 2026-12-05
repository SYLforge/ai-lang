"""Stage 3 Pillar A: Orthogonal Subspace Projected LoRA (OPLoRA).

Extracts top-k singular vectors (U_k, V_k) in FP32 on CPU from Qwen/Qwen3.5-4B
BF16 safetensors (via Gram eigendecomposition), caches them to disk, and injects
PEFT 0.22 native `lora_variant` orthogonal projections onto 4-bit NF4 LoRA layers
without ever allocating dense d x d projection matrices.
"""

from __future__ import annotations

import argparse
import glob
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn

_TARGET_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)
_SKIP_TOKENS = ("visual", "vision", "audio", "merger", "connector", "mm_")


def _compute_top_k_svd_gram(weight: torch.Tensor, k: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute orthonormal top-k singular vectors (U_k, V_k) in FP32 via CPU Gram eigh."""
    w = weight.detach().to(device="cpu", dtype=torch.float32)
    m, n = w.shape
    k_eff = min(int(k), m, n)
    if m >= n:
        gram = w.T @ w
        evals, evecs = torch.linalg.eigh(gram)
        v_k = evecs[:, -k_eff:].flip(1).contiguous()
        s_k = evals[-k_eff:].flip(0).clamp(min=1e-12).sqrt()
        u_k = (w @ v_k) / s_k.unsqueeze(0)
    else:
        gram = w @ w.T
        evals, evecs = torch.linalg.eigh(gram)
        u_k = evecs[:, -k_eff:].flip(1).contiguous()
        s_k = evals[-k_eff:].flip(0).clamp(min=1e-12).sqrt()
        v_k = (w.T @ u_k) / s_k.unsqueeze(0)

    u_k, _ = torch.linalg.qr(u_k, mode="reduced")
    v_k, _ = torch.linalg.qr(v_k, mode="reduced")
    return u_k.contiguous(), v_k.contiguous()


def _resolve_hf_snapshot_dir(model_id: str = "Qwen/Qwen3.5-4B") -> Path:
    safe_name = "models--" + model_id.replace("/", "--")
    hub_root = Path(os.environ.get("HF_HOME", "/root/.cache/huggingface")) / "hub" / safe_name / "snapshots"
    snaps = sorted(hub_root.glob("*"))
    if not snaps:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model_id, local_files_only=True))
    return snaps[-1]


def extract_oplora_svd_cache(
    cache_path: Path,
    model_id: str = "Qwen/Qwen3.5-4B",
    k: int = 16,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Extract and cache top-k (U_k, V_k) FP32 singular vectors on CPU from BF16 safetensors."""
    if cache_path.exists() and not rebuild:
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if int(payload.get("k", -1)) == int(k) and payload.get("factors"):
            print(
                f"[OPLoRA SVD Cache] Reusing {cache_path} "
                f"(layers={len(payload['factors'])}, k={k}, max_ortho_err={payload.get('max_ortho_err', 0.0):.2e})"
            )
            return payload

    from safetensors import safe_open

    snap_dir = _resolve_hf_snapshot_dir(model_id)
    st_files = sorted(glob.glob(str(snap_dir / "*.safetensors")))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors found in {snap_dir}")

    factors: dict[str, dict[str, Any]] = {}
    max_ortho_err = 0.0
    print(f"=== [OPLoRA] Extracting CPU Gram SVD (k={k}) from {len(st_files)} safetensors ===")
    for sf in st_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            for key in f.keys():
                lower_k = key.lower()
                if any(tok in lower_k for tok in _SKIP_TOKENS):
                    continue
                if not key.endswith(_TARGET_SUFFIXES):
                    continue
                sl = f.get_slice(key)
                sh = tuple(sl.get_shape())
                if len(sh) != 2:
                    continue
                w = f.get_tensor(key)
                u_k, v_k = _compute_top_k_svd_gram(w, k=k)
                eye_u = torch.eye(u_k.shape[1], dtype=torch.float32)
                eye_v = torch.eye(v_k.shape[1], dtype=torch.float32)
                err_u = float((u_k.T @ u_k - eye_u).abs().max().item())
                err_v = float((v_k.T @ v_k - eye_v).abs().max().item())
                max_ortho_err = max(max_ortho_err, err_u, err_v)
                mod_key = key[: -len(".weight")]
                factors[mod_key] = {"U": u_k, "V": v_k, "shape": sh}

    payload = {
        "model_id": model_id,
        "k": int(k),
        "max_ortho_err": float(max_ortho_err),
        "num_layers": len(factors),
        "factors": factors,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(
        f"[OPLoRA SVD Cache] Saved {len(factors)} layers (k={k}, max_ortho_err={max_ortho_err:.2e}) -> {cache_path}"
    )
    return payload


def compute_factors_from_model(model: nn.Module, k: int = 16) -> dict[str, Any]:
    """Build in-memory OPLoRA SVD cache from an existing PyTorch module (for unit tests)."""
    factors: dict[str, dict[str, Any]] = {}
    max_ortho_err = 0.0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        w = mod.weight
        if w.ndim != 2:
            continue
        u_k, v_k = _compute_top_k_svd_gram(w, k=k)
        eye = torch.eye(u_k.shape[1], dtype=torch.float32)
        err = max(
            float((u_k.T @ u_k - eye).abs().max().item()),
            float((v_k.T @ v_k - eye).abs().max().item()),
        )
        max_ortho_err = max(max_ortho_err, err)
        factors[name] = {"U": u_k, "V": v_k, "shape": tuple(w.shape)}
    return {"k": int(k), "max_ortho_err": float(max_ortho_err), "num_layers": len(factors), "factors": factors}


class OPLoRAVariant:
    """PEFT 0.22 `lora_variant` applying thin double-sided orthogonal projection in FP32."""

    def forward(
        self,
        module: nn.Module,
        active_adapter: str,
        x: torch.Tensor,
        result: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        u_k: torch.Tensor = module._oplora_U  # type: ignore[attr-defined]
        v_k: torch.Tensor = module._oplora_V  # type: ignore[attr-defined]
        lora_a = module.lora_A[active_adapter]  # type: ignore[index]
        lora_b = module.lora_B[active_adapter]  # type: ignore[index]
        dropout = module.lora_dropout[active_adapter]  # type: ignore[index]
        scaling = float(module.scaling[active_adapter])  # type: ignore[index]

        x_f = x.float()
        x_proj = x_f - (x_f @ v_k) @ v_k.T
        delta = lora_b(lora_a(dropout(x_proj.to(dtype=lora_a.weight.dtype)))).float() * scaling
        delta_orth = delta - (delta @ u_k) @ u_k.T
        return result + delta_orth.to(dtype=result.dtype)


def _match_factor_key(mod_name: str, factors: dict[str, dict[str, Any]]) -> str | None:
    cand = mod_name
    for prefix in ("base_model.model.", "base_model."):
        if cand.startswith(prefix):
            cand = cand[len(prefix) :]
    for candidate in (mod_name, cand, f"model.{cand}", cand[len("model.") :] if cand.startswith("model.") else cand):
        if candidate in factors:
            return candidate
    return None


def install_oplora_projections(
    model: nn.Module,
    svd_cache: dict[str, Any],
    adapter_names: Sequence[str] = ("policy",),
) -> int:
    """Attach FP32 (U_k, V_k) buffers & `OPLoRAVariant` onto matched PEFT LoRA modules."""
    factors: dict[str, dict[str, Any]] = svd_cache["factors"]
    variant = OPLoRAVariant()
    attached = 0

    for mod_name, mod in model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "lora_variant")):
            continue
        matched_key = _match_factor_key(mod_name, factors)
        if matched_key is None:
            continue
        entry = factors[matched_key]
        # Determine target device cleanly from adapter or base layer weights
        dev = None
        for p in mod.parameters():
            dev = p.device
            break
        if dev is None:
            dev = torch.device("cpu")
        u_t = entry["U"].to(device=dev, dtype=torch.float32)
        v_t = entry["V"].to(device=dev, dtype=torch.float32)
        mod.register_buffer("_oplora_U", u_t, persistent=False)
        mod.register_buffer("_oplora_V", v_t, persistent=False)
        for aname in adapter_names:
            if aname in mod.lora_A:  # type: ignore[operator]
                mod.lora_variant[aname] = variant  # type: ignore[index]
        attached += 1

    if attached == 0:
        raise RuntimeError("OPLoRA found 0 matching LoRA modules in model!")
    return attached


@contextmanager
def folded_oplora_eval(
    model: nn.Module,
    adapter_name: str = "policy",
) -> Iterator[None]:
    """Temporarily fold orthogonal projections directly into (A_orth, B_orth) weights for fast eval.

    Mathematically identical to OPLoRAVariant (U_k^T (B_orth A_orth) V_k == 0) while executing
    standard 2-kernel LoRA without 4 extra projection launches per layer per token. Restores exact
    original weights and lora_variant on exit.
    """
    saved: list[tuple[nn.Module, torch.Tensor, torch.Tensor, Any]] = []
    with torch.no_grad():
        for mod in model.modules():
            if not (
                hasattr(mod, "_oplora_U")
                and hasattr(mod, "_oplora_V")
                and hasattr(mod, "lora_A")
                and hasattr(mod, "lora_B")
                and hasattr(mod, "lora_variant")
            ):
                continue
            if adapter_name not in mod.lora_A:  # type: ignore[operator]
                continue
            la = mod.lora_A[adapter_name]  # type: ignore[index]
            lb = mod.lora_B[adapter_name]  # type: ignore[index]
            var = mod.lora_variant.pop(adapter_name, None)  # type: ignore[attr-defined]
            a_orig = la.weight.detach().clone()
            b_orig = lb.weight.detach().clone()
            saved.append((mod, a_orig, b_orig, var))

            u_k = mod._oplora_U.float()  # type: ignore[attr-defined]
            v_k = mod._oplora_V.float()  # type: ignore[attr-defined]
            a_f = a_orig.float()
            b_f = b_orig.float()
            a_orth = a_f - (a_f @ v_k) @ v_k.T
            b_orth = b_f - u_k @ (u_k.T @ b_f)
            la.weight.copy_(a_orth.to(dtype=la.weight.dtype))
            lb.weight.copy_(b_orth.to(dtype=lb.weight.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for mod, a_orig, b_orig, var in saved:
                mod.lora_A[adapter_name].weight.copy_(a_orig)  # type: ignore[index]
                mod.lora_B[adapter_name].weight.copy_(b_orig)  # type: ignore[index]
                if var is not None:
                    mod.lora_variant[adapter_name] = var  # type: ignore[index]


@torch.no_grad()
def audit_oplora_interference(
    model: nn.Module,
    adapter_name: str = "policy",
) -> dict[str, float]:
    """Verify U_k^T @ dW_orth @ V_k == 0 (max interference ratio rho_k < 1e-5)."""
    rhos: list[float] = []
    raw_rhos: list[float] = []
    for mod in model.modules():
        if not (
            hasattr(mod, "_oplora_U")
            and hasattr(mod, "_oplora_V")
            and hasattr(mod, "lora_A")
            and hasattr(mod, "lora_B")
        ):
            continue
        if adapter_name not in mod.lora_A:  # type: ignore[operator]
            continue
        u_k = mod._oplora_U.float()  # type: ignore[attr-defined]
        v_k = mod._oplora_V.float()  # type: ignore[attr-defined]
        a_w = mod.lora_A[adapter_name].weight.detach().float()  # type: ignore[index]
        b_w = mod.lora_B[adapter_name].weight.detach().float()  # type: ignore[index]
        scaling = float(mod.scaling[adapter_name])  # type: ignore[index]

        # Compute thin right projection A_orth = A (I - V_k V_k^T) -> [r, d_in]
        a_orth = a_w - (a_w @ v_k) @ v_k.T
        # Thin left projection B_orth = (I - U_k U_k^T) B -> [d_out, r]
        b_orth = b_w - u_k @ (u_k.T @ b_w)
        # Project onto top-k singular subspace without forming d_out x d_in matrix
        proj = (u_k.T @ b_orth) @ (a_orth @ v_k) * scaling
        norm_orth = float(torch.linalg.norm(b_orth @ a_orth * scaling).item())
        rho_k = float(torch.linalg.norm(proj).item()) / max(norm_orth, 1e-12)
        rhos.append(rho_k)

        raw_proj = (u_k.T @ b_w) @ (a_w @ v_k) * scaling
        raw_norm = float(torch.linalg.norm(b_w @ a_w * scaling).item())
        if raw_norm > 1e-9:
            raw_rhos.append(float(torch.linalg.norm(raw_proj).item()) / raw_norm)

    return {
        "layers_checked": float(len(rhos)),
        "max_rho_k": float(max(rhos)) if rhos else 0.0,
        "mean_rho_k": float(sum(rhos) / len(rhos)) if rhos else 0.0,
        "unprojected_mean_rho_k": float(sum(raw_rhos) / len(raw_rhos)) if raw_rhos else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OPLoRA CPU Gram SVD Cache")
    parser.add_argument("--output", type=str, default="v2_hangul/cache/oplora_uv_k16.pt")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    extract_oplora_svd_cache(
        cache_path=Path(args.output), model_id=args.model, k=args.k, rebuild=args.rebuild
    )


if __name__ == "__main__":
    main()
