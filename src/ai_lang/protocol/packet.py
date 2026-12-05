"""Structured AI-Lang wire packet, exact bit accounting, and text bit comparator."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Literal

import torch

ResidualDType = Literal["none", "int4", "int8", "fp16", "bf16", "fp32"]

_DTYPE_BITS: dict[ResidualDType, int] = {
    "none": 0,
    "int4": 4,
    "int8": 8,
    "fp16": 16,
    "bf16": 16,
    "fp32": 32,
}


def quantize_residual_tensor(
    tensor: torch.Tensor,
    dtype: ResidualDType,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Quantize residual tensor for simulated rate-distortion wire transmission.

    Returns ``(quantized_float_tensor, scale_per_packet)`` where ``quantized_float_tensor``
    accurately preserves the quantization noise of ``int4``/``int8``/``fp16``/``bf16``
    while keeping differentiable STE passthrough during training if needed.
    """
    if dtype == "none":
        return None, None
    if dtype == "fp32":
        return tensor.float(), None
    if dtype == "bf16":
        return tensor.bfloat16().float(), None
    if dtype == "fp16":
        return tensor.half().float(), None

    qmax = 7.0 if dtype == "int4" else 127.0
    t_f32 = tensor.float()
    max_abs = t_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = max_abs / qmax
    q_int = torch.round((t_f32 / scale).clamp(-qmax, qmax))
    dequant = q_int * scale
    # STE passthrough so gradients can still flow during end-to-end training
    out = t_f32 + (dequant - t_f32).detach()
    return out.to(tensor.dtype), scale


@dataclass
class AILangPacket:
    """Wire-level representation of an AI-Lang transmission.

    Combines Stratum 1 discrete FSQ indices with optional Stratum 2 continuous
    (or quantized) nuance residuals, enabling exact Shannon bit accounting and
    binary wire serialization.
    """

    fsq_indices: torch.Tensor  # [B, M] long (or [M])
    bits_per_fsq_code: float
    residual: torch.Tensor | None = None  # [B, M, D_r]
    residual_dtype: ResidualDType = "none"
    residual_dim: int = 0
    num_packets: int = 0

    def __post_init__(self) -> None:
        if self.fsq_indices.ndim == 1:
            self.num_packets = int(self.fsq_indices.shape[0])
        else:
            self.num_packets = int(self.fsq_indices.shape[1])
        if self.residual is not None:
            self.residual_dim = int(self.residual.shape[-1])

    def num_bits(self, include_scale_overhead: bool = True) -> float:
        """Exact transmitted bit budget per example (averaged over batch)."""
        stratum1_bits = float(self.num_packets) * float(self.bits_per_fsq_code)
        if self.residual is None or self.residual_dtype == "none":
            return stratum1_bits
        bits_per_elem = _DTYPE_BITS[self.residual_dtype]
        stratum2_bits = float(self.num_packets * self.residual_dim * bits_per_elem)
        if include_scale_overhead and self.residual_dtype in ("int4", "int8"):
            # One fp16 scale factor per packet
            stratum2_bits += float(self.num_packets * 16)
        return stratum1_bits + stratum2_bits

    def to_bytes(self, batch_idx: int = 0) -> bytes:
        """Serialize a single example's AI-Lang packet into a compact binary payload."""
        idx = self.fsq_indices[batch_idx] if self.fsq_indices.ndim > 1 else self.fsq_indices
        idx_list = [int(x) for x in idx.detach().cpu().tolist()]
        dtype_code = list(_DTYPE_BITS.keys()).index(self.residual_dtype)
        header = struct.pack(">BBH", len(idx_list), dtype_code, self.residual_dim)
        # Store each FSQ code index as uint16 (supports up to 65,536 codes)
        body = struct.pack(f">{len(idx_list)}H", *idx_list)

        if self.residual is None or self.residual_dtype == "none":
            return header + body

        res = self.residual[batch_idx] if self.residual.ndim > 2 else self.residual
        res_f32 = res.detach().float().cpu()
        if self.residual_dtype in ("int4", "int8"):
            qmax = 7.0 if self.residual_dtype == "int4" else 127.0
            scales = res_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
            q = torch.round((res_f32 / scales).clamp(-qmax, qmax)).to(torch.int8)
            scale_bytes = scales.squeeze(-1).half().numpy().tobytes()
            if self.residual_dtype == "int8":
                return header + body + scale_bytes + q.numpy().tobytes()
            # Pack pairs of int4 values into bytes
            flat_q = (q.reshape(-1) + 8).to(torch.uint8).numpy()
            if len(flat_q) % 2 == 1:
                import numpy as np
                flat_q = np.append(flat_q, 0)
            packed = ((flat_q[0::2] & 0x0F) << 4) | (flat_q[1::2] & 0x0F)
            return header + body + scale_bytes + packed.tobytes()

        if self.residual_dtype in ("fp16", "bf16"):
            return header + body + res_f32.half().numpy().tobytes()
        return header + body + res_f32.numpy().tobytes()

    @classmethod
    def from_bytes(cls, payload: bytes, bits_per_fsq_code: float) -> "AILangPacket":
        """Deserialize a binary AI-Lang wire payload back into an ``AILangPacket``."""
        import numpy as np

        m_packets, dtype_code, res_dim = struct.unpack(">BBH", payload[:4])
        dtype_name: ResidualDType = list(_DTYPE_BITS.keys())[dtype_code]  # type: ignore[assignment]
        offset = 4
        idx_tuple = struct.unpack(f">{m_packets}H", payload[offset : offset + 2 * m_packets])
        offset += 2 * m_packets
        idx_t = torch.tensor(idx_tuple, dtype=torch.long)

        if dtype_name == "none" or res_dim == 0:
            return cls(
                fsq_indices=idx_t,
                bits_per_fsq_code=bits_per_fsq_code,
                residual=None,
                residual_dtype="none",
            )

        rest = payload[offset:]
        if dtype_name in ("int4", "int8"):
            scale_bytes = 2 * m_packets
            scales = torch.from_numpy(
                np.frombuffer(rest[:scale_bytes], dtype=np.float16).copy()
            ).float().unsqueeze(-1)
            q_bytes = rest[scale_bytes:]
            if dtype_name == "int8":
                q = torch.from_numpy(
                    np.frombuffer(q_bytes, dtype=np.int8).copy()
                ).float().reshape(m_packets, res_dim)
            else:
                packed = np.frombuffer(q_bytes, dtype=np.uint8)
                hi = ((packed >> 4) & 0x0F).astype(np.int8) - 8
                lo = (packed & 0x0F).astype(np.int8) - 8
                unpacked = np.empty(packed.size * 2, dtype=np.int8)
                unpacked[0::2] = hi
                unpacked[1::2] = lo
                q = torch.from_numpy(unpacked[: m_packets * res_dim].copy()).float().reshape(
                    m_packets, res_dim
                )
            res = q * scales
        elif dtype_name in ("fp16", "bf16"):
            res = torch.from_numpy(
                np.frombuffer(rest, dtype=np.float16).copy()
            ).float().reshape(m_packets, res_dim)
        else:
            res = torch.from_numpy(
                np.frombuffer(rest, dtype=np.float32).copy()
            ).reshape(m_packets, res_dim)

        return cls(
            fsq_indices=idx_t,
            bits_per_fsq_code=bits_per_fsq_code,
            residual=res,
            residual_dtype=dtype_name,
        )


def text_bits(text: str, tokenizer: Any | None = None) -> dict[str, float]:
    """Compute exact wire UTF-8 bits and theoretical token-index bits for natural language."""
    utf8_bits = float(len(text.encode("utf-8")) * 8)
    if tokenizer is None:
        return {"utf8_bits": utf8_bits, "token_count": 0.0, "token_index_bits": 0.0}
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    vocab_size = getattr(tokenizer, "vocab_size", len(tokenizer))
    bits_per_token = math.log2(max(2, int(vocab_size)))
    return {
        "utf8_bits": utf8_bits,
        "token_count": float(len(token_ids)),
        "token_index_bits": float(len(token_ids)) * bits_per_token,
    }
