"""Unit tests for Stratum 1 FSQ quantization, bit math, and wire serialization."""

import math
import torch

from ai_lang.protocol import AILangPacket, FSQ


def test_fsq_bounds_and_bijection():
    fsq = FSQ([8, 8, 8, 5, 5])
    assert fsq.codebook_size == 12800
    assert math.isclose(fsq.bits_per_code, 3 * math.log2(8) + 2 * math.log2(5), rel_tol=1e-6)

    torch.manual_seed(0)
    z = torch.randn(32, 4, 5) * 3.0
    codes, idx = fsq(z)
    assert codes.shape == (32, 4, 5)
    assert idx.shape == (32, 4)
    assert int(idx.min()) >= 0
    assert int(idx.max()) < fsq.codebook_size
    assert float(codes.min()) >= -1.01
    assert float(codes.max()) <= 1.01

    # Exact bijection between indices and codes
    recovered_codes = fsq.indices_to_codes(idx)
    assert torch.allclose(codes, recovered_codes, atol=1e-5)
    recovered_idx = fsq.codes_to_indices(codes)
    assert torch.equal(idx, recovered_idx)


def test_fsq_ste_gradient_flow():
    fsq = FSQ([8, 5, 4])
    z = torch.randn(8, 3, requires_grad=True)
    codes, _ = fsq(z)
    loss = codes.pow(2).sum()
    loss.backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert float(z.grad.abs().sum()) > 0.0


def test_packet_serialization_roundtrip():
    fsq = FSQ([8, 8, 8, 5, 5])
    idx = torch.tensor([[10, 421, 9999, 12799]], dtype=torch.long)
    res = torch.randn(1, 4, 64)

    for dtype in ("none", "int4", "int8", "fp16"):
        pkt = AILangPacket(
            fsq_indices=idx,
            bits_per_fsq_code=fsq.bits_per_code,
            residual=None if dtype == "none" else res,
            residual_dtype=dtype,  # type: ignore[arg-type]
        )
        raw = pkt.to_bytes(0)
        restored = AILangPacket.from_bytes(raw, fsq.bits_per_code)
        assert torch.equal(pkt.fsq_indices[0], restored.fsq_indices)
        if dtype != "none":
            assert restored.residual is not None
            assert restored.residual.shape == (4, 64)
            tol = 0.4 if dtype == "int4" else (0.06 if dtype == "int8" else 1e-2)
            assert torch.allclose(res[0], restored.residual, atol=tol)
