"""Interactive CLI demo inspecting an AI-Lang wire packet vs Korean/English text."""

from __future__ import annotations

import argparse

import torch

from ai_lang.protocol import AILangCodec, text_bits


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Lang Packet & Wire-Bit Inspector")
    parser.add_argument("--num-packets", type=int, default=4, help="Concept packet count M")
    parser.add_argument("--residual-dim", type=int, default=64, help="Stratum 2 residual dim")
    parser.add_argument(
        "--residual-dtype",
        type=str,
        default="int8",
        choices=["none", "int4", "int8", "bf16"],
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    codec = AILangCodec(
        src_dim=1024,
        dst_dim=1024,
        num_packets=args.num_packets,
        fsq_levels=(8, 8, 8, 5, 5),
        residual_dim=args.residual_dim,
        mode="ailang",
        residual_dtype=args.residual_dtype,  # type: ignore[arg-type]
    )

    sample_en = (
        "Step 1: Alpha starts at 14. Step 2: Beta equals Alpha plus 9 which is 23. "
        "Step 3: Gamma equals twice Beta plus 4 which is 50. Final answer: 50."
    )
    sample_ko = (
        "1단계: 가람의 기준값은 14입니다. 2단계: 누리는 가람에 9를 더한 23입니다. "
        "3단계: 다온은 누리의 2배에 4를 더한 50입니다. 최종 정답: 50."
    )

    dummy_hidden = torch.randn(1, 24, 1024)
    out = codec(dummy_hidden)
    wire_bytes = out.packet.to_bytes(0)
    roundtrip = out.packet.from_bytes(wire_bytes, codec.fsq.bits_per_code)

    en_bits = text_bits(sample_en)["utf8_bits"]
    ko_bits = text_bits(sample_ko)["utf8_bits"]
    ai_bits = out.packet.num_bits()

    print("=== AI-Lang Wire Protocol Demo ===")
    print(f"FSQ Codebook Size : {codec.fsq.codebook_size:,} ({codec.fsq.bits_per_code:.2f} bits/code)")
    print(f"Packets (M)       : {args.num_packets}")
    print(f"Residual Mode     : {args.residual_dtype} (dim={args.residual_dim})")
    print(f"FSQ Indices       : {out.packet.fsq_indices[0].tolist()}")
    print(f"Serialized Bytes  : {len(wire_bytes)} bytes")
    print(f"AI-Lang Wire Bits : {ai_bits:.1f} bits")
    print(f"English CoT Bits  : {en_bits:.1f} bits (Compression: {en_bits / ai_bits:.2f}x)")
    print(f"Korean CoT Bits   : {ko_bits:.1f} bits (Compression: {ko_bits / ai_bits:.2f}x)")
    assert torch.equal(out.packet.fsq_indices[0], roundtrip.fsq_indices)
    print("Wire round-trip   : VERIFIED")


if __name__ == "__main__":
    main()
