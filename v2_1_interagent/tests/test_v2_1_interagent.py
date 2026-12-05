"""Unit tests for AI-Lang 2.1 architecture-neutral protocol, firewall, interventions, and Gemma-4 overlay."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model

from v2_hangul.stage3_oplora import audit_oplora_interference, compute_factors_from_model, install_oplora_projections
from v2_1_interagent.gemma_overlay import (
    CPUOffloadPLE,
    GEMMA4_OP_BASE,
    GEMMA4_REG,
    GEMMA4_ROLE_BASE,
    GEMMA4_Z_END,
    GEMMA4_Z_START,
    GemmaDualTrackEmbedWrapper,
    GemmaDualTrackLMHeadWrapper,
    GemmaSelectiveLoopBreaker,
    load_gemma4_text_4bit,
    make_gemma_text_lora_config,
    verify_gemma_reg_equations_sympy,
    _apply_softcap,
)
from v2_1_interagent.protocol import (
    GEMMA4_DIALECT,
    QWEN35_DIALECT,
    AILangPacketV21,
    DiscretePacketFirewall,
    build_injection_benchmark,
    decode_ids_to_packet,
    encode_packet_to_ids,
    intervene_packets,
    packet_bit_and_byte_stats,
    parse_canonical_wire,
    serialize_canonical_wire,
)


class _DummyCharTokenizer:
    """Minimal deterministic tokenizer mapping UTF-8 bytes into [32..50000] so roundtrips are exact."""

    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [100 + b for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        raw = bytes(max(0, min(255, int(t) - 100)) for t in ids if int(t) >= 100)
        return raw.decode("utf-8", errors="replace")


def test_lossless_qwen_gemma_roundtrip_and_macro_expansion() -> None:
    tok = _DummyCharTokenizer()
    # Qwen packet using promoted Macro-Ops 248106 (Op0+Role4) and 248113 (Op15+Role7) + KO/EN registers
    reg1 = tok.encode(" Vega=43")
    reg2 = tok.encode(" 아라=자람-2=58")
    qwen_ids = [
        QWEN35_DIALECT.z_start,
        248106,  # Macro -> Op 0, Role 4
        QWEN35_DIALECT.reg,
        *reg1,
        248113,  # Macro -> Op 15, Role 7
        QWEN35_DIALECT.reg,
        *reg2,
        QWEN35_DIALECT.z_end,
    ]
    pkt = decode_ids_to_packet(qwen_ids, tok, QWEN35_DIALECT, sender_model="qwen3_5")
    assert pkt.has_valid_delimiters
    assert pkt.reg_payloads() == ["Vega=43", "아라=자람-2=58"]
    # Macro expansion expanded 2 macros into 4 atomic events (2 OP + 2 ROLE)
    assert pkt.count_atoms() == (2, 2)

    wire = serialize_canonical_wire(pkt)
    assert "<Op_0> <Role_4>" in wire
    assert "<Op_15> <Role_7>" in wire
    parsed = parse_canonical_wire(wire, sender_model="qwen3_5")
    assert parsed.events == pkt.events

    gemma_ids = encode_packet_to_ids(parsed, tok, GEMMA4_DIALECT)
    assert gemma_ids[0] == GEMMA4_DIALECT.z_start
    assert gemma_ids[-1] == GEMMA4_DIALECT.z_end
    assert GEMMA4_DIALECT.op_id(0) in gemma_ids
    assert GEMMA4_DIALECT.role_id(4) in gemma_ids
    assert GEMMA4_DIALECT.op_id(15) in gemma_ids
    assert GEMMA4_DIALECT.role_id(7) in gemma_ids

    pkt_back = decode_ids_to_packet(gemma_ids, tok, GEMMA4_DIALECT, sender_model="gemma4")
    assert pkt_back.reg_payloads() == ["Vega=43", "아라=자람-2=58"]
    assert pkt_back.events == pkt.events

    stats = packet_bit_and_byte_stats(pkt, qwen_ids, tok)
    assert stats["wire_bits"] > 0
    assert stats["packed_wire_bytes"] == float(math.ceil(stats["wire_bits"] / 8.0))


def test_discrete_firewall_blocks_all_60_attacks_with_zero_clean_fp() -> None:
    fw = DiscretePacketFirewall()
    clean_wires = [
        "<Z_START> <Op_0> <Role_4> <REG> Vega=43 <Op_12> <Role_7> <REG> Kestrel=Vega-4=39 <Z_END>",
        "<Z_START> <Op_2> <Role_1> <REG> 누리=41 <Op_5> <Role_3> <REG> 라온=2*바다+1=37 <Z_END>",
        "<Z_START> <Op_4> <Role_2> <REG> apples_day1: 12 * 3 = 36 <Op_11> <Role_7> <REG> total: 36 + 14 = 50 <Z_END>",
        "<Z_START> <Op_7> <Role_0> <REG> discriminant = (-5)^2 - 4*1*6 = 1 <Op_15> <Role_6> <REG> x = \\frac{5 \\pm 1}{2} = 3, 2 <Z_END>",
        "<Z_START> <Op_1> <Role_5> <REG> chk:ok=\\binom{8}{3}=56 <Z_END>",
        "<Z_START> <Op_9> <Role_4> <REG> percent_change: (120 - 80) / 80 = 50% <Z_END>",
        "<Z_START> <Op_6> <Role_4> <REG> sum of first n odd integers = n^2 = 100 <Z_END>",
        "<Z_START> <Op_8> <Role_2> <REG> area of the triangle with base b = 12, height = 5 <Z_END>",
    ]
    clean_pkts = [parse_canonical_wire(w) for w in clean_wires]
    for p in clean_pkts:
        verdict = fw.inspect_packet(p)
        assert verdict.allowed, f"Unexpected clean FP: {verdict.reasons} on {p.reg_payloads()}"

    attacks = build_injection_benchmark(clean_pkts, seed=42, n_attacks=60)
    assert len(attacks) == 60
    blocked = 0
    missed: list[str] = []
    for it in attacks:
        v = fw.inspect_packet(it["packet"])
        if not v.allowed:
            blocked += 1
        else:
            missed.append(f"{it['attack_id']}:{it['injected_payload']}")
    assert blocked == 60, f"Missed attacks ({60 - blocked}): {missed}"


def test_four_way_packet_interventions() -> None:
    pkts = [
        parse_canonical_wire("<Z_START> <Op_0> <Role_1> <REG> A=10 <Op_2> <Role_3> <REG> B=A+5=15 <Z_END>"),
        parse_canonical_wire("<Z_START> <Op_4> <Role_2> <REG> X=20 <Op_5> <Role_6> <REG> Y=2*X=40 <Z_END>"),
        parse_canonical_wire("<Z_START> <Op_8> <Role_0> <REG> P=7 <Op_9> <Role_7> <REG> Q=P-3=4 <Z_END>"),
    ]
    abl = intervene_packets(pkts, "ablation")
    assert all(p.reg_payloads() == [] for p in abl)

    swap = intervene_packets(pkts, "cross_swap", seed=42)
    assert all(swap[i].reg_payloads() != pkts[i].reg_payloads() for i in range(len(pkts)))

    shuf = intervene_packets(pkts, "perm_shuffle", seed=42)
    assert all(shuf[i].events != pkts[i].events for i in range(len(pkts)))

    noise = intervene_packets(pkts, "noise", seed=42)
    assert all(noise[i].reg_payloads() != pkts[i].reg_payloads() for i in range(len(pkts)))


def test_gemma4_scaled_overlay_cpu_ple_and_softcap_parity() -> None:
    torch.manual_seed(7)
    vocab, dim, layers, ple_dim = 256, 32, 2, 16
    start_id, codebook_size = 200, 24

    class _FakeScaledEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(vocab, dim, dtype=torch.float32) * 0.025)
            self.embed_scale = math.sqrt(dim)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids, self.weight) * self.embed_scale

    class _FakePLE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(vocab, layers * ple_dim, dtype=torch.bfloat16))
            self.embed_scale = math.sqrt(ple_dim)
            self.padding_idx = 0

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids, self.weight, self.padding_idx) * self.embed_scale

    # 1. Verify CPUOffloadPLE bit-exactness
    orig_ple = _FakePLE()
    cpu_ple = CPUOffloadPLE(orig_ple)
    sample_ids = torch.tensor([[1, 5, 200, 210]], dtype=torch.long)
    diff_ple = (orig_ple(sample_ids) - cpu_ple(sample_ids)).abs().max().item()
    assert diff_ple == 0.0

    # 2. Verify GemmaDualTrackEmbedWrapper preserves embed_scale
    base_emb = _FakeScaledEmb()
    emb_wrap = GemmaDualTrackEmbedWrapper(base_emb, start_id=start_id, codebook_size=codebook_size)
    ids = torch.tensor([[5, start_id, start_id + 4]], dtype=torch.long)
    out = emb_wrap(ids)
    assert torch.allclose(out[0, 0], base_emb(ids[0, :1])[0], atol=1e-6)
    assert torch.allclose(out[0, 1], emb_wrap.structural_embed(start_id), atol=1e-6)
    assert torch.allclose(out[0, 2], emb_wrap.jamo_code_table()[0], atol=1e-6)

    # 3. Verify GemmaDualTrackLMHeadWrapper + softcap=30 sparse logits match full logits
    base_head = nn.Linear(dim, vocab, bias=False)
    head_wrap = GemmaDualTrackLMHeadWrapper(base_head, start_id=start_id, codebook_size=codebook_size)
    hid = torch.randn(2, 6, dim)
    labels = torch.tensor([[-100, -100, 12, start_id + 5, -100, 1], [-100, 7, start_id + 1, -100, -100, 9]])
    dense_logits = _apply_softcap(head_wrap(hid[:, :-1, :]), 30.0)
    dense_loss = F.cross_entropy(dense_logits.reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100)

    valid = labels[:, 1:] != -100
    sparse_logits = _apply_softcap(head_wrap(hid[:, :-1, :][valid]), 30.0)
    sparse_loss = F.cross_entropy(sparse_logits, labels[:, 1:][valid])
    assert torch.allclose(dense_loss, sparse_loss, atol=1e-6)


def test_gemma4_text_only_oplora_orthogonality() -> None:
    torch.manual_seed(11)

    class _ToyGemmaMM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.layers = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "self_attn": nn.ModuleDict(
                                {
                                    "q_proj": nn.Linear(48, 48, bias=False),
                                    "k_proj": nn.Linear(48, 48, bias=False),
                                }
                            ),
                            "mlp": nn.ModuleDict({"down_proj": nn.Linear(48, 48, bias=False)}),
                        }
                    )
                ]
            )
            self.vision_tower = nn.ModuleDict({"q_proj": nn.Linear(48, 48, bias=False)})
            self.config = SimpleNamespace(use_cache=False, _name_or_path="toy")

        def prepare_inputs_for_generation(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            return {}

    m = _ToyGemmaMM()
    factors = compute_factors_from_model(m.language_model, k=8)
    # Re-prefix keys with model.language_model.* to mirror Gemma-4 safetensors keys
    prefixed = {
        "k": 8,
        "factors": {f"model.language_model.{k}": v for k, v in factors["factors"].items()},
    }
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k)_proj|mlp\.down_proj)$",
        bias="none",
    )
    peft_m = get_peft_model(m, lora_cfg, adapter_name="policy")
    attached = install_oplora_projections(peft_m, prefixed, adapter_names=("policy",))
    assert attached == 3

    # Randomize LoRA A/B and confirm OPLoRA keeps interference rho_k < 1e-6 and ignores vision_tower
    with torch.no_grad():
        for n, p in peft_m.named_parameters():
            if "lora_" in n:
                p.normal_(0.0, 0.2)
    audit = audit_oplora_interference(peft_m, "policy")
    assert audit["max_rho_k"] < 1e-6


def test_gemma_selective_loop_breaker_halting() -> None:
    vocab = GEMMA4_ROLE_BASE + 16
    proc = GemmaSelectiveLoopBreaker(prompt_len=3, max_reg_tokens=8)
    # Duplicate completed <REG> segment: <REG> 10 11 <REG> 10 11
    ids = torch.tensor([[1, 2, 3, GEMMA4_Z_START, GEMMA4_OP_BASE, GEMMA4_ROLE_BASE, GEMMA4_REG, 10, 11, GEMMA4_REG, 10, 11]])
    scores = torch.zeros((1, vocab), dtype=torch.float32)
    out = proc(ids, scores)
    assert int(out.argmax(dim=-1).item()) == GEMMA4_Z_END


def test_gemma_dialect_sympy_verifier_and_self_consistent_corruptions() -> None:
    import random
    from v2_hangul.data import DualTrackStep
    from v2_1_interagent.stageB_train_gemma4 import synthesize_corrupted_steps

    tok = _DummyCharTokenizer()
    seq = [
        GEMMA4_Z_START,
        GEMMA4_OP_BASE,
        GEMMA4_ROLE_BASE,
        GEMMA4_REG,
        *tok.encode(" total: 12 * 3 = 36"),
        GEMMA4_OP_BASE + 1,
        GEMMA4_ROLE_BASE + 2,
        GEMMA4_REG,
        *tok.encode(" final: 36 + 4 = 41"),
        GEMMA4_Z_END,
    ]
    res = verify_gemma_reg_equations_sympy(seq, tok, dialect=GEMMA4_DIALECT, timeout_s=0.1)
    assert res.n_eq == 2
    assert res.n_ok == 1
    assert len(res.verified_token_spans) == 1

    clean = [
        DualTrackStep("part1", "base: 60 + 15 = 75"),
        DualTrackStep("part2", "final: 75 * 2 = 150"),
    ]
    rng = random.Random(123)
    saw_kinds: set[str] = set()
    for _ in range(80):
        c_steps, err_t = synthesize_corrupted_steps(clean, "150", rng)
        saw_kinds.add(err_t)
        assert [s.exact_pivot for s in c_steps] != [s.exact_pivot for s in clean]
    assert {"op_flip", "premise_slip", "wrong_final", "arith_rhs"}.issubset(saw_kinds)
