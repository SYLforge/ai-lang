"""AILangCodec: Stratified Encoder, Protocol Bottleneck, Injector, and Flow Predictor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flow_head import RectifiedFlowHead
from .fsq import FSQ
from .packet import AILangPacket, ResidualDType, quantize_residual_tensor
from .sigreg import SIGRegLoss

CodecMode = Literal["raw_mse", "fsq_only", "ailang"]


@dataclass
class CodecForwardOutput:
    """Structured output from one encoding-transmission-injection pass."""

    prefix_embeds: torch.Tensor        # [B, M, D_dst]
    packet: AILangPacket
    fsq_codes: torch.Tensor            # [B, M, d_q]
    residual_clean: torch.Tensor       # [B, M, d_r] (pre-wire quantization)
    residual_tx: torch.Tensor          # [B, M, d_r] (post-wire quantization)
    sigreg_loss: torch.Tensor          # scalar
    flow_loss: torch.Tensor            # scalar
    recon_align_loss: torch.Tensor     # scalar (auxiliary coherence loss)
    rx_bottleneck_h: torch.Tensor      # [B, M, D_bot] post-wire fused representation
    slot_orth_loss: torch.Tensor       # scalar (inter-packet factorization penalty)


class PerceiverCompressor(nn.Module):
    """Cross-attention compressor mapping variable-length hidden states ``[B, T, D_src]``
    into ``M`` fixed concept slots ``[B, M, D_bot]``.
    """

    def __init__(
        self,
        src_dim: int,
        bottleneck_dim: int,
        num_packets: int,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.num_packets = num_packets
        self.queries = nn.Parameter(torch.randn(1, num_packets, bottleneck_dim) * 0.02)
        self.kv_proj = nn.Linear(src_dim, bottleneck_dim)
        self.kv_norm = nn.LayerNorm(bottleneck_dim)
        self.q_norm = nn.LayerNorm(bottleneck_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=bottleneck_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(bottleneck_dim),
            nn.Linear(bottleneck_dim, bottleneck_dim * 2),
            nn.GELU(),
            nn.Linear(bottleneck_dim * 2, bottleneck_dim),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = hidden_states.shape[0]
        kv = self.kv_norm(self.kv_proj(hidden_states.float()))
        q = self.q_norm(self.queries.expand(bsz, -1, -1).float())
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()
        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        x = q + attn_out
        return x + self.ffn(x)


class AILangCodec(nn.Module):
    """3-Stratum Neural Protocol Codec bridging Sender and Receiver models.

    Supports ablation modes:
    - ``raw_mse`` (Tier 2): Unquantized continuous bottleneck without FSQ/SIGReg.
    - ``fsq_only`` (Tier 3): Pure discrete Stratum 1 FSQ codes (AI vocabulary).
    - ``ailang`` (Tier 4): Full Stratified Protocol (Stratum 1 FSQ + Stratum 2
      SIGReg-regularized continuous residual + Conditional Rectified Flow Head).
    """

    def __init__(
        self,
        src_dim: int,
        dst_dim: int,
        num_packets: int = 4,
        fsq_levels: Sequence[int] = (8, 8, 8, 5, 5),
        residual_dim: int = 32,
        bottleneck_dim: int = 256,
        mode: CodecMode = "ailang",
        residual_dtype: ResidualDType = "int8",
        sigreg_slices: int = 128,
        sigreg_knots: int = 17,
        use_flow_head: bool = True,
        target_embed_rms: float = 0.04,
        speaker_embed_rms: float = 0.02,
    ) -> None:
        super().__init__()
        self.src_dim = src_dim
        self.dst_dim = dst_dim
        self.num_packets = num_packets
        self.residual_dim = residual_dim
        self.bottleneck_dim = bottleneck_dim
        self.mode: CodecMode = mode
        self.residual_dtype: ResidualDType = residual_dtype
        self.use_flow_head = use_flow_head
        self.target_embed_rms = float(target_embed_rms)
        self.speaker_embed_rms = float(speaker_embed_rms)

        # End-to-end Speaker summary slots appended after Sender prompt (RMS-matched)
        self.speaker_slots = nn.Parameter(
            torch.randn(1, num_packets, src_dim) * self.speaker_embed_rms
        )
        self.slot_proj = nn.Sequential(
            nn.LayerNorm(src_dim),
            nn.Linear(src_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, bottleneck_dim),
        )

        self.compressor = PerceiverCompressor(
            src_dim=src_dim,
            bottleneck_dim=bottleneck_dim,
            num_packets=num_packets,
            num_heads=8 if bottleneck_dim % 8 == 0 else 4,
        )
        # Per-slot batch centering removes boilerplate mean independently per packet slot
        self.bn_bottleneck = nn.BatchNorm1d(num_packets * bottleneck_dim, affine=True)
        self.fsq = FSQ(fsq_levels)
        self.to_fsq = nn.Linear(bottleneck_dim, self.fsq.dim)
        # Per-slot FSQ logit normalization spreads codes across the full grid from Step 1
        self.bn_fsq = nn.BatchNorm1d(num_packets * self.fsq.dim, affine=False)
        self.to_residual = nn.Linear(bottleneck_dim, residual_dim)

        self.sigreg = SIGRegLoss(num_slices=sigreg_slices, num_knots=sigreg_knots)
        self.nce_proj = nn.Linear(bottleneck_dim, dst_dim)

        # Receiver side: fuses FSQ codes + residual (or raw latent) into dst_dim soft tokens
        self.from_fsq = nn.Sequential(
            nn.Linear(self.fsq.dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, bottleneck_dim),
        )
        self.from_residual = nn.Sequential(
            nn.Linear(residual_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, bottleneck_dim),
        )
        self.rx_mlp = nn.Sequential(
            nn.LayerNorm(bottleneck_dim),
            nn.Linear(bottleneck_dim, bottleneck_dim * 2),
            nn.GELU(),
            nn.Linear(bottleneck_dim * 2, dst_dim),
        )
        # Learnable packet-position embedding & RMS scale matching Receiver embedding geometry
        self.rx_pos = nn.Parameter(torch.randn(1, num_packets, dst_dim) * 0.02)
        self.rx_scale = nn.Parameter(torch.tensor(0.55))

        # Optional Conditional Rectified Flow Head predicting Stratum 2 residual
        # conditioned on (Receiver query summary + Stratum 1 FSQ codes)
        cond_dim = dst_dim + self.fsq.dim
        self.flow_head = (
            RectifiedFlowHead(
                latent_dim=residual_dim,
                cond_dim=cond_dim,
                hidden_dim=bottleneck_dim,
                num_layers=3,
            )
            if use_flow_head
            else None
        )

    def _quantize_latents(
        self,
        latents: torch.Tensor,
        residual_dtype_override: ResidualDType | None = None,
    ) -> tuple[AILangPacket, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map bottleneck latents ``[B, M, D_bot]`` through Stratum 1 FSQ + Stratum 2 residual."""
        r_dtype = residual_dtype_override or self.residual_dtype

        if self.mode == "raw_mse":
            res_raw = self.to_residual(latents)
            res_tx, _ = quantize_residual_tensor(res_raw, r_dtype if r_dtype != "none" else "bf16")
            assert res_tx is not None
            dummy_idx = torch.zeros(
                (latents.shape[0], self.num_packets), device=latents.device, dtype=torch.long
            )
            pkt = AILangPacket(
                fsq_indices=dummy_idx,
                bits_per_fsq_code=0.0,
                residual=res_tx,
                residual_dtype=r_dtype if r_dtype != "none" else "bf16",
            )
            zero_codes = torch.zeros(
                (latents.shape[0], self.num_packets, self.fsq.dim),
                device=latents.device,
                dtype=torch.float32,
            )
            return pkt, zero_codes, res_raw, res_tx

        raw_logits = self.to_fsq(latents)
        bsz = raw_logits.shape[0]
        flat_fsq = raw_logits.reshape(bsz, self.num_packets * self.fsq.dim).float()
        if bsz > 1 or not self.training:
            flat_fsq = self.bn_fsq(flat_fsq)
        fsq_logits = (1.4 * flat_fsq).reshape(bsz, self.num_packets, self.fsq.dim)
        fsq_codes, fsq_idx = self.fsq(fsq_logits)

        if self.mode == "fsq_only" or r_dtype == "none":
            res_clean = torch.zeros(
                (latents.shape[0], self.num_packets, self.residual_dim),
                device=latents.device,
                dtype=torch.float32,
            )
            pkt = AILangPacket(
                fsq_indices=fsq_idx,
                bits_per_fsq_code=self.fsq.bits_per_code,
                residual=None,
                residual_dtype="none",
            )
            return pkt, fsq_codes, res_clean, res_clean

        res_clean = self.to_residual(latents)
        res_tx, _ = quantize_residual_tensor(res_clean, r_dtype)
        assert res_tx is not None
        pkt = AILangPacket(
            fsq_indices=fsq_idx,
            bits_per_fsq_code=self.fsq.bits_per_code,
            residual=res_tx,
            residual_dtype=r_dtype,
        )
        return pkt, fsq_codes, res_clean, res_tx

    def _center_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Apply per-slot BatchNorm1d centering over ``[B, M, D_bot]``."""
        bsz, m_pkt, dim = latents.shape
        flat = latents.reshape(bsz, m_pkt * dim).float()
        if bsz > 1 or not self.training:
            flat = self.bn_bottleneck(flat)
        return flat.reshape(bsz, m_pkt, dim)

    @staticmethod
    def compute_slot_orth_loss(latents: torch.Tensor) -> torch.Tensor:
        """Penalize redundant information across the M packet slots via off-diag cosine^2."""
        m_pkt = latents.shape[1]
        if m_pkt < 2:
            return latents.new_zeros((), dtype=torch.float32)
        z_norm = F.normalize(latents.float(), dim=-1)
        sim = torch.bmm(z_norm, z_norm.transpose(1, 2))  # [B, M, M]
        eye = torch.eye(m_pkt, device=latents.device, dtype=torch.bool).unsqueeze(0)
        off_diag = sim.masked_select(~eye)
        return off_diag.pow(2).mean()

    def encode(
        self,
        sender_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        residual_dtype_override: ResidualDType | None = None,
    ) -> tuple[AILangPacket, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode variable-length Sender hidden states ``[B, T, D_src]`` into an ``AILangPacket``."""
        latents = self._center_latents(self.compressor(sender_hidden, attention_mask=attention_mask))
        self._last_latents = latents
        return self._quantize_latents(latents, residual_dtype_override=residual_dtype_override)

    def encode_from_slots(
        self,
        slot_hiddens: torch.Tensor,
        residual_dtype_override: ResidualDType | None = None,
    ) -> tuple[AILangPacket, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode Sender ``M`` summary slot hidden states ``[B, M, D_src]`` directly."""
        latents = self._center_latents(self.slot_proj(slot_hiddens.float()))
        self._last_latents = latents
        return self._quantize_latents(latents, residual_dtype_override=residual_dtype_override)

    def _fuse_wire_features(
        self,
        fsq_codes: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.mode == "raw_mse":
            assert residual is not None
            return self.from_residual(residual.float())
        if self.mode == "fsq_only" or residual is None:
            return self.from_fsq(fsq_codes.float())
        return self.from_fsq(fsq_codes.float()) + self.from_residual(residual.float())

    def decode_to_prefix(
        self,
        fsq_codes: torch.Tensor,
        residual: torch.Tensor | None,
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Map Stratum 1 FSQ codes + Stratum 2 residual into Receiver prefix embeddings."""
        h = self._fuse_wire_features(fsq_codes, residual)
        raw_vec = self.rx_mlp(h) + self.rx_pos.float() * 0.1
        # RMSNorm alignment to Receiver token embedding magnitude
        rms = raw_vec.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        scale = self.target_embed_rms * F.softplus(self.rx_scale.float())
        prefix = (raw_vec / rms) * scale
        return prefix.to(target_dtype)

    def compute_infonce_loss(
        self,
        rx_bottleneck_h: torch.Tensor,
        target_sem_vecs: torch.Tensor,
        temperature: float = 0.1,
    ) -> torch.Tensor:
        """Symmetric InfoNCE loss forcing distinct semantic states into distinct AI-Lang packets."""
        if rx_bottleneck_h.shape[0] < 2:
            return rx_bottleneck_h.new_zeros((), dtype=torch.float32)
        z_pkt = F.normalize(self.nce_proj(rx_bottleneck_h.mean(dim=1).float()), dim=-1)
        z_sem = F.normalize(target_sem_vecs.detach().float(), dim=-1)
        logits = (z_pkt @ z_sem.T) / float(temperature)
        labels = torch.arange(z_pkt.shape[0], device=z_pkt.device, dtype=torch.long)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    def decode_packet(
        self,
        packet: AILangPacket,
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Decode a serialized/received ``AILangPacket`` directly into Receiver soft prefix."""
        fsq_codes = self.fsq.indices_to_codes(packet.fsq_indices, dtype=torch.float32)
        return self.decode_to_prefix(fsq_codes, packet.residual, target_dtype=target_dtype)

    def forward_from_slots(
        self,
        slot_hiddens: torch.Tensor,
        receiver_query_cond: torch.Tensor | None = None,
        target_dtype: torch.dtype = torch.bfloat16,
        residual_dtype_override: ResidualDType | None = None,
    ) -> CodecForwardOutput:
        """Differentiable encode -> bottleneck -> decode from ``M`` Speaker slot states."""
        pkt, fsq_codes, res_clean, res_tx = self.encode_from_slots(
            slot_hiddens, residual_dtype_override=residual_dtype_override
        )
        return self._finish_forward(
            pkt, fsq_codes, res_clean, res_tx, slot_hiddens, receiver_query_cond, target_dtype
        )

    def forward(
        self,
        sender_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        receiver_query_cond: torch.Tensor | None = None,
        target_dtype: torch.dtype = torch.bfloat16,
        residual_dtype_override: ResidualDType | None = None,
    ) -> CodecForwardOutput:
        """Full differentiable encode -> bottleneck -> decode pass with regularization losses."""
        pkt, fsq_codes, res_clean, res_tx = self.encode(
            sender_hidden,
            attention_mask=attention_mask,
            residual_dtype_override=residual_dtype_override,
        )
        return self._finish_forward(
            pkt, fsq_codes, res_clean, res_tx, sender_hidden, receiver_query_cond, target_dtype
        )

    def _finish_forward(
        self,
        pkt: AILangPacket,
        fsq_codes: torch.Tensor,
        res_clean: torch.Tensor,
        res_tx: torch.Tensor,
        ref_tensor: torch.Tensor,
        receiver_query_cond: torch.Tensor | None,
        target_dtype: torch.dtype,
    ) -> CodecForwardOutput:
        if self.mode == "ailang" and res_clean.numel() > 0 and pkt.residual_dtype != "none":
            sigreg_loss = self.sigreg(res_clean)
        else:
            sigreg_loss = ref_tensor.new_zeros((), dtype=torch.float32)

        if (
            self.mode == "ailang"
            and self.flow_head is not None
            and receiver_query_cond is not None
            and pkt.residual_dtype != "none"
        ):
            q_exp = receiver_query_cond.float().unsqueeze(1).expand(-1, self.num_packets, -1)
            cond = torch.cat([q_exp, fsq_codes.float().detach()], dim=-1)
            flow_loss = self.flow_head.compute_loss(res_clean.detach(), cond)
        else:
            flow_loss = ref_tensor.new_zeros((), dtype=torch.float32)

        res_used = res_tx if pkt.residual_dtype != "none" else None
        rx_h = self._fuse_wire_features(fsq_codes, res_used)
        prefix_embeds = self.decode_to_prefix(
            fsq_codes,
            res_used,
            target_dtype=target_dtype,
        )
        recon_align = ref_tensor.new_zeros((), dtype=torch.float32)
        slot_orth = (
            self.compute_slot_orth_loss(self._last_latents)
            if hasattr(self, "_last_latents")
            else ref_tensor.new_zeros((), dtype=torch.float32)
        )

        return CodecForwardOutput(
            prefix_embeds=prefix_embeds,
            packet=pkt,
            fsq_codes=fsq_codes,
            residual_clean=res_clean,
            residual_tx=res_tx,
            sigreg_loss=sigreg_loss,
            flow_loss=flow_loss,
            recon_align_loss=recon_align,
            rx_bottleneck_h=rx_h,
            slot_orth_loss=slot_orth,
        )

    @torch.no_grad()
    def sample_student_prefix(
        self,
        fsq_indices: torch.Tensor,
        receiver_query_cond: torch.Tensor,
        steps: int = 4,
        solver: str = "heun",
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Student reconstructs Stratum 2 residual via Flow Matching from Stratum 1 FSQ + query."""
        assert self.flow_head is not None, "FlowHead required for student sampling"
        fsq_codes = self.fsq.indices_to_codes(fsq_indices, dtype=torch.float32)
        q_exp = receiver_query_cond.float().unsqueeze(1).expand(-1, self.num_packets, -1)
        cond = torch.cat([q_exp, fsq_codes], dim=-1)
        res_pred = self.flow_head.sample(cond, steps=steps, solver=solver)
        prefix = self.decode_to_prefix(fsq_codes, res_pred, target_dtype=target_dtype)
        return prefix, res_pred
