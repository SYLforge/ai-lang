"""Unit tests for AI-Lang 2.2.1 scaling modules (CPU-fast)."""

from __future__ import annotations

import torch
import torch.nn as nn

from v2_2_1_scaling.nanbeige_compat import get_nanbeige_decoder_layers, patch_transformers_for_nanbeige
from v2_2_1_scaling.phase3_train_hsrm import LoopedHSRMCollector, locate_spec_reg_end_token
from v2_2_1_scaling.phase4_coresident_eval import _fit_sublinear_scaling, run_spec_v3_firewall_audit


def test_patch_transformers_dynamic_cache_legacy_helpers() -> None:
    from transformers.cache_utils import DynamicCache

    patch_transformers_for_nanbeige()
    assert hasattr(DynamicCache, "from_legacy_cache")
    assert hasattr(DynamicCache, "to_legacy_cache")
    empty = DynamicCache.from_legacy_cache(None)
    assert isinstance(empty, DynamicCache)
    assert empty.to_legacy_cache() == ()


def test_looped_hsrm_collector_increments_once_per_token_and_captures_drift() -> None:
    class TinyLayer(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.lin = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.1 * self.lin(x)

    class TinyLoopedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": 32, "num_loops": 2})()
            self.layers = nn.ModuleList([TinyLayer(32) for _ in range(18)])

        def forward_step(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for _loop in range(2):
                for lyr in self.layers:
                    h = lyr(h)
            return h

    torch.manual_seed(7)
    m = TinyLoopedModel()
    layers, hsz, nloops = get_nanbeige_decoder_layers(m)
    assert len(layers) == 18 and hsz == 32 and nloops == 2

    with LoopedHSRMCollector(m, batch_size=2, max_steps=6, layer_indices=(8, 12, 17), device="cpu") as col:
        for _step in range(3):
            x = torch.randn(2, 4, 32)
            _ = m.forward_step(x)
        assert col._step == 3
        assert col.loop_drift[:2, :3].min().item() > 0.0
        st = col.extract_sample_states(batch_idx=0, gen_ids=[10, 11, 12], reg_end_tok_idx=1)
        assert st.shape == (4, 3, 32)


def test_locate_spec_reg_end_and_sublinear_fit_and_firewall() -> None:
    class FakeTok:
        def __init__(self) -> None:
            self.pieces = {1: "@PROPOSE|MAX=4\n", 2: "<Z>p</Z>\n", 3: "<REG>\nr0|G|SET|x=2|2\n", 4: "</REG>\n", 5: "<ANS>2</ANS>"}

        def decode(self, ids, skip_special_tokens=False) -> str:
            return "".join(self.pieces[int(i)] for i in ids)

    pos = locate_spec_reg_end_token([1, 2, 3, 4, 5], FakeTok())
    assert pos == 3

    fit = _fit_sublinear_scaling([50.0, 100.0, 200.0, 400.0], [10.0, 14.14, 20.0, 28.28])
    assert abs(fit["slope_one_minus_kappa"] - 0.5) < 0.02
    assert abs(fit["kappa"] - 0.5) < 0.02
    assert fit["r2"] > 0.99

    fw = run_spec_v3_firewall_audit()
    assert fw["attacks_blocked"] == 60 and fw["total_attacks"] == 60
    assert fw["clean_fp"] == 0
