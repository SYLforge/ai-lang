"""Unit tests for SIGReg anti-collapse regularizer and effective rank."""

import torch

from ai_lang.protocol import SIGRegLoss, effective_rank, isotropy_score


def test_sigreg_distinguishes_isotropic_vs_collapsed():
    torch.manual_seed(7)
    sigreg = SIGRegLoss(num_slices=128, num_knots=17)

    z_iso = torch.randn(256, 32)
    z_rank1 = torch.randn(256, 1) @ torch.ones(1, 32)

    loss_iso = sigreg(z_iso)
    loss_col = sigreg(z_rank1)

    assert loss_col.item() > loss_iso.item() * 3.0
    assert effective_rank(z_iso) > 20.0
    assert effective_rank(z_rank1) < 1.5
    assert isotropy_score(z_iso) > 0.6
    assert isotropy_score(z_rank1) < 0.1


def test_sigreg_uncollapses_representation_via_grad():
    torch.manual_seed(11)
    sigreg = SIGRegLoss(num_slices=128, num_knots=17)

    # Start near-collapsed rank-1 matrix with tiny noise
    base = torch.randn(128, 1) @ torch.ones(1, 16) + 0.02 * torch.randn(128, 16)
    z = base.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.2)

    rank_before = effective_rank(z)
    loss_before = sigreg(z).item()
    for _ in range(250):
        opt.zero_grad()
        loss = sigreg(z)
        loss.backward()
        opt.step()
    rank_after = effective_rank(z)
    loss_after = sigreg(z).item()

    assert rank_before < 2.0
    assert rank_after > 10.0
    assert loss_after < loss_before * 0.2
