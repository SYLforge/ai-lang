"""Unit tests proving Rectified Flow Matching beats MSE on multimodal targets."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_lang.protocol import RectifiedFlowHead


def test_flow_head_solves_bimodal_regression_where_mse_fails():
    torch.manual_seed(123)
    dim = 16
    cond_dim = 8

    # Condition vector fixed -> target is bimodal: either +2.5 * u or -2.5 * u
    u = F.normalize(torch.ones(1, dim), dim=-1) * 3.0
    cond = torch.zeros(256, cond_dim)
    signs = torch.where(torch.rand(256, 1) > 0.5, 1.0, -1.0)
    targets = signs * u

    # Baseline 1: Naive MSE MLP collapses to the invalid midpoint 0.0
    mse_net = nn.Sequential(nn.Linear(cond_dim, 64), nn.SiLU(), nn.Linear(64, dim))
    opt_mse = torch.optim.Adam(mse_net.parameters(), lr=1e-2)
    for _ in range(150):
        opt_mse.zero_grad()
        pred = mse_net(cond)
        F.mse_loss(pred, targets).backward()
        opt_mse.step()

    with torch.no_grad():
        mse_samples = mse_net(cond[:64])
        dist_pos = (mse_samples - u).norm(dim=-1)
        dist_neg = (mse_samples + u).norm(dim=-1)
        mse_nearest_mode_err = torch.minimum(dist_pos, dist_neg).mean().item()

    # Baseline 2: RectifiedFlowHead learns the bimodal distribution accurately
    flow = RectifiedFlowHead(latent_dim=dim, cond_dim=cond_dim, hidden_dim=128, num_layers=3)
    opt_flow = torch.optim.Adam(flow.parameters(), lr=3e-3)
    for _ in range(350):
        opt_flow.zero_grad()
        loss = flow.compute_loss(targets, cond)
        loss.backward()
        opt_flow.step()

    with torch.no_grad():
        flow_samples = flow.sample(cond[:128], steps=6, solver="heun")
        d_pos = (flow_samples - u).norm(dim=-1)
        d_neg = (flow_samples + u).norm(dim=-1)
        flow_nearest_mode_err = torch.minimum(d_pos, d_neg).mean().item()
        frac_pos = float((d_pos < d_neg).float().mean().item())

    # MSE collapses near 0 (error ~3.0), while Flow hits both modes accurately
    assert mse_nearest_mode_err > 2.5
    assert flow_nearest_mode_err < 1.0
    assert 0.25 < frac_pos < 0.75
