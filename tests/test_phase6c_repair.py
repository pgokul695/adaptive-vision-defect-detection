"""Phase 6C unit tests: non-constant intervention sensitivity, finite-diff gradients, and B5 spatial gate."""
from __future__ import annotations

import torch

from model.stage2.phase6b_paired_fusion import FourScalePairedFusion
from model.stage2.phase6c_repair import FourScalePatchGateFusion
from tests.test_phase6b_paired_fusion import _make_synthetic_feats_and_bank


def test_nonconstant_gate_interventions_change_outputs():
    c_ch, v_ch, c_feats, v_feats, bank = _make_synthetic_feats_and_bank(7)
    m = FourScalePairedFusion(c_ch, v_ch, arm="B4_ADAPTIVE_GATE_NN")
    a_orig = torch.tensor([[0.9, 0.1, 0.8, 0.2], [0.1, 0.9, 0.2, 0.8]], dtype=torch.float32)
    a_mean = a_orig.mean(dim=0, keepdim=True).expand_as(a_orig)
    a_shuf = a_orig[[1, 0]]

    out_orig = m.forward_with_bank(c_feats, v_feats, bank, override_alphas=a_orig)
    out_mean = m.forward_with_bank(c_feats, v_feats, bank, override_alphas=a_mean)
    out_shuf = m.forward_with_bank(c_feats, v_feats, bank, override_alphas=a_shuf)

    assert not torch.allclose(out_orig["anomaly_map"], out_mean["anomaly_map"], atol=1e-4)
    assert not torch.allclose(out_orig["anomaly_map"], out_shuf["anomaly_map"], atol=1e-4)


def test_b5_patch_gate_gradients_and_finite_difference():
    c_ch, v_ch, c_feats, v_feats, bank = _make_synthetic_feats_and_bank(99)
    b5 = FourScalePatchGateFusion(c_ch, v_ch)
    out = b5.forward_with_bank(c_feats, v_feats, bank, exclude_img_indices=[0, 1])
    loss = out["anomaly_map"].mean()
    loss.backward()

    # Check finite gradients on all 4 spatial gates
    for s in range(4):
        grads = [p.grad for p in b5.gates[s].parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)

    # Finite-difference check on last layer bias of scale 2 gate
    p = b5.gates[2].mlp[2].bias
    ad_grad = float(p.grad.item())
    eps = 1e-3
    with torch.no_grad():
        p.add_(eps)
        l_plus = float(b5.forward_with_bank(c_feats, v_feats, bank, exclude_img_indices=[0, 1])["anomaly_map"].mean())
        p.sub_(2 * eps)
        l_minus = float(b5.forward_with_bank(c_feats, v_feats, bank, exclude_img_indices=[0, 1])["anomaly_map"].mean())
        p.add_(eps)
    fd_grad = (l_plus - l_minus) / (2 * eps)
    assert abs(ad_grad - fd_grad) < 2e-3


def test_b5_alpha_1_and_0_match_b0_and_b1():
    c_ch, v_ch, c_feats, v_feats, bank = _make_synthetic_feats_and_bank(15)
    m_b0 = FourScalePairedFusion(c_ch, v_ch, arm="B0_CNN_ONLY_NN")
    m_b1 = FourScalePairedFusion(c_ch, v_ch, arm="B1_SWIN_ONLY_NN")
    b5 = FourScalePatchGateFusion(c_ch, v_ch)

    ov_ones = [torch.ones((2, c_feats[s].shape[2] * c_feats[s].shape[3])) for s in range(4)]
    ov_zeros = [torch.zeros((2, c_feats[s].shape[2] * c_feats[s].shape[3])) for s in range(4)]

    out_b0 = m_b0.forward_with_bank(c_feats, v_feats, bank)
    out_b1 = m_b1.forward_with_bank(c_feats, v_feats, bank)
    out_b5_1 = b5.forward_with_bank(c_feats, v_feats, bank, override_alphas_per_scale=ov_ones)
    out_b5_0 = b5.forward_with_bank(c_feats, v_feats, bank, override_alphas_per_scale=ov_zeros)

    assert torch.allclose(out_b0["anomaly_map"], out_b5_1["anomaly_map"], atol=1e-6)
    assert torch.allclose(out_b1["anomaly_map"], out_b5_0["anomaly_map"], atol=1e-6)
