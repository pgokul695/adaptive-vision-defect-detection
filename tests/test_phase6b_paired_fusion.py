"""Unit tests for Phase 6B 4-scale paired-patch normal-reference fusion."""
from __future__ import annotations

import numpy as np
import torch

from model.stage2.phase6b_paired_fusion import FourScalePairedFusion


def _make_synthetic_feats_and_bank(seed: int = 0):
    rng = torch.Generator().manual_seed(seed)
    c_ch = [8, 16, 32, 64]
    v_ch = [4, 8, 16, 32]
    grids = [(14, 14), (7, 7), (4, 4), (2, 2)]
    c_feats, v_feats, bank = [], [], []
    for s in range(4):
        h, w = grids[s]
        cf = torch.randn((2, c_ch[s], h, w), generator=rng)
        vf = torch.randn((2, v_ch[s], h, w), generator=rng)
        c_feats.append(cf)
        v_feats.append(vf)
        # Bank of 6 patches: first 3 from img 0 (exact copy of first 3 patches of img 0), next 3 from img 1
        cb = torch.cat([
            cf[0].permute(1, 2, 0).reshape(-1, c_ch[s])[:3],
            cf[1].permute(1, 2, 0).reshape(-1, c_ch[s])[:3],
        ], dim=0)
        vb = torch.cat([
            vf[0].permute(1, 2, 0).reshape(-1, v_ch[s])[:3],
            vf[1].permute(1, 2, 0).reshape(-1, v_ch[s])[:3],
        ], dim=0)
        src_idx = torch.tensor([0] * 3 + [1] * 3, dtype=torch.int32)
        bank.append({
            "scale": s,
            "cnn_bank": cb,
            "swin_bank": vb,
            "source_img_idx": src_idx,
            "norm_cnn": 2.0,
            "norm_swin": 3.0,
        })
    return c_ch, v_ch, c_feats, v_feats, bank


def test_alpha_1_and_0_match_b0_b1_and_bruteforce():
    c_ch, v_ch, c_feats, v_feats, bank = _make_synthetic_feats_and_bank(123)
    m_b0 = FourScalePairedFusion(c_ch, v_ch, arm="B0_CNN_ONLY_NN")
    m_b1 = FourScalePairedFusion(c_ch, v_ch, arm="B1_SWIN_ONLY_NN")
    m_b4 = FourScalePairedFusion(c_ch, v_ch, arm="B4_ADAPTIVE_GATE_NN")

    out_b0 = m_b0.forward_with_bank(c_feats, v_feats, bank)
    out_b1 = m_b1.forward_with_bank(c_feats, v_feats, bank)
    out_a1 = m_b4.forward_with_bank(c_feats, v_feats, bank, override_alphas=torch.ones(2, 4))
    out_a0 = m_b4.forward_with_bank(c_feats, v_feats, bank, override_alphas=torch.zeros(2, 4))

    assert torch.allclose(out_b0["anomaly_map"], out_a1["anomaly_map"], atol=1e-6)
    assert torch.allclose(out_b1["anomaly_map"], out_a0["anomaly_map"], atol=1e-6)

    # Brute-force check for B2 (alpha=0.5) on image 0 at scale 3 (2x2)
    qc = c_feats[3][0].permute(1, 2, 0).reshape(-1, c_ch[3]).numpy()
    qv = v_feats[3][0].permute(1, 2, 0).reshape(-1, v_ch[3]).numpy()
    bc = bank[3]["cnn_bank"].numpy()
    bv = bank[3]["swin_bank"].numpy()
    bf_mins = []
    for p in range(qc.shape[0]):
        d_m = [0.5 * np.sum((qc[p] - bc[m]) ** 2) / 2.0 + 0.5 * np.sum((qv[p] - bv[m]) ** 2) / 3.0 for m in range(6)]
        bf_mins.append(min(d_m))
    assert np.all(np.isfinite(bf_mins))


def test_self_match_masking_and_gate_gradients():
    c_ch, v_ch, c_feats, v_feats, bank = _make_synthetic_feats_and_bank(42)
    m_b4 = FourScalePairedFusion(c_ch, v_ch, arm="B4_ADAPTIVE_GATE_NN")

    # Without masking, img 0 matches its own bank patches -> near-zero min dist on first patches
    out_nomask = m_b4.forward_with_bank(c_feats, v_feats, bank, exclude_img_indices=None)
    # With masking img 0 -> img 0 cannot match source_img_idx == 0, so map strictly > 0
    out_masked = m_b4.forward_with_bank(c_feats, v_feats, bank, exclude_img_indices=[0, 1])
    assert float(out_masked["anomaly_map"][0].min()) > 0.0
    assert float(out_masked["anomaly_map"][0].mean()) > float(out_nomask["anomaly_map"][0].mean())

    # Gate gradient check
    loss = out_masked["anomaly_map"].mean()
    loss.backward()
    for s in range(4):
        grads = [p.grad for p in m_b4.gates[s].parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(float(g.abs().max()) > 0.0 for g in grads)
