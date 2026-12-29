"""Unit, geometry, padding-mask, uniform-parity, shared-init, and gradient tests for Phase 6M."""
from __future__ import annotations

import torch

from model.stage2.phase6m_models import LocalCrossAttnScale2Head, extract_4x4_cnn1_windows


def test_4x4_window_mapping_and_thin_line_alignment() -> None:
    # Put a 1-pixel horizontal line at y1=11, x1=10..19 and vertical line at x1=42
    cf1 = torch.zeros((1, 8, 56, 56), dtype=torch.float32)
    cf1[0, 0, 11, 10:20] = 5.0
    cf1[0, 1, 30:40, 42] = 5.0

    tokens, valid_mask, coords = extract_4x4_cnn1_windows(cf1)
    assert tokens.shape == (784, 16, 8)
    assert valid_mask.shape == (784, 16)
    assert coords.shape == (784, 16, 2)

    vm2d = valid_mask.view(28, 28, 16)
    assert int(vm2d[0, 0].sum().item()) == 9     # top-left corner: 3x3 valid
    assert int(vm2d[0, 10].sum().item()) == 12   # top border: 3x4 valid
    assert int(vm2d[10, 10].sum().item()) == 16  # interior: 4x4 valid

    # Cell (y2=5, x2=6) covers y1=[9..12], x1=[11..14], which contains y1=11!
    cell_idx = 5 * 28 + 6
    assert float(tokens[cell_idx, :, 0].max().item()) == 5.0
    # Cell (y2=16, x2=21) covers x1=[41..44], which contains x1=42!
    cell_idx_v = 16 * 28 + 21
    assert float(tokens[cell_idx_v, :, 1].max().item()) == 5.0


def test_padding_zero_weight_uniform_parity_shared_init_and_gradients() -> None:
    torch.manual_seed(42)
    m_pool = LocalCrossAttnScale2Head("pool", c_cnn=16, c_swin=12, c_fine_cnn=8, d_proj=32, hidden=16)
    m_attn = LocalCrossAttnScale2Head("attn", c_cnn=16, c_swin=12, c_fine_cnn=8, d_proj=32, hidden=16)
    m_attn.load_state_dict(m_pool.state_dict(), strict=False)
    assert torch.allclose(m_pool.v_proj.weight, m_attn.v_proj.weight)
    assert torch.allclose(m_pool.mlp[0].weight, m_attn.mlp[0].weight)

    cf1 = torch.randn(1, 8, 56, 56)
    tokens, valid_mask, _ = extract_4x4_cnn1_windows(cf1)
    qc = torch.randn(784, 16)
    qv = torch.randn(784, 12)
    dc = torch.rand(784, 4) + 0.5
    dv = torch.rand(784, 4) + 0.5
    coarse = torch.randn(784, 2)

    # Uniform override on M_ATTN must match M_POOL exactly
    unif = valid_mask.float()
    a_pool, w_pool = m_pool.compute_alpha(qc, qv, dc.min(1).values, dv.min(1).values, tokens, valid_mask, coarse)
    a_unif, w_unif = m_attn.compute_alpha(qc, qv, dc.min(1).values, dv.min(1).values, tokens, valid_mask, coarse, override_attn=unif)
    assert torch.allclose(a_pool, a_unif, atol=1e-6)
    assert torch.allclose(w_pool, w_unif, atol=1e-6)
    assert torch.all(w_pool[~valid_mask] == 0.0)

    # Learned attention: zero on padding, sums to 1, gradients reach q/k/v/mlp
    a_att, w_att = m_attn.compute_alpha(qc, qv, dc.min(1).values, dv.min(1).values, tokens, valid_mask, coarse)
    assert torch.all(w_att[~valid_mask] == 0.0)
    assert torch.allclose(w_att.sum(dim=-1), torch.ones(784), atol=1e-5)

    m2, _ = m_attn.fuse_scale2(dc, dv, a_att, 28, 28)
    m2.sum().backward()
    for p_name, param in [("q_proj", m_attn.q_proj.weight), ("k_proj", m_attn.k_proj.weight), ("v_proj", m_attn.v_proj.weight), ("mlp", m_attn.mlp[0].weight)]:
        assert param.grad is not None and float(param.grad.abs().max()) > 0.0, f"No grad on {p_name}"

