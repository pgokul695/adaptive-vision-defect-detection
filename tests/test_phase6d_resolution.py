"""Unit tests for Phase 6D 448x448 Swin-T + ResNet-50 alignment and exact 2x bank mapping."""
from __future__ import annotations

import torch

from model.backbones.cnn_backbone import CNNBackbone
from model.backbones.vit_backbone import ViTBackbone


def test_448_alignment_and_2x_bank_mapping():
    cnn = CNNBackbone("resnet50", pretrained=False, out_indices=(1, 2, 3, 4)).eval()
    vit448 = ViTBackbone("swin_tiny_patch4_window7_224", pretrained=False, out_indices=(0, 1, 2, 3), img_size=448).eval()
    x = torch.zeros(1, 3, 448, 448)
    cf = cnn(x)
    vf = vit448(x)
    expected_grids = [(112, 112), (56, 56), (28, 28), (14, 14)]
    for s in range(4):
        assert cf[s].shape[-2:] == expected_grids[s]
        assert vf[s].shape[-2:] == expected_grids[s]

    # Exact 2x mapping from 224 grid (56x56) to 448 grid (112x112)
    h224, w224 = 56, 56
    h448, w448 = 112, 112
    idx_224 = 3135  # last patch of image 0: y=55, x=55
    p_s_224 = h224 * w224
    img_i = idx_224 // p_s_224
    rem = idx_224 % p_s_224
    y224, x224 = rem // w224, rem % w224
    y448, x448 = 2 * y224, 2 * x224
    assert (img_i, y448, x448) == (0, 110, 110)
    assert y448 < h448 and x448 < w448

