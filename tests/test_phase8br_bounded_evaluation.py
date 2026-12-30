"""Phase 8B-R tests: exact parity of bounded Pixel AP/AUROC & AUPRO against sklearn and reference."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.aupro_reference import compute_reference_aupro
from model.stage2.phase8br_bounded_metrics import compute_bounded_pixel_ap_auroc


def test_bounded_pixel_ap_auroc_parity_adversarial(tmp_path):
    rng = np.random.Generator(np.random.PCG64(42))
    # 1. Random unbounded scores (>1.0) + imbalanced masks + clean images
    maps = [rng.uniform(0.5, 15.0, size=(32, 32)).astype(np.float32) for _ in range(6)]
    masks = [np.zeros((32, 32), dtype=np.uint8) for _ in range(6)]
    masks[0][4:8, 4:8] = 1
    masks[2][10:12, 10:14] = 1
    masks[5][0:2, 0:2] = 1

    ap_b, auc_b = compute_bounded_pixel_ap_auroc(zip(maps, masks), tmp_path)
    y_all = np.concatenate([m.ravel() for m in masks])
    s_all = np.concatenate([m.ravel() for m in maps])
    assert abs(ap_b - float(average_precision_score(y_all, s_all))) <= 1e-10
    assert abs(auc_b - float(roc_auc_score(y_all, s_all))) <= 1e-10

    # 2. Adversarial ties & tightly clustered scores
    maps_t = [np.full((16, 16), 3.14159, dtype=np.float32) for _ in range(4)]
    maps_t[1][2:6, 2:6] = 3.14160
    maps_t[3][8:10, 8:10] = 3.14158
    masks_t = [np.zeros((16, 16), dtype=np.uint8) for _ in range(4)]
    masks_t[1][2:5, 2:5] = 1
    masks_t[2][4:6, 4:6] = 1
    ap_bt, auc_bt = compute_bounded_pixel_ap_auroc(zip(maps_t, masks_t), tmp_path)
    yt = np.concatenate([m.ravel() for m in masks_t])
    st = np.concatenate([m.ravel() for m in maps_t])
    assert abs(ap_bt - float(average_precision_score(yt, st))) <= 1e-10
    assert abs(auc_bt - float(roc_auc_score(yt, st))) <= 1e-10

    # 3. Constant scores
    maps_c = [np.full((16, 16), 5.0, dtype=np.float32) for _ in range(2)]
    masks_c = [np.zeros((16, 16), dtype=np.uint8) for _ in range(2)]
    masks_c[0][1:3, 1:3] = 1
    ap_bc, auc_bc = compute_bounded_pixel_ap_auroc(zip(maps_c, masks_c), tmp_path)
    yc = np.concatenate([m.ravel() for m in masks_c])
    sc = np.concatenate([m.ravel() for m in maps_c])
    assert abs(ap_bc - float(average_precision_score(yc, sc))) <= 1e-10
    assert abs(auc_bc - float(roc_auc_score(yc, sc))) <= 1e-10


def test_bounded_aupro_parity_with_reference(tmp_path):
    rng = np.random.Generator(np.random.PCG64(99))
    maps = [rng.uniform(1.0, 20.0, size=(32, 32)).astype(np.float32) for _ in range(4)]
    masks = [np.zeros((32, 32), dtype=np.uint8) for _ in range(4)]
    masks[0][2:6, 2:6] = 1
    masks[0][20:24, 20:24] = 1  # disconnected region
    masks[2][10:15, 10:15] = 1
    maps[0][2:6, 2:6] += 8.0

    ref_05 = compute_reference_aupro(np.stack(maps), np.stack(masks), max_fpr=0.05)["aupro"]
    bnd_05 = compute_bounded_aupro(zip(maps, masks), max_fpr=0.05, temp_root=tmp_path)["aupro"]
    assert abs(ref_05 - bnd_05) <= 1e-6

    ref_30 = compute_reference_aupro(np.stack(maps), np.stack(masks), max_fpr=0.30)["aupro"]
    bnd_30 = compute_bounded_aupro(zip(maps, masks), max_fpr=0.30, temp_root=tmp_path)["aupro"]
    assert abs(ref_30 - bnd_30) <= 1e-6
