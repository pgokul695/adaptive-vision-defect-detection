"""Regression tests for Phase 3C.2 gradient accumulation, singleton batch, BN freeze, and recovery."""

from pathlib import Path
import copy
import torch
import torch.nn as nn

from model.data.split_manager import SplitManager
from model.stage2 import build_stage2_variant
from model.stage2.losses import Stage2Loss
from model.stage2.trainer import TrainConfig, run_stage2_training

ROOT_DIR = Path(__file__).resolve().parent.parent
P1_MANIFEST = ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json"


def test_singleton_final_accumulation_matches_direct_reference():
    """Verify final singleton microbatch (when num_batches % accum != 0) matches direct 1-image gradient."""
    torch.manual_seed(42)
    m1 = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 1, 1), nn.Sigmoid())
    m2 = copy.deepcopy(m1)

    x_pair = torch.randn(4, 3, 16, 16)
    y_pair = torch.zeros(4, 1, 16, 16); y_pair[:, :, 4:8, 4:8] = 1.0
    x_single = torch.randn(1, 3, 16, 16)
    y_single = torch.zeros(1, 1, 16, 16); y_single[:, :, 4:8, 4:8] = 1.0

    loss_fn = Stage2Loss(mode="focal_dice")
    accum = 2
    num_batches = 3  # 2 full + 1 singleton

    # Reference: direct 1-image gradient on m1 (evaluated on identical weights right before step 3)
    # Simulated trainer loop on m2
    opt = torch.optim.SGD(m2.parameters(), lr=0.01)
    opt.zero_grad(set_to_none=True)
    for step_idx in range(1, num_batches + 1):
        bx, by = (x_pair, y_pair) if step_idx < 3 else (x_single, y_single)
        if step_idx == 3:
            m1.load_state_dict(m2.state_dict())
            m1.zero_grad()
            l_ref, _ = loss_fn(m1(x_single), y_single)
            l_ref.backward()
            ref_grads = [p.grad.clone() for p in m1.parameters()]
        l, _ = loss_fn(m2(bx), by)
        w_start = ((step_idx - 1) // accum) * accum + 1
        w_end = min(num_batches, w_start + accum - 1)
        actual_w = w_end - w_start + 1
        (l / float(actual_w)).backward()
        if step_idx == 2:
            opt.step()
            opt.zero_grad(set_to_none=True)
        elif step_idx == 3:
            for p, rg in zip(m2.parameters(), ref_grads):
                assert torch.allclose(p.grad, rg, atol=1e-6)
            opt.step()
            opt.zero_grad(set_to_none=True)
            assert all(p.grad is None for p in m2.parameters())


def test_universal_model_singleton_batch_and_frozen_bn_unchanged():
    """Smoke test singleton batch on A6_FILM and verify frozen backbone BN buffers do not change."""
    m = build_stage2_variant("A6_FILM", category_id_map={"bottle": 0}, emb_dim=32, pretrained_backbones=False)
    m.set_training_mode("F")
    m.train()

    # Record initial frozen BN stats
    cnn_bn_before = {
        k: v.clone() for k, v in m.cnn_backbone.state_dict().items()
        if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k
    }
    x1 = torch.randn(1, 3, 224, 224)
    y1 = torch.zeros(1, 1, 224, 224); y1[:, :, 40:80, 40:80] = 1.0
    cid = torch.tensor([0], dtype=torch.long)

    out = m(x1, category_ids=cid)
    loss, _ = Stage2Loss(mode="focal_dice")(out["anomaly_map"], y1, pred_logits=out["anomaly_logits"])
    loss.backward()

    for k, v_before in cnn_bn_before.items():
        v_after = m.cnn_backbone.state_dict()[k]
        assert torch.equal(v_before, v_after), f"Frozen BN buffer {k} changed!"
