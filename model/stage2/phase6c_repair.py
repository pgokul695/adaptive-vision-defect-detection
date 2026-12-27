"""Phase 6C Task 4-5: Spatial patch-level gate repair (B5_PATCH_GATE_NN) on dev data only."""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.data.datasets import denormalize_imagenet
from model.data.transforms import PairedTransform
from model.stage2.phase6b_paired_fusion import AlignedFourScaleBackbones, FourScalePairedFusion, _chunked_sq_dists
from model.stage2.synthetic import _renormalize, generate_cutpaste, generate_scar, generate_texture_corruption

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]


class PerPatchAdaptiveGate(nn.Module):
    """Spatial patch-level gate alpha_s(y, x) in [0, 1] from local CNN/Swin descriptors + branch min-dists."""

    def __init__(self, c_cnn: int, c_swin: int, hidden: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(c_cnn + c_swin + 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        q_cnn: torch.Tensor,
        q_swin: torch.Tensor,
        d_cnn_min: torch.Tensor,
        d_swin_min: torch.Tensor,
    ) -> torch.Tensor:
        """Args: q_cnn [P, C_c], q_swin [P, C_v], d_cnn_min [P], d_swin_min [P] -> alpha [P]."""
        qc_n = F.normalize(q_cnn, p=2, dim=1)
        qv_n = F.normalize(q_swin, p=2, dim=1)
        ev = torch.stack([torch.log1p(d_cnn_min), torch.log1p(d_swin_min)], dim=1)
        x = torch.cat([qc_n, qv_n, ev], dim=1)
        return self.mlp(x).squeeze(1)


class FourScalePatchGateFusion(nn.Module):
    """B5_PATCH_GATE_NN: 4-scale paired-patch fusion with spatial per-patch gating."""

    def __init__(self, cnn_channels: List[int], swin_channels: List[int]) -> None:
        super().__init__()
        self.gates = nn.ModuleList([
            PerPatchAdaptiveGate(cnn_channels[s], swin_channels[s], hidden=32)
            for s in range(4)
        ])
        self.margin = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

    def forward_with_bank(
        self,
        c_feats: List[torch.Tensor],
        v_feats: List[torch.Tensor],
        bank_scales: List[Dict[str, Any]],
        exclude_img_indices: Optional[List[int]] = None,
        override_alphas_per_scale: Optional[List[torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        b = c_feats[0].shape[0]
        dev = c_feats[0].device
        scale_maps_224 = []
        alphas_out: List[torch.Tensor] = []  # [4] tensors of [B, P_s]

        for s in range(4):
            sc_data = bank_scales[s]
            c_bank = sc_data["cnn_bank"].to(dev)
            v_bank = sc_data["swin_bank"].to(dev)
            src_idx = sc_data["source_img_idx"].to(dev)
            norm_c = float(sc_data["norm_cnn"])
            norm_v = float(sc_data["norm_swin"])
            hs, ws = c_feats[s].shape[2], c_feats[s].shape[3]

            b_maps, b_alphas = [], []
            for bi in range(b):
                qc = c_feats[s][bi].permute(1, 2, 0).reshape(-1, c_feats[s].shape[1])
                qv = v_feats[s][bi].permute(1, 2, 0).reshape(-1, v_feats[s].shape[1])
                ex_i = exclude_img_indices[bi] if exclude_img_indices is not None else None
                with torch.no_grad():
                    if ex_i is not None:
                        valid_m = src_idx != int(ex_i)
                        c_b = c_bank[valid_m]
                        v_b = v_bank[valid_m]
                    else:
                        c_b = c_bank
                        v_b = v_bank
                    dc = _chunked_sq_dists(qc, c_b) / norm_c
                    dv = _chunked_sq_dists(qv, v_b) / norm_v
                    dc_min = dc.min(dim=1).values
                    dv_min = dv.min(dim=1).values

                if override_alphas_per_scale is not None:
                    alpha_p = override_alphas_per_scale[s][bi].to(dev)
                else:
                    alpha_p = self.gates[s](qc, qv, dc_min, dv_min)  # [P_s]

                d_joint = alpha_p.unsqueeze(1) * dc + (1.0 - alpha_p.unsqueeze(1)) * dv
                d_min = d_joint.min(dim=1).values.view(1, 1, hs, ws)
                b_maps.append(d_min)
                b_alphas.append(alpha_p)

            s_grid = torch.cat(b_maps, dim=0)
            s_up = F.interpolate(s_grid, size=(224, 224), mode="bilinear", align_corners=False)
            scale_maps_224.append(s_up)
            alphas_out.append(torch.stack(b_alphas, dim=0))

        fused_map = 0.25 * sum(scale_maps_224)
        scores = fused_map.view(b, -1).max(dim=1).values
        return {"anomaly_map": fused_map.squeeze(1), "anomaly_score": scores, "spatial_alphas": alphas_out}


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase6c"
    runs_dir = ROOT_DIR / "runs/phase6c"
    lock = json.loads((docs_dir / "phase6c_repair_protocol_lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((docs_dir / "phase6c_repair_protocol.yaml").read_bytes()).hexdigest() == lock["protocol_sha256"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbones = AlignedFourScaleBackbones(pretrained=True).to(device)
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    train_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    val_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in p1["samples"]:
        if s["category"] in PILOT_CATS:
            if s["experimental_split"] == "train_nominal":
                train_by_cat[s["category"]].append(s)
            elif s["experimental_split"] == "val_nominal":
                val_by_cat[s["category"]].append(s)

    banks = {c: torch.load(ROOT_DIR / f"runs/phase6b/banks/{c}_paired_bank.pt", map_location="cpu", weights_only=False) for c in PILOT_CATS}
    tf = PairedTransform(profile="test", image_size=224)

    # 1. Train B5_PATCH_GATE_NN on identical synthetic budget (5 epochs, batch_size=2, lr=1e-3, seed=42)
    b5 = FourScalePatchGateFusion(backbones.cnn_channels, backbones.vit_channels).to(device)
    opt = torch.optim.AdamW(b5.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    imgs_by_cat: Dict[str, torch.Tensor] = {}
    for c in PILOT_CATS:
        recs = sorted(train_by_cat[c], key=lambda x: str(x["sample_id"]))
        imgs_by_cat[c] = torch.stack([tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in recs], dim=0)

    rng = random.Random(42)
    np_rng = np.random.Generator(np.random.PCG64(42))
    t0 = time.perf_counter()
    ep_losses_list = []

    for ep in range(5):
        order = [(c, i) for c in PILOT_CATS for i in range(len(imgs_by_cat[c]))]
        perm = np_rng.permutation(len(order))
        by_cat_idx: Dict[str, List[int]] = defaultdict(list)
        for pi in perm:
            c, i = order[int(pi)]
            by_cat_idx[c].append(i)
        ep_l = []
        for c in PILOT_CATS:
            idxs = by_cat_idx[c]
            b_scales = banks[c]["scales"]
            for st in range(0, len(idxs), 2):
                b_idxs = idxs[st : st + 2]
                syn_i, syn_m = [], []
                for bi in b_idxs:
                    if rng.random() < 0.5:
                        cor, m = generate_cutpaste(denormalize_imagenet(imgs_by_cat[c][bi]), rng)
                        syn_i.append(_renormalize(cor)); syn_m.append(m.squeeze(0))
                    else:
                        syn_i.append(imgs_by_cat[c][bi]); syn_m.append(torch.zeros((224, 224), dtype=torch.float32))
                xb = torch.stack(syn_i, dim=0).to(device)
                mb = torch.stack(syn_m, dim=0).to(device)
                with torch.no_grad():
                    cf, vf = backbones.extract_4scales(xb)
                out = b5.forward_with_bank(cf, vf, b_scales, exclude_img_indices=b_idxs)
                loss = bce((b5.logit_scale * (out["anomaly_map"] - b5.margin)).float(), mb.float())
                opt.zero_grad(); loss.backward(); opt.step()
                ep_l.append(float(loss.item()))
        ep_losses_list.append(round(float(np.mean(ep_l)), 5))
    train_sec = time.perf_counter() - t0
    torch.save(b5.state_dict(), runs_dir / "b5_patch_gate.pt")
    b5.eval()

    # 2. Compute train_nominal mean spatial gate per scale for B5_MEAN
    train_alpha_means = [0.0] * 4
    n_train_tot = 0
    with torch.no_grad():
        for c in PILOT_CATS:
            recs = sorted(train_by_cat[c], key=lambda x: str(x["sample_id"]))[:30]
            b_scales = banks[c]["scales"]
            for st in range(0, len(recs), 2):
                br = recs[st : st + 2]
                imgs = torch.stack([tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
                cf, vf = backbones.extract_4scales(imgs)
                out = b5.forward_with_bank(cf, vf, b_scales)
                for s in range(4):
                    train_alpha_means[s] += float(out["spatial_alphas"][s].sum().item()) / out["spatial_alphas"][s].shape[1]
                n_train_tot += len(br)
    b5_mean_per_scale = [m / n_train_tot for m in train_alpha_means]

    # 3. Held-out synthetic dev suite (val_nominal + mixed cutpaste/texture/scar; zero test_final access!)
    b1 = FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B1_SWIN_ONLY_NN").to(device)
    b3 = FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B3_STATIC_LEARNED_NN").to(device)
    b3.load_state_dict(torch.load(ROOT_DIR / "runs/phase6b/b3_static_gate.pt", map_location=device, weights_only=False))
    b3.eval()
    f0010 = FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B4_ADAPTIVE_GATE_NN").to(device)
    a0010 = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32, device=device)

    dev_rng_py = random.Random(999)
    dev_rng_np = np.random.Generator(np.random.PCG64(999))

    arms = ["B1_SWIN_ONLY_NN", "B3_STATIC_LEARNED_NN", "FIXED_0010_NN", "B5_PATCH_GATE_NN", "B5_MEAN_GATE_NN", "B5_SHUFFLED_GATE_NN"]
    dev_results = []
    evidence_samples = []

    for c in PILOT_CATS:
        recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
        b_scales = banks[c]["scales"]
        dev_imgs, dev_masks, dev_labels, dev_kinds = [], [], [], []
        for i, r in enumerate(recs):
            x0, _, _ = tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)
            if i % 2 == 0:
                img01 = denormalize_imagenet(x0)
                k_mod = i % 6
                if k_mod == 0:
                    cor, m = generate_cutpaste(img01, dev_rng_py); kind = "cutpaste"
                elif k_mod == 2:
                    cor, m = generate_texture_corruption(img01, dev_rng_py, dev_rng_np); kind = "texture_corruption"
                else:
                    cor, m = generate_scar(img01, dev_rng_py); kind = "scar"
                dev_imgs.append(_renormalize(cor))
                dev_masks.append((m.squeeze(0).numpy() > 0.5).astype(np.uint8))
                dev_labels.append(1)
                dev_kinds.append(kind)
            else:
                dev_imgs.append(x0)
                dev_masks.append(np.zeros((224, 224), dtype=np.uint8))
                dev_labels.append(0)
                dev_kinds.append("clean")

        y_img = np.asarray(dev_labels, dtype=np.int32)
        gt_m = np.stack(dev_masks, axis=0)

        # Precompute B5 spatial alphas for B5_MEAN and B5_SHUFFLED
        b5_alphas_cat = [[] for _ in range(4)]
        scores_by_arm: Dict[str, List[float]] = {a: [] for a in arms}
        maps_by_arm: Dict[str, List[np.ndarray]] = {a: [] for a in arms}

        with torch.no_grad():
            for i in range(len(dev_imgs)):
                xb = dev_imgs[i].unsqueeze(0).to(device)
                cf, vf = backbones.extract_4scales(xb)
                o1 = b1.forward_with_bank(cf, vf, b_scales)
                o3 = b3.forward_with_bank(cf, vf, b_scales)
                o0 = f0010.forward_with_bank(cf, vf, b_scales, override_alphas=a0010)
                o5 = b5.forward_with_bank(cf, vf, b_scales)
                ov_mean = [torch.full_like(o5["spatial_alphas"][s], b5_mean_per_scale[s]) for s in range(4)]
                o5m = b5.forward_with_bank(cf, vf, b_scales, override_alphas_per_scale=ov_mean)

                for s in range(4):
                    b5_alphas_cat[s].append(o5["spatial_alphas"][s].cpu())

                for ak, oo in [("B1_SWIN_ONLY_NN", o1), ("B3_STATIC_LEARNED_NN", o3), ("FIXED_0010_NN", o0), ("B5_PATCH_GATE_NN", o5), ("B5_MEAN_GATE_NN", o5m)]:
                    scores_by_arm[ak].append(float(oo["anomaly_score"].item()))
                    maps_by_arm[ak].append(oo["anomaly_map"].squeeze(0).cpu().numpy())

            # B5_SHUFFLED: permute spatial alphas across images in this category
            perm = np.random.default_rng(321 + len(c)).permutation(len(dev_imgs))
            for i in range(len(dev_imgs)):
                xb = dev_imgs[i].unsqueeze(0).to(device)
                cf, vf = backbones.extract_4scales(xb)
                ov_shuf = [b5_alphas_cat[s][int(perm[i])] for s in range(4)]
                o5s = b5.forward_with_bank(cf, vf, b_scales, override_alphas_per_scale=ov_shuf)
                scores_by_arm["B5_SHUFFLED_GATE_NN"].append(float(o5s["anomaly_score"].item()))
                maps_by_arm["B5_SHUFFLED_GATE_NN"].append(o5s["anomaly_map"].squeeze(0).cpu().numpy())

        # Explainability evidence record for first anomalous dev example of category
        ex_idx = 0
        evidence_samples.append({
            "category": c,
            "kind": dev_kinds[ex_idx],
            "b5_score": scores_by_arm["B5_PATCH_GATE_NN"][ex_idx],
            "b5_mean_score": scores_by_arm["B5_MEAN_GATE_NN"][ex_idx],
            "b5_shuffled_score": scores_by_arm["B5_SHUFFLED_GATE_NN"][ex_idx],
            "b5_spatial_alpha_stats": {
                f"scale_{s}": {
                    "mean": round(float(b5_alphas_cat[s][ex_idx].mean()), 4),
                    "std": round(float(b5_alphas_cat[s][ex_idx].std()), 4),
                    "min": round(float(b5_alphas_cat[s][ex_idx].min()), 4),
                    "max": round(float(b5_alphas_cat[s][ex_idx].max()), 4),
                }
                for s in range(4)
            },
        })

        for ak in arms:
            sc_arr = np.asarray(scores_by_arm[ak], dtype=np.float64)
            mp_arr = np.stack(maps_by_arm[ak], axis=0)
            dev_results.append({
                "arm": ak, "category": c,
                "dev_image_auroc": round(float(roc_auc_score(y_img, sc_arr)), 6),
                "dev_pixel_auroc": round(float(roc_auc_score(gt_m.ravel(), mp_arr.ravel())), 6),
                "dev_pixel_ap": round(float(average_precision_score(gt_m.ravel(), mp_arr.ravel())), 6),
            })

    df_dev = pd.DataFrame(dev_results)
    df_dev.to_csv(docs_dir / "phase6c_dev_per_category.csv", index=False)
    summary_dev = df_dev.groupby("arm")[["dev_image_auroc", "dev_pixel_auroc", "dev_pixel_ap"]].mean().round(6)
    summary_dev.to_csv(docs_dir / "phase6c_dev_summary.csv")

    rep_json = {
        "train_sec": round(train_sec, 2),
        "epoch_losses": ep_losses_list,
        "b5_train_mean_alpha_per_scale": [round(x, 4) for x in b5_mean_per_scale],
        "dev_summary": summary_dev.to_dict(orient="index"),
        "explainability_evidence_samples": evidence_samples,
    }
    (docs_dir / "phase6c_repair_summary.json").write_text(json.dumps(rep_json, indent=2), encoding="utf-8")
    print("=== PHASE 6C REPAIR DEV SUMMARY ===")
    print(summary_dev.to_string())
    print("\n=== SPATIAL ALPHA STATS (EXPLAINABILITY EVIDENCE) ===")
    print(json.dumps(evidence_samples, indent=2))


if __name__ == "__main__":
    main()

