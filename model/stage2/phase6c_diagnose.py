"""Phase 6C Tasks 1-3: Reconcile B0/B1/B4 intersections, diagnose gate collapse, and measure dev branch preference."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.data.datasets import denormalize_imagenet
from model.data.transforms import PairedTransform
from model.stage2.phase6b_paired_fusion import AlignedFourScaleBackbones, FourScalePairedFusion, _chunked_sq_dists
from model.stage2.synthetic import _renormalize, generate_cutpaste, generate_texture_corruption

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase6c"
    runs_dir = ROOT_DIR / "runs/phase6c"
    docs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reconcile 3-way B0 / B1 / B4 intersection from archived runs/phase6b/per_image_results.csv
    df_pi = pd.read_csv(ROOT_DIR / "runs/phase6b/per_image_results.csv")
    piv = df_pi.pivot(index=["category", "sample_id", "label"], columns="arm", values="decision").reset_index()

    def _3way(sub: pd.DataFrame) -> Dict[str, int]:
        d0 = sub["B0_CNN_ONLY_NN"].values == 1
        d1 = sub["B1_SWIN_ONLY_NN"].values == 1
        d4 = sub["B4_ADAPTIVE_GATE_NN"].values == 1
        out = {}
        for b0 in (0, 1):
            for b1 in (0, 1):
                for b4 in (0, 1):
                    out[f"b0={b0}_b1={b1}_b4={b4}"] = int(((d0 == b0) & (d1 == b1) & (d4 == b4)).sum())
        out["total"] = int(len(sub))
        return out

    intersection = {
        "anomalous_437": _3way(piv[piv["label"] == 1]),
        "normal_162": _3way(piv[piv["label"] == 0]),
    }

    # 2. Exact unrounded inspection of saved B3 & B4 checkpoints on val_nominal
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbones = AlignedFourScaleBackbones(pretrained=True).to(device)
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    val_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    train_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in p1["samples"]:
        if s["category"] in PILOT_CATS:
            if s["experimental_split"] == "val_nominal":
                val_by_cat[s["category"]].append(s)
            elif s["experimental_split"] == "train_nominal":
                train_by_cat[s["category"]].append(s)

    banks = {c: torch.load(ROOT_DIR / f"runs/phase6b/banks/{c}_paired_bank.pt", map_location="cpu", weights_only=False) for c in PILOT_CATS}

    b4 = FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B4_ADAPTIVE_GATE_NN").to(device)
    b4.load_state_dict(torch.load(ROOT_DIR / "runs/phase6b/b4_adaptive_gate.pt", map_location=device, weights_only=False))
    b4.eval()

    b3 = FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B3_STATIC_LEARNED_NN").to(device)
    b3.load_state_dict(torch.load(ROOT_DIR / "runs/phase6b/b3_static_gate.pt", map_location=device, weights_only=False))
    b3.eval()

    tf = PairedTransform(profile="test", image_size=224)
    logits_per_scale = [[] for _ in range(4)]
    alphas_per_scale = [[] for _ in range(4)]
    with torch.no_grad():
        for c in PILOT_CATS:
            recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
            for st in range(0, len(recs), 8):
                br = recs[st : st + 8]
                imgs = torch.stack([tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
                cf, vf = backbones.extract_4scales(imgs)
                for s in range(4):
                    # Extract pre-sigmoid logit by running mlp[:-1]
                    gc = torch.nn.functional.normalize(torch.nn.functional.adaptive_avg_pool2d(cf[s], (1, 1)).flatten(1), p=2, dim=1)
                    gv = torch.nn.functional.normalize(torch.nn.functional.adaptive_avg_pool2d(vf[s], (1, 1)).flatten(1), p=2, dim=1)
                    z = b4.gates[s].mlp[:-1](torch.cat([gc, gv], dim=1)).squeeze(1)
                    logits_per_scale[s].append(z.cpu().numpy())
                    alphas_per_scale[s].append(torch.sigmoid(z).cpu().numpy())

    exact_b4_val = {}
    for s in range(4):
        z = np.concatenate(logits_per_scale[s])
        a = np.concatenate(alphas_per_scale[s])
        exact_b4_val[f"scale_{s}"] = {
            "logit_min": float(z.min()), "logit_median": float(np.median(z)), "logit_max": float(z.max()), "logit_std": float(z.std()),
            "alpha_min": float(a.min()), "alpha_median": float(np.median(a)), "alpha_max": float(a.max()), "alpha_std": float(a.std()),
            "frac_alpha_lt_1e-3": float((a < 1e-3).mean()), "frac_alpha_gt_0.999": float((a > 0.999).mean()),
        }

    # 3. Retrospective instrumented replay of first 25 optimizer steps on screw train_nominal
    b4_rep = FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B4_ADAPTIVE_GATE_NN").to(device)
    opt = torch.optim.AdamW(list(b4_rep.gates.parameters()) + [b4_rep.margin, b4_rep.logit_scale], lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    recs_screw = sorted(train_by_cat["screw"], key=lambda x: str(x["sample_id"]))
    imgs_screw = torch.stack([tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in recs_screw], dim=0)
    rng = random.Random(42)
    step_logs = []
    for step in range(25):
        b_idxs = [(step * 2) % len(recs_screw), (step * 2 + 1) % len(recs_screw)]
        out_imgs, out_masks = [], []
        for bi in b_idxs:
            if rng.random() < 0.5:
                cor, m = generate_cutpaste(denormalize_imagenet(imgs_screw[bi]), rng)
                out_imgs.append(_renormalize(cor))
                out_masks.append(m.squeeze(0))
            else:
                out_imgs.append(imgs_screw[bi])
                out_masks.append(torch.zeros((224, 224), dtype=torch.float32))
        xb = torch.stack(out_imgs, dim=0).to(device)
        mb = torch.stack(out_masks, dim=0).to(device)
        with torch.no_grad():
            cf, vf = backbones.extract_4scales(xb)
        out = b4_rep.forward_with_bank(cf, vf, banks["screw"]["scales"], exclude_img_indices=b_idxs)
        loss = bce((b4_rep.logit_scale * (out["anomaly_map"] - b4_rep.margin)).float(), mb.float())
        opt.zero_grad()
        loss.backward()
        gnorms = [round(float(torch.nn.utils.clip_grad_norm_(b4_rep.gates[s].parameters(), 1e9)), 4) for s in range(4)]
        opt.step()
        if step in (0, 1, 5, 10, 24):
            step_logs.append({
                "step": step,
                "loss": round(float(loss.item()), 4),
                "alphas_mean": out["alphas"].detach().cpu().numpy().mean(axis=0).round(4).tolist(),
                "gate_grad_norms": gnorms,
            })

    # 4. Synthetic development branch-preference analysis (val_nominal + cutpaste / texture_corruption)
    np_rng = np.random.Generator(np.random.PCG64(777))
    py_rng = random.Random(777)
    pref_rows = []
    # Also check literal [0,0,1,0] vs b4_adaptive_gate on synthetic dev set
    literal_0010 = FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B4_ADAPTIVE_GATE_NN").to(device)
    lit_alpha_val = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)

    dev_scores_b4, dev_scores_0010, dev_labels = [], [], []
    for c in PILOT_CATS:
        recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))[:16]
        bank_scales = banks[c]["scales"]
        scale_c_pos = [[] for _ in range(4)]
        scale_c_neg = [[] for _ in range(4)]
        scale_v_pos = [[] for _ in range(4)]
        scale_v_neg = [[] for _ in range(4)]
        for i, r in enumerate(recs):
            x0, _, _ = tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)
            if i % 2 == 0:
                img01 = denormalize_imagenet(x0)
                cor01, m = generate_cutpaste(img01, py_rng) if (i % 4 == 0) else generate_texture_corruption(img01, py_rng, np_rng)
                x_in = _renormalize(cor01).unsqueeze(0).to(device)
                m_224 = m.squeeze(0).numpy() > 0.5
                dev_labels.append(1)
            else:
                x_in = x0.unsqueeze(0).to(device)
                m_224 = np.zeros((224, 224), dtype=bool)
                dev_labels.append(0)

            with torch.no_grad():
                cf, vf = backbones.extract_4scales(x_in)
                out_b4 = b4.forward_with_bank(cf, vf, bank_scales)
                out_0010 = literal_0010.forward_with_bank(cf, vf, bank_scales, override_alphas=lit_alpha_val.unsqueeze(0))
                dev_scores_b4.append(float(out_b4["anomaly_score"].item()))
                dev_scores_0010.append(float(out_0010["anomaly_score"].item()))

                for s in range(4):
                    sc_d = bank_scales[s]
                    qc = cf[s][0].permute(1, 2, 0).reshape(-1, cf[s].shape[1])
                    qv = vf[s][0].permute(1, 2, 0).reshape(-1, vf[s].shape[1])
                    dc = (_chunked_sq_dists(qc, sc_d["cnn_bank"].to(device)).min(dim=1).values / float(sc_d["norm_cnn"])).view(1, 1, cf[s].shape[2], cf[s].shape[3])
                    dv = (_chunked_sq_dists(qv, sc_d["swin_bank"].to(device)).min(dim=1).values / float(sc_d["norm_swin"])).view(1, 1, vf[s].shape[2], vf[s].shape[3])
                    dc_up = torch.nn.functional.interpolate(dc, size=(224, 224), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
                    dv_up = torch.nn.functional.interpolate(dv, size=(224, 224), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
                    if m_224.any():
                        scale_c_pos[s].append(dc_up[m_224])
                        scale_v_pos[s].append(dv_up[m_224])
                        scale_c_neg[s].append(dc_up[~m_224])
                        scale_v_neg[s].append(dv_up[~m_224])
                    else:
                        scale_c_neg[s].append(dc_up.ravel())
                        scale_v_neg[s].append(dv_up.ravel())

        for s in range(4):
            cp = np.concatenate(scale_c_pos[s]); cn = np.concatenate(scale_c_neg[s])
            vp = np.concatenate(scale_v_pos[s]); vn = np.concatenate(scale_v_neg[s])
            auc_c = float(roc_auc_score(np.concatenate([np.ones(len(cp)), np.zeros(len(cn))]), np.concatenate([cp, cn])))
            auc_v = float(roc_auc_score(np.concatenate([np.ones(len(vp)), np.zeros(len(vn))]), np.concatenate([vp, vn])))
            pref_rows.append({
                "category": c, "scale": s,
                "cnn_pixel_auroc": round(auc_c, 4), "swin_pixel_auroc": round(auc_v, 4),
                "better_branch": "CNN" if auc_c > auc_v else "Swin",
                "delta_cnn_minus_swin": round(auc_c - auc_v, 4),
            })

    df_pref = pd.DataFrame(pref_rows)
    df_pref.to_csv(docs_dir / "dev_branch_preference.csv", index=False)

    diag = {
        "pilot_3way_intersection": intersection,
        "b3_static_alphas": torch.sigmoid(b3.static_logits).detach().cpu().numpy().tolist(),
        "b4_exact_val_nominal_stats": exact_b4_val,
        "retrospective_first_25_steps": step_logs,
        "literal_0010_vs_b4_on_syn_dev": {
            "max_score_abs_diff": float(np.max(np.abs(np.array(dev_scores_b4) - np.array(dev_scores_0010)))),
            "b4_auroc": float(roc_auc_score(dev_labels, dev_scores_b4)),
            "literal_0010_auroc": float(roc_auc_score(dev_labels, dev_scores_0010)),
        },
        "dev_branch_preference_summary": df_pref.groupby("scale")[["cnn_pixel_auroc", "swin_pixel_auroc", "delta_cnn_minus_swin"]].mean().round(4).to_dict(orient="index"),
    }
    (docs_dir / "phase6c_diagnosis.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(json.dumps(diag, indent=2))
    print("\n=== DEV BRANCH PREFERENCE BY CATEGORY & SCALE ===")
    print(df_pref.to_string(index=False))


if __name__ == "__main__":
    main()

