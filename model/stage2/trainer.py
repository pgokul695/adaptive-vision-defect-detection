"""Reproducible multi-category Stage 2 P1 trainer with matched init, step recovery, and stability tracking."""

import csv
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from model.data.leakage import LeakageAuditor
from model.data.samplers import ManifestDataset, make_dataloader
from model.data.split_manager import SplitManager
from model.stage2.architectures import UniversalStage2Model
from model.stage2.losses import NumericalStabilityError, Stage2Loss
from model.stage2.synthetic import ReproducibleSyntheticDataset


@dataclass
class TrainConfig:
    arch_name: str = "A5_CATEGORY_GATE"
    training_mode: str = "F"
    emb_dim: int = 32
    image_size: int = 224
    batch_size: int = 8
    grad_accum_steps: int = 1
    epochs: int = 15
    backbone_lr: float = 1e-5
    head_lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    sampling: str = "category_balanced"
    synthetic_strategy: str = "mixed"
    synthetic_prob: float = 0.5
    loss_mode: str = "focal_dice"
    seed: int = 42
    patience: int = 999  # Do not early-stop weaker architectures in fixed-budget pilot
    save_every_steps: int = 0
    snapshot_steps: List[int] = field(default_factory=list)
    max_consecutive_amp_skips: int = 5
    categories: Optional[List[str]] = None

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode("utf-8")).hexdigest()


def _capture_rng_states() -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: Dict[str, Any]) -> None:
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        torch.set_rng_state(states["torch_cpu"].cpu())
    if "torch_cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in states["torch_cuda"]])


def save_checkpoint_atomic(payload: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def apply_matched_initialization(
    model: UniversalStage2Model,
    ref_state_dict: Optional[Dict[str, torch.Tensor]],
) -> Dict[str, str]:
    """Copy compatible initial weights from reference (e.g. A4) and return checksums of shared tensors."""
    if ref_state_dict is not None:
        m_sd = model.state_dict()
        loaded = {}
        for k, v in ref_state_dict.items():
            # Direct match for projections, gates, fpn_merge, head
            if k in m_sd and m_sd[k].shape == v.shape:
                loaded[k] = v.clone()
            # Map A4 gates.* -> A5 cat_gates.*.base_gate.*
            if k.startswith("gates."):
                nk = k.replace("gates.", "cat_gates.", 1).replace(".mlp.", ".base_gate.mlp.", 1)
                if nk in m_sd and m_sd[nk].shape == v.shape:
                    loaded[nk] = v.clone()
        model.load_state_dict(loaded, strict=False)

    checksums = {}
    for k, v in model.state_dict().items():
        if any(k.startswith(p) for p in ("cnn_projections.", "vit_projections.", "gates.", "fpn_merge.", "head.")):
            checksums[k] = hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()[:16]
    return checksums


def run_stage2_training(
    manifest_path: Path,
    dataset_root: Path,
    output_dir: Path,
    cfg: TrainConfig,
    resume_from: Optional[Path] = None,
    max_steps_per_epoch: Optional[int] = None,
    matched_ref_state: Optional[Dict[str, torch.Tensor]] = None,
    record_witness: bool = False,
    on_microbatch_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run controlled P1 multi-category Stage 2 training with step-level recovery & stability tracking."""
    manifest = SplitManager.load_manifest(manifest_path)
    LeakageAuditor.assert_clean(manifest, expected_protocol="P1_ONE_CLASS")

    output_dir = Path(output_dir)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    cat_id_map: Dict[str, int] = {}
    for s in manifest["samples"]:
        if cfg.categories is None or s["category"] in cfg.categories:
            cat_id_map[s["category"]] = int(s["category_id"])

    model = UniversalStage2Model(
        arch_name=cfg.arch_name,
        category_id_map=cat_id_map,
        emb_dim=cfg.emb_dim,
        image_size=cfg.image_size,
        pretrained_backbones=True,
    ).to(device)
    init_checksums = apply_matched_initialization(model, matched_ref_state)
    model.set_training_mode(cfg.training_mode)

    train_base = ManifestDataset(
        manifest=manifest, dataset_root=dataset_root, split="train_nominal",
        task="stage2", profile="train", image_size=cfg.image_size, categories=cfg.categories, seed=cfg.seed,
    )
    val_base = ManifestDataset(
        manifest=manifest, dataset_root=dataset_root, split="val_nominal",
        task="stage2", profile="val", image_size=cfg.image_size, categories=cfg.categories, seed=cfg.seed,
    )

    train_ds = ReproducibleSyntheticDataset(
        train_base, strategy=cfg.synthetic_strategy, anomaly_prob=cfg.synthetic_prob,
        seed=cfg.seed + 101, deterministic_per_index=False,
    )
    val_ds = ReproducibleSyntheticDataset(
        val_base, strategy=cfg.synthetic_strategy, anomaly_prob=0.5,
        seed=cfg.seed + 202, deterministic_per_index=True,
    )

    val_loader = make_dataloader(val_ds, batch_size=cfg.batch_size, sampling="deterministic", seed=cfg.seed)
    optimizer = AdamW(model.get_param_groups(cfg.backbone_lr, cfg.head_lr, cfg.weight_decay))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    loss_fn = Stage2Loss(mode=cfg.loss_mode)

    start_epoch = 1
    resume_step_in_epoch = 0
    successful_updates = 0
    amp_skipped_steps = 0
    consecutive_skips = 0
    best_val_dice = -1.0
    patience_counter = 0

    if resume_from is not None and Path(resume_from).is_file():
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        if ckpt.get("arch_name") != cfg.arch_name:
            raise ValueError(f"Checkpoint arch '{ckpt.get('arch_name')}' != '{cfg.arch_name}'.")
        if ckpt.get("manifest_hash") != manifest["manifest_hash"]:
            raise ValueError("Checkpoint manifest_hash mismatch.")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if amp_enabled and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        _restore_rng_states(ckpt["rng_states"])
        successful_updates = int(ckpt["successful_updates"])
        amp_skipped_steps = int(ckpt.get("amp_skipped_steps", 0))
        best_val_dice = float(ckpt["best_val_dice"])
        patience_counter = int(ckpt.get("patience_counter", 0))
        if ckpt.get("mid_epoch", False):
            start_epoch = int(ckpt["epoch"])
            resume_step_in_epoch = int(ckpt["step_in_epoch"])
        else:
            start_epoch = int(ckpt["epoch"]) + 1
            resume_step_in_epoch = 0

    def _build_ckpt(epoch_val: int, step_in_ep: int, mid_ep: bool) -> Dict[str, Any]:
        return {
            "epoch": epoch_val,
            "step_in_epoch": step_in_ep,
            "mid_epoch": mid_ep,
            "successful_updates": successful_updates,
            "amp_skipped_steps": amp_skipped_steps,
            "syn_call_counter": train_ds._call_counter,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_states": _capture_rng_states(),
            "arch_name": cfg.arch_name,
            "training_mode": cfg.training_mode,
            "category_id_map": cat_id_map,
            "manifest_hash": manifest["manifest_hash"],
            "config_hash": cfg.config_hash(),
            "best_val_dice": best_val_dice,
            "patience_counter": patience_counter,
            "total_epochs": cfg.epochs,
            "config": asdict(cfg),
        }

    if 0 in cfg.snapshot_steps and start_epoch == 1 and resume_step_in_epoch == 0:
        save_checkpoint_atomic(_build_ckpt(0, 0, False), ckpt_dir / "step_0000.pt")

    csv_path = output_dir / "training_log.csv"
    write_header = not (resume_from is not None and csv_path.is_file())
    csv_f = open(csv_path, "a" if not write_header else "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    if write_header:
        writer.writerow(["epoch", "successful_updates", "amp_skipped_steps", "train_loss", "train_dice", "val_loss", "val_dice", "epoch_sec"])

    history: List[Dict[str, Any]] = []
    step_losses: List[float] = []
    witness_records: List[Dict[str, Any]] = []

    for epoch in range(start_epoch, cfg.epochs + 1):
        t_ep = time.perf_counter()
        train_loader = make_dataloader(
            train_ds, batch_size=cfg.batch_size, sampling=cfg.sampling, seed=cfg.seed + epoch * 17
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss_acc, tr_dice_acc, tr_batches = 0.0, 0.0, 0
        did_opt_step_in_epoch = False

        for step_idx, batch in enumerate(train_loader, start=1):
            if epoch == start_epoch and step_idx <= resume_step_in_epoch:
                continue
            if max_steps_per_epoch is not None and step_idx > max_steps_per_epoch:
                break

            if record_witness:
                witness_records.append({
                    "epoch": epoch,
                    "step": step_idx,
                    "sample_ids": batch["sample_id"],
                    "category_ids": batch["category_id"].tolist(),
                    "mask_sum": float(batch["mask"].sum().item()),
                })

            if on_microbatch_fn is not None:
                on_microbatch_fn(epoch, step_idx, batch["sample_id"], batch["image"], batch["mask"])

            imgs = batch["image"].to(device)
            masks = batch["mask"].to(device)
            cat_ids = batch["category_id"].to(device)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = model(imgs, category_ids=cat_ids)
                loss, met = loss_fn(out["anomaly_map"], masks, pred_logits=out.get("anomaly_logits"))
                window_start = ((step_idx - 1) // cfg.grad_accum_steps) * cfg.grad_accum_steps + 1
                window_end = min(len(train_loader), window_start + cfg.grad_accum_steps - 1)
                actual_window = max(1, window_end - window_start + 1)
                scaled_loss = loss / float(actual_window)

            scaler.scale(scaled_loss).backward()
            step_losses.append(met["total"])

            if (step_idx % cfg.grad_accum_steps == 0) or (step_idx == len(train_loader)):
                scaler.unscale_(optimizer)
                if cfg.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], cfg.grad_clip_norm
                    )
                scale_before = scaler.get_scale() if amp_enabled else 1.0
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale() if amp_enabled else 1.0
                optimizer.zero_grad(set_to_none=True)
                did_opt_step_in_epoch = True

                if amp_enabled and scale_after < scale_before:
                    amp_skipped_steps += 1
                    consecutive_skips += 1
                    if consecutive_skips >= cfg.max_consecutive_amp_skips:
                        raise NumericalStabilityError(
                            f"Persistent AMP overflow: {consecutive_skips} consecutive skipped steps."
                        )
                else:
                    successful_updates += 1
                    consecutive_skips = 0
                    if successful_updates in cfg.snapshot_steps:
                        save_checkpoint_atomic(
                            _build_ckpt(epoch, step_idx, True),
                            ckpt_dir / f"step_{successful_updates:04d}.pt",
                        )

            tr_loss_acc += met["total"]
            tr_dice_acc += met["dice_score"]
            tr_batches += 1

            if cfg.save_every_steps > 0 and (step_idx % cfg.save_every_steps == 0):
                save_checkpoint_atomic(_build_ckpt(epoch, step_idx, True), ckpt_dir / "mid_epoch.pt")

        if did_opt_step_in_epoch:
            scheduler.step()
        resume_step_in_epoch = 0

        tr_loss = tr_loss_acc / max(1, tr_batches)
        tr_dice = tr_dice_acc / max(1, tr_batches)

        model.eval()
        va_loss_acc, va_dice_acc, va_batches = 0.0, 0.0, 0
        with torch.no_grad():
            for step_idx, batch in enumerate(val_loader, start=1):
                if max_steps_per_epoch is not None and step_idx > max_steps_per_epoch:
                    break
                imgs = batch["image"].to(device)
                masks = batch["mask"].to(device)
                cat_ids = batch["category_id"].to(device)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    out = model(imgs, category_ids=cat_ids)
                    _, met = loss_fn(out["anomaly_map"], masks, pred_logits=out.get("anomaly_logits"))
                va_loss_acc += met["total"]
                va_dice_acc += met["dice_score"]
                va_batches += 1

        va_loss = va_loss_acc / max(1, va_batches)
        va_dice = va_dice_acc / max(1, va_batches)
        ep_sec = time.perf_counter() - t_ep

        is_best = va_dice > best_val_dice + 1e-4
        if is_best:
            best_val_dice = va_dice
            patience_counter = 0
        else:
            patience_counter += 1

        ckpt_payload = _build_ckpt(epoch, 0, False)
        save_checkpoint_atomic(ckpt_payload, ckpt_dir / "last.pt")
        if is_best:
            save_checkpoint_atomic(ckpt_payload, ckpt_dir / "best.pt")

        writer.writerow([epoch, successful_updates, amp_skipped_steps, round(tr_loss, 5), round(tr_dice, 5), round(va_loss, 5), round(va_dice, 5), round(ep_sec, 2)])
        csv_f.flush()
        history.append({"epoch": epoch, "successful_updates": successful_updates, "amp_skipped_steps": amp_skipped_steps, "train_loss": tr_loss, "train_dice": tr_dice, "val_loss": va_loss, "val_dice": va_dice})

        if patience_counter >= cfg.patience:
            break

    csv_f.close()
    return {
        "arch_name": cfg.arch_name,
        "manifest_hash": manifest["manifest_hash"],
        "init_checksums": init_checksums,
        "best_val_dice": best_val_dice,
        "successful_updates": successful_updates,
        "amp_skipped_steps": amp_skipped_steps,
        "step_losses": step_losses,
        "witness": witness_records,
        "history": history,
    }
