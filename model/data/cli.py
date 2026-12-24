"""Command-line interface for dataset inventory, manifests, validation, auditing, and smoke tests."""

import argparse
import json
from pathlib import Path
import sys
import tarfile

import dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.adapters import MVTecAD1Adapter, MVTecAD2Adapter
from model.data.datasets import resolve_dataset_roots
from model.data.leakage import LeakageAuditor
from model.data.registry import CategoryRegistry, DefectRegistry
from model.data.samplers import ManifestDataset, make_dataloader
from model.data.split_manager import SplitManager
from model.data.validation import validate_dataset_inventory


def _get_adapter(dataset: str, root_override: str | None = None):
    dotenv.load_dotenv()
    ad1_root, ad2_root = resolve_dataset_roots()
    if dataset == "mvtec_ad1":
        root = Path(root_override) if root_override else (ad1_root or ROOT_DIR / "mvtec_anomaly_detection")
        return MVTecAD1Adapter(root), root
    elif dataset == "mvtec_ad2":
        root = Path(root_override) if root_override else ad2_root
        if root is None:
            raise FileNotFoundError("MVTEC_AD2_ROOT is not configured.")
        return MVTecAD2Adapter(root), root
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AVDD Dataset & Protocol CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("inventory", "validate", "stats"):
        p = sub.add_parser(cmd)
        p.add_argument("--dataset", default="mvtec_ad1")
        p.add_argument("--root", default=None)
        p.add_argument("--out", default=None)
        p.add_argument("--no-near-dup", action="store_true")

    pm = sub.add_parser("manifest")
    pm.add_argument("--dataset", default="mvtec_ad1")
    pm.add_argument("--root", default=None)
    pm.add_argument("--protocol", required=True, choices=["P1_ONE_CLASS", "P2_FEW_SHOT", "P3_SUBCLASSIFICATION", "P4_CROSS_CATEGORY"])
    pm.add_argument("--seed", type=int, default=42)
    pm.add_argument("--budget", type=int, default=3)
    pm.add_argument("--out", required=True)

    pa = sub.add_parser("audit")
    pa.add_argument("--manifest", required=True)
    pa.add_argument("--protocol", default=None)

    ps = sub.add_parser("smoke-test")
    ps.add_argument("--manifest", required=True)
    ps.add_argument("--split", default="train_nominal")
    ps.add_argument("--root", default=None)
    ps.add_argument("--batch-size", type=int, default=4)

    pp = sub.add_parser("package")
    pp.add_argument("--out", required=True)

    args = parser.parse_args()

    if args.command in ("inventory", "validate", "stats"):
        adapter, root = _get_adapter(args.dataset, args.root)
        records, corrupt = adapter.scan_inventory(compute_hashes=True)
        report = validate_dataset_inventory(
            records,
            root_dir=root,
            corrupt_reports=corrupt,
            check_near_duplicates=not args.no_near_dup,
        )
        payload = {
            "validation": report.to_dict(),
            "categories": adapter.category_registry.to_dict(),
            "defects": adapter.defect_registry.to_dict(),
        }
        if args.command == "inventory":
            payload["samples"] = [r.to_dict() for r in records]
        text = json.dumps(payload, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"Wrote {args.command} output to {args.out}")
        else:
            print(text[:2000])

    elif args.command == "manifest":
        adapter, root = _get_adapter(args.dataset, args.root)
        records, _ = adapter.scan_inventory(compute_hashes=True)
        if args.protocol == "P1_ONE_CLASS":
            manifest = SplitManager.build_p1_manifest(records, seed=args.seed)
        elif args.protocol == "P2_FEW_SHOT":
            manifest = SplitManager.build_p2_manifest(records, budget_per_defect=args.budget, seed=args.seed)
        elif args.protocol == "P3_SUBCLASSIFICATION":
            manifest = SplitManager.build_p3_manifest(records, seed=args.seed)
        elif args.protocol == "P4_CROSS_CATEGORY":
            cats = sorted({r.category for r in records})
            manifest = SplitManager.build_p4_manifest(
                records,
                seen_categories=cats[:9],
                dev_categories=cats[9:12],
                eval_categories=cats[12:],
                few_shot_k=args.budget,
                seed=args.seed,
            )
        SplitManager.save_manifest(manifest, Path(args.out))
        print(f"Saved {args.protocol} manifest (hash={manifest['manifest_hash'][:12]}) -> {args.out}")

    elif args.command == "audit":
        m = SplitManager.load_manifest(Path(args.manifest))
        report = LeakageAuditor.assert_clean(m, expected_protocol=args.protocol)
        print(json.dumps(report.to_dict(), indent=2))

    elif args.command == "smoke-test":
        m = SplitManager.load_manifest(Path(args.manifest))
        dotenv.load_dotenv()
        ad1_root, _ = resolve_dataset_roots()
        root = Path(args.root) if args.root else (ad1_root or ROOT_DIR / "mvtec_anomaly_detection")
        ds = ManifestDataset(m, dataset_root=root, split=args.split)
        dl = make_dataloader(ds, batch_size=args.batch_size, sampling="deterministic")
        batch = next(iter(dl))
        print(f"Smoke test OK: split={args.split}, samples={len(ds)}, batch_image={tuple(batch['image'].shape)}, categories={batch['category']}")

    elif args.command == "package":
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_path, "w:gz") as tar:
            for rel in ("model", "backend", "sdk", "tests", "pytest.ini", ".env.example"):
                p = ROOT_DIR / rel
                if p.exists():
                    tar.add(
                        p,
                        arcname=rel,
                        filter=lambda ti: None
                        if any(x in ti.name for x in ("__pycache__", "checkpoints", "subclassifier_crops", ".pt", ".joblib"))
                        else ti,
                    )
        print(f"Packaged lightweight code+manifests bundle -> {out_path}")


if __name__ == "__main__":
    main()

