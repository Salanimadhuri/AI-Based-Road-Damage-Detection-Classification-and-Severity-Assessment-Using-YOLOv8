"""
train.py  –  Configurable single-class & multi-class YOLOv8 training & validation CLI.

Note: No dataset is bundled or fabricated. Supply a real labeled YOLO dataset
(and configure data.yaml or data_multiclass.example.yaml) before running training.

Usage
-----
Validate dataset readiness without training:
    python train.py --data data.yaml --validate-only
    python train.py --data data_multiclass.example.yaml --validate-only

Fine-tune single-class best.pt (when dataset is present):
    python train.py --weights best.pt --data data.yaml --epochs 30 --batch 16

Train multi-class model (when multi-class dataset is present):
    python train.py --weights yolov8s.pt --data data_multiclass.example.yaml --epochs 50
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

import config

config.ensure_yolo_config_dir()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Define and parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Configurable single-class or multi-class YOLOv8 road-damage training CLI."
    )
    parser.add_argument(
        "--weights", type=str, default="best.pt",
        help="Starting weights file (default: best.pt)"
    )
    parser.add_argument(
        "--data", type=str, default="data.yaml",
        help="Path to dataset YAML (default: data.yaml)"
    )
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Number of training epochs (default: 30)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Input image size in pixels (default: 640)"
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch size; use -1 for auto-batch (default: 16)"
    )
    parser.add_argument(
        "--lr0", type=float, default=0.01,
        help="Initial learning rate (default: 0.01)"
    )
    parser.add_argument(
        "--freeze", type=int, default=0,
        help="Number of backbone layers to freeze (default: 0)"
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Dataloader worker count (default: 4)"
    )
    parser.add_argument(
        "--device", type=str, default="",
        help="Training device: '' = auto, 'cpu', '0', '0,1' (default: auto)"
    )
    parser.add_argument(
        "--project", type=str, default="runs/detect",
        help="Root directory for saving run outputs (default: runs/detect)"
    )
    parser.add_argument(
        "--name", type=str, default=None,
        help="Sub-directory name for this run (defaults to 'road_damage_6class' for nc>1 else 'pothole_finetune')"
    )
    parser.add_argument(
        "--patience", type=int, default=10,
        help="Early-stopping patience in epochs (default: 10)"
    )
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Validate dataset YAML, directories, and label files without running training"
    )
    parser.add_argument(
        "--skip-eval", action="store_true",
        help="Skip validation evaluation after training"
    )
    return parser.parse_args(argv)


def _normalize_names(raw_names: Any) -> dict[int, str]:
    """Normalize YOLO YAML names (list or dict) into {int_id: class_name}."""
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    raise ValueError(f"Unsupported 'names' format in dataset YAML: {type(raw_names).__name__}")


def _resolve_split_dir(base_root: Path, split_value: str) -> Path:
    """
    Resolve a dataset split path cleanly, including Roboflow exports that emit
    '../train/images', '../valid/images', and '../test/images' without a 'path:' key.
    """
    split_path = Path(split_value)
    if split_path.is_absolute():
        return split_path.resolve(strict=False)

    direct = (base_root / split_path).resolve(strict=False)
    if direct.exists():
        return direct

    parts = list(split_path.parts)
    if parts and parts[0] == "..":
        stripped_parts = list(parts)
        while stripped_parts and stripped_parts[0] == "..":
            stripped_parts.pop(0)
        if stripped_parts:
            roboflow_rel = (base_root / Path(*stripped_parts)).resolve(strict=False)
            if roboflow_rel.exists():
                return roboflow_rel

    return direct


def _infer_label_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts)
    return images_dir.parent / "labels"


def _check_ultralytics_dataset(yaml_path: Path) -> tuple[bool, str]:
    """Verify Ultralytics dataset parser compatibility without downloading anything."""
    try:
        from ultralytics.data.utils import check_det_dataset

        parsed = check_det_dataset(str(yaml_path), autodownload=False)
        return isinstance(parsed, dict) and "train" in parsed and "val" in parsed, ""
    except Exception as exc:
        return False, str(exc)


def validate_dataset_config(data_yaml_path: str | Path) -> dict[str, Any]:
    """
    Validate a YOLO dataset YAML and inspect actual image/label availability on disk.
    Supports standard relative paths, absolute paths, and Roboflow '../split/images'
    exports, compatible with the installed Ultralytics dataset loader.
    Never downloads or fabricates synthetic images or labels.
    """
    yaml_path = Path(data_yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML structure in {yaml_path}")

    for req_key in ("train", "val", "nc", "names"):
        if req_key not in cfg:
            raise ValueError(f"Missing required key '{req_key}' in {yaml_path}")

    nc = int(cfg["nc"])
    names = _normalize_names(cfg["names"])
    if nc < 1 or nc != len(names):
        raise ValueError(
            f"Class count mismatch in {yaml_path}: nc={nc}, len(names)={len(names)}"
        )

    raw_root = str(cfg.get("path", "")).strip()
    if raw_root:
        root_candidate = Path(raw_root)
        dataset_root = (
            root_candidate
            if root_candidate.is_absolute()
            else (yaml_path.resolve().parent / root_candidate)
        ).resolve(strict=False)
    else:
        dataset_root = yaml_path.resolve().parent

    train_img_dir = _resolve_split_dir(dataset_root, str(cfg["train"]))
    val_img_dir = _resolve_split_dir(dataset_root, str(cfg["val"]))
    test_img_dir = _resolve_split_dir(dataset_root, str(cfg["test"])) if cfg.get("test") else None

    train_lbl_dir = _infer_label_dir(train_img_dir)
    val_lbl_dir = _infer_label_dir(val_img_dir)
    test_lbl_dir = _infer_label_dir(test_img_dir) if test_img_dir is not None else None

    train_images = (
        [p for p in train_img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        if train_img_dir.is_dir()
        else []
    )
    val_images = (
        [p for p in val_img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        if val_img_dir.is_dir()
        else []
    )
    test_images = (
        [p for p in test_img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        if test_img_dir is not None and test_img_dir.is_dir()
        else []
    )
    train_labels = list(train_lbl_dir.rglob("*.txt")) if train_lbl_dir.is_dir() else []
    val_labels = list(val_lbl_dir.rglob("*.txt")) if val_lbl_dir.is_dir() else []
    test_labels = (
        list(test_lbl_dir.rglob("*.txt"))
        if test_lbl_dir is not None and test_lbl_dir.is_dir()
        else []
    )

    issues: list[str] = []
    if not dataset_root.exists():
        issues.append(f"Dataset root does not exist: {dataset_root}")
    if not train_img_dir.is_dir():
        issues.append(f"Training images directory missing: {train_img_dir}")
    elif len(train_images) == 0:
        issues.append(f"No training images found in: {train_img_dir}")
    if not val_img_dir.is_dir():
        issues.append(f"Validation images directory missing: {val_img_dir}")
    elif len(val_images) == 0:
        issues.append(f"No validation images found in: {val_img_dir}")
    if test_img_dir is not None and not test_img_dir.is_dir():
        issues.append(f"Test images directory missing: {test_img_dir}")
    if len(train_labels) == 0:
        issues.append(f"No YOLO training label (.txt) files found in: {train_lbl_dir}")
    if len(val_labels) == 0:
        issues.append(f"No YOLO validation label (.txt) files found in: {val_lbl_dir}")

    ultralytics_ok = False
    if len(issues) == 0:
        ultralytics_ok, ul_err = _check_ultralytics_dataset(yaml_path)
        if not ultralytics_ok and ul_err:
            issues.append(f"Ultralytics dataset check failed: {ul_err}")

    return {
        "yaml_path": str(yaml_path),
        "dataset_root": str(dataset_root),
        "train_dir": str(train_img_dir),
        "val_dir": str(val_img_dir),
        "test_dir": str(test_img_dir) if test_img_dir is not None else None,
        "nc": nc,
        "names": names,
        "is_multiclass": nc > 1,
        "train_image_count": len(train_images),
        "val_image_count": len(val_images),
        "test_image_count": len(test_images),
        "train_label_count": len(train_labels),
        "val_label_count": len(val_labels),
        "test_label_count": len(test_labels),
        "ultralytics_compatible": ultralytics_ok,
        "ready": len(issues) == 0,
        "issues": issues,
    }


def train(args: argparse.Namespace) -> Path:
    """Validate weights and real dataset availability, then fine-tune/train."""
    from ultralytics import YOLO

    weights_path = Path(args.weights)
    data_path = Path(args.data)

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights file not found: {weights_path}\n"
            "Make sure best.pt is in the project root, or pass --weights <path>."
        )

    report = validate_dataset_config(data_path)
    if not report["ready"]:
        joined = "\n  - ".join(report["issues"])
        raise FileNotFoundError(
            f"Dataset is not ready for training ({data_path}):\n  - {joined}\n"
            "Provide a labeled YOLO dataset before starting training."
        )

    run_name = args.name or ("road_damage_6class" if report["nc"] > 1 else "pothole_finetune")
    run_dir = (Path(args.project) / run_name).resolve(strict=False)
    if (run_dir / "weights" / "best.pt") == config.MODEL_PATH.resolve(strict=False):
        raise ValueError("Refusing to overwrite original single-class best.pt.")

    print(f"\n{'='*60}")
    print("  Road Damage Detection – Training")
    print(f"{'='*60}")
    print(f"  Weights  : {weights_path}")
    print(f"  Dataset  : {data_path} (nc={report['nc']}: {report['names']})")
    print(f"  Train/Val/Test: {report['train_image_count']} / {report['val_image_count']} / {report['test_image_count']} images")
    print(f"  Epochs   : {args.epochs}")
    print(f"  Img size : {args.imgsz}")
    print(f"  Batch    : {args.batch}")
    print(f"  Device   : {args.device or 'auto'}")
    print(f"  Output   : {args.project}/{run_name}")
    print(f"{'='*60}\n")

    model = YOLO(str(weights_path))
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        freeze=args.freeze,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=run_name,
        patience=args.patience,
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )

    print(f"\nTraining complete. Results saved to: {run_dir}")
    return run_dir


def evaluate(run_dir: Path, data_path: str, imgsz: int, device: str) -> dict:
    """Evaluate best checkpoint on validation split."""
    from ultralytics import YOLO

    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.exists():
        print(f"\n[WARNING] best.pt not found at {best_weights}. Skipping evaluation.")
        return {}

    model = YOLO(str(best_weights))
    metrics = model.val(data=data_path, imgsz=imgsz, device=device, verbose=True)

    results = {
        "metrics/precision(B)": metrics.box.mp,
        "metrics/recall(B)": metrics.box.mr,
        "metrics/mAP50(B)": metrics.box.map50,
        "metrics/mAP50-95(B)": metrics.box.map,
        "fitness": metrics.fitness,
    }
    return results


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.validate_only:
        summary = validate_dataset_config(cli_args.data)
        print(f"Dataset YAML : {summary['yaml_path']}")
        print(f"Dataset Root : {summary['dataset_root']}")
        print(f"Classes (nc) : {summary['nc']} -> {summary['names']}")
        print(f"Train images : {summary['train_image_count']} | labels: {summary['train_label_count']} ({summary['train_dir']})")
        print(f"Val images   : {summary['val_image_count']} | labels: {summary['val_label_count']} ({summary['val_dir']})")
        if summary["test_dir"]:
            print(f"Test images  : {summary['test_image_count']} | labels: {summary['test_label_count']} ({summary['test_dir']})")
        print(f"Ultralytics  : {summary['ultralytics_compatible']}")
        print(f"Ready        : {summary['ready']}")
        if summary["issues"]:
            print("Issues:")
            for issue in summary["issues"]:
                print(f"  - {issue}")
    else:
        out_dir = train(cli_args)
        if not cli_args.skip_eval:
            evaluate(
                run_dir=out_dir,
                data_path=cli_args.data,
                imgsz=cli_args.imgsz,
                device=cli_args.device,
            )
