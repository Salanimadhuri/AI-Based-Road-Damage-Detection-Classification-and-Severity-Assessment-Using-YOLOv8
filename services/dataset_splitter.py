"""Leakage-controlled Roboflow YOLO dataset splitting by source-image stem."""

from __future__ import annotations

import hashlib
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

DEFAULT_SIX_CLASS_NAMES = [
    "alligator cracking",
    "edge cracking",
    "longitudinal cracking",
    "patching",
    "rutting",
    "transverse cracking",
]


def extract_source_group_key(filename: str) -> tuple[str, bool]:
    """
    Extract the Roboflow source-image prefix before '.rf.' for group splitting.
    Returns `(group_key, used_rf_marker)`.
    """
    if ".rf." in filename:
        return filename.split(".rf.", 1)[0], True
    return Path(filename).stem, False


def _parse_label_boxes(label_path: Path, nc: int) -> tuple[list[int], dict[str, int]]:
    """Parse and validate a YOLO detection label file without modifying it."""
    stats = {"boxes": 0, "empty": 0, "malformed": 0, "invalid_cls": 0, "invalid_box": 0}
    if not label_path.exists():
        return [], stats
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        stats["empty"] = 1
        return [], stats

    cls_ids: list[int] = []
    for raw in text.splitlines():
        parts = raw.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            stats["malformed"] += 1
            continue
        try:
            cid = int(parts[0])
            xc, yc, w, h = [float(v) for v in parts[1:]]
        except ValueError:
            stats["malformed"] += 1
            continue
        stats["boxes"] += 1
        if not (0 <= cid < nc):
            stats["invalid_cls"] += 1
        else:
            cls_ids.append(cid)
        if any(math.isnan(v) or math.isinf(v) for v in (xc, yc, w, h)) or not (
            0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
        ):
            stats["invalid_box"] += 1
    return cls_ids, stats


def build_leakage_controlled_split(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    ratios: tuple[float, float, float] = (0.75, 0.15, 0.10),
    seed: int = 42,
    copy_files: bool = True,
) -> dict[str, Any]:
    """
    Create a leakage-controlled copy of a Roboflow YOLOv8 dataset by grouping all
    augmented variants sharing the same '.rf.' base stem into a single split.

    Never modifies or deletes any files inside `src_dir`.
    """
    src_root = Path(src_dir).resolve()
    dst_root = Path(dst_dir).resolve()
    src_yaml = src_root / "data.yaml"
    if not src_yaml.exists():
        raise FileNotFoundError(f"Source dataset YAML not found: {src_yaml}")

    cfg = yaml.safe_load(src_yaml.read_text(encoding="utf-8")) or {}
    nc = int(cfg.get("nc", 6))
    raw_names = cfg.get("names", DEFAULT_SIX_CLASS_NAMES)
    names = (
        {idx: str(n) for idx, n in enumerate(raw_names)}
        if isinstance(raw_names, list)
        else {int(k): str(v) for k, v in raw_names.items()}
    )

    groups: dict[str, dict[str, Any]] = {}
    missing_labels_src = 0
    missing_rf_markers = 0

    for split in ("train", "valid", "test"):
        img_dir = src_root / split / "images"
        lbl_dir = src_root / split / "labels"
        if not img_dir.is_dir():
            continue
        for img_p in sorted(img_dir.iterdir()):
            if not img_p.is_file() or img_p.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                missing_labels_src += 1
                continue
            gkey, had_rf = extract_source_group_key(img_p.name)
            if not had_rf:
                missing_rf_markers += 1
            cls_ids, box_stats = _parse_label_boxes(lbl_p, nc)
            entry = groups.setdefault(
                gkey,
                {
                    "group_key": gkey,
                    "items": [],
                    "cls_counts": Counter(),
                    "total_boxes": 0,
                    "empty_count": 0,
                    "source_splits": set(),
                },
            )
            entry["items"].append((img_p, lbl_p, cls_ids, box_stats))
            entry["cls_counts"].update(cls_ids)
            entry["total_boxes"] += len(cls_ids)
            entry["empty_count"] += box_stats["empty"]
            entry["source_splits"].add(split)

    total_images = sum(len(g["items"]) for g in groups.values())
    if total_images == 0:
        raise ValueError(f"No valid image/label pairs found in {src_root}")

    global_cls = Counter()
    for g in groups.values():
        global_cls.update(g["cls_counts"])

    # Sort classes rarest-first so minority classes (e.g. rutting) stay balanced across splits
    rarest_order = [cid for cid, _ in sorted(global_cls.items(), key=lambda kv: kv[1])]
    ambiguous_groups = [g["group_key"] for g in groups.values() if len(g["items"]) > 6]
    multi_orig_split_groups = [g["group_key"] for g in groups.values() if len(g["source_splits"]) > 1]

    rng = random.Random(seed)
    group_list = list(groups.values())
    rng.shuffle(group_list)

    # Order groups so rare-class groups are allocated first across splits
    def _group_priority(g: dict[str, Any]) -> tuple[int, int]:
        for rank, cid in enumerate(rarest_order):
            if g["cls_counts"][cid] > 0:
                return (rank, -len(g["items"]))
        return (len(rarest_order) + 1, -len(g["items"]))

    group_list.sort(key=_group_priority)

    split_names = ("train", "valid", "test")
    target_ratios = {s: r / sum(ratios) for s, r in zip(split_names, ratios)}
    split_groups: dict[str, list[dict[str, Any]]] = {s: [] for s in split_names}
    split_img_counts = {s: 0 for s in split_names}
    split_cls_counts: dict[str, Counter] = {s: Counter() for s in split_names}

    for g in group_list:
        g_size = len(g["items"])
        best_split = "train"
        best_score = -1e18
        for s in split_names:
            tgt_imgs = target_ratios[s] * total_images
            img_deficit = (tgt_imgs - split_img_counts[s]) / max(1.0, tgt_imgs)

            rare_bonus = 0.0
            for cid in rarest_order:
                c_in_g = g["cls_counts"][cid]
                if c_in_g > 0 and global_cls[cid] > 0:
                    tgt_c = target_ratios[s] * global_cls[cid]
                    c_deficit = (tgt_c - split_cls_counts[s][cid]) / max(1.0, tgt_c)
                    rare_bonus += 2.0 * c_deficit

            # Mild penalty for overshooting target ratio when g_size is added
            overshoot_pen = max(0.0, (split_img_counts[s] + g_size - tgt_imgs) / max(1.0, tgt_imgs))
            score = img_deficit + rare_bonus - 0.8 * overshoot_pen
            if score > best_score:
                best_score = score
                best_split = s

        split_groups[best_split].append(g)
        split_img_counts[best_split] += g_size
        split_cls_counts[best_split].update(g["cls_counts"])

    if copy_files:
        for s in split_names:
            (dst_root / s / "images").mkdir(parents=True, exist_ok=True)
            (dst_root / s / "labels").mkdir(parents=True, exist_ok=True)
            for g in split_groups[s]:
                for img_p, lbl_p, _, _ in g["items"]:
                    shutil.copy2(img_p, dst_root / s / "images" / img_p.name)
                    shutil.copy2(lbl_p, dst_root / s / "labels" / lbl_p.name)

        clean_yaml = {
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
            "nc": nc,
            "names": [names[i] for i in range(nc)],
        }
        (dst_root / "data.yaml").write_text(
            yaml.safe_dump(clean_yaml, sort_keys=False), encoding="utf-8"
        )

    # Verify zero cross-split stem overlap on the assigned plan
    assigned_stems = {s: {g["group_key"] for g in split_groups[s]} for s in split_names}
    leak_tv = len(assigned_stems["train"] & assigned_stems["valid"])
    leak_tt = len(assigned_stems["train"] & assigned_stems["test"])
    leak_vt = len(assigned_stems["valid"] & assigned_stems["test"])

    return {
        "src_dir": str(src_root),
        "dst_dir": str(dst_root),
        "seed": seed,
        "total_images": total_images,
        "total_groups": len(groups),
        "missing_labels_src": missing_labels_src,
        "missing_rf_markers": missing_rf_markers,
        "ambiguous_large_groups_count": len(ambiguous_groups),
        "ambiguous_large_groups_sample": sorted(ambiguous_groups)[:15],
        "groups_spanning_multiple_original_splits": len(multi_orig_split_groups),
        "leakage_checks": {"train_valid": leak_tv, "train_test": leak_tt, "valid_test": leak_vt},
        "splits": {
            s: {
                "group_count": len(split_groups[s]),
                "image_count": split_img_counts[s],
                "box_count": int(sum(split_cls_counts[s].values())),
                "class_counts": {names[cid]: int(split_cls_counts[s][cid]) for cid in range(nc)},
            }
            for s in split_names
        },
        "names": names,
    }
