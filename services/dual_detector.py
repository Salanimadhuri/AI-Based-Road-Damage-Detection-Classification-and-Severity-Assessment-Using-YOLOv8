"""Dual-model inference engine supporting single-model fallback & 7 unified classes.

Architecture:
- Model 1 (`best.pt`): single-class pothole detector (preserved untouched; unified ID 0).
- Model 2 (`runs/detect/road_damage_6class/weights/best.pt`): 6-class road damage detector
  (unified IDs 1..6: alligator cracking, edge cracking, longitudinal cracking, patching,
  rutting, transverse cracking).

If Model 2 weights are absent, the engine safely falls back to Model 1 alone and reports:
"Pothole model active; six-class model not yet installed."
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, ImageDraw

import config
from services.detection import load_yolo_model, resolve_class_label, run_detection
from services.severity import assess_pothole_severity
from services.video_tracker import compute_iou

logger = logging.getLogger(__name__)

DEFAULT_SIX_CLASS_WEIGHTS: Path = config.SIX_CLASS_MODEL_PATH

SIX_CLASS_NAMES: dict[int, str] = {
    0: "alligator cracking",
    1: "edge cracking",
    2: "longitudinal cracking",
    3: "patching",
    4: "rutting",
    5: "transverse cracking",
}

UNIFIED_DUAL_CLASSES: dict[int, str] = {
    0: "pothole",
    1: "alligator cracking",
    2: "edge cracking",
    3: "longitudinal cracking",
    4: "patching",
    5: "rutting",
    6: "transverse cracking",
}

_NAME_TO_UNIFIED_ID: dict[str, int] = {name: cid for cid, name in UNIFIED_DUAL_CLASSES.items()}

_DUAL_COLORS: dict[str, tuple[int, int, int]] = {
    "pothole": (239, 68, 68),
    "alligator cracking": (249, 115, 22),
    "edge cracking": (234, 179, 8),
    "longitudinal cracking": (59, 130, 246),
    "patching": (34, 197, 94),
    "rutting": (168, 85, 247),
    "transverse cracking": (20, 184, 166),
}


def get_dual_model_status(distress_weights: Path | str | None = None) -> dict[str, Any]:
    """Return honest availability status of primary best.pt and secondary 6-class weights."""
    sec_path = Path(distress_weights) if distress_weights is not None else config.SIX_CLASS_MODEL_PATH
    exists = sec_path.exists() and sec_path.is_file() and sec_path.stat().st_size > 0
    if exists:
        return {
            "primary_available": config.MODEL_PATH.exists(),
            "secondary_available": True,
            "weights_path": str(sec_path),
            "status_message": "Dual-model active: Pothole model (best.pt) + six-class road damage model loaded.",
        }
    return {
        "primary_available": config.MODEL_PATH.exists(),
        "secondary_available": False,
        "weights_path": str(sec_path),
        "status_message": "Pothole model active; six-class model not yet installed.",
    }


def load_dual_models(
    pothole_weights: Path | str | None = None,
    distress_weights: Path | str | None = None,
    *,
    require_secondary: bool = False,
) -> tuple[Any, Any | None]:
    """
    Load the preserved primary pothole model and (if available) the secondary 6-class model.
    Never modifies or overwrites existing `best.pt`.
    """
    pothole_model = load_yolo_model(pothole_weights or config.MODEL_PATH)
    sec_path = Path(distress_weights) if distress_weights is not None else config.SIX_CLASS_MODEL_PATH
    if not sec_path.exists() or not sec_path.is_file() or sec_path.stat().st_size <= 0:
        if require_secondary:
            raise FileNotFoundError(
                f"Secondary 6-class model weights not found at '{sec_path}'. "
                "Train the separate 6-class model first."
            )
        return pothole_model, None
    try:
        return pothole_model, load_yolo_model(sec_path)
    except Exception as exc:
        if require_secondary:
            raise
        logger.warning("Could not load optional 6-class weights at '%s': %s", sec_path, exc)
        return pothole_model, None


@st.cache_resource
def load_secondary_model():
    """Cached Streamlit loader returning the 6-class YOLO model if installed, else None."""
    sec_path = config.SIX_CLASS_MODEL_PATH
    if not sec_path.exists() or not sec_path.is_file() or sec_path.stat().st_size <= 0:
        return None
    try:
        return load_yolo_model(sec_path)
    except Exception as exc:
        logger.warning("Failed loading optional 6-class model '%s': %s", sec_path, exc)
        return None


def _normalize_primary_detection(det: dict[str, Any]) -> dict[str, Any]:
    """Tag a primary best.pt detection as unified_class_id=0 ('pothole')."""
    out = dict(det)
    out["label"] = "pothole"
    out["damage_class"] = "pothole"
    out["source_model"] = "pothole_1class"
    out["source_class_id"] = int(det.get("source_class_id", 0))
    out["unified_class_id"] = 0
    return out


def _normalize_secondary_detection(
    det: dict[str, Any],
    model_names: Any = None,
) -> dict[str, Any]:
    """Map secondary 6-class ID (0..5) onto unified ID (1..6) without colliding with pothole=0."""
    out = dict(det)
    raw_cls_id = int(det.get("source_class_id", det.get("cls_id", 0)))
    resolved_map = model_names if model_names is not None else SIX_CLASS_NAMES
    label = str(det.get("label") or resolve_class_label(raw_cls_id, resolved_map)).strip().lower()
    if label == "pothole":
        unified_id = raw_cls_id + 1
        label = SIX_CLASS_NAMES.get(raw_cls_id, label)
    else:
        unified_id = _NAME_TO_UNIFIED_ID.get(label, raw_cls_id + 1)

    out["label"] = label
    out["damage_class"] = label
    out["source_model"] = "road_damage_6class"
    out["source_class_id"] = raw_cls_id
    out["unified_class_id"] = unified_id
    return out


def deduplicate_dual_detections(
    detections: list[dict[str, Any]],
    *,
    same_class_iou_threshold: float = 0.50,
    cross_model_iou_threshold: float = 0.70,
) -> tuple[list[dict[str, Any]], int]:
    """
    Remove genuine duplicate boxes while preserving distinct co-occurring damage classes.

    - Same label overlaps above `same_class_iou_threshold`: keep higher-confidence box.
    - Cross-model overlaps above `cross_model_iou_threshold`: keep higher-confidence box.
    Returns `(kept_detections, suppressed_count)`.
    """
    ordered = sorted(detections, key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
    kept: list[dict[str, Any]] = []
    suppressed = 0

    for cand in ordered:
        cand_box = cand["box"]
        cand_lbl = str(cand.get("label", "")).lower()
        cand_src = cand.get("source_model", "")
        is_dup = False
        for existing in kept:
            iou = compute_iou(cand_box, existing["box"])
            if cand_lbl == str(existing.get("label", "")).lower():
                if iou >= same_class_iou_threshold:
                    is_dup = True
                    break
            elif cand_src != existing.get("source_model", ""):
                if iou >= cross_model_iou_threshold:
                    is_dup = True
                    break
        if is_dup:
            suppressed += 1
        else:
            kept.append(cand)

    return kept, suppressed


def _extract_secondary_raw_boxes(
    pil_image: Image.Image,
    distress_model: Any,
    conf_threshold: float,
    imgsz: int,
    augment: bool,
) -> list[dict[str, Any]]:
    """Run secondary 6-class model while keeping raw class IDs intact."""
    try:
        results = distress_model.predict(
            pil_image,
            conf=float(conf_threshold),
            imgsz=max(32, int(imgsz)),
            augment=bool(augment),
            verbose=False,
        )
    except TypeError:
        results = distress_model.predict(pil_image, conf=float(conf_threshold), verbose=False)

    if not results or results[0] is None:
        return []
    res = results[0]
    boxes = list(res.boxes) if getattr(res, "boxes", None) is not None else []
    model_names = getattr(distress_model, "names", None) or SIX_CLASS_NAMES
    out: list[dict[str, Any]] = []
    for box in boxes:
        raw_id = int(box.cls)
        conf = float(box.conf)
        coords = [float(v) for v in box.xyxy[0].tolist()]
        label = resolve_class_label(raw_id, model_names)
        out.append(
            _normalize_secondary_detection(
                {
                    "box": coords,
                    "confidence": round(conf, 4),
                    "label": label,
                    "source_class_id": raw_id,
                },
                model_names=model_names,
            )
        )
    return out


def _enrich_combined_severity(
    detections: list[dict[str, Any]],
    frame_width: int,
    frame_height: int,
    *,
    class_modifiers: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Compute consistent configurable heuristic severity across all 7 unified classes."""
    count = max(1, len(detections))
    enriched_list: list[dict[str, Any]] = []
    for det in detections:
        cls_name = str(det.get("damage_class") or det.get("label") or "pothole").strip().lower()
        assessed = assess_pothole_severity(
            box=det["box"],
            frame_width=frame_width,
            frame_height=frame_height,
            confidence=float(det["confidence"]),
            frame_detection_count=count,
            damage_class=cls_name,
            class_modifiers=class_modifiers,
        )
        item = dict(det)
        item["severity"] = assessed.severity_level
        item["severity_score"] = assessed.score
        item["risk_category"] = assessed.risk_category
        item["repair_priority"] = assessed.repair_priority
        item["response_time"] = assessed.response_time
        item["bbox_area"] = assessed.bbox_area
        item["bbox_area_ratio"] = assessed.bbox_area_ratio
        item["explanation"] = assessed.explanation
        item["measurement_basis"] = assessed.measurement_basis
        item["score_breakdown"] = assessed.score_breakdown
        enriched_list.append(item)
    return enriched_list


def draw_dual_detections(pil_image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    """Render combined dual-model bounding boxes cleanly on a copy of the RGB image."""
    canvas = pil_image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for det in detections:
        x1, y1, x2, y2 = [float(v) for v in det["box"]]
        lbl = str(det.get("label", "damage"))
        conf = float(det.get("confidence", 0.0)) * 100.0
        col = _DUAL_COLORS.get(lbl.lower(), (255, 255, 255))
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
        draw.text((x1 + 4, max(2.0, y1 - 14)), f"{lbl} {conf:.0f}%", fill=col)
    return canvas


def run_dual_detection(
    pil_image: Image.Image,
    pothole_model: Any,
    distress_model: Any | None = None,
    *,
    pothole_conf: float = 0.20,
    distress_conf: float = 0.25,
    imgsz: int = 640,
    augment: bool = False,
    same_class_iou_threshold: float = 0.50,
    cross_model_iou_threshold: float = 0.70,
    class_modifiers: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Execute unified road damage detection without colliding class IDs:
    - Model 1 (`pothole_model` / `best.pt`): pothole (`unified_class_id=0`)
    - Model 2 (`distress_model`, optional): 6 road-damage classes (`unified_class_id=1..6`)
    """
    primary_annotated, raw_potholes = run_detection(
        pil_image,
        pothole_model,
        conf_threshold=pothole_conf,
        imgsz=imgsz,
        augment=augment,
    )
    primary_norm = [_normalize_primary_detection(d) for d in raw_potholes]

    secondary_norm: list[dict[str, Any]] = []
    if distress_model is not None:
        secondary_norm = _extract_secondary_raw_boxes(
            pil_image,
            distress_model,
            conf_threshold=distress_conf,
            imgsz=imgsz,
            augment=augment,
        )

    combined, suppressed_cnt = deduplicate_dual_detections(
        primary_norm + secondary_norm,
        same_class_iou_threshold=same_class_iou_threshold,
        cross_model_iou_threshold=cross_model_iou_threshold,
    )
    combined = _enrich_combined_severity(
        combined,
        pil_image.width,
        pil_image.height,
        class_modifiers=class_modifiers,
    )
    annotated = draw_dual_detections(pil_image, combined) if distress_model is not None else primary_annotated

    return {
        "annotated_image": annotated,
        "detections": combined,
        "pothole_count": sum(1 for d in combined if d["unified_class_id"] == 0),
        "distress_count": sum(1 for d in combined if d["unified_class_id"] > 0),
        "suppressed_overlaps": suppressed_cnt,
        "secondary_model_active": distress_model is not None,
    }
