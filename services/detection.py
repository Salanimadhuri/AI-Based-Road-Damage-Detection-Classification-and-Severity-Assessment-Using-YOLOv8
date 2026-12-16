"""YOLOv8 pothole detection, severity integration, image saving, and logging helpers."""

from __future__ import annotations

import hashlib
import logging
import math
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, ImageOps

import config
from db.repositories import insert_detection
from services.severity import assess_pothole_severity, normalize_severity_label

logger = logging.getLogger(__name__)


def validate_conf_threshold(conf_threshold: float) -> float:
    """Validate and return confidence threshold in [0.0, 1.0]."""
    try:
        val = float(conf_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Confidence threshold must be numeric, got {conf_threshold!r}.") from exc
    if math.isnan(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"Confidence threshold must be between 0.0 and 1.0, got {conf_threshold!r}.")
    return val


def validate_upload_size(file_bytes: bytes, max_mb: int, label: str = "file") -> None:
    """Reject empty or oversized uploads before decoding into memory/OpenCV."""
    if not file_bytes:
        raise ValueError(f"Uploaded {label} is empty (0 bytes).")
    limit_bytes = max(1, int(max_mb)) * 1024 * 1024
    if len(file_bytes) > limit_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise ValueError(
            f"Uploaded {label} ({size_mb:.1f} MB) exceeds the {int(max_mb)} MB limit."
        )


def resolve_class_label(cls_id: int, model_names: Any) -> str:
    """
    Resolve predicted class ID to a human-readable label using actual model.names.
    For single-class models exported with generic numeric names (e.g. {0: '0'}),
    falls back explicitly to 'pothole' while preserving multi-class mappings.
    """
    raw_name: Any = None
    num_classes = 0

    if isinstance(model_names, dict):
        num_classes = len(model_names)
        raw_name = model_names.get(cls_id)
    elif isinstance(model_names, (list, tuple)):
        num_classes = len(model_names)
        if 0 <= cls_id < num_classes:
            raw_name = model_names[cls_id]

    if raw_name is None:
        return f"class_{cls_id}" if num_classes > 1 else "pothole"

    label = str(raw_name).strip()
    if num_classes <= 1 and label.lower() in {"", "0", "class_0", "item_0"}:
        return "pothole"
    return label


def load_yolo_model(model_path: Path | str | None = None):
    """Load the pre-trained YOLOv8 model weights safely without auto-downloading."""
    config.ensure_yolo_config_dir()
    from ultralytics import YOLO

    target = Path(model_path) if model_path is not None else config.MODEL_PATH
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(
            f"YOLOv8 model weights not found at '{target}'. "
            "Ensure best.pt exists in the project root."
        )
    if target.stat().st_size <= 0:
        raise ValueError(f"YOLOv8 model weights file at '{target}' is empty/corrupted.")

    try:
        return YOLO(str(target))
    except Exception as exc:
        logger.exception("Failed to load YOLOv8 model from %s", target)
        raise RuntimeError(f"Failed to load YOLOv8 model from '{target}': {exc}") from exc


@st.cache_resource
def load_model():
    """Cached Streamlit resource loader for best.pt."""
    return load_yolo_model(config.MODEL_PATH)


def _extract_segmentation_area(result: Any, idx: int) -> float | None:
    """Return segmentation mask area in px² if the model outputs masks, else None."""
    masks = getattr(result, "masks", None)
    if masks is None or getattr(masks, "data", None) is None:
        return None
    try:
        mask_tensor = masks.data[idx]
        return float((mask_tensor > 0.5).sum().item())
    except Exception as exc:
        logger.warning("Could not extract segmentation mask area for box %s: %s", idx, exc)
        return None


def _validate_and_prepare_image(pil_image: Image.Image) -> Image.Image:
    """Validate PIL image integrity, transpose EXIF orientation, and convert to RGB."""
    if pil_image is None or not isinstance(pil_image, Image.Image):
        raise ValueError("Invalid image provided for detection.")
    try:
        pil_image.load()
        prepared = ImageOps.exif_transpose(pil_image).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Corrupted or unreadable image: {exc}") from exc
    w, h = prepared.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Image has invalid dimensions: {w}x{h}.")
    return prepared


def run_detection(
    pil_image: Image.Image,
    model: Any,
    conf_threshold: float,
    calibrated_px_per_cm: float | None = None,
    measured_depth_cm: float | None = None,
    imgsz: int = 640,
    iou_threshold: float = 0.45,
    augment: bool = False,
):
    """
    Run YOLO inference on a PIL image and compute 4-tier severity assessments.

    Returns
    -------
    annotated_image : PIL.Image  – image with YOLOv8 bounding boxes drawn
    detections      : list[dict] – one dict per detected object with box, confidence,
                                   severity level, 0-100 score, priority, and explanation
    """
    if model is None:
        raise RuntimeError("YOLO model is not loaded.")

    conf = validate_conf_threshold(conf_threshold)
    iou = validate_conf_threshold(iou_threshold)
    safe_imgsz = max(32, int(imgsz))
    prepared_image = _validate_and_prepare_image(pil_image)

    try:
        results = model.predict(
            prepared_image,
            conf=conf,
            iou=iou,
            imgsz=safe_imgsz,
            augment=bool(augment),
            verbose=False,
        )
    except TypeError:
        # Backward compatibility for simple mock objects accepting only (img, conf, verbose)
        try:
            results = model.predict(prepared_image, conf=conf, verbose=False)
        except Exception as exc:
            logger.exception("YOLO inference failed")
            raise RuntimeError(f"YOLO inference failed: {exc}") from exc
    except Exception as exc:
        logger.exception("YOLO inference failed")
        raise RuntimeError(f"YOLO inference failed: {exc}") from exc

    if not results or results[0] is None:
        logger.warning("YOLO model.predict returned empty results list.")
        return prepared_image.copy(), []

    result = results[0]
    try:
        annotated_bgr = result.plot()
        annotated_rgb = annotated_bgr[:, :, ::-1]
        annotated_image = Image.fromarray(annotated_rgb)
    except Exception as exc:
        logger.warning("Failed to plot annotated result image: %s", exc)
        annotated_image = prepared_image.copy()

    frame_w, frame_h = prepared_image.size
    boxes = list(result.boxes) if getattr(result, "boxes", None) is not None else []
    frame_count = len(boxes)
    model_names = getattr(model, "names", None)

    detections: list[dict] = []
    for idx, box in enumerate(boxes):
        cls_id = int(box.cls)
        label = resolve_class_label(cls_id, model_names)
        confidence = float(box.conf)
        coords = box.xyxy[0].tolist()
        seg_area = _extract_segmentation_area(result, idx)

        assessment = assess_pothole_severity(
            box=coords,
            frame_width=frame_w,
            frame_height=frame_h,
            confidence=confidence,
            frame_detection_count=frame_count,
            segmentation_area=seg_area,
            calibrated_px_per_cm=calibrated_px_per_cm,
            measured_depth_cm=measured_depth_cm,
            damage_class=label,
        )

        detections.append(
            {
                "label": label,
                "damage_class": label,
                "source_class_id": cls_id,
                "unified_class_id": 0 if label == "pothole" else cls_id,
                "source_model": "pothole_1class",
                "confidence": round(confidence, 4),
                "box": coords,
                "severity": assessment.severity_level,
                "severity_score": assessment.score,
                "risk_category": assessment.risk_category,
                "repair_priority": assessment.repair_priority,
                "response_time": assessment.response_time,
                "bbox_area": assessment.bbox_area,
                "bbox_area_ratio": assessment.bbox_area_ratio,
                "explanation": assessment.explanation,
                "measurement_basis": assessment.measurement_basis,
                "score_breakdown": assessment.score_breakdown,
            }
        )

    return annotated_image, detections


def summarize_frame_detections(
    detections: list[dict],
    frame_width: int,
    frame_height: int,
) -> dict[str, Any]:
    """Compute verified aggregate detection metrics for a single image or frame."""
    if not detections:
        return {
            "hazard_count": 0,
            "class_counts": {},
            "severity_counts": {"CRITICAL": 0, "HIGH": 0, "MODERATE": 0, "LOW": 0},
            "mean_confidence": 0.0,
            "max_confidence": 0.0,
            "mean_severity_score": 0.0,
            "peak_severity_score": 0.0,
            "peak_severity_level": "NONE",
            "total_damage_area_px": 0.0,
            "total_frame_coverage_pct": 0.0,
        }

    class_counts: dict[str, int] = {}
    sev_counts = {"CRITICAL": 0, "HIGH": 0, "MODERATE": 0, "LOW": 0}
    confs: list[float] = []
    scores: list[float] = []
    total_area = 0.0

    for d in detections:
        lbl = str(d.get("label", "pothole"))
        class_counts[lbl] = class_counts.get(lbl, 0) + 1
        sev = normalize_severity_label(d.get("severity", "LOW"))
        sev_counts[sev] = sev_counts.get(sev, 0) + 1
        confs.append(float(d.get("confidence", 0.0)))
        scores.append(float(d.get("severity_score", 0.0)))
        total_area += float(d.get("bbox_area", 0.0))

    frame_area = float(max(1, frame_width) * max(1, frame_height))
    peak_idx = max(range(len(detections)), key=lambda i: scores[i])

    return {
        "hazard_count": len(detections),
        "class_counts": class_counts,
        "severity_counts": sev_counts,
        "mean_confidence": round(sum(confs) / len(confs), 3),
        "max_confidence": round(max(confs), 3),
        "mean_severity_score": round(sum(scores) / len(scores), 1),
        "peak_severity_score": round(max(scores), 1),
        "peak_severity_level": normalize_severity_label(detections[peak_idx].get("severity", "LOW")),
        "total_damage_area_px": round(total_area, 1),
        "total_frame_coverage_pct": round(min(100.0, (total_area / frame_area) * 100.0), 2),
    }


def probe_low_confidence_candidates(
    pil_image: Image.Image,
    model: Any,
    active_conf_threshold: float,
    floor_conf: float = 0.10,
    use_tta: bool = True,
) -> list[dict]:
    """
    When primary detection returns zero boxes, check down to `floor_conf` (and optionally
    with Test-Time Augmentation) to catch borderline or water-filled potholes before
    reporting zero hazards.
    """
    conf = validate_conf_threshold(active_conf_threshold)
    if conf <= floor_conf and not use_tta:
        return []
    _, low_dets = run_detection(
        pil_image,
        model,
        conf_threshold=min(conf, floor_conf),
        augment=use_tta,
    )
    return low_dets


def get_inference_error_verdict(error_message: str) -> dict:
    """Return an explicit error verdict so failed inference never reports a clean road."""
    return {
        "level": "Detection Failed (Error)",
        "emoji": "❌",
        "color": "error",
        "message": (
            f"Road hazard detection could not complete ({error_message}). "
            "Do not treat this road as safe; inspect manually and check system logs."
        ),
    }


def get_safety_verdict(
    detections: list,
    low_conf_candidates: list | None = None,
) -> dict:
    """Return a road-safety verdict summary without falsely certifying 0-box frames as Safe."""
    count = len(detections)
    if count == 0:
        if low_conf_candidates:
            peak_cand = max(d["confidence"] for d in low_conf_candidates)
            return {
                "level": "Needs Review (Low-Confidence Candidates)",
                "emoji": "⚠️",
                "color": "warning",
                "message": (
                    f"0 detections above threshold, but {len(low_conf_candidates)} borderline candidate(s) "
                    f"appeared (peak confidence {peak_cand * 100:.1f}%). Lower Confidence Threshold "
                    "or inspect manually — do not assume the road is hazard-free."
                ),
            }
        return {
            "level": "No AI Detections (Unverified)",
            "emoji": "ℹ️",
            "color": "warning",
            "message": (
                "No potholes detected at the current threshold. Water-filled, shadowed, or "
                "occluded potholes may still exist — visually verify before marking road as safe."
            ),
        }

    levels = {normalize_severity_label(d.get("severity", "LOW")) for d in detections}
    if "CRITICAL" in levels or count >= 4:
        return {
            "level": "Critical Hazard",
            "emoji": "🚨",
            "color": "error",
            "message": f"{count} hazard(s) detected including critical severity. Immediate repair dispatch recommended.",
        }
    if "HIGH" in levels or count >= 3:
        return {
            "level": "Dangerous",
            "emoji": "🚨",
            "color": "error",
            "message": f"{count} hazard(s) detected. Road repair is urgently recommended.",
        }
    return {
        "level": "Caution",
        "emoji": "⚠️",
        "color": "warning",
        "message": f"{count} hazard(s) detected. Drive carefully and reduce speed.",
    }


def build_unique_snapshot_filename(prefix: str = "pothole") -> str:
    """Generate a collision-free snapshot filename with microsecond timestamp + UUID suffix."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    short_id = uuid.uuid4().hex[:6]
    return f"{prefix}_{ts}_{short_id}.jpg"


def save_snapshot(
    frame: Image.Image,
    box: list[float] | tuple[float, float, float, float],
    snapshot_dir: Path | str | None = None,
) -> str | None:
    """Crop bounding box region from frame and persist it with a collision-free filename."""
    target_dir = Path(snapshot_dir) if snapshot_dir is not None else config.SNAPSHOT_DIR
    snap_path = target_dir / build_unique_snapshot_filename()

    x1, y1, x2, y2 = box
    crop_box = (
        max(0, int(x1)),
        max(0, int(y1)),
        min(frame.width, int(x2)),
        min(frame.height, int(y2)),
    )
    if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
        logger.warning("Skipping snapshot save for invalid/empty crop box: %s", crop_box)
        return None

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        crop = frame.crop(crop_box)
        crop.save(str(snap_path), format="JPEG")
        return str(snap_path)
    except Exception as exc:
        logger.warning("Failed to save pothole snapshot to '%s': %s", snap_path, exc)
        return None


def save_detection_frame(
    annotated_frame: Image.Image,
    snapshot_dir: Path | str | None = None,
    prefix: str = "frame",
) -> str | None:
    """Persist an annotated detection frame image for inspection history."""
    base_dir = Path(snapshot_dir) if snapshot_dir is not None else config.SNAPSHOT_DIR
    frames_dir = base_dir / "frames"
    frame_path = frames_dir / build_unique_snapshot_filename(prefix=prefix)
    try:
        frames_dir.mkdir(parents=True, exist_ok=True)
        annotated_frame.convert("RGB").save(str(frame_path), format="JPEG", quality=90)
        return str(frame_path)
    except Exception as exc:
        logger.warning("Failed to save detection frame to '%s': %s", frame_path, exc)
        return None


def _ensure_detection_assessment(detection: dict, frame: Image.Image) -> dict:
    """Ensure severity fields exist on a detection dict (supports raw/legacy dicts)."""
    if "severity_score" in detection and "severity" in detection and "explanation" in detection:
        return detection

    w, h = frame.size
    assessed = assess_pothole_severity(
        box=detection["box"],
        frame_width=w,
        frame_height=h,
        confidence=detection["confidence"],
        frame_detection_count=1,
        damage_class=str(detection.get("damage_class") or detection.get("label") or "pothole"),
    )
    enriched = dict(detection)
    enriched["severity"] = assessed.severity_level
    enriched["severity_score"] = assessed.score
    enriched["risk_category"] = assessed.risk_category
    enriched["repair_priority"] = assessed.repair_priority
    enriched["response_time"] = assessed.response_time
    enriched["bbox_area"] = assessed.bbox_area
    enriched["bbox_area_ratio"] = assessed.bbox_area_ratio
    enriched["explanation"] = assessed.explanation
    return enriched


def log_detection(
    detection: dict,
    frame: Image.Image,
    source: str,
    created_by: str = "",
    image_path: str = "",
    track_id: str = "",
    frame_number: int | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    address: str = "",
    is_simulated_location: int = 0,
    min_log_conf: float | None = None,
    db_path: Path | str | None = None,
    snapshot_dir: Path | str | None = None,
) -> int | None:
    """Persist a single detection and its severity assessment if confidence meets threshold."""
    threshold = config.LOG_CONF_THRESHOLD if min_log_conf is None else validate_conf_threshold(min_log_conf)
    if detection["confidence"] < threshold:
        return None

    det = _ensure_detection_assessment(detection, frame)
    x1, y1, x2, y2 = det["box"]
    bbox_area = det.get("bbox_area", max(0.0, (x2 - x1) * (y2 - y1)))
    severity = normalize_severity_label(det["severity"])
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    snap_path = None
    if severity in {"HIGH", "CRITICAL"}:
        snap_path = save_snapshot(frame, (x1, y1, x2, y2), snapshot_dir=snapshot_dir)

    det_id = insert_detection(
        timestamp=timestamp,
        confidence=det["confidence"],
        severity=severity,
        bbox_area=bbox_area,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        source=source,
        snapshot_path=snap_path,
        severity_score=det.get("severity_score", 0.0),
        risk_category=det.get("risk_category", ""),
        repair_priority=det.get("repair_priority", ""),
        severity_explanation=det.get("explanation", ""),
        bbox_area_ratio=det.get("bbox_area_ratio", 0.0),
        latitude=latitude,
        longitude=longitude,
        address=address,
        is_simulated_location=is_simulated_location,
        track_id=track_id,
        frame_number=frame_number,
        image_path=image_path,
        created_by=created_by,
        damage_class=str(det.get("damage_class") or det.get("label") or "pothole"),
        unified_class_id=int(det.get("unified_class_id", 0)),
        source_model=str(det.get("source_model") or "pothole_1class"),
        db_path=db_path,
    )
    if severity == "CRITICAL":
        from services.notifications import notify_critical_pothole_if_enabled

        notify_critical_pothole_if_enabled(
            detection_id=det_id,
            severity=severity,
            severity_score=float(det.get("severity_score", 0.0)),
            address=address,
            latitude=latitude,
            longitude=longitude,
            db_path=db_path,
        )
    return det_id


def compute_upload_signature(image_bytes: bytes, inspection_nonce: int = 0) -> tuple[str, int]:
    """Compute a deterministic session key for an uploaded image and inspection nonce."""
    digest = hashlib.sha256(image_bytes).hexdigest()
    return (digest, int(inspection_nonce))


def should_log_upload_inspection(
    session_state: dict,
    upload_sig: tuple[str, int],
    detections: list[dict],
) -> bool:
    """
    Prevent duplicate DB inserts across Streamlit reruns for the same uploaded image
    while allowing logging when:
    - a new image or new intentional inspection nonce is active, or
    - the prior pass on the same image had 0 detections and detections are now found.
    """
    last_sig = session_state.get("last_logged_upload_sig")
    if last_sig != upload_sig:
        return True
    prev_had_dets = bool(session_state.get("last_logged_upload_had_dets", False))
    return (not prev_had_dets) and bool(detections)


def log_detections_for_frame(
    detections: list,
    frame: Image.Image,
    source: str,
    created_by: str = "",
    save_annotated_frame_image: bool = False,
    annotated_frame: Image.Image | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    address: str = "",
    is_simulated_location: int = 0,
    min_log_conf: float | None = None,
    db_path: Path | str | None = None,
    snapshot_dir: Path | str | None = None,
) -> list[int]:
    """Log all qualifying detections from a frame and return inserted row IDs."""
    threshold = config.LOG_CONF_THRESHOLD if min_log_conf is None else validate_conf_threshold(min_log_conf)
    qualifying = [d for d in detections if d["confidence"] >= threshold]
    if not qualifying:
        return []

    saved_frame_path = ""
    if save_annotated_frame_image:
        target_img = annotated_frame or frame
        saved_frame_path = save_detection_frame(
            target_img, snapshot_dir=snapshot_dir, prefix=source
        ) or ""

    inserted_ids: list[int] = []
    for det in qualifying:
        row_id = log_detection(
            det,
            frame,
            source=source,
            created_by=created_by,
            image_path=saved_frame_path,
            latitude=latitude,
            longitude=longitude,
            address=address,
            is_simulated_location=is_simulated_location,
            min_log_conf=threshold,
            db_path=db_path,
            snapshot_dir=snapshot_dir,
        )
        if row_id is not None:
            inserted_ids.append(row_id)
    return inserted_ids
