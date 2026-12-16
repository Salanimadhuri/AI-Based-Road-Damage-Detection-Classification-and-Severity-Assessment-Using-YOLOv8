"""Video upload processing and cross-frame pothole tracking/deduplication."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

import config
from services.detection import (
    log_detection,
    run_detection,
    save_detection_frame,
    validate_conf_threshold,
)

logger = logging.getLogger(__name__)


def compute_iou(
    box_a: list[float] | tuple[float, float, float, float],
    box_b: list[float] | tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def _box_centroid(box: list[float] | tuple[float, float, float, float]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


@dataclass
class TrackedPothole:
    track_id: str
    first_frame: int
    last_frame: int
    last_box: list[float]
    frames_seen: int = 1
    missed_frames: int = 0
    best_detection: dict = field(default_factory=dict)
    best_frame: Image.Image | None = None
    best_annotated_frame: Image.Image | None = None
    best_frame_number: int = 0


class PotholeTracker:
    """
    Lightweight IoU + centroid proximity tracker to deduplicate the same pothole
    across consecutive video or webcam frames.
    """

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_missed_frames: int = 8,
        centroid_diag_ratio: float = 0.10,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.centroid_diag_ratio = centroid_diag_ratio
        self._next_id = 1
        self._active_tracks: dict[str, TrackedPothole] = {}
        self._all_tracks: dict[str, TrackedPothole] = {}

    def _new_track_id(self) -> str:
        tid = f"TRK-{self._next_id:04d}"
        self._next_id += 1
        return tid

    def update(
        self,
        detections: list[dict],
        frame_index: int,
        frame_size: tuple[int, int],
        raw_frame: Image.Image | None = None,
        annotated_frame: Image.Image | None = None,
    ) -> tuple[list[dict], list[str]]:
        """
        Match frame detections against active tracks.

        Returns
        -------
        tracked_detections : list[dict] – copy of detections with 'track_id' attached
        newly_created_ids  : list[str]  – track IDs created on this frame
        """
        frame_w, frame_h = max(1, frame_size[0]), max(1, frame_size[1])
        diag = math.hypot(frame_w, frame_h)
        max_centroid_dist = max(45.0, diag * self.centroid_diag_ratio)

        matched_track_ids: set[str] = set()
        newly_created_ids: list[str] = []
        tracked_detections: list[dict] = []

        for det in detections:
            box = [float(v) for v in det["box"]]
            cx, cy = _box_centroid(box)

            best_tid: str | None = None
            best_score = -1.0

            for tid, track in self._active_tracks.items():
                if tid in matched_track_ids:
                    continue
                iou = compute_iou(box, track.last_box)
                tx, ty = _box_centroid(track.last_box)
                dist = math.hypot(cx - tx, cy - ty)

                if iou >= self.iou_threshold:
                    match_score = 1.0 + iou
                elif dist <= max_centroid_dist:
                    match_score = 1.0 - (dist / max_centroid_dist)
                else:
                    continue

                if match_score > best_score:
                    best_score = match_score
                    best_tid = tid

            det_copy = dict(det)
            if best_tid is not None:
                matched_track_ids.add(best_tid)
                track = self._active_tracks[best_tid]
                track.last_box = box
                track.last_frame = frame_index
                track.frames_seen += 1
                track.missed_frames = 0

                curr_rank = (
                    float(det_copy.get("severity_score", 0.0)),
                    float(det_copy.get("confidence", 0.0)),
                )
                prev_rank = (
                    float(track.best_detection.get("severity_score", 0.0)),
                    float(track.best_detection.get("confidence", 0.0)),
                )
                if curr_rank >= prev_rank:
                    track.best_detection = det_copy
                    track.best_frame_number = frame_index
                    if raw_frame is not None:
                        track.best_frame = raw_frame.copy()
                    if annotated_frame is not None:
                        track.best_annotated_frame = annotated_frame.copy()

                det_copy["track_id"] = best_tid
            else:
                new_tid = self._new_track_id()
                track = TrackedPothole(
                    track_id=new_tid,
                    first_frame=frame_index,
                    last_frame=frame_index,
                    last_box=box,
                    frames_seen=1,
                    missed_frames=0,
                    best_detection=det_copy,
                    best_frame=raw_frame.copy() if raw_frame is not None else None,
                    best_annotated_frame=(
                        annotated_frame.copy() if annotated_frame is not None else None
                    ),
                    best_frame_number=frame_index,
                )
                self._active_tracks[new_tid] = track
                self._all_tracks[new_tid] = track
                matched_track_ids.add(new_tid)
                newly_created_ids.append(new_tid)
                det_copy["track_id"] = new_tid

            tracked_detections.append(det_copy)

        # Age unmatched tracks
        expired = []
        for tid, track in self._active_tracks.items():
            if tid not in matched_track_ids:
                track.missed_frames += 1
                if track.missed_frames > self.max_missed_frames:
                    expired.append(tid)
        for tid in expired:
            del self._active_tracks[tid]

        return tracked_detections, newly_created_ids

    def get_unique_tracks(self, min_frames_seen: int = 1) -> list[TrackedPothole]:
        """Return all unique tracked potholes meeting the minimum observation threshold."""
        return [
            t for t in self._all_tracks.values() if t.frames_seen >= max(1, min_frames_seen)
        ]


@dataclass
class VideoProcessingResult:
    total_frames_read: int
    frames_processed: int
    fps: float
    duration_sec: float
    raw_frame_detections: int
    unique_tracks: list[TrackedPothole]
    output_video_path: str | None
    logged_ids: list[int]


def _draw_tracked_annotations(bgr_frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw clean bounding boxes, track IDs, and severity labels onto a BGR video frame."""
    color_bgr = {
        "LOW": (94, 197, 34),
        "MODERATE": (8, 179, 234),
        "HIGH": (22, 115, 249),
        "CRITICAL": (68, 68, 239),
    }
    canvas = bgr_frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
        sev = str(det.get("severity", "LOW")).upper()
        lbl = str(det.get("damage_class") or det.get("label") or "pothole")
        tid = det.get("track_id", "")
        conf = float(det.get("confidence", 0.0)) * 100.0
        col = color_bgr.get(sev, (255, 255, 255))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        label = f"{tid} {lbl} {sev} {conf:.0f}%" if tid else f"{lbl} {sev} {conf:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, y_text - th - 8), (x1 + tw + 8, y_text), col, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, y_text - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )
    return canvas


def _create_video_writer(out_path: Path, fps: float, width: int, height: int):
    """Create an OpenCV VideoWriter prioritizing reliable mp4v on Windows."""
    if width <= 0 or height <= 0:
        logger.warning("Invalid video dimensions %sx%s; skipping video writer.", width, height)
        return None, None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc_name, suffix in (("mp4v", ".mp4"), ("XVID", ".avi"), ("MJPG", ".avi")):
        candidate = out_path.with_suffix(suffix)
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(str(candidate), fourcc, max(1.0, fps), (width, height))
        if writer.isOpened():
            return writer, candidate
        writer.release()
    logger.warning("Could not initialize any VideoWriter codec for %s", out_path)
    return None, None


def process_video_file(
    video_path: str | Path,
    model: Any,
    conf_threshold: float,
    *,
    frame_stride: int = 2,
    max_frames: int | None = None,
    min_frames_seen: int = 1,
    save_annotated_video: bool = True,
    log_to_db: bool = True,
    created_by: str = "",
    gps_telemetry: list[dict] | None = None,
    fallback_latitude: float | None = None,
    fallback_longitude: float | None = None,
    fallback_address: str = "",
    is_simulated_location: int = 0,
    resolve_addresses: bool = True,
    db_path: Path | str | None = None,
    snapshot_dir: Path | str | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    distress_model: Any | None = None,
    imgsz: int = 640,
) -> VideoProcessingResult:
    """
    Process a video file frame-by-frame with YOLOv8 and deduplicate potholes across
    consecutive frames using PotholeTracker.
    """
    conf = validate_conf_threshold(conf_threshold)
    src_path = Path(video_path)
    if not src_path.exists() or not src_path.is_file():
        raise FileNotFoundError(f"Video file not found: {src_path}")
    if src_path.stat().st_size <= 0:
        raise ValueError(f"Video file is empty or corrupted: {src_path}")

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video file (unsupported or corrupted): {src_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 0:
        fps = 24.0
    total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError(f"Invalid video frame dimensions ({width}x{height}) in: {src_path}")

    stride = max(1, int(frame_stride))
    tracker = PotholeTracker(iou_threshold=0.25, max_missed_frames=max(6, stride * 4))

    out_video_path: Path | None = None
    writer = None
    if save_annotated_video:
        base_snap = Path(snapshot_dir) if snapshot_dir is not None else config.SNAPSHOT_DIR
        videos_dir = base_snap / "videos"
        target_out = videos_dir / f"annotated_{src_path.stem}.mp4"
        writer, out_video_path = _create_video_writer(target_out, fps / stride, width, height)

    total_read = 0
    processed_count = 0
    raw_detection_count = 0

    try:
        while True:
            ok, bgr_frame = cap.read()
            if not ok or bgr_frame is None or bgr_frame.size == 0:
                break
            total_read += 1

            if max_frames is not None and total_read > max_frames:
                break

            if (total_read - 1) % stride != 0:
                continue

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(rgb_frame)
            if distress_model is not None:
                from services.dual_detector import run_dual_detection

                dual_out = run_dual_detection(
                    pil_frame,
                    model,
                    distress_model=distress_model,
                    pothole_conf=conf,
                    distress_conf=conf,
                    imgsz=imgsz,
                )
                detections = dual_out["detections"]
            else:
                _, detections = run_detection(pil_frame, model, conf, imgsz=imgsz)
            raw_detection_count += len(detections)

            tracked_dets, _ = tracker.update(
                detections,
                frame_index=total_read,
                frame_size=pil_frame.size,
                raw_frame=pil_frame,
            )

            if writer is not None:
                annotated_bgr = _draw_tracked_annotations(bgr_frame, tracked_dets)
                writer.write(annotated_bgr)

            processed_count += 1
            if progress_callback is not None and total_frames_est > 0:
                progress_callback(min(total_read, total_frames_est), total_frames_est)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if total_read == 0 or processed_count == 0:
        if out_video_path is not None and out_video_path.exists():
            out_video_path.unlink(missing_ok=True)
        raise ValueError(f"Video file contains no readable frames: {src_path}")

    unique_tracks = tracker.get_unique_tracks(min_frames_seen=min_frames_seen)
    logged_ids: list[int] = []

    if log_to_db:
        from services.geolocation import lookup_gps_for_frame, reverse_geocode

        log_floor = min(config.LOG_CONF_THRESHOLD, float(conf_threshold))
        for track in unique_tracks:
            best_det = track.best_detection
            if best_det.get("confidence", 0.0) < log_floor:
                continue
            ref_frame = track.best_frame
            if ref_frame is None:
                continue

            lat, lon = fallback_latitude, fallback_longitude
            addr = fallback_address
            if gps_telemetry:
                matched_gps = lookup_gps_for_frame(
                    gps_telemetry, track.best_frame_number, fps=fps
                )
                if matched_gps is not None:
                    lat, lon = matched_gps
                    if resolve_addresses:
                        addr = reverse_geocode(
                            lat, lon, is_simulated=bool(is_simulated_location)
                        )["address"]
            if lat is not None and lon is not None and not addr and resolve_addresses:
                addr = reverse_geocode(
                    lat, lon, is_simulated=bool(is_simulated_location)
                )["address"]

            saved_img_path = (
                save_detection_frame(
                    ref_frame,
                    snapshot_dir=snapshot_dir,
                    prefix=f"video_{track.track_id}",
                )
                or ""
            )
            row_id = log_detection(
                best_det,
                ref_frame,
                source="video",
                created_by=created_by,
                image_path=saved_img_path,
                track_id=track.track_id,
                frame_number=track.best_frame_number,
                latitude=lat,
                longitude=lon,
                address=addr,
                is_simulated_location=is_simulated_location,
                min_log_conf=log_floor,
                db_path=db_path,
                snapshot_dir=snapshot_dir,
            )
            if row_id is not None:
                logged_ids.append(row_id)

    return VideoProcessingResult(
        total_frames_read=total_read,
        frames_processed=processed_count,
        fps=round(fps, 2),
        duration_sec=round(total_read / fps, 2),
        raw_frame_detections=raw_detection_count,
        unique_tracks=unique_tracks,
        output_video_path=str(out_video_path) if out_video_path else None,
        logged_ids=logged_ids,
    )
