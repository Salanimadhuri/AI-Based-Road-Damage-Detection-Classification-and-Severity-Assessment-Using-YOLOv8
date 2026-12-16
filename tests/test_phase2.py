"""Phase 2 verification suite: 4-tier severity assessment, video processing, and frame tracking."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
from PIL import Image

import config
from db.connection import get_connection
from db.migrations import init_db
from db.repositories import load_detections_df
from services.detection import load_yolo_model, log_detections_for_frame
from services.severity import assess_pothole_severity, normalize_severity_label
from services.video_tracker import PotholeTracker, compute_iou, process_video_file


def test_four_tier_severity_scoring_and_uncalibrated_honesty():
    # Small distant pothole -> LOW
    low = assess_pothole_severity(
        box=[100, 80, 145, 110],
        frame_width=640,
        frame_height=480,
        confidence=0.52,
        frame_detection_count=1,
    )
    assert low.severity_level == "LOW"
    assert 0 <= low.score < 35
    assert "no physical depth" in low.explanation.lower()

    # Medium pothole -> MODERATE
    mod = assess_pothole_severity(
        box=[180, 200, 280, 280],
        frame_width=640,
        frame_height=480,
        confidence=0.72,
        frame_detection_count=1,
    )
    assert mod.severity_level == "MODERATE"
    assert 35 <= mod.score < 55

    # Large foreground pothole with co-occurring hazard -> HIGH
    high = assess_pothole_severity(
        box=[160, 260, 340, 390],
        frame_width=640,
        frame_height=480,
        confidence=0.84,
        frame_detection_count=2,
    )
    assert high.severity_level == "HIGH"
    assert 55 <= high.score < 75

    # Massive clustered foreground pothole -> CRITICAL
    crit = assess_pothole_severity(
        box=[100, 240, 400, 450],
        frame_width=640,
        frame_height=480,
        confidence=0.92,
        frame_detection_count=3,
    )
    assert crit.severity_level == "CRITICAL"
    assert 75 <= crit.score <= 100
    assert "P1" in crit.repair_priority


def test_severity_normalization_preserves_legacy_labels():
    assert normalize_severity_label("Low") == "LOW"
    assert normalize_severity_label("Medium") == "MODERATE"
    assert normalize_severity_label("High") == "HIGH"
    assert normalize_severity_label("CRITICAL") == "CRITICAL"


def test_severity_assessments_and_frame_images_persisted(tmp_path: Path):
    db_path = tmp_path / "sev.db"
    snap_dir = tmp_path / "snaps"
    init_db(db_path)

    img = Image.new("RGB", (640, 480), color=(95, 95, 95))
    assessment = assess_pothole_severity(
        box=[100, 220, 360, 420],
        frame_width=640,
        frame_height=480,
        confidence=0.90,
        frame_detection_count=2,
    )
    det = {
        "label": "pothole",
        "confidence": 0.90,
        "box": [100.0, 220.0, 360.0, 420.0],
        "severity": assessment.severity_level,
        "severity_score": assessment.score,
        "risk_category": assessment.risk_category,
        "repair_priority": assessment.repair_priority,
        "bbox_area": assessment.bbox_area,
        "bbox_area_ratio": assessment.bbox_area_ratio,
        "explanation": assessment.explanation,
    }

    ids = log_detections_for_frame(
        [det],
        img,
        source="upload",
        created_by="inspector",
        save_annotated_frame_image=True,
        annotated_frame=img,
        db_path=db_path,
        snapshot_dir=snap_dir,
    )
    assert len(ids) == 1

    df = load_detections_df(db_path=db_path)
    assert df.iloc[0]["severity_score"] == assessment.score
    assert Path(df.iloc[0]["image_path"]).exists()
    assert Path(df.iloc[0]["snapshot_path"]).exists()

    con = get_connection(db_path)
    sa_rows = con.execute("SELECT * FROM severity_assessments").fetchall()
    con.close()
    assert len(sa_rows) == 1
    assert sa_rows[0]["severity_level"] == assessment.severity_level


def test_pothole_tracker_deduplicates_consecutive_frames():
    assert compute_iou([0, 0, 100, 100], [0, 0, 100, 100]) == 1.0
    assert compute_iou([0, 0, 50, 50], [200, 200, 250, 250]) == 0.0

    tracker = PotholeTracker(iou_threshold=0.25, max_missed_frames=5)
    img = Image.new("RGB", (640, 480), color=(80, 80, 80))

    # Simulate one pothole shifting slightly across 10 consecutive frames + 1 separate pothole
    for f_idx in range(1, 11):
        shift = f_idx * 4
        dets = [
            {
                "label": "pothole",
                "confidence": 0.80 + (0.01 if f_idx == 5 else 0.0),
                "box": [100.0 + shift, 200.0 + shift, 220.0 + shift, 300.0 + shift],
                "severity": "HIGH",
                "severity_score": 65.0 + (2.0 if f_idx == 5 else 0.0),
                "risk_category": "High Structural Hazard",
                "repair_priority": "P2",
                "bbox_area": 12000.0,
                "bbox_area_ratio": 0.039,
                "explanation": "test",
            },
            {
                "label": "pothole",
                "confidence": 0.65,
                "box": [450.0, 120.0, 520.0, 180.0],
                "severity": "MODERATE",
                "severity_score": 42.0,
                "risk_category": "Moderate Pavement Distress",
                "repair_priority": "P3",
                "bbox_area": 4200.0,
                "bbox_area_ratio": 0.013,
                "explanation": "test",
            },
        ]
        tracker.update(dets, frame_index=f_idx, frame_size=(640, 480), raw_frame=img)

    unique = tracker.get_unique_tracks(min_frames_seen=2)
    assert len(unique) == 2
    assert all(t.frames_seen == 10 for t in unique)


def _write_test_video(path: Path, num_frames: int = 12) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (320, 240)
    )
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((240, 320, 3), 100, dtype=np.uint8)
        cv2.circle(frame, (150 + i * 2, 140), 30, (40, 40, 40), -1)
        writer.write(frame)
    writer.release()


def test_process_video_file_deduplicates_and_writes_output(tmp_path: Path):
    db_path = tmp_path / "vid.db"
    snap_dir = tmp_path / "vid_snaps"
    vid_path = tmp_path / "survey.mp4"
    init_db(db_path)
    _write_test_video(vid_path, num_frames=10)

    # Create a mock YOLO model returning one moving box across every sampled frame
    class _FakeTensor:
        def __init__(self, vals):
            self._vals = np.array(vals, dtype=float)

        def tolist(self):
            return self._vals.tolist()

        def __float__(self):
            return float(self._vals)

        def __int__(self):
            return int(self._vals)

    class _FakeBox:
        def __init__(self, coords, conf):
            self.cls = _FakeTensor(0)
            self.conf = _FakeTensor(conf)
            self.xyxy = [_FakeTensor(coords)]

    call_idx = {"n": 0}

    def _fake_predict(img_array, conf=0.25, verbose=False):
        call_idx["n"] += 1
        shift = call_idx["n"] * 3
        res = MagicMock()
        res.plot.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        res.boxes = [_FakeBox([80 + shift, 110, 180 + shift, 200], 0.88)]
        res.masks = None
        return [res]

    fake_model = MagicMock()
    fake_model.names = {0: "pothole"}
    fake_model.predict.side_effect = _fake_predict

    result = process_video_file(
        vid_path,
        fake_model,
        0.25,
        frame_stride=2,
        save_annotated_video=True,
        log_to_db=True,
        created_by="admin",
        db_path=db_path,
        snapshot_dir=snap_dir,
    )

    assert result.frames_processed == 5
    assert result.raw_frame_detections == 5
    assert len(result.unique_tracks) == 1
    assert len(result.logged_ids) == 1
    assert result.output_video_path is not None
    assert Path(result.output_video_path).exists()

    df = load_detections_df(db_path=db_path)
    assert len(df) == 1
    assert df.iloc[0]["source"] == "video"
    assert df.iloc[0]["track_id"] == "TRK-0001"


def test_real_yolo_video_pipeline_runs_cleanly(tmp_path: Path):
    db_path = tmp_path / "real_vid.db"
    snap_dir = tmp_path / "real_vid_snaps"
    vid_path = tmp_path / "real_survey.mp4"
    init_db(db_path)
    _write_test_video(vid_path, num_frames=6)

    model = load_yolo_model(config.MODEL_PATH)
    result = process_video_file(
        vid_path,
        model,
        0.25,
        frame_stride=2,
        save_annotated_video=True,
        log_to_db=True,
        db_path=db_path,
        snapshot_dir=snap_dir,
    )
    assert result.frames_processed == 3
    assert result.output_video_path is not None
    assert Path(result.output_video_path).exists()
