"""Phase 1 Reliability & Hardening verification suite (Requirements A–E)."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from PIL import Image

import config
from services.camera import get_camera, read_camera_frame, release_camera
from services.detection import (
    get_inference_error_verdict,
    get_safety_verdict,
    load_yolo_model,
    resolve_class_label,
    run_detection,
    save_detection_frame,
    save_snapshot,
    validate_conf_threshold,
)
from services.video_tracker import process_video_file


def test_a_model_loading_architecture_and_classes():
    model = load_yolo_model(config.MODEL_PATH)
    assert model.task == "detect"
    assert model.names == {0: "0"}
    yaml_cfg = getattr(model.model, "yaml", {})
    assert yaml_cfg.get("nc") == 1
    print(f"Architecture nc={yaml_cfg.get('nc')}, depth={yaml_cfg.get('depth_multiple')}, width={yaml_cfg.get('width_multiple')}, names={model.names}")


def test_b_normal_road_and_pothole_image_detection():
    model = load_yolo_model(config.MODEL_PATH)

    # Normal plain road surface (zero detections expected)
    clean_road = Image.new("RGB", (640, 480), color=(115, 118, 122))
    ann_clean, dets_clean = run_detection(clean_road, model, conf_threshold=0.25)
    assert isinstance(ann_clean, Image.Image)
    assert dets_clean == []
    verdict_clean = get_safety_verdict(dets_clean)
    assert verdict_clean["level"] != "Safe"

    # Pothole sample image
    pothole_img = Image.open(config.BASE_DIR / "sample_data" / "sample_road_image.jpg")
    ann_pothole, dets_pothole = run_detection(pothole_img, model, conf_threshold=0.20)
    assert isinstance(ann_pothole, Image.Image)
    assert len(dets_pothole) >= 1
    assert dets_pothole[0]["label"] == "pothole"
    assert dets_pothole[0]["confidence"] >= 0.40
    assert len(dets_pothole[0]["box"]) == 4


def test_c_sample_survey_video_tracking_and_output(tmp_path: Path):
    model = load_yolo_model(config.MODEL_PATH)
    sample_vid = config.BASE_DIR / "sample_data" / "sample_survey_video.mp4"
    assert sample_vid.exists()

    result = process_video_file(
        sample_vid,
        model,
        conf_threshold=0.20,
        frame_stride=4,
        save_annotated_video=True,
        log_to_db=False,
        snapshot_dir=tmp_path / "vid_snaps",
    )
    assert result.frames_processed >= 1
    assert result.output_video_path is not None
    out_p = Path(result.output_video_path)
    assert out_p.exists() and out_p.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_p))
    assert cap.isOpened()
    cap.release()


def test_d_webcam_init_read_and_cleanup():
    import streamlit as st

    st.session_state.pop("camera", None)
    fake_model = MagicMock()
    fake_result = MagicMock()
    fake_result.plot.return_value = np.zeros((120, 160, 3), dtype=np.uint8)
    fake_result.boxes = []
    fake_model.predict.return_value = [fake_result]

    # Case 1: camera fails to open -> returns None and cleans up
    closed_cap = MagicMock()
    closed_cap.isOpened.return_value = False
    with patch("services.camera.cv2.VideoCapture", return_value=closed_cap):
        assert get_camera() is None
        assert closed_cap.release.called
        assert st.session_state.get("camera") is None

    # Case 2: camera opens and reads valid frame
    open_cap = MagicMock()
    open_cap.isOpened.return_value = True
    open_cap.read.return_value = (True, np.zeros((120, 160, 3), dtype=np.uint8))
    with patch("services.camera.cv2.VideoCapture", return_value=open_cap):
        cam = get_camera()
        assert cam is open_cap
        ann, dets = read_camera_frame(0.20, fake_model)
        assert isinstance(ann, Image.Image)
        assert dets == []

    # Case 3: frame read fails -> automatically releases camera
    open_cap.read.return_value = (False, None)
    ann_fail, dets_fail = read_camera_frame(0.20, fake_model)
    assert ann_fail is None
    assert dets_fail == []
    assert open_cap.release.called
    assert st.session_state.get("camera") is None

    release_camera()


def test_e_error_handling_and_edge_cases(tmp_path: Path, caplog, monkeypatch):
    # 1. Missing model file
    with pytest.raises(FileNotFoundError):
        load_yolo_model(tmp_path / "nonexistent_best.pt")

    # 2. Corrupted / empty model file
    corrupt_pt = tmp_path / "corrupt.pt"
    corrupt_pt.write_bytes(b"not valid torch weights")
    with pytest.raises(RuntimeError):
        load_yolo_model(corrupt_pt)

    # 3. Invalid confidence threshold
    with pytest.raises(ValueError):
        validate_conf_threshold(-0.1)
    with pytest.raises(ValueError):
        validate_conf_threshold(1.5)
    with pytest.raises(ValueError):
        validate_conf_threshold(float("nan"))

    # 4. Invalid image
    dummy_model = MagicMock()
    with pytest.raises(ValueError):
        run_detection(None, dummy_model, 0.20)  # type: ignore[arg-type]

    # 5. Empty inference results handled gracefully without crashing
    img = Image.new("RGB", (200, 150), color=(80, 80, 80))
    dummy_model.predict.return_value = []
    ann_empty, dets_empty = run_detection(img, dummy_model, 0.20)
    assert isinstance(ann_empty, Image.Image)
    assert dets_empty == []

    # 6. Class label resolution preserves multi-class and falls back for generic '0'
    assert resolve_class_label(0, {0: "0"}) == "pothole"
    assert resolve_class_label(0, {0: "D00_longitudinal_crack", 1: "D40_pothole"}) == "D00_longitudinal_crack"
    assert resolve_class_label(1, ["crack", "pothole"]) == "pothole"

    # 7. Corrupted / empty video raises ValueError cleanly
    bad_vid = tmp_path / "bad.mp4"
    bad_vid.write_bytes(b"corrupt video bytes")
    with pytest.raises(ValueError):
        process_video_file(bad_vid, dummy_model, 0.20, log_to_db=False)

    # 8. Unwritable snapshot directory logs warning instead of silently failing
    with caplog.at_level(logging.WARNING):
        with patch("pathlib.Path.mkdir", side_effect=PermissionError("Access denied")):
            res_snap = save_snapshot(img, (10, 10, 80, 80), snapshot_dir=tmp_path / "locked")
            res_frame = save_detection_frame(img, snapshot_dir=tmp_path / "locked")
    assert res_snap is None
    assert res_frame is None
    assert any("Failed to save" in rec.message for rec in caplog.records)

    # 9. Inference error verdict never reports a clean road
    err_v = get_inference_error_verdict("CUDA OOM")
    assert err_v["color"] == "error"
    assert "Safe" not in err_v["level"]

    # 10. YOLO_CONFIG_DIR permission fallback does not crash
    monkeypatch.delenv("YOLO_CONFIG_DIR", raising=False)
    with patch("config._is_dir_usable", side_effect=[False, True]):
        cfg_dir = config.ensure_yolo_config_dir()
        assert cfg_dir == config.BASE_DIR / ".ultralytics"
