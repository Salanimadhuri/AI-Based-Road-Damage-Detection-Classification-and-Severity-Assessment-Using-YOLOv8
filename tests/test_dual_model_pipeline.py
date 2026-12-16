"""Regression tests for Roboflow 6-class path validation and standalone dual-model inference."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

import config
from services.dual_detector import (
    DEFAULT_SIX_CLASS_WEIGHTS,
    SIX_CLASS_NAMES,
    UNIFIED_DUAL_CLASSES,
    deduplicate_dual_detections,
    load_dual_models,
    run_dual_detection,
)
from train import validate_dataset_config


def test_roboflow_yaml_path_resolution_on_synthetic_layout(tmp_path: Path):
    ds = tmp_path / "roboflow_ds"
    for split in ("train", "valid", "test"):
        (ds / split / "images").mkdir(parents=True)
        (ds / split / "labels").mkdir(parents=True)
        Image.new("RGB", (64, 64)).save(ds / split / "images" / f"{split}_01.jpg")
        (ds / split / "labels" / f"{split}_01.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    yaml_path = ds / "data.yaml"
    yaml_path.write_text(
        "train: ../train/images\n"
        "val: ../valid/images\n"
        "test: ../test/images\n\n"
        "nc: 6\n"
        "names: ['alligator cracking', 'edge cracking', 'longitudinal cracking', 'patching', 'rutting', 'transverse cracking']\n",
        encoding="utf-8",
    )

    rep = validate_dataset_config(yaml_path)
    assert rep["ready"] is True
    assert rep["ultralytics_compatible"] is True
    assert rep["train_image_count"] == 1
    assert rep["val_image_count"] == 1
    assert rep["test_image_count"] == 1
    assert Path(rep["train_dir"]) == (ds / "train" / "images").resolve()
    assert Path(rep["val_dir"]) == (ds / "valid" / "images").resolve()
    assert Path(rep["test_dir"]) == (ds / "test" / "images").resolve()


def test_extracted_dataset_multiclass_and_separate_6class_config():
    for yaml_file in (
        config.BASE_DIR / "dataset_multiclass" / "data.yaml",
        config.BASE_DIR / "data_road_damage_6class.yaml",
    ):
        rep = validate_dataset_config(yaml_file)
        assert rep["ready"] is True, rep["issues"]
        assert rep["ultralytics_compatible"] is True
        assert rep["nc"] == 6
        assert rep["names"] == SIX_CLASS_NAMES
        assert rep["train_image_count"] == 8214
        assert rep["val_image_count"] == 783
        assert rep["test_image_count"] == 391

    assert DEFAULT_SIX_CLASS_WEIGHTS.resolve(strict=False) != config.MODEL_PATH.resolve(strict=False)
    assert "road_damage_6class" in DEFAULT_SIX_CLASS_WEIGHTS.as_posix()


def test_dual_model_combiner_preserves_classes_confidences_and_deduplicates(tmp_path: Path):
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
        def __init__(self, cls_id: int, conf: float, coords: list[float]):
            self.cls = _FakeTensor(cls_id)
            self.conf = _FakeTensor(conf)
            self.xyxy = [_FakeTensor(coords)]

    pothole_model = MagicMock()
    pothole_model.names = {0: "0"}
    p_res = MagicMock()
    p_res.plot.return_value = np.zeros((320, 320, 3), dtype=np.uint8)
    p_res.masks = None
    p_res.boxes = [
        _FakeBox(0, 0.91, [20.0, 20.0, 120.0, 120.0]),
        _FakeBox(0, 0.45, [150.0, 150.0, 240.0, 240.0]),
    ]
    pothole_model.predict.return_value = [p_res]

    distress_model = MagicMock()
    distress_model.names = SIX_CLASS_NAMES
    d_res = MagicMock()
    d_res.boxes = [
        # Secondary class_id 0 ("alligator cracking") distinct location -> unified_class_id=1
        _FakeBox(0, 0.84, [180.0, 20.0, 290.0, 110.0]),
        # Secondary class_id 5 ("transverse cracking") heavily overlapping weaker pothole box -> keeps higher conf (0.88)
        _FakeBox(5, 0.88, [152.0, 152.0, 238.0, 238.0]),
    ]
    distress_model.predict.return_value = [d_res]

    img = Image.new("RGB", (320, 320), color=(90, 90, 90))
    out = run_dual_detection(
        img,
        pothole_model=pothole_model,
        distress_model=distress_model,
        cross_model_iou_threshold=0.70,
    )

    dets = out["detections"]
    assert out["suppressed_overlaps"] == 1
    assert out["secondary_model_active"] is True
    assert out["pothole_count"] == 1
    assert out["distress_count"] == 2

    labels = {d["label"] for d in dets}
    assert labels == {"pothole", "alligator cracking", "transverse cracking"}

    by_label = {d["label"]: d for d in dets}
    assert by_label["pothole"]["unified_class_id"] == 0
    assert by_label["pothole"]["confidence"] == 0.91
    assert by_label["alligator cracking"]["source_class_id"] == 0
    assert by_label["alligator cracking"]["unified_class_id"] == 1
    assert by_label["transverse cracking"]["source_class_id"] == 5
    assert by_label["transverse cracking"]["unified_class_id"] == 6
    assert by_label["transverse cracking"]["confidence"] == 0.88
    assert by_label["transverse cracking"]["box"] == [152.0, 152.0, 238.0, 238.0]
    assert set(UNIFIED_DUAL_CLASSES.keys()) == set(range(7))

    # Same-class duplicate check
    same_kept, same_sup = deduplicate_dual_detections(
        [
            {"label": "rutting", "source_model": "road_damage_6class", "confidence": 0.72, "box": [10, 10, 80, 80]},
            {"label": "rutting", "source_model": "road_damage_6class", "confidence": 0.55, "box": [12, 12, 78, 78]},
        ]
    )
    assert len(same_kept) == 1
    assert same_sup == 1

    # Missing secondary weights falls back gracefully when require_secondary=False
    p_loaded, s_loaded = load_dual_models(distress_weights=tmp_path / "missing_6class.pt")
    assert p_loaded is not None
    assert s_loaded is None

    # Original best.pt untouched
    assert (
        hashlib.sha256(config.MODEL_PATH.read_bytes()).hexdigest().upper()
        == "AF2AC6CE7BFEC72E71643659AC946CAF80CED84869E526A60135C457ABFBB200"
    )


def test_clean_leakage_controlled_dataset_yaml_and_status(tmp_path: Path):
    from services.dual_detector import get_dual_model_status

    rep = validate_dataset_config(config.BASE_DIR / "data_road_damage_6class_clean.yaml")
    assert rep["ready"] is True
    assert rep["ultralytics_compatible"] is True
    assert rep["train_image_count"] == 7041
    assert rep["val_image_count"] == 1408
    assert rep["test_image_count"] == 939

    # Missing 6-class weights returns required status message cleanly
    missing_status = get_dual_model_status(tmp_path / "does_not_exist.pt")
    assert missing_status["secondary_available"] is False
    assert missing_status["status_message"] == "Pothole model active; six-class model not yet installed."

    # Present non-empty weights file toggles secondary_available=True
    dummy_pt = tmp_path / "weights.pt"
    dummy_pt.write_bytes(b"weights-placeholder")
    present_status = get_dual_model_status(dummy_pt)
    assert present_status["secondary_available"] is True


def test_seven_class_severity_db_map_analytics_video_and_camera_integration(tmp_path: Path):
    import cv2
    from unittest.mock import patch

    from db.migrations import init_db
    from db.repositories import load_detections_df
    from services.analytics import build_full_analytics_bundle
    from services.camera import read_camera_frame
    from services.detection import log_detections_for_frame
    from services.inspector_ai import ai_respond, build_log_context
    from services.mapping import filter_detections_for_map
    from services.reports import generate_inspection_pdf_report
    from services.severity import assess_pothole_severity, compute_road_condition_score
    from services.video_tracker import process_video_file

    # 1. Configurable 7-class severity rules
    base_pothole = assess_pothole_severity(
        box=[120, 200, 320, 340], frame_width=640, frame_height=480, confidence=0.80, damage_class="pothole"
    )
    alligator = assess_pothole_severity(
        box=[120, 200, 320, 340], frame_width=640, frame_height=480, confidence=0.80, damage_class="alligator cracking"
    )
    patching = assess_pothole_severity(
        box=[120, 200, 320, 340], frame_width=640, frame_height=480, confidence=0.80, damage_class="patching"
    )
    assert alligator.score > base_pothole.score > patching.score

    # 2. Unified 7-class detection, DB logging, RCI, Map filter, Analytics & PDF report
    class _FT:
        def __init__(self, v):
            self._v = np.array(v, dtype=float)
        def tolist(self): return self._v.tolist()
        def __float__(self): return float(self._v)
        def __int__(self): return int(self._v)

    class _FB:
        def __init__(self, c, conf, box):
            self.cls = _FT(c); self.conf = _FT(conf); self.xyxy = [_FT(box)]

    m1 = MagicMock(); m1.names = {0: "0"}
    def _p1(*a, **kw):
        r = MagicMock(); r.plot.return_value = np.zeros((240, 320, 3), dtype=np.uint8); r.masks = None
        r.boxes = [_FB(0, 0.89, [20, 40, 120, 150])]
        return [r]
    m1.predict.side_effect = _p1

    m2 = MagicMock(); m2.names = SIX_CLASS_NAMES
    def _p2(*a, **kw):
        r = MagicMock()
        r.boxes = [_FB(0, 0.82, [150, 40, 290, 160]), _FB(4, 0.78, [20, 160, 140, 230])]
        return [r]
    m2.predict.side_effect = _p2

    db_path = tmp_path / "dual_int.db"
    snap_dir = tmp_path / "snaps"
    init_db(db_path)

    img = Image.new("RGB", (320, 240), color=(90, 90, 90))
    res = run_dual_detection(img, m1, distress_model=m2)
    assert len(res["detections"]) == 3
    ids = log_detections_for_frame(
        res["detections"],
        img,
        source="upload",
        latitude=12.9716,
        longitude=77.5946,
        address="Dual Test Corridor",
        db_path=db_path,
        snapshot_dir=snap_dir,
    )
    assert len(ids) == 3

    df = load_detections_df(db_path=db_path)
    assert set(df["damage_class"]) == {"pothole", "alligator cracking", "rutting"}
    assert set(df["unified_class_id"]) == {0, 1, 5}

    rci = compute_road_condition_score(df)
    assert rci["damage_class_counts"]["alligator cracking"] == 1
    assert rci["damage_class_counts"]["rutting"] == 1

    filtered = filter_detections_for_map(df, damage_classes=["rutting"])
    assert len(filtered) == 1
    assert filtered.iloc[0]["damage_class"] == "rutting"

    bundle = build_full_analytics_bundle(db_path=db_path)
    cls_dist = bundle["damage_class_dist"]
    assert int(cls_dist[cls_dist["damage_class"] == "rutting"]["count"].iloc[0]) == 1

    ctx = build_log_context(df, db_path=db_path)
    assert "alligator cracking" in ctx
    assert "rutting" in ai_respond("Show severity breakdown by class", ctx, db_path=db_path).lower()

    pdf_bytes = generate_inspection_pdf_report(db_path=db_path, include_snapshots=False)
    assert pdf_bytes.startswith(b"%PDF")

    # 3. Dual-model video & webcam paths
    vid_path = tmp_path / "dual_vid.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(4):
        writer.write(np.full((240, 320, 3), 100, dtype=np.uint8))
    writer.release()

    vid_res = process_video_file(
        vid_path,
        m1,
        0.25,
        frame_stride=2,
        distress_model=m2,
        db_path=db_path,
        snapshot_dir=snap_dir,
    )
    assert len(vid_res.logged_ids) >= 2

    fake_cam = MagicMock()
    fake_cam.read.return_value = (True, np.zeros((240, 320, 3), dtype=np.uint8))
    with patch("services.camera.get_camera", return_value=fake_cam):
        cam_img, cam_dets = read_camera_frame(0.25, m1, distress_model=m2)
        assert isinstance(cam_img, Image.Image)
        assert {d["damage_class"] for d in cam_dets} == {"pothole", "alligator cracking", "rutting"}

