"""Phase 2 verification suite: Enhanced detection, verified Road Condition Score, and multi-class training prep."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

import config
from services.detection import (
    load_yolo_model,
    run_detection,
    summarize_frame_detections,
)
from services.severity import (
    assess_image_road_condition,
    compute_road_condition_score,
)
from train import parse_args, train, validate_dataset_config


def test_actual_dataset_availability_on_disk():
    # Confirm no YOLO image dataset is fabricated or assumed on disk
    rep_single = validate_dataset_config(config.BASE_DIR / "data.yaml")
    assert rep_single["nc"] == 1
    assert rep_single["is_multiclass"] is False
    assert rep_single["ready"] is False
    assert rep_single["train_image_count"] == 0

    rep_multi = validate_dataset_config(config.BASE_DIR / "data_multiclass.example.yaml")
    assert rep_multi["nc"] == 6
    assert rep_multi["is_multiclass"] is True
    assert rep_multi["ready"] is False
    assert rep_multi["train_image_count"] == 0


def test_train_refuses_to_run_without_real_dataset():
    args = parse_args(["--weights", "best.pt", "--data", "data_multiclass.example.yaml"])
    with pytest.raises(FileNotFoundError):
        train(args)


def test_multiclass_yaml_validation_accepts_valid_layout(tmp_path: Path):
    ds_root = tmp_path / "custom_multi"
    (ds_root / "images" / "train").mkdir(parents=True)
    (ds_root / "images" / "val").mkdir(parents=True)
    (ds_root / "labels" / "train").mkdir(parents=True)
    (ds_root / "labels" / "val").mkdir(parents=True)

    Image.new("RGB", (64, 64)).save(ds_root / "images" / "train" / "img1.jpg")
    Image.new("RGB", (64, 64)).save(ds_root / "images" / "val" / "img2.jpg")
    (ds_root / "labels" / "train" / "img1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (ds_root / "labels" / "val" / "img2.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    yaml_file = tmp_path / "custom.yaml"
    yaml_file.write_text(
        f"path: {ds_root.as_posix()}\ntrain: images/train\nval: images/val\nnc: 2\nnames:\n  0: pothole\n  1: crack\n",
        encoding="utf-8",
    )
    rep = validate_dataset_config(yaml_file)
    assert rep["ready"] is True
    assert rep["is_multiclass"] is True
    assert rep["train_image_count"] == 1
    assert rep["val_image_count"] == 1


def test_enhanced_detection_tta_and_verified_road_condition_scoring():
    model = load_yolo_model(config.MODEL_PATH)
    sample_img = Image.open(config.BASE_DIR / "sample_data" / "sample_road_image.jpg")

    _, dets_std = run_detection(sample_img, model, conf_threshold=0.20, augment=False)
    _, dets_tta = run_detection(sample_img, model, conf_threshold=0.20, augment=True)

    assert len(dets_std) >= 1
    assert len(dets_tta) >= 1
    assert dets_tta[0]["confidence"] >= dets_std[0]["confidence"]
    assert dets_tta[0]["score_breakdown"] is not None

    summary = summarize_frame_detections(dets_tta, sample_img.width, sample_img.height)
    assert summary["hazard_count"] == len(dets_tta)
    assert summary["total_frame_coverage_pct"] > 0

    cond = assess_image_road_condition(dets_tta, sample_img.width, sample_img.height)
    assert cond["condition_score"] is not None
    assert 0.0 <= cond["condition_score"] < 100.0

    # Empty logs must remain Unassessed
    empty_rci = compute_road_condition_score(pd.DataFrame())
    assert empty_rci["condition_score"] is None
    assert empty_rci["display_value"] == "Unassessed"

    # Populated log produces verified bounded score
    populated_df = pd.DataFrame(
        [
            {"severity": "CRITICAL", "severity_score": 85.0},
            {"severity": "MODERATE", "severity_score": 45.0},
        ]
    )
    pop_rci = compute_road_condition_score(populated_df)
    assert pop_rci["condition_score"] is not None
    assert 0.0 <= pop_rci["condition_score"] < 100.0
    assert pop_rci["critical_high_count"] == 1


def test_original_best_pt_preserved_in_phase2():
    digest = hashlib.sha256(config.MODEL_PATH.read_bytes()).hexdigest().upper()
    assert digest == "AF2AC6CE7BFEC72E71643659AC946CAF80CED84869E526A60135C457ABFBB200"


def test_upload_session_deduplication_and_intentional_reinspect():
    from services.detection import compute_upload_signature, should_log_upload_inspection

    state: dict = {}
    img_bytes = b"sample-road-image-bytes"
    dets = [{"label": "pothole", "confidence": 0.85, "box": [10, 10, 100, 100]}]

    sig0 = compute_upload_signature(img_bytes, inspection_nonce=0)
    # 1. First pass -> logs
    assert should_log_upload_inspection(state, sig0, dets) is True
    state["last_logged_upload_sig"] = sig0
    state["last_logged_upload_had_dets"] = True

    # 2. Passive Streamlit rerun on same image & nonce -> deduplicated (no duplicate insert)
    assert should_log_upload_inspection(state, sig0, dets) is False

    # 3. Intentional new inspection (nonce=1) on same image -> allowed
    sig1 = compute_upload_signature(img_bytes, inspection_nonce=1)
    assert should_log_upload_inspection(state, sig1, dets) is True

    # 4. Zero-detection first pass followed by non-empty pass (e.g. after lowering threshold) -> allowed
    state2 = {"last_logged_upload_sig": sig0, "last_logged_upload_had_dets": False}
    assert should_log_upload_inspection(state2, sig0, dets) is True


def test_damage_density_uses_actual_image_ratio_not_640x480(tmp_path: Path):
    from db.migrations import init_db
    from db.repositories import insert_detection
    from services.risk_model import aggregate_road_segments_from_db, compute_segment_damage_density

    db_path = tmp_path / "density.db"
    init_db(db_path)

    # Large 1448x1086 image with 568,306.6 px^2 pothole -> actual ratio = 0.3614
    insert_detection(
        timestamp="2026-12-15 10:26:01",
        confidence=0.859,
        severity="HIGH",
        severity_score=74.3,
        bbox_area=568306.6,
        bbox_area_ratio=0.3614,
        x1=100.7, y1=305.0, x2=1186.4, y2=828.4,
        source="upload",
        severity_explanation="actual 1448x1086 ratio",
        db_path=db_path,
    )

    seg_df = aggregate_road_segments_from_db(db_path=db_path)
    assert len(seg_df) == 1
    density = float(seg_df.iloc[0]["damage_density"])
    expected = compute_segment_damage_density(1, 0.3614, 74.3)
    assert density == expected
    assert 0.1 <= density <= 100.0


def test_top_metrics_placeholder_refreshes_in_same_run_without_rerun(tmp_path: Path):
    import sqlite3
    from streamlit.testing.v1 import AppTest

    from db.migrations import init_db
    from db.repositories import insert_detection

    db_path = tmp_path / "kpi_refresh.db"
    init_db(db_path)
    for i in range(3):
        insert_detection(
            timestamp=f"2026-12-15 10:26:0{i}",
            confidence=0.859,
            severity="HIGH",
            severity_score=74.3,
            bbox_area=568306.6,
            bbox_area_ratio=0.3614,
            x1=100.7,
            y1=305.0,
            x2=1186.4,
            y2=828.4,
            source="upload",
            db_path=db_path,
        )

    app_file = tmp_path / "kpi_placeholder_harness.py"
    app_file.write_text(
        f"""
import streamlit as st
from PIL import Image
from services.detection import log_detections_for_frame
from ui.tabs import render_top_metrics

DB_PATH = r"{db_path}"
SNAP_DIR = r"{tmp_path}"

top_ph = st.empty()
render_top_metrics(placeholder=top_ph, db_path=DB_PATH)

img = Image.new("RGB", (100, 100), color="gray")
dets = [{{
    "label": "pothole",
    "confidence": 0.88,
    "box": (10.0, 10.0, 60.0, 60.0),
    "severity": "HIGH",
    "severity_score": 74.3,
    "risk_category": "High Structural Hazard",
    "repair_priority": "P2 - Urgent Repair",
    "bbox_area": 2500.0,
    "bbox_area_ratio": 0.25,
    "explanation": "test",
}}]
ids = log_detections_for_frame(
    dets, img, source="upload", min_log_conf=0.20, db_path=DB_PATH, snapshot_dir=SNAP_DIR
)
assert len(ids) == 1
render_top_metrics(placeholder=top_ph, db_path=DB_PATH)
""",
        encoding="utf-8",
    )

    at = AppTest.from_file(str(app_file)).run()
    assert not at.exception
    rendered_html = "\n".join(m.value for m in at.markdown)
    assert '<div class="metric-value">4</div>' in rendered_html
    assert '<div class="metric-value">3</div>' not in rendered_html
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 4


def test_upload_workflow_kpi_sync_dedup_and_log_new_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import io
    import sqlite3
    from streamlit.testing.v1 import AppTest

    import config
    from db.migrations import init_db
    from db.repositories import insert_detection

    db_path = tmp_path / "workflow_kpi.db"
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir(parents=True, exist_ok=True)
    init_db(db_path)
    for i in range(3):
        insert_detection(
            timestamp=f"2026-12-15 10:26:0{i}",
            confidence=0.859,
            severity="HIGH",
            severity_score=74.3,
            bbox_area=568306.6,
            bbox_area_ratio=0.3614,
            x1=100.7,
            y1=305.0,
            x2=1186.4,
            y2=828.4,
            source="upload",
            db_path=db_path,
        )

    buf = io.BytesIO()
    Image.new("RGB", (200, 200), color="gray").save(buf, format="PNG")
    img_bytes = buf.getvalue()

    class FakeUpload(io.BytesIO):
        name = "test_pothole.png"

    infer_calls = {"count": 0}

    def fake_run_detection(image, model, conf_threshold, imgsz=640, augment=False):
        infer_calls["count"] += 1
        det = {
            "label": "pothole",
            "confidence": 0.859,
            "box": (20.0, 20.0, 140.0, 140.0),
            "severity": "HIGH",
            "severity_score": 74.3,
            "risk_category": "High Structural Hazard",
            "repair_priority": "P2 - Urgent Repair",
            "bbox_area": 14400.0,
            "bbox_area_ratio": 0.36,
            "explanation": "synthetic unit test detection",
        }
        return image.copy(), ([det] if conf_threshold <= 0.859 else [])

    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.setattr(config, "SNAPSHOT_DIR", snap_dir)
    monkeypatch.setattr("streamlit.file_uploader", lambda *a, **kw: FakeUpload(img_bytes))
    monkeypatch.setattr("ui.tabs.load_model", lambda: object())
    monkeypatch.setattr("ui.tabs.load_secondary_model", lambda: None)
    monkeypatch.setattr("ui.tabs.run_detection", fake_run_detection)

    app_file = tmp_path / "workflow_harness.py"
    app_file.write_text(
        """
import streamlit as st
from ui.tabs import render_top_metrics, render_live_detection_tab

st.session_state["username"] = "madhuri"
conf = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.20, 0.05, key="conf_slider")

top_ph = st.empty()
def _refresh():
    render_top_metrics(placeholder=top_ph)

_refresh()
render_live_detection_tab(conf, on_metrics_changed=_refresh)
""",
        encoding="utf-8",
    )

    def _count_rows() -> int:
        with sqlite3.connect(db_path) as conn:
            return conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]

    # Pass 1: Initial upload -> inserts record #4, updates KPI to 4 in same run, 1 inference
    at = AppTest.from_file(str(app_file)).run()
    assert not at.exception
    assert infer_calls["count"] == 1
    assert _count_rows() == 4
    assert '<div class="metric-value">4</div>' in "\n".join(m.value for m in at.markdown)
    assert any("Record ID(s): #4" in s.value for s in at.success)

    # Pass 2: Change confidence slider -> NO DB insert, KPI stays 4, deduplicated message shown
    at.sidebar.slider(key="conf_slider").set_value(0.30).run()
    assert not at.exception
    assert infer_calls["count"] == 2
    assert _count_rows() == 4
    assert '<div class="metric-value">4</div>' in "\n".join(m.value for m in at.markdown)
    assert any("no new record was inserted" in i.value for i in at.info)

    # Pass 3: Click Log New Inspection -> inserts #5, updates KPI to 5, avoids repeated inference!
    at.button(key="img_new_inspection_btn").click().run()
    assert not at.exception
    assert infer_calls["count"] == 2
    assert _count_rows() == 5
    assert '<div class="metric-value">5</div>' in "\n".join(m.value for m in at.markdown)
    assert any("Record ID(s): #5" in s.value for s in at.success)

    # Pass 4: Change confidence slider again -> runs 1 inference for new slider, NO DB insert, KPI stays 5
    at.sidebar.slider(key="conf_slider").set_value(0.25).run()
    assert not at.exception
    assert infer_calls["count"] == 3
    assert _count_rows() == 5
    assert '<div class="metric-value">5</div>' in "\n".join(m.value for m in at.markdown)
    assert any("no new record was inserted" in i.value for i in at.info)


