"""Phase 8 verification suite: Sample data, end-to-end demo seeding & full system check."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

import config
from db.repositories import authenticate_user, load_detections_df
from sample_data.seed_demo_data import seed_demo_records
from services.analytics import build_full_analytics_bundle
from services.geolocation import parse_video_gps_telemetry
from services.mapping import build_severity_map
from services.reports import generate_inspection_pdf_report


def test_sample_data_files_exist_and_parse():
    sample_dir = config.BASE_DIR / "sample_data"
    img_path = sample_dir / "sample_road_image.jpg"
    vid_path = sample_dir / "sample_survey_video.mp4"
    csv_path = sample_dir / "sample_video_gps_telemetry.csv"

    assert img_path.exists()
    assert vid_path.exists()
    assert csv_path.exists()

    with Image.open(img_path) as im:
        assert im.size == (640, 480)

    pts = parse_video_gps_telemetry(csv_path.read_bytes(), csv_path.name)
    assert len(pts) == 5


def test_seed_demo_records_and_end_to_end_pipeline(tmp_path: Path):
    db_path = tmp_path / "seeded.db"
    snap_dir = tmp_path / "seeded_snaps"

    res = seed_demo_records(db_path=db_path, snapshot_dir=snap_dir)
    assert res["detections_seeded"] == 4
    assert res["complaints_seeded"] == 2
    assert res["repairs_seeded"] == 1

    # Demo citizen account works
    assert authenticate_user("citizen_demo", "citizen123", db_path=db_path) is not None

    # All seeded records are explicitly labeled simulated
    det_df = load_detections_df(db_path=db_path)
    assert len(det_df) == 4
    assert all(det_df["is_simulated_location"] == 1)
    assert all(det_df["address"].str.contains("SIMULATED TEST"))

    # Map, analytics, ML risk & PDF all succeed end-to-end
    fmap = build_severity_map(det_df)
    assert "SIMULATED TEST LOCATION" in fmap.get_root().render()

    bundle = build_full_analytics_bundle(granularity="Daily", db_path=db_path)
    assert len(bundle["risk_df"]) >= 1
    assert bundle["repair_cost_stats"]["total_repairs"] >= 1

    pdf_bytes = generate_inspection_pdf_report(
        generated_by="admin", granularity="Daily", db_path=db_path
    )
    assert pdf_bytes.startswith(b"%PDF-")


def test_best_pt_sha256_unchanged():
    digest = hashlib.sha256(config.MODEL_PATH.read_bytes()).hexdigest().upper()
    assert digest == "AF2AC6CE7BFEC72E71643659AC946CAF80CED84869E526A60135C457ABFBB200"


def test_rgb_pil_detection_matches_filepath_and_zero_box_verdict_is_honest(tmp_path: Path, monkeypatch):
    from services.detection import (
        get_safety_verdict,
        load_yolo_model,
        log_detections_for_frame,
        probe_low_confidence_candidates,
        run_detection,
    )
    from db.migrations import init_db

    model = load_yolo_model(config.MODEL_PATH)
    sample_img = Image.open(config.BASE_DIR / "sample_data" / "sample_road_image.jpg")

    # Previously failed at conf=0.25 due to RGB->BGR channel swap (confidence dropped to 0.187)
    _, dets = run_detection(sample_img, model, conf_threshold=0.25)
    assert len(dets) >= 1
    assert dets[0]["confidence"] >= 0.40

    # Zero-box verdict must never falsely certify road as Safe
    verdict_empty = get_safety_verdict([])
    assert verdict_empty["level"] != "Safe"
    assert verdict_empty["color"] == "warning"

    # Low-confidence probe catches borderline detections when primary threshold is high
    low_cands = probe_low_confidence_candidates(sample_img, model, active_conf_threshold=0.60)
    assert len(low_cands) >= 1
    verdict_review = get_safety_verdict([], low_conf_candidates=low_cands)
    assert "Needs Review" in verdict_review["level"]

    # Logging respects passed min_log_conf (e.g., 0.20)
    db_path = tmp_path / "log_thresh.db"
    init_db(db_path)
    ids = log_detections_for_frame(
        [{"label": "pothole", "confidence": 0.30, "box": [10.0, 10.0, 100.0, 100.0]}],
        sample_img,
        source="upload",
        min_log_conf=0.20,
        db_path=db_path,
    )
    assert len(ids) == 1

    # Empty DB must show Unassessed instead of 100 Clean Road Score
    from streamlit.testing.v1 import AppTest

    empty_db = tmp_path / "empty_ui.db"
    monkeypatch.setattr(config, "DB_PATH", empty_db)
    init_db(empty_db)
    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=20)
    at.run()
    at.text_input[0].input("admin").run()
    at.text_input[1].input("roadsafety2026").run()
    at.button[0].click().run()
    assert not at.exception
    html_text = " ".join(m.value for m in at.markdown)
    assert "Unassessed" in html_text
