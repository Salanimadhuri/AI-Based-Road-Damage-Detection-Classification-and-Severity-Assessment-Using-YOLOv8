"""Comprehensive regression checks for the Master Project Completion refinements."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import config
from db.migrations import init_db
from db.repositories import insert_detection, register_user
from services.complaints import (
    get_admin_dashboard_summary,
    submit_complaint,
    update_complaint_status,
)
from services.detection import validate_upload_size
from services.geolocation import assess_video_telemetry_sync, parse_video_gps_telemetry
from services.inspector_ai import ai_respond, build_log_context
from services.mapping import build_severity_map
from services.repairs import REPAIR_STATUSES, get_repair_record
from services.risk_model import (
    PROTOTYPE_DISCLAIMER,
    predict_road_risk,
    validate_and_prepare_risk_features,
)
from services.severity import assess_pothole_severity, compute_road_condition_score


def test_upload_size_validation():
    with pytest.raises(ValueError, match="empty"):
        validate_upload_size(b"", 25, label="image")
    with pytest.raises(ValueError, match="exceeds"):
        validate_upload_size(b"x" * (2 * 1024 * 1024 + 1), max_mb=2, label="image")
    validate_upload_size(b"ok-bytes", max_mb=25, label="image")


def test_severity_response_time_and_rci_deduplication():
    sev = assess_pothole_severity(
        box=[100, 260, 320, 420],
        frame_width=640,
        frame_height=480,
        confidence=0.88,
        frame_detection_count=1,
    )
    assert sev.response_time in {"Immediate (<24 hrs)", "48–72 hours"}

    dup_rows = [
        {
            "id": i,
            "source": "upload",
            "confidence": 0.859,
            "severity": "HIGH",
            "severity_score": 74.3,
            "bbox_area": 568306.6,
            "x1": 100.7,
            "y1": 305.0,
            "x2": 1186.4,
            "y2": 828.4,
            "address": "",
        }
        for i in range(1, 6)
    ] + [
        {
            "id": 6,
            "source": "upload",
            "confidence": 0.60,
            "severity": "LOW",
            "severity_score": 22.0,
            "bbox_area": 1800.0,
            "x1": 10.0,
            "y1": 10.0,
            "x2": 55.0,
            "y2": 50.0,
            "address": "Test Rd",
        }
    ]
    rci = compute_road_condition_score(pd.DataFrame(dup_rows))
    assert rci["verified_detection_count"] == 6
    assert rci["unique_inspection_count"] == 2
    assert rci["rci_category"] in {"Good", "Fair", "Poor", "Hazardous"}
    assert rci["severity_counts"] == {"LOW": 1, "MODERATE": 0, "HIGH": 0 + 5, "CRITICAL": 0}
    # Deduplicated score weighs 1 HIGH + 1 LOW equally rather than 5 HIGH + 1 LOW
    assert rci["dedup_condition_score"] > rci["condition_score"]


def test_hazard_map_never_plots_fabricated_offsets_for_unlocated_rows():
    df = pd.DataFrame(
        [
            {
                "id": 1,
                "timestamp": "2026-12-15 10:26:01",
                "confidence": 0.86,
                "severity": "HIGH",
                "severity_score": 74.3,
                "x1": 100.0,
                "y1": 200.0,
                "x2": 500.0,
                "y2": 450.0,
                "latitude": None,
                "longitude": None,
                "address": "",
                "source": "upload",
            }
        ]
    )
    fmap = build_severity_map(df)
    rendered = fmap.get_root().render()
    assert "Location unavailable" in rendered
    assert "Illustrative pixel offset" not in rendered


def test_sample_video_telemetry_sync_advisory():
    csv_path = config.BASE_DIR / "sample_data" / "sample_video_gps_telemetry.csv"
    pts = parse_video_gps_telemetry(csv_path.read_bytes(), csv_path.name)
    sync = assess_video_telemetry_sync(pts, fps=12.0, total_frames=24)
    assert sync["has_telemetry"] is True
    assert sync["sync_mode"] == "frame_index"
    assert sync["is_simulated_sample"] is True
    assert len(sync["warnings"]) >= 1


def test_risk_feature_validation_and_prototype_label():
    sanitized = validate_and_prepare_risk_features(
        {
            "pothole_count": -4,
            "avg_severity_score": 90.0,
            "max_severity_score": float("nan"),
            "damage_density": 250.0,
            "days_since_last_repair": -10,
        }
    )
    assert sanitized["pothole_count"] == 0
    assert sanitized["damage_density"] == 0.0
    assert sanitized["days_since_last_repair"] == 0

    pred = predict_road_risk(
        {
            "pothole_count": 5,
            "avg_severity_score": 68.0,
            "max_severity_score": 50.0,  # deliberately inverted -> clamped >= avg
            "damage_density": 18.0,
            "repeat_reports": 3,
            "hazard_concentration": 6.0,
            "historical_repairs": 1,
            "days_since_last_repair": 180,
        }
    )
    assert pred["validated_features"]["max_severity_score"] == 68.0
    assert "Top prototype model factors" in pred["feature_explanation"]
    assert "not validated for real-world" in PROTOTYPE_DISCLAIMER.lower()


def test_duplicate_complaint_guard_detection_link_and_ai_inspector(tmp_path: Path):
    db_path = tmp_path / "ops_master.db"
    init_db(db_path)
    register_user("cit_m", "pass1234", "Citizen Reporter", "Citizen M", db_path=db_path)

    det_id = insert_detection(
        timestamp="2026-12-15 11:00:00",
        confidence=0.89,
        severity="CRITICAL",
        severity_score=86.0,
        bbox_area=24000.0,
        x1=20,
        y1=80,
        x2=220,
        y2=200,
        source="upload",
        latitude=12.9756,
        longitude=77.6066,
        address="MG Road",
        db_path=db_path,
    )

    c1 = submit_complaint(
        citizen_username="cit_m",
        title="Broken asphalt patch",
        description="Large pothole in center lane",
        address="MG Road",
        latitude=12.9756,
        longitude=77.6066,
        db_path=db_path,
    )
    with pytest.raises(ValueError, match="Active duplicate complaint"):
        submit_complaint(
            citizen_username="cit_m",
            title="Broken asphalt patch",
            description="Large pothole in center lane",
            address="MG Road",
            db_path=db_path,
        )

    assert {"Reported", "Verified", "Assigned", "In Progress", "Completed", "Rejected"}.issubset(
        set(REPAIR_STATUSES)
    )
    update_complaint_status(
        c1["id"],
        new_status="Repair Assigned",
        assigned_inspector="inspector",
        linked_detection_id=det_id,
        db_path=db_path,
    )
    summary = get_admin_dashboard_summary(db_path=db_path)
    assert summary["verified_mapped_hazards"] == 1
    assert summary["repairs_in_progress"] == 1
    assert summary["unique_inspections"] == 1

    # Verify AI Inspector includes SQLite complaint, GPS, and repair state
    from db.repositories import load_detections_df

    df = load_detections_df(db_path=db_path)
    ctx = build_log_context(df, db_path=db_path)
    assert "GPS-tagged detections: 1/1" in ctx
    assert "Complaints: 1 unresolved" in ctx
    gps_resp = ai_respond("Show GPS locations and complaints", ctx, db_path=db_path)
    assert "Verified GPS Detections" in gps_resp
    assert "Pending Repairs" in gps_resp
    assert get_repair_record(1, db_path=db_path)["detection_id"] == det_id
