"""Phase 7 verification suite: Advanced analytics, PDF inspection reports & UI polish."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

import config
from db.migrations import init_db
from db.repositories import insert_detection, register_user
from services.analytics import (
    build_full_analytics_bundle,
    compute_complaint_resolution_stats,
    compute_location_damage_stats,
    compute_period_detection_trends,
    compute_repair_cost_analysis,
    compute_severity_distribution,
)
from services.complaints import submit_complaint, update_complaint_status
from services.detection import save_snapshot
from services.repairs import create_repair_record
from services.reports import generate_inspection_pdf_report


def test_period_trends_severity_location_complaint_and_cost_analytics(tmp_path: Path):
    db_path = tmp_path / "analytics.db"
    snap_dir = tmp_path / "snaps"
    init_db(db_path)
    register_user("cit_an", "pass1234", "Citizen Reporter", "Citizen AN", db_path=db_path)

    img = Image.new("RGB", (320, 240), color=(90, 90, 90))
    snap = save_snapshot(img, (20, 20, 140, 140), snapshot_dir=snap_dir)

    insert_detection(
        timestamp="2026-11-05 10:00:00",
        confidence=0.89,
        severity="CRITICAL",
        severity_score=84.0,
        bbox_area=14400.0,
        x1=20, y1=20, x2=140, y2=140,
        source="upload",
        snapshot_path=snap,
        latitude=12.9756,
        longitude=77.6066,
        address="MG Road",
        db_path=db_path,
    )
    insert_detection(
        timestamp="2026-12-10 11:00:00",
        confidence=0.72,
        severity="MODERATE",
        severity_score=44.0,
        bbox_area=4200.0,
        x1=30, y1=30, x2=90, y2=100,
        source="video",
        latitude=12.9800,
        longitude=77.6100,
        address="Brigade Road",
        db_path=db_path,
    )

    c1 = submit_complaint(
        citizen_username="cit_an",
        title="MG Road crater",
        description="Needs repair",
        address="MG Road",
        db_path=db_path,
        snapshot_dir=snap_dir,
    )
    update_complaint_status(c1["id"], new_status="Resolved", db_path=db_path)

    create_repair_record(
        severity="CRITICAL",
        pothole_count=1,
        complaint_id=c1["id"],
        assigned_inspector="inspector",
        db_path=db_path,
        snapshot_dir=snap_dir,
    )

    daily = build_full_analytics_bundle(granularity="Daily", db_path=db_path)
    weekly = compute_period_detection_trends(daily["detections_df"], granularity="Weekly")
    monthly = compute_period_detection_trends(daily["detections_df"], granularity="Monthly")

    assert len(daily["period_trends"]) == 2
    assert len(weekly) == 2
    assert len(monthly) == 2

    sev = compute_severity_distribution(daily["detections_df"])
    assert int(sev[sev["severity"] == "CRITICAL"]["count"].iloc[0]) == 1

    loc = compute_location_damage_stats(daily["detections_df"], daily["complaints_df"])
    assert "MG Road" in set(loc["location"])

    cmp_stats = compute_complaint_resolution_stats(daily["complaints_df"])
    assert cmp_stats["resolved"] == 1
    assert cmp_stats["resolution_rate_pct"] == 100.0

    rep_stats = compute_repair_cost_analysis(daily["repairs_df"])
    # 1 synced repair from Resolved complaint + 1 explicitly created repair work order = 2
    assert rep_stats["total_repairs"] == 2
    assert rep_stats["total_approx_cost"] > 0
    assert rep_stats["is_approximate"] is True


def test_pdf_inspection_report_generation_with_snapshots(tmp_path: Path):
    db_path = tmp_path / "pdf_rep.db"
    snap_dir = tmp_path / "pdf_snaps"
    init_db(db_path)

    img = Image.new("RGB", (320, 240), color=(70, 70, 70))
    snap = save_snapshot(img, (20, 20, 200, 180), snapshot_dir=snap_dir)

    insert_detection(
        timestamp="2026-12-14 15:00:00",
        confidence=0.92,
        severity="CRITICAL",
        severity_score=87.5,
        bbox_area=28800.0,
        x1=20, y1=20, x2=200, y2=180,
        source="upload",
        snapshot_path=snap,
        latitude=12.9756,
        longitude=77.6066,
        address="MG Road — ₹Zone² Test",
        db_path=db_path,
    )

    pdf_bytes = generate_inspection_pdf_report(
        generated_by="admin",
        granularity="Monthly",
        include_snapshots=True,
        db_path=db_path,
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2500


def test_analytics_tab_renders_in_streamlit(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    test_db = tmp_path / "ui_analytics.db"
    monkeypatch.setattr(config, "DB_PATH", test_db)
    init_db(test_db)
    insert_detection(
        timestamp="2026-12-14 15:00:00",
        confidence=0.88,
        severity="HIGH",
        severity_score=66.0,
        bbox_area=9000.0,
        x1=10, y1=10, x2=100, y2=110,
        source="upload",
        address="Test Road",
        db_path=test_db,
    )

    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=20)
    at.run()
    at.text_input[0].input("admin").run()
    at.text_input[1].input("roadsafety2026").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("Advanced Analytics & Inspection Reports" in s.value for s in at.subheader)
