"""Phase 5 verification suite: Citizen Complaint Portal, Admin Dashboard, and role-based UI."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

import config
from db.connection import get_connection
from db.migrations import init_db
from db.repositories import register_user
from services.complaints import (
    COMPLAINT_STATUSES,
    get_admin_dashboard_summary,
    get_complaint,
    list_complaints,
    list_inspectors,
    submit_complaint,
    update_complaint_status,
)


def test_citizen_complaint_submission_and_history(tmp_path: Path):
    db_path = tmp_path / "cmp.db"
    snap_dir = tmp_path / "snaps"
    init_db(db_path)

    ok, _ = register_user("citizen1", "pass1234", "Citizen Reporter", "Citizen One", db_path=db_path)
    assert ok

    raw_img = Image.new("RGB", (320, 240), color=(90, 90, 90))
    ann_img = Image.new("RGB", (320, 240), color=(100, 90, 90))
    dets = [
        {
            "label": "pothole",
            "confidence": 0.91,
            "box": [40.0, 80.0, 220.0, 200.0],
            "severity": "CRITICAL",
            "severity_score": 82.0,
            "risk_category": "Critical Safety Emergency",
            "repair_priority": "P1 - Immediate Dispatch (<24 hrs)",
            "bbox_area": 21600.0,
            "bbox_area_ratio": 0.281,
            "explanation": "test critical",
        }
    ]

    created = submit_complaint(
        citizen_username="citizen1",
        title="Large crater near bus stop",
        description="Deep pothole causing sudden braking in left lane.",
        original_image=raw_img,
        annotated_image=ann_img,
        detections=dets,
        latitude=12.9756,
        longitude=77.6066,
        address="MG Road Bus Stop",
        is_simulated_location=0,
        also_log_detections=True,
        db_path=db_path,
        snapshot_dir=snap_dir,
    )

    assert created["complaint_code"].startswith("CMP-")
    assert created["status"] == "Submitted"
    assert created["severity_level"] == "CRITICAL"

    hist = list_complaints(citizen_username="citizen1", db_path=db_path)
    assert len(hist) == 1
    assert Path(hist.iloc[0]["photo_path"]).exists()
    assert Path(hist.iloc[0]["annotated_photo_path"]).exists()

    # Empty title should fail validation
    with pytest.raises(ValueError):
        submit_complaint(
            citizen_username="citizen1",
            title="   ",
            description="desc",
            db_path=db_path,
        )


def test_admin_complaint_lifecycle_inspector_assignment_and_summary(tmp_path: Path):
    db_path = tmp_path / "admin.db"
    snap_dir = tmp_path / "snaps"
    init_db(db_path)
    register_user("citizen_a", "pass1234", "Citizen Reporter", "Alice", db_path=db_path)

    inspectors = list_inspectors(db_path=db_path)
    assert any(i["username"] == "inspector" for i in inspectors)

    img = Image.new("RGB", (320, 240), color=(75, 75, 75))
    c1 = submit_complaint(
        citizen_username="citizen_a",
        title="Damaged junction",
        description="Multiple potholes at intersection",
        original_image=img,
        detections=[
            {
                "label": "pothole",
                "confidence": 0.85,
                "box": [60.0, 100.0, 180.0, 190.0],
                "severity": "HIGH",
                "severity_score": 66.0,
                "risk_category": "High Structural Hazard",
                "repair_priority": "P2",
                "bbox_area": 10800.0,
                "bbox_area_ratio": 0.14,
                "explanation": "test high",
            }
        ],
        latitude=12.9716,
        longitude=77.5946,
        address="Brigade Road Junction",
        db_path=db_path,
        snapshot_dir=snap_dir,
    )
    c2 = submit_complaint(
        citizen_username="citizen_a",
        title="False alarm",
        description="Shadow on dry asphalt",
        latitude=12.9720,
        longitude=77.5950,
        address="Church Street",
        db_path=db_path,
    )

    # Walk complaint 1 through statuses and inspector assignment
    for st_name in ["Under Review", "Verified", "Repair Assigned", "In Progress", "Resolved"]:
        updated = update_complaint_status(
            c1["id"],
            new_status=st_name,
            admin_notes=f"Transitioned to {st_name}",
            assigned_inspector="inspector" if st_name in {"Repair Assigned", "In Progress", "Resolved"} else "",
            db_path=db_path,
        )
        assert updated["status"] == st_name

    # Reject complaint 2
    update_complaint_status(c2["id"], new_status="Rejected", admin_notes="Duplicate/no hazard", db_path=db_path)

    with pytest.raises(ValueError):
        update_complaint_status(c2["id"], new_status="InvalidStatus", db_path=db_path)

    # Verify repair_records synced
    con = get_connection(db_path)
    rep = con.execute("SELECT * FROM repair_records WHERE complaint_id = ?", (c1["id"],)).fetchone()
    con.close()
    assert rep is not None
    assert rep["assigned_inspector"] == "inspector"
    assert rep["repair_status"] == "Completed"

    summary = get_admin_dashboard_summary(db_path=db_path)
    assert summary["total_complaints"] == 2
    assert summary["resolved_complaints"] == 1
    assert summary["rejected_complaints"] == 1
    assert summary["pending_complaints"] == 0
    assert summary["total_potholes"] == 1
    assert summary["high_critical_potholes"] == 1
    assert not summary["location_reports"].empty
    assert len(COMPLAINT_STATUSES) == 7
    assert get_complaint(c1["id"], db_path=db_path)["status"] == "Resolved"


def test_role_based_streamlit_views(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    test_db = tmp_path / "rbac_ui.db"
    monkeypatch.setattr(config, "DB_PATH", test_db)
    init_db(test_db)
    register_user("cit_user", "citpass123", "Citizen Reporter", "Citizen Tester", db_path=test_db)

    # Admin login view
    at_admin = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=20)
    at_admin.run()
    at_admin.text_input[0].input("admin").run()
    at_admin.text_input[1].input("roadsafety2026").run()
    at_admin.button[0].click().run()
    assert not at_admin.exception
    assert any("Municipal Road Safety Operations Dashboard" in s.value for s in at_admin.subheader)

    # Citizen login view (should see Citizen Portal, NOT Admin Dashboard)
    at_cit = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=20)
    at_cit.run()
    at_cit.text_input[0].input("cit_user").run()
    at_cit.text_input[1].input("citpass123").run()
    at_cit.button[0].click().run()
    assert not at_cit.exception
    assert any("Citizen Road Hazard Complaint Portal" in s.value for s in at_cit.subheader)
    assert not any("Municipal Road Safety Operations Dashboard" in s.value for s in at_cit.subheader)
