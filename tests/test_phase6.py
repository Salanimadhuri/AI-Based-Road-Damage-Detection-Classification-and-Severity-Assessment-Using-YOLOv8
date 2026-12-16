"""Phase 6 verification suite: Repair management, cost estimation, and smart notifications."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

import config
from db.connection import get_connection
from db.migrations import init_db
from db.repositories import register_user
from services.complaints import submit_complaint, update_complaint_status
from services.detection import log_detection
from services.notifications import (
    check_unresolved_high_priority_alerts,
    dispatch_notification,
    get_notification_settings,
    list_notifications,
    update_notification_settings,
)
from services.repairs import (
    create_repair_record,
    estimate_repair_cost,
    get_cost_settings,
    list_repair_records,
    update_cost_settings,
    update_repair_record,
)


def test_configurable_approximate_cost_estimation(tmp_path: Path):
    db_path = tmp_path / "cost.db"
    init_db(db_path)

    defaults = get_cost_settings(db_path=db_path)
    assert defaults["currency"] == "INR"

    update_cost_settings(
        currency="USD",
        base_mobilization=100.0,
        low_patch_cost=50.0,
        moderate_patch_cost=120.0,
        high_patch_cost=250.0,
        critical_patch_cost=500.0,
        contingency_pct=10.0,
        db_path=db_path,
    )

    est = estimate_repair_cost("HIGH", pothole_count=2, db_path=db_path)
    # (100 + 250 * 2) * 1.10 = 660.0
    assert est["currency"] == "USD"
    assert est["approximate_cost"] == 660.0
    assert "approximate" in est["assumptions"]["disclaimer"].lower()


def test_repair_lifecycle_before_after_photos_and_verification(tmp_path: Path):
    db_path = tmp_path / "repairs.db"
    snap_dir = tmp_path / "snaps"
    init_db(db_path)
    register_user("cit_r", "pass1234", "Citizen Reporter", "Citizen R", db_path=db_path)

    cmp = submit_complaint(
        citizen_username="cit_r",
        title="Pothole near market",
        description="Severe crater",
        latitude=12.9716,
        longitude=77.5946,
        address="Market Road",
        db_path=db_path,
        snapshot_dir=snap_dir,
    )

    before_img = Image.new("RGB", (200, 150), color=(90, 90, 90))
    after_img = Image.new("RGB", (200, 150), color=(140, 140, 140))

    created = create_repair_record(
        severity="CRITICAL",
        pothole_count=2,
        complaint_id=cmp["id"],
        assigned_inspector="inspector",
        start_date="2026-12-14",
        notes="Dispatching patching crew",
        before_image=before_img,
        db_path=db_path,
        snapshot_dir=snap_dir,
    )
    assert created["repair_status"] == "Assigned"
    assert Path(created["before_photo_path"]).exists()

    verified = update_repair_record(
        created["id"],
        repair_status="Verified",
        after_image=after_img,
        verified_by="admin",
        notes="Resurfaced and verified",
        db_path=db_path,
        snapshot_dir=snap_dir,
    )
    assert verified["repair_status"] == "Verified"
    assert verified["verified_by"] == "admin"
    assert Path(verified["after_photo_path"]).exists()

    history = list_repair_records(db_path=db_path)
    assert len(history) == 1


def test_smart_notifications_smtp_and_auto_triggers(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "notif.db"
    snap_dir = tmp_path / "snaps"
    init_db(db_path)
    register_user("cit_n", "pass1234", "Citizen Reporter", "Citizen N", email="cit@example.com", db_path=db_path)

    # 1. Critical pothole auto-notification (in-app fallback when SMTP unconfigured)
    img = Image.new("RGB", (640, 480), color=(80, 80, 80))
    det = {
        "label": "pothole",
        "confidence": 0.94,
        "box": [80.0, 200.0, 420.0, 440.0],
        "severity": "CRITICAL",
        "severity_score": 88.0,
        "risk_category": "Critical Safety Emergency",
        "repair_priority": "P1 - Immediate Dispatch (<24 hrs)",
        "bbox_area": 81600.0,
        "bbox_area_ratio": 0.265,
        "explanation": "critical test",
    }
    log_detection(det, img, source="upload", db_path=db_path, snapshot_dir=snap_dir)

    # 2. Complaint Verified & Repair Status change notifications
    cmp = submit_complaint(
        citizen_username="cit_n",
        title="Highway edge collapse",
        description="Dangerous edge drop",
        detections=[det],
        original_image=img,
        db_path=db_path,
        snapshot_dir=snap_dir,
    )
    update_complaint_status(cmp["id"], new_status="Verified", admin_notes="Confirmed", db_path=db_path)
    update_complaint_status(
        cmp["id"],
        new_status="Repair Assigned",
        assigned_inspector="inspector",
        db_path=db_path,
    )

    # 3. Unresolved High-Priority SLA check (backdate created_at beyond 48h)
    old_ts = (datetime.now() - timedelta(hours=72)).strftime("%Y-%m-%d %H:%M:%S")
    con = get_connection(db_path)
    con.execute("UPDATE citizen_complaints SET created_at = ? WHERE id = ?", (old_ts, cmp["id"]))
    con.commit()
    con.close()

    overdue = check_unresolved_high_priority_alerts(db_path=db_path, emit_notifications=True)
    assert len(overdue) == 1

    notifs = list_notifications(db_path=db_path)
    event_types = set(notifs["event_type"])
    assert "critical_pothole" in event_types
    assert "complaint_verified" in event_types
    assert "repair_status_change" in event_types
    assert "unresolved_high_priority_sla" in event_types

    # 4. Real SMTP send path (mocked smtplib.SMTP using env config)
    update_notification_settings(
        email_enabled=True,
        alert_recipient="ops@municipality.gov",
        notify_critical_pothole=True,
        notify_complaint_verified=True,
        notify_repair_status_change=True,
        notify_unresolved_high_priority=True,
        unresolved_sla_hours=48,
        db_path=db_path,
    )
    assert get_notification_settings(db_path=db_path)["email_enabled"] == 1

    monkeypatch.setattr(config, "SMTP_HOST", "smtp.example.com")
    monkeypatch.setattr(config, "SMTP_PORT", 587)
    monkeypatch.setattr(config, "SMTP_USER", "alerts@example.com")
    monkeypatch.setattr(config, "SMTP_PASSWORD", "env-test-secret")
    monkeypatch.setattr(config, "SMTP_USE_TLS", True)

    mock_smtp_instance = MagicMock()
    mock_smtp_cm = MagicMock()
    mock_smtp_cm.__enter__.return_value = mock_smtp_instance

    with patch("services.notifications.smtplib.SMTP", return_value=mock_smtp_cm):
        sent_res = dispatch_notification(
            event_type="critical_pothole",
            subject="SMTP Test",
            message="Testing SMTP dispatch",
            db_path=db_path,
        )
    assert sent_res["status"] == "sent"
    assert sent_res["channel"] == "email+in_app"
    assert mock_smtp_instance.send_message.called
