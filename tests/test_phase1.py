"""Phase 1 verification suite: migrations, auth hashing, detection, map, camera, analytics, and UI."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import config
from db.migrations import init_db
from db.repositories import (
    authenticate_user,
    clear_detections,
    get_user,
    insert_detection,
    load_detections_df,
    register_user,
)
from services.alerts import generate_alert_summary
from services.auth import hash_password, is_hashed_password, verify_password
from services.camera import read_camera_frame
from services.detection import (
    build_unique_snapshot_filename,
    get_safety_verdict,
    load_yolo_model,
    log_detections_for_frame,
    run_detection,
    save_snapshot,
)
from services.inspector_ai import ai_respond, build_log_context
from services.mapping import build_severity_map


def test_config_paths_and_best_pt_preserved():
    assert config.BASE_DIR.is_absolute()
    assert config.DB_PATH.is_absolute()
    assert config.MODEL_PATH.exists(), "best.pt must remain present in project root"
    assert config.MODEL_PATH.stat().st_size > 1_000_000


def test_password_hashing_and_verification():
    hashed = hash_password("roadsafety2026")
    assert is_hashed_password(hashed)
    assert hashed != "roadsafety2026"
    assert verify_password("roadsafety2026", hashed)
    assert not verify_password("wrongpass", hashed)


def test_legacy_database_migration_preserves_users_and_detections(tmp_path: Path):
    legacy_db = tmp_path / "legacy_detections.db"
    con = sqlite3.connect(str(legacy_db))
    con.execute(
        """
        CREATE TABLE users (
            username  TEXT PRIMARY KEY,
            password  TEXT NOT NULL,
            role      TEXT NOT NULL,
            full_name TEXT NOT NULL DEFAULT ''
        )
        """
    )
    con.execute(
        """
        CREATE TABLE detections (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp     TEXT    NOT NULL,
            confidence    REAL    NOT NULL,
            severity      TEXT    NOT NULL,
            bbox_area     REAL    NOT NULL,
            x1 REAL, y1 REAL, x2 REAL, y2 REAL,
            source        TEXT    NOT NULL,
            snapshot_path TEXT
        )
        """
    )
    # Insert legacy plaintext users (including modified admin password)
    con.execute(
        "INSERT INTO users (username, password, role, full_name) VALUES (?, ?, ?, ?)",
        ("admin", "custom_admin_pw", "Municipality Admin", "Custom Admin"),
    )
    con.execute(
        "INSERT INTO users (username, password, role, full_name) VALUES (?, ?, ?, ?)",
        ("legacy_citizen", "citizen123", "Citizen Reporter", "Legacy Citizen"),
    )
    # Insert legacy detection row
    con.execute(
        """
        INSERT INTO detections
            (timestamp, confidence, severity, bbox_area, x1, y1, x2, y2, source, snapshot_path)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("2026-01-10 10:15:00", 0.87, "High", 4200.0, 10.0, 20.0, 80.0, 80.0, "upload", None),
    )
    con.commit()
    con.close()

    applied = init_db(legacy_db)
    assert 1 in applied
    assert 2 in applied

    # Re-running migrations should be idempotent
    assert init_db(legacy_db) == []

    # Check passwords migrated to hashes and custom admin password preserved
    con = sqlite3.connect(str(legacy_db))
    rows = {r[0]: r[1] for r in con.execute("SELECT username, password FROM users").fetchall()}
    con.close()
    assert is_hashed_password(rows["admin"])
    assert is_hashed_password(rows["legacy_citizen"])
    assert is_hashed_password(rows["inspector"])

    assert authenticate_user("admin", "custom_admin_pw", db_path=legacy_db) is not None
    assert authenticate_user("admin", "roadsafety2026", db_path=legacy_db) is None
    assert authenticate_user("legacy_citizen", "citizen123", db_path=legacy_db) is not None
    assert authenticate_user("inspector", "inspect123", db_path=legacy_db) is not None

    # Check existing detection record preserved
    df = load_detections_df(db_path=legacy_db)
    assert len(df) == 1
    assert df.iloc[0]["timestamp"] == "2026-01-10 10:15:00"
    assert df.iloc[0]["severity"] == "High"


def test_user_registration_and_login(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)

    ok, msg = register_user(
        "jane_doe", "securepass1", "Citizen Reporter", "Jane Doe", email="jane@test.local", db_path=db_path
    )
    assert ok, msg
    dup_ok, _ = register_user("jane_doe", "securepass1", "Citizen Reporter", "Jane Doe", db_path=db_path)
    assert not dup_ok

    profile = get_user("jane_doe", db_path=db_path)
    assert profile is not None
    assert profile["role"] == "Citizen Reporter"
    assert authenticate_user("jane_doe", "securepass1", db_path=db_path) is not None
    assert authenticate_user("jane_doe", "badpass", db_path=db_path) is None


def test_snapshot_filenames_have_no_collisions(tmp_path: Path):
    img = Image.new("RGB", (320, 240), color=(90, 90, 90))
    names = {build_unique_snapshot_filename() for _ in range(25)}
    assert len(names) == 25

    saved_paths = set()
    for _ in range(10):
        path = save_snapshot(img, (20, 20, 120, 120), snapshot_dir=tmp_path)
        assert path is not None
        assert Path(path).exists()
        saved_paths.add(path)
    assert len(saved_paths) == 10


def test_yolov8_model_detection_and_logging(tmp_path: Path):
    db_path = tmp_path / "detect.db"
    snap_dir = tmp_path / "snaps"
    init_db(db_path)

    model = load_yolo_model(config.MODEL_PATH)
    img = Image.new("RGB", (640, 480), color=(110, 110, 110))
    annotated, detections = run_detection(img, model, conf_threshold=0.25)

    assert isinstance(annotated, Image.Image)
    assert isinstance(detections, list)

    # Also verify logging + verdict + analytics retrieval with explicit detection payload
    sample_dets = [
        {"label": "pothole", "confidence": 0.91, "box": [100.0, 120.0, 260.0, 240.0]},
        {"label": "pothole", "confidence": 0.55, "box": [300.0, 200.0, 360.0, 250.0]},
    ]
    verdict = get_safety_verdict(sample_dets)
    assert verdict["level"] == "Caution"

    inserted = log_detections_for_frame(
        sample_dets, img, source="upload", created_by="admin", db_path=db_path, snapshot_dir=snap_dir
    )
    assert len(inserted) == 2

    df = load_detections_df(db_path=db_path)
    assert len(df) == 2
    assert set(df["severity"]).issubset({"LOW", "MODERATE", "HIGH", "CRITICAL"})
    assert "HIGH" in set(df["severity"])
    assert df[df["severity"] == "HIGH"].iloc[0]["snapshot_path"] is not None

    clear_detections(db_path=db_path)
    assert load_detections_df(db_path=db_path).empty


def test_camera_frame_helper_handles_success_and_failure():
    fake_model = MagicMock()
    fake_result = MagicMock()
    fake_result.plot.return_value = np.zeros((120, 160, 3), dtype=np.uint8)
    fake_result.boxes = []
    fake_model.predict.return_value = [fake_result]

    fake_cam = MagicMock()
    fake_cam.read.return_value = (True, np.zeros((120, 160, 3), dtype=np.uint8))

    with patch("services.camera.get_camera", return_value=fake_cam):
        annotated, dets = read_camera_frame(0.25, fake_model)
        assert isinstance(annotated, Image.Image)
        assert dets == []

    fake_cam.read.return_value = (False, None)
    with patch("services.camera.get_camera", return_value=fake_cam):
        annotated, dets = read_camera_frame(0.25, fake_model)
        assert annotated is None
        assert dets == []


def test_map_alerts_and_ai_inspector(tmp_path: Path):
    db_path = tmp_path / "map_ai.db"
    init_db(db_path)
    insert_detection(
        timestamp="2026-12-14 14:00:00",
        confidence=0.88,
        severity="High",
        bbox_area=6400.0,
        x1=50.0,
        y1=60.0,
        x2=130.0,
        y2=140.0,
        source="upload",
        db_path=db_path,
    )
    df = load_detections_df(db_path=db_path)

    fmap = build_severity_map(df)
    html = fmap.get_root().render()
    assert "HIGH" in html.upper()

    alert_text = generate_alert_summary(df)
    assert "POTHOLE INCIDENT REPORT" in alert_text

    ctx = build_log_context(df)
    resp = ai_respond("What repairs are urgent?", ctx, db_path=db_path)
    assert "Immediate Repair Required" in resp

    csv_data = df.to_csv(index=False)
    assert "High" in csv_data


def test_streamlit_app_renders_login_and_dashboard(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    test_db = tmp_path / "ui_test.db"
    monkeypatch.setattr(config, "DB_PATH", test_db)
    init_db(test_db)

    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Sign in via session state / form
    at.text_input[0].input("admin").run()
    at.text_input[1].input("roadsafety2026").run()
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["authenticated"] is True
    assert at.session_state["username"] == "admin"
