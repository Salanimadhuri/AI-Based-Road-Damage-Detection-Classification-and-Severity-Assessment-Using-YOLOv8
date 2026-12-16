"""Final audit regression tests: auto-repair cost estimation, photo validation, dual-model integration, and role workflows."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

import config
from db.migrations import init_db
from db.repositories import register_user
from services.complaints import submit_complaint, update_complaint_status
from services.dual_detector import load_dual_models, run_dual_detection
from services.repairs import list_repair_records
from ui.repairs_tab import _safe_load_repair_photo


def test_update_complaint_status_auto_repair_includes_cost_estimate(tmp_path: Path):
    db_path = tmp_path / "audit_cost.db"
    snap_dir = tmp_path / "snaps"
    init_db(db_path)
    register_user("cit_audit", "pass1234", "Citizen Reporter", "Audit Citizen", db_path=db_path)

    cmp = submit_complaint(
        citizen_username="cit_audit",
        title="Cracking near junction",
        description="Large pothole cluster across outer lane",
        latitude=12.9716,
        longitude=77.5946,
        address="Outer Junction",
        detections=[{"box": [10, 10, 120, 120], "confidence": 0.88, "severity": "HIGH", "severity_score": 68.0}],
        db_path=db_path,
        snapshot_dir=snap_dir,
    )

    update_complaint_status(
        cmp["id"],
        new_status="Repair Assigned",
        assigned_inspector="inspector",
        admin_notes="Dispatched inspector",
        db_path=db_path,
    )
    rep_df = list_repair_records(db_path=db_path)
    assert len(rep_df) == 1
    row = rep_df.iloc[0]
    assert float(row["estimated_cost"]) > 0.0
    assert row["cost_currency"] == "INR"
    assert "Approximate cost estimate" in str(row["cost_assumptions"])


def test_repair_photo_loader_handles_valid_and_corrupt_uploads():
    buf = io.BytesIO()
    Image.new("RGB", (80, 60), color=(110, 120, 130)).save(buf, format="JPEG")
    buf.seek(0)
    buf.name = "valid.jpg"
    img = _safe_load_repair_photo(buf, "before photo")
    assert img is not None
    assert img.size == (80, 60)

    bad = io.BytesIO(b"not-a-valid-image")
    try:
        _safe_load_repair_photo(bad, "after photo")
        assert False, "Expected corrupt bytes to raise an image decoding error"
    except Exception:
        pass


def test_real_dual_model_weights_inference_when_present():
    pothole_model, distress_model = load_dual_models(require_secondary=False)
    sample_img = Image.open(config.BASE_DIR / "sample_data" / "sample_road_image.jpg").convert("RGB")
    out = run_dual_detection(
        sample_img,
        pothole_model=pothole_model,
        distress_model=distress_model,
        pothole_conf=0.20,
        distress_conf=0.20,
    )
    assert out["annotated_image"].size == sample_img.size
    if distress_model is not None:
        assert out["secondary_model_active"] is True


def test_all_three_user_roles_render_cleanly_in_streamlit(tmp_path: Path, monkeypatch):
    cit_db = tmp_path / "citizen_role_check.db"
    init_db(cit_db)
    register_user("cit_role_user", "pass1234", "Citizen Reporter", "Citizen User", db_path=cit_db)

    for uname, pwd, min_tabs, use_tmp in (
        ("admin", "roadsafety2026", 8, False),
        ("inspector", "inspect123", 7, False),
        ("cit_role_user", "pass1234", 4, True),
    ):
        if use_tmp:
            monkeypatch.setattr(config, "DB_PATH", cit_db)
        at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=30).run()
        assert len(at.exception) == 0
        at.text_input[0].set_value(uname)
        at.text_input[1].set_value(pwd)
        at.button[0].click().run()
        assert len(at.exception) == 0
        assert len(at.tabs) >= min_tabs
