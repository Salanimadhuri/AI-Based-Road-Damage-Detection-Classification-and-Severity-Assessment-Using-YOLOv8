"""Populate clearly labeled [SIMULATED TEST] sample records for local demonstration.

Usage:
    python sample_data/seed_demo_data.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from db.migrations import init_db
from db.repositories import insert_detection, register_user
from services.complaints import submit_complaint, update_complaint_status
from services.detection import save_snapshot
from services.repairs import create_repair_record, update_repair_record


def _make_sample_pothole_image(path: Path) -> Image.Image:
    """Create a synthetic asphalt road image with dark pothole-like patches for testing."""
    img = Image.new("RGB", (640, 480), color=(92, 95, 102))
    draw = ImageDraw.Draw(img)
    # Road lane lines
    draw.rectangle([308, 20, 332, 160], fill=(225, 225, 210))
    draw.rectangle([308, 260, 332, 440], fill=(225, 225, 210))
    # Simulated road damage regions
    draw.ellipse([120, 250, 290, 370], fill=(38, 35, 34), outline=(65, 62, 60), width=5)
    draw.ellipse([145, 275, 260, 345], fill=(24, 22, 22))
    draw.ellipse([410, 170, 505, 235], fill=(44, 42, 40), outline=(68, 65, 63), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path), format="JPEG", quality=92)
    return img


def seed_demo_records(db_path: Path | str | None = None, snapshot_dir: Path | str | None = None) -> dict:
    """Insert clearly labeled [SIMULATED TEST] records into the database."""
    target_db = Path(db_path) if db_path is not None else config.DB_PATH
    target_snaps = Path(snapshot_dir) if snapshot_dir is not None else config.SNAPSHOT_DIR

    init_db(target_db)
    register_user(
        "citizen_demo",
        "citizen123",
        "Citizen Reporter",
        "Demo Citizen Reporter",
        email="citizen.demo@example.com",
        db_path=target_db,
    )

    sample_img_path = PROJECT_ROOT / "sample_data" / "sample_road_image.jpg"
    sample_img = _make_sample_pothole_image(sample_img_path)

    now = datetime.now()
    simulated_detections = [
        {
            "ts": (now - timedelta(days=4)).strftime("%Y-%m-%d %H:%M:%S"),
            "conf": 0.91,
            "sev": "CRITICAL",
            "score": 84.5,
            "area": 21400.0,
            "box": (120.0, 250.0, 290.0, 370.0),
            "lat": 12.975600,
            "lon": 77.606600,
            "addr": "[SIMULATED TEST] MG Road Corridor, Bengaluru",
            "source": "upload",
        },
        {
            "ts": (now - timedelta(days=3)).strftime("%Y-%m-%d %H:%M:%S"),
            "conf": 0.85,
            "sev": "HIGH",
            "score": 66.2,
            "area": 12800.0,
            "box": (140.0, 240.0, 280.0, 330.0),
            "lat": 12.975660,
            "lon": 77.606640,
            "addr": "[SIMULATED TEST] MG Road Corridor, Bengaluru",
            "source": "video",
        },
        {
            "ts": (now - timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"),
            "conf": 0.76,
            "sev": "MODERATE",
            "score": 45.8,
            "area": 6100.0,
            "box": (410.0, 170.0, 505.0, 235.0),
            "lat": 12.971800,
            "lon": 77.594800,
            "addr": "[SIMULATED TEST] Brigade Road Junction, Bengaluru",
            "source": "upload",
        },
        {
            "ts": (now - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"),
            "conf": 0.62,
            "sev": "LOW",
            "score": 26.4,
            "area": 2200.0,
            "box": (260.0, 110.0, 315.0, 150.0),
            "lat": 12.980200,
            "lon": 77.612100,
            "addr": "[SIMULATED TEST] Cubbon Park Perimeter Rd, Bengaluru",
            "source": "camera",
        },
    ]

    det_ids = []
    for item in simulated_detections:
        snap = None
        if item["sev"] in {"HIGH", "CRITICAL"}:
            snap = save_snapshot(sample_img, item["box"], snapshot_dir=target_snaps)
        did = insert_detection(
            timestamp=item["ts"],
            confidence=item["conf"],
            severity=item["sev"],
            severity_score=item["score"],
            risk_category="Simulated Test Hazard",
            repair_priority="P1 - Immediate" if item["sev"] == "CRITICAL" else "P2 - Urgent",
            severity_explanation=f"[SIMULATED TEST] Seeded demo observation ({item['sev']} {item['score']}/100).",
            bbox_area=item["area"],
            x1=item["box"][0],
            y1=item["box"][1],
            x2=item["box"][2],
            y2=item["box"][3],
            source=item["source"],
            snapshot_path=snap,
            latitude=item["lat"],
            longitude=item["lon"],
            address=item["addr"],
            is_simulated_location=1,
            created_by="admin",
            db_path=target_db,
        )
        det_ids.append(did)

    # Seed 2 sample citizen complaints (1 Verified/Assigned, 1 Resolved)
    c1 = submit_complaint(
        citizen_username="citizen_demo",
        title="[SIMULATED TEST] Deep crater near MG Road Metro",
        description="Wide pothole in the left traffic lane causing sudden braking.",
        original_image=sample_img,
        latitude=12.975600,
        longitude=77.606600,
        address="[SIMULATED TEST] MG Road Corridor, Bengaluru",
        is_simulated_location=1,
        also_log_detections=False,
        db_path=target_db,
        snapshot_dir=target_snaps,
    )
    update_complaint_status(
        c1["id"],
        new_status="Verified",
        admin_notes="Verified by municipal team (demo data).",
        db_path=target_db,
    )

    c2 = submit_complaint(
        citizen_username="citizen_demo",
        title="[SIMULATED TEST] Junction surface breakup",
        description="Damaged asphalt patch near crosswalk.",
        original_image=sample_img,
        latitude=12.971800,
        longitude=77.594800,
        address="[SIMULATED TEST] Brigade Road Junction, Bengaluru",
        is_simulated_location=1,
        also_log_detections=False,
        db_path=target_db,
        snapshot_dir=target_snaps,
    )
    update_complaint_status(
        c2["id"],
        new_status="Repair Assigned",
        assigned_inspector="inspector",
        admin_notes="Assigned to Field Inspector.",
        db_path=target_db,
    )

    rep = create_repair_record(
        severity="HIGH",
        pothole_count=2,
        detection_id=det_ids[1],
        assigned_inspector="inspector",
        start_date=(now - timedelta(days=2)).strftime("%Y-%m-%d"),
        notes="[SIMULATED TEST] Cold-mix emergency patch work order.",
        before_image=sample_img,
        db_path=target_db,
        snapshot_dir=target_snaps,
    )
    update_repair_record(
        rep["id"],
        repair_status="Verified",
        after_image=sample_img,
        verified_by="admin",
        notes="[SIMULATED TEST] Completed and verified.",
        db_path=target_db,
        snapshot_dir=target_snaps,
    )

    return {
        "detections_seeded": len(det_ids),
        "complaints_seeded": 2,
        "repairs_seeded": 1,
        "demo_citizen_login": "citizen_demo / citizen123",
    }


if __name__ == "__main__":
    summary = seed_demo_records()
    print("Seeded sample simulated test data:", summary)
