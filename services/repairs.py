"""Road repair management, configurable approximate cost estimation & verification."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

import config
from db.connection import get_connection
from services.detection import build_unique_snapshot_filename
from services.notifications import dispatch_notification
from services.severity import normalize_severity_label

REPAIR_STATUSES: list[str] = [
    "Reported",
    "Pending",
    "Verified",
    "Assigned",
    "In Progress",
    "Completed",
    "Rejected",
]

REPAIR_PRIORITIES: list[str] = [
    "P1 - Immediate",
    "P2 - Urgent",
    "P3 - Scheduled",
    "P4 - Routine",
]


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_cost_settings(db_path: Path | str | None = None) -> dict[str, Any]:
    """Load configurable repair cost estimation assumptions."""
    con = get_connection(db_path)
    try:
        row = con.execute("SELECT * FROM repair_cost_settings WHERE id = 1").fetchone()
        if row:
            return dict(row)
        return {
            "id": 1,
            "currency": "INR",
            "base_mobilization": 1500.0,
            "low_patch_cost": 2000.0,
            "moderate_patch_cost": 4500.0,
            "high_patch_cost": 9000.0,
            "critical_patch_cost": 16000.0,
            "contingency_pct": 15.0,
        }
    finally:
        con.close()


def update_cost_settings(
    *,
    currency: str,
    base_mobilization: float,
    low_patch_cost: float,
    moderate_patch_cost: float,
    high_patch_cost: float,
    critical_patch_cost: float,
    contingency_pct: float,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Persist configurable repair cost estimation assumptions."""
    con = get_connection(db_path)
    try:
        con.execute(
            """
            UPDATE repair_cost_settings
            SET currency = ?, base_mobilization = ?, low_patch_cost = ?,
                moderate_patch_cost = ?, high_patch_cost = ?, critical_patch_cost = ?,
                contingency_pct = ?, updated_at = ?
            WHERE id = 1
            """,
            (
                currency.strip().upper() or "INR",
                max(0.0, float(base_mobilization)),
                max(0.0, float(low_patch_cost)),
                max(0.0, float(moderate_patch_cost)),
                max(0.0, float(high_patch_cost)),
                max(0.0, float(critical_patch_cost)),
                max(0.0, float(contingency_pct)),
                _now_iso(),
            ),
        )
        con.commit()
    finally:
        con.close()
    return get_cost_settings(db_path=db_path)


def estimate_repair_cost(
    severity: str,
    pothole_count: int = 1,
    settings: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Compute an approximate repair cost estimate using configurable unit assumptions.
    Always explicitly labeled as approximate.
    """
    cfg = settings or get_cost_settings(db_path=db_path)
    norm_sev = normalize_severity_label(severity)
    unit_map = {
        "LOW": float(cfg["low_patch_cost"]),
        "MODERATE": float(cfg["moderate_patch_cost"]),
        "HIGH": float(cfg["high_patch_cost"]),
        "CRITICAL": float(cfg["critical_patch_cost"]),
    }
    count = max(1, int(pothole_count))
    unit_cost = unit_map[norm_sev]
    mobilization = float(cfg["base_mobilization"])
    contingency_pct = float(cfg["contingency_pct"])

    subtotal = mobilization + (unit_cost * count)
    contingency = subtotal * (contingency_pct / 100.0)
    approx_total = round(subtotal + contingency, 2)

    priority_map = {
        "CRITICAL": "P1 - Immediate",
        "HIGH": "P2 - Urgent",
        "MODERATE": "P3 - Scheduled",
        "LOW": "P4 - Routine",
    }

    assumptions = {
        "disclaimer": "Approximate cost estimate based on configurable municipal assumptions; actual contractor quote required.",
        "currency": cfg["currency"],
        "severity": norm_sev,
        "pothole_count": count,
        "base_mobilization": mobilization,
        "unit_patch_cost": unit_cost,
        "contingency_pct": contingency_pct,
    }

    return {
        "approximate_cost": approx_total,
        "currency": cfg["currency"],
        "recommended_priority": priority_map[norm_sev],
        "assumptions": assumptions,
        "assumptions_json": json.dumps(assumptions),
    }


def save_repair_photo(
    image: Image.Image,
    kind: str,
    snapshot_dir: Path | str | None = None,
) -> str:
    """Save a before or after repair photograph."""
    base_dir = Path(snapshot_dir) if snapshot_dir is not None else config.SNAPSHOT_DIR
    repair_dir = base_dir / "repairs"
    repair_dir.mkdir(parents=True, exist_ok=True)
    path = repair_dir / build_unique_snapshot_filename(prefix=f"repair_{kind}")
    image.convert("RGB").save(str(path), format="JPEG", quality=90)
    return str(path)


def create_repair_record(
    *,
    severity: str,
    pothole_count: int = 1,
    complaint_id: int | None = None,
    detection_id: int | None = None,
    location_id: int | None = None,
    assigned_inspector: str = "",
    start_date: str = "",
    notes: str = "",
    before_image: Image.Image | None = None,
    custom_cost: float | None = None,
    db_path: Path | str | None = None,
    snapshot_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Create a repair assignment with approximate cost estimate."""
    est = estimate_repair_cost(severity, pothole_count=pothole_count, db_path=db_path)
    approx_cost = float(custom_cost) if custom_cost is not None else est["approximate_cost"]
    before_path = (
        save_repair_photo(before_image, "before", snapshot_dir=snapshot_dir)
        if before_image is not None
        else ""
    )

    status = "Assigned" if assigned_inspector.strip() else "Pending"
    now_str = _now_iso()

    con = get_connection(db_path)
    try:
        cur = con.execute(
            """
            INSERT INTO repair_records (
                complaint_id, detection_id, location_id, assigned_inspector,
                repair_priority, estimated_cost, cost_currency, cost_assumptions,
                repair_status, start_date, before_photo_path, notes,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                complaint_id,
                detection_id,
                location_id,
                assigned_inspector.strip().lower(),
                est["recommended_priority"],
                round(approx_cost, 2),
                est["currency"],
                est["assumptions_json"],
                status,
                start_date,
                before_path,
                notes.strip(),
                now_str,
                now_str,
            ),
        )
        repair_id = int(cur.lastrowid)
        if complaint_id is not None and assigned_inspector.strip():
            con.execute(
                """
                UPDATE citizen_complaints
                SET status = 'Repair Assigned', assigned_inspector = ?, updated_at = ?
                WHERE id = ? AND status IN ('Submitted', 'Under Review', 'Verified')
                """,
                (assigned_inspector.strip().lower(), now_str, int(complaint_id)),
            )
        con.commit()
    finally:
        con.close()

    if assigned_inspector.strip():
        dispatch_notification(
            event_type="repair_status_change",
            subject=f"[Repair #{repair_id} Assigned] Inspector {assigned_inspector}",
            message=(
                f"Repair #{repair_id} ({est['recommended_priority']}) assigned to '{assigned_inspector}'. "
                f"Approximate cost estimate: {est['currency']} {approx_cost:,.2f}."
            ),
            recipient_username=assigned_inspector,
            related_entity_type="repair_record",
            related_entity_id=repair_id,
            db_path=db_path,
        )

    return get_repair_record(repair_id, db_path=db_path)


def get_repair_record(repair_id: int, db_path: Path | str | None = None) -> dict | None:
    """Fetch a single repair record."""
    con = get_connection(db_path)
    try:
        row = con.execute("SELECT * FROM repair_records WHERE id = ?", (int(repair_id),)).fetchone()
        return dict(row) if row else None
    finally:
        con.close()


def update_repair_record(
    repair_id: int,
    *,
    repair_status: str,
    assigned_inspector: str | None = None,
    repair_priority: str | None = None,
    start_date: str | None = None,
    completion_date: str | None = None,
    estimated_cost: float | None = None,
    before_image: Image.Image | None = None,
    after_image: Image.Image | None = None,
    verified_by: str | None = None,
    notes: str | None = None,
    db_path: Path | str | None = None,
    snapshot_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Update repair workflow, attach before/after photos, and handle verification."""
    if repair_status not in REPAIR_STATUSES:
        raise ValueError(f"Invalid repair status: {repair_status}")

    existing = get_repair_record(repair_id, db_path=db_path)
    if existing is None:
        raise ValueError(f"Repair record #{repair_id} not found.")

    now_str = _now_iso()
    before_path = existing["before_photo_path"]
    if before_image is not None:
        before_path = save_repair_photo(before_image, "before", snapshot_dir=snapshot_dir)

    after_path = existing["after_photo_path"]
    if after_image is not None:
        after_path = save_repair_photo(after_image, "after", snapshot_dir=snapshot_dir)

    if repair_status == "Verified" and not verified_by:
        raise ValueError("Verifier username is required to mark a repair as Verified.")

    ver_by = verified_by if repair_status == "Verified" else existing["verified_by"]
    ver_at = now_str if repair_status == "Verified" else existing["verified_at"]

    insp_val = (
        assigned_inspector.strip().lower()
        if assigned_inspector is not None
        else existing["assigned_inspector"]
    )
    prio_val = repair_priority or existing["repair_priority"]
    s_date = start_date if start_date is not None else existing["start_date"]
    c_date = completion_date if completion_date is not None else existing["completion_date"]
    if repair_status in {"Completed", "Verified"} and not c_date:
        c_date = now_str[:10]
    cost_val = float(estimated_cost) if estimated_cost is not None else float(existing["estimated_cost"])
    notes_val = notes if notes is not None else existing["notes"]

    con = get_connection(db_path)
    try:
        con.execute(
            """
            UPDATE repair_records
            SET assigned_inspector = ?, repair_priority = ?, estimated_cost = ?,
                repair_status = ?, start_date = ?, completion_date = ?,
                before_photo_path = ?, after_photo_path = ?,
                verified_by = ?, verified_at = ?, notes = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                insp_val,
                prio_val,
                round(cost_val, 2),
                repair_status,
                s_date,
                c_date,
                before_path,
                after_path,
                ver_by,
                ver_at,
                notes_val,
                now_str,
                int(repair_id),
            ),
        )

        # Sync complaint / detection status cleanly
        if existing["complaint_id"] is not None:
            comp_status_map = {
                "Assigned": "Repair Assigned",
                "In Progress": "In Progress",
                "Completed": "Resolved",
                "Verified": "Resolved",
                "Rejected": "Rejected",
            }
            if repair_status in comp_status_map:
                con.execute(
                    "UPDATE citizen_complaints SET status = ?, updated_at = ? WHERE id = ?",
                    (comp_status_map[repair_status], now_str, existing["complaint_id"]),
                )
        if existing["detection_id"] is not None and repair_status in {"Completed", "Verified"}:
            con.execute(
                "UPDATE detections SET status = 'Resolved' WHERE id = ?",
                (existing["detection_id"],),
            )
        con.commit()
    finally:
        con.close()

    if repair_status != existing["repair_status"]:
        dispatch_notification(
            event_type="repair_status_change",
            subject=f"[Repair #{repair_id}] Status updated to {repair_status}",
            message=f"Repair #{repair_id} changed from '{existing['repair_status']}' to '{repair_status}'.",
            recipient_username=insp_val or "admin",
            related_entity_type="repair_record",
            related_entity_id=repair_id,
            db_path=db_path,
        )

    return get_repair_record(repair_id, db_path=db_path)


def list_repair_records(
    *,
    status_filter: list[str] | None = None,
    inspector: str | None = None,
    db_path: Path | str | None = None,
) -> pd.DataFrame:
    """Load repair records and maintenance history."""
    con = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT r.*, c.complaint_code, c.title AS complaint_title, c.address AS complaint_address
            FROM repair_records r
            LEFT JOIN citizen_complaints c ON c.id = r.complaint_id
            ORDER BY r.id DESC
            """,
            con,
        )
    finally:
        con.close()

    if df.empty:
        return df
    if status_filter is not None:
        df = df[df["repair_status"].isin(status_filter)]
    if inspector:
        df = df[df["assigned_inspector"] == inspector.strip().lower()]
    return df.reset_index(drop=True)
