"""Citizen complaint lifecycle, inspector assignment, and municipal admin aggregation service."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

import config
from db.connection import get_connection
from db.repositories import load_detections_df
from services.detection import build_unique_snapshot_filename, log_detections_for_frame
from services.risk_model import aggregate_road_segments_from_db
from services.severity import compute_road_condition_score, deduplicate_detection_records, normalize_severity_label

COMPLAINT_STATUSES: list[str] = [
    "Submitted",
    "Under Review",
    "Verified",
    "Repair Assigned",
    "In Progress",
    "Resolved",
    "Rejected",
]

PENDING_COMPLAINT_STATUSES: set[str] = {
    "Submitted",
    "Under Review",
    "Verified",
    "Repair Assigned",
    "In Progress",
}

STATUS_BADGE_COLORS: dict[str, str] = {
    "Submitted": "#60a5fa",
    "Under Review": "#a78bfa",
    "Verified": "#22d3ee",
    "Repair Assigned": "#facc15",
    "In Progress": "#f97316",
    "Resolved": "#22c55e",
    "Rejected": "#ef4444",
}


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _generate_complaint_code() -> str:
    date_part = datetime.now().strftime("%Y%m%d")
    rand_part = uuid.uuid4().hex[:6].upper()
    return f"CMP-{date_part}-{rand_part}"


def save_complaint_images(
    original_image: Image.Image,
    annotated_image: Image.Image | None = None,
    snapshot_dir: Path | str | None = None,
) -> tuple[str, str]:
    """Save citizen-uploaded photo and optional AI-annotated photo."""
    base_dir = Path(snapshot_dir) if snapshot_dir is not None else config.SNAPSHOT_DIR
    comp_dir = base_dir / "complaints"
    comp_dir.mkdir(parents=True, exist_ok=True)

    orig_path = comp_dir / build_unique_snapshot_filename(prefix="complaint_raw")
    original_image.convert("RGB").save(str(orig_path), format="JPEG", quality=90)

    ann_path_str = ""
    if annotated_image is not None:
        ann_path = comp_dir / build_unique_snapshot_filename(prefix="complaint_ai")
        annotated_image.convert("RGB").save(str(ann_path), format="JPEG", quality=90)
        ann_path_str = str(ann_path)

    return str(orig_path), ann_path_str


def submit_complaint(
    *,
    citizen_username: str,
    title: str,
    description: str,
    original_image: Image.Image | None = None,
    annotated_image: Image.Image | None = None,
    detections: list[dict] | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    address: str = "",
    is_simulated_location: int = 0,
    also_log_detections: bool = True,
    db_path: Path | str | None = None,
    snapshot_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Validate and store a citizen road-damage complaint in SQLite."""
    clean_title = title.strip()
    clean_desc = description.strip()
    if not clean_title:
        raise ValueError("Complaint title is required.")
    if not clean_desc:
        raise ValueError("Road damage description is required.")

    photo_path = ""
    annotated_photo_path = ""
    if original_image is not None:
        photo_path, annotated_photo_path = save_complaint_images(
            original_image,
            annotated_image=annotated_image,
            snapshot_dir=snapshot_dir,
        )

    dets = detections or []
    ai_count = len(dets)
    if dets:
        peak_det = max(dets, key=lambda d: float(d.get("severity_score", 0.0)))
        sev_level = normalize_severity_label(peak_det.get("severity", "MODERATE"))
        sev_score = float(peak_det.get("severity_score", 0.0))
    else:
        sev_level = "MODERATE"
        sev_score = 0.0

    code = _generate_complaint_code()
    now_str = _now_iso()

    con = get_connection(db_path)
    try:
        dup_row = con.execute(
            """
            SELECT complaint_code FROM citizen_complaints
            WHERE citizen_username = ?
              AND lower(trim(title)) = lower(?)
              AND lower(trim(description)) = lower(?)
              AND lower(trim(address)) = lower(?)
              AND status NOT IN ('Resolved', 'Rejected')
            LIMIT 1
            """,
            (
                citizen_username.strip().lower(),
                clean_title,
                clean_desc,
                address.strip(),
            ),
        ).fetchone()
        if dup_row is not None:
            raise ValueError(
                f"Active duplicate complaint already exists ({dup_row['complaint_code']}). "
                "Please track it in Complaint History instead of submitting twice."
            )
        cur = con.execute(
            """
            INSERT INTO citizen_complaints (
                complaint_code, citizen_username, title, description,
                photo_path, annotated_photo_path, latitude, longitude,
                address, is_simulated_location, ai_detected_count,
                severity_level, severity_score, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Submitted', ?, ?)
            """,
            (
                code,
                citizen_username.strip().lower(),
                clean_title,
                clean_desc,
                photo_path,
                annotated_photo_path,
                latitude,
                longitude,
                address.strip(),
                int(is_simulated_location),
                ai_count,
                sev_level,
                round(sev_score, 1),
                now_str,
                now_str,
            ),
        )
        complaint_id = int(cur.lastrowid)
        con.commit()
    finally:
        con.close()

    if also_log_detections and dets and original_image is not None:
        log_detections_for_frame(
            dets,
            original_image,
            source="citizen_portal",
            created_by=citizen_username.strip().lower(),
            save_annotated_frame_image=False,
            latitude=latitude,
            longitude=longitude,
            address=address,
            is_simulated_location=is_simulated_location,
            db_path=db_path,
            snapshot_dir=snapshot_dir,
        )

    return {
        "id": complaint_id,
        "complaint_code": code,
        "status": "Submitted",
        "severity_level": sev_level,
        "severity_score": round(sev_score, 1),
        "ai_detected_count": ai_count,
        "created_at": now_str,
    }


def list_complaints(
    *,
    citizen_username: str | None = None,
    assigned_inspector: str | None = None,
    status_filter: list[str] | None = None,
    search_query: str = "",
    db_path: Path | str | None = None,
) -> pd.DataFrame:
    """Query citizen complaints with optional citizen, inspector, status, and search filters."""
    con = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT id, complaint_code, citizen_username, title, description,
                   photo_path, annotated_photo_path, latitude, longitude,
                   address, is_simulated_location, ai_detected_count,
                   severity_level, severity_score, status,
                   assigned_inspector, admin_notes, created_at, updated_at
            FROM citizen_complaints
            ORDER BY id DESC
            """,
            con,
        )
    finally:
        con.close()

    if df.empty:
        return df

    if citizen_username:
        df = df[df["citizen_username"] == citizen_username.strip().lower()]
    if assigned_inspector:
        df = df[df["assigned_inspector"] == assigned_inspector.strip().lower()]
    if status_filter is not None:
        df = df[df["status"].isin(status_filter)]

    q = search_query.strip().lower()
    if q:
        mask = (
            df["complaint_code"].fillna("").str.lower().str.contains(q, regex=False)
            | df["title"].fillna("").str.lower().str.contains(q, regex=False)
            | df["address"].fillna("").str.lower().str.contains(q, regex=False)
            | df["citizen_username"].fillna("").str.lower().str.contains(q, regex=False)
        )
        df = df[mask]

    return df.reset_index(drop=True)


def get_complaint(complaint_id: int, db_path: Path | str | None = None) -> dict | None:
    """Fetch a single complaint record by ID."""
    con = get_connection(db_path)
    try:
        row = con.execute(
            "SELECT * FROM citizen_complaints WHERE id = ?",
            (int(complaint_id),),
        ).fetchone()
        return dict(row) if row else None
    finally:
        con.close()


def list_inspectors(db_path: Path | str | None = None) -> list[dict]:
    """Return active Field Inspectors for assignment dropdowns."""
    con = get_connection(db_path)
    try:
        rows = con.execute(
            """
            SELECT u.username, u.full_name, u.email,
                   COALESCE(i.badge_number, '') AS badge_number,
                   COALESCE(i.zone, 'Zone-1') AS zone,
                   COALESCE(i.availability_status, 'Available') AS availability_status
            FROM users u
            LEFT JOIN inspectors i ON i.username = u.username
            WHERE u.role = 'Field Inspector' AND u.is_active = 1
            ORDER BY u.username ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def update_complaint_status(
    complaint_id: int,
    *,
    new_status: str,
    admin_notes: str | None = None,
    assigned_inspector: str | None = None,
    linked_detection_id: int | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Update complaint status, inspector assignment, optional detection link, and sync repair."""
    if new_status not in COMPLAINT_STATUSES:
        raise ValueError(f"Invalid complaint status: {new_status}")

    con = get_connection(db_path)
    try:
        existing = con.execute(
            "SELECT * FROM citizen_complaints WHERE id = ?",
            (int(complaint_id),),
        ).fetchone()
        if not existing:
            raise ValueError(f"Complaint ID {complaint_id} not found.")

        now_str = _now_iso()
        inspector_val = (
            assigned_inspector.strip().lower()
            if assigned_inspector is not None
            else existing["assigned_inspector"]
        )
        notes_val = admin_notes if admin_notes is not None else existing["admin_notes"]

        effective_status = new_status
        if assigned_inspector and existing["status"] in {"Submitted", "Under Review", "Verified"} and new_status == existing["status"]:
            effective_status = "Repair Assigned"

        con.execute(
            """
            UPDATE citizen_complaints
            SET status = ?, assigned_inspector = ?, admin_notes = ?, updated_at = ?
            WHERE id = ?
            """,
            (effective_status, inspector_val, notes_val, now_str, int(complaint_id)),
        )

        # Sync or create linked repair record when assigned / in progress / resolved / detection linked
        if effective_status in {"Repair Assigned", "In Progress", "Resolved"} or inspector_val or linked_detection_id is not None:
            repair_row = con.execute(
                "SELECT id, detection_id FROM repair_records WHERE complaint_id = ?",
                (int(complaint_id),),
            ).fetchone()
            repair_status_map = {
                "Repair Assigned": "Assigned",
                "In Progress": "In Progress",
                "Resolved": "Completed",
            }
            rep_status = repair_status_map.get(effective_status, "Pending")
            sev = normalize_severity_label(existing["severity_level"])
            priority = (
                "P1 - Immediate"
                if sev == "CRITICAL"
                else "P2 - Urgent"
                if sev == "HIGH"
                else "P3 - Scheduled"
            )
            det_link = int(linked_detection_id) if linked_detection_id is not None else (
                repair_row["detection_id"] if repair_row is not None else None
            )
            if repair_row is None:
                from services.repairs import estimate_repair_cost

                p_cnt = max(1, int(existing["ai_detected_count"] or 1))
                cost_est = estimate_repair_cost(sev, pothole_count=p_cnt, db_path=db_path)
                con.execute(
                    """
                    INSERT INTO repair_records (
                        complaint_id, detection_id, assigned_inspector, repair_priority,
                        estimated_cost, cost_currency, cost_assumptions,
                        repair_status, start_date, completion_date, notes,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(complaint_id),
                        det_link,
                        inspector_val,
                        priority,
                        cost_est["approximate_cost"],
                        cost_est["currency"],
                        cost_est["assumptions_json"],
                        rep_status,
                        now_str[:10] if effective_status == "In Progress" else "",
                        now_str[:10] if effective_status == "Resolved" else "",
                        notes_val,
                        now_str,
                        now_str,
                    ),
                )
            else:
                con.execute(
                    """
                    UPDATE repair_records
                    SET detection_id = ?, assigned_inspector = ?, repair_status = ?, notes = ?, updated_at = ?,
                        completion_date = CASE WHEN ? = 'Completed' AND completion_date = '' THEN ? ELSE completion_date END
                    WHERE id = ?
                    """,
                    (
                        det_link,
                        inspector_val,
                        rep_status,
                        notes_val,
                        now_str,
                        rep_status,
                        now_str[:10],
                        repair_row["id"],
                    ),
                )

        con.commit()
        updated = con.execute(
            "SELECT * FROM citizen_complaints WHERE id = ?",
            (int(complaint_id),),
        ).fetchone()
        result = dict(updated)
    finally:
        con.close()

    if effective_status != existing["status"]:
        from services.notifications import notify_complaint_status_event

        notify_complaint_status_event(
            complaint_id=int(complaint_id),
            complaint_code=result["complaint_code"],
            citizen_username=result["citizen_username"],
            new_status=effective_status,
            admin_notes=notes_val,
            db_path=db_path,
        )

    return result


def get_admin_dashboard_summary(db_path: Path | str | None = None) -> dict[str, Any]:
    """Compute real KPIs, location-wise summaries, detection trends, and road risk stats."""
    det_df = load_detections_df(db_path=db_path)
    comp_df = list_complaints(db_path=db_path)
    risk_df = aggregate_road_segments_from_db(db_path=db_path)
    rci = compute_road_condition_score(det_df)

    total_potholes = len(det_df)
    unique_inspections = len(deduplicate_detection_records(det_df)) if total_potholes else 0
    verified_mapped_hazards = (
        int(det_df.dropna(subset=["latitude", "longitude"]).shape[0])
        if total_potholes and {"latitude", "longitude"}.issubset(det_df.columns)
        else 0
    )
    if total_potholes:
        norm_sev = det_df["severity"].apply(normalize_severity_label)
        high_critical_potholes = int(norm_sev.isin(["HIGH", "CRITICAL"]).sum())
    else:
        high_critical_potholes = 0

    con_rep = get_connection(db_path)
    try:
        rep_rows = con_rep.execute("SELECT repair_status FROM repair_records").fetchall()
    finally:
        con_rep.close()
    rep_statuses = [str(r["repair_status"]) for r in rep_rows]
    repairs_in_progress = sum(1 for s in rep_statuses if s in {"Assigned", "In Progress"})
    repairs_completed = sum(1 for s in rep_statuses if s in {"Completed", "Verified"})
    repairs_pending = sum(1 for s in rep_statuses if s in {"Reported", "Pending", "Assigned", "In Progress"})

    total_complaints = len(comp_df)
    pending_complaints = (
        int(comp_df["status"].isin(PENDING_COMPLAINT_STATUSES).sum())
        if total_complaints
        else 0
    )
    resolved_complaints = (
        int((comp_df["status"] == "Resolved").sum()) if total_complaints else 0
    )
    rejected_complaints = (
        int((comp_df["status"] == "Rejected").sum()) if total_complaints else 0
    )

    risk_stats = {
        "total_segments": len(risk_df),
        "high_risk": int((risk_df["risk_class"] == "High-risk").sum()) if not risk_df.empty else 0,
        "medium_risk": int((risk_df["risk_class"] == "Medium-risk").sum()) if not risk_df.empty else 0,
        "low_risk": int((risk_df["risk_class"] == "Low-risk").sum()) if not risk_df.empty else 0,
        "avg_risk_score": round(float(risk_df["road_risk_score"].mean()), 1) if not risk_df.empty else 0.0,
    }

    # Location-wise report aggregation
    loc_df = pd.DataFrame(
        columns=["location", "detections", "high_critical", "avg_severity_score", "complaints"]
    )
    if not comp_df.empty and not det_df.empty:
        c_grp = (
            comp_df.assign(location=comp_df["address"].fillna("").replace("", "Unspecified Location"))
            .groupby("location", as_index=False)
            .agg(complaints=("id", "count"))
        )
        d_grp = (
            det_df.assign(
                location=det_df["address"].fillna("").replace("", "Unspecified Location"),
                norm_sev=det_df["severity"].apply(normalize_severity_label),
            )
            .groupby("location", as_index=False)
            .agg(
                detections=("id", "count"),
                high_critical=("norm_sev", lambda s: int(s.isin(["HIGH", "CRITICAL"]).sum())),
                avg_severity_score=("severity_score", "mean"),
            )
        )
        loc_df = pd.merge(d_grp, c_grp, on="location", how="outer").fillna(0)
        loc_df["detections"] = loc_df["detections"].astype(int)
        loc_df["high_critical"] = loc_df["high_critical"].astype(int)
        loc_df["complaints"] = loc_df["complaints"].astype(int)
        loc_df["avg_severity_score"] = loc_df["avg_severity_score"].round(1)
    elif not det_df.empty:
        loc_df = (
            det_df.assign(
                location=det_df["address"].fillna("").replace("", "Unspecified Location"),
                norm_sev=det_df["severity"].apply(normalize_severity_label),
            )
            .groupby("location", as_index=False)
            .agg(
                detections=("id", "count"),
                high_critical=("norm_sev", lambda s: int(s.isin(["HIGH", "CRITICAL"]).sum())),
                avg_severity_score=("severity_score", "mean"),
            )
        )
        loc_df["complaints"] = 0
        loc_df["avg_severity_score"] = loc_df["avg_severity_score"].round(1)
    elif not comp_df.empty:
        loc_df = (
            comp_df.assign(location=comp_df["address"].fillna("").replace("", "Unspecified Location"))
            .groupby("location", as_index=False)
            .agg(complaints=("id", "count"))
        )
        loc_df["detections"] = 0
        loc_df["high_critical"] = 0
        loc_df["avg_severity_score"] = 0.0

    # Detection trends by date
    trends_df = pd.DataFrame(columns=["date", "detections"])
    if not det_df.empty:
        dt = pd.to_datetime(det_df["timestamp"], errors="coerce").dt.date.dropna()
        if not dt.empty:
            trends_df = (
                dt.value_counts()
                .rename_axis("date")
                .reset_index(name="detections")
                .sort_values("date")
                .reset_index(drop=True)
            )

    return {
        "total_potholes": total_potholes,
        "unique_inspections": unique_inspections,
        "verified_mapped_hazards": verified_mapped_hazards,
        "high_critical_potholes": high_critical_potholes,
        "rci": rci,
        "total_complaints": total_complaints,
        "pending_complaints": pending_complaints,
        "resolved_complaints": resolved_complaints,
        "rejected_complaints": rejected_complaints,
        "repairs_in_progress": repairs_in_progress,
        "repairs_completed": repairs_completed,
        "repairs_pending": repairs_pending,
        "risk_stats": risk_stats,
        "location_reports": loc_df,
        "detection_trends": trends_df,
    }
