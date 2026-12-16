"""Repository functions for users and pothole detections."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from db.connection import get_connection
from services.auth import hash_password, is_hashed_password, verify_password


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def authenticate_user(
    username: str,
    password: str,
    db_path: Path | str | None = None,
) -> dict | None:
    """
    Validate user credentials against the users table.
    Upgrades any legacy plaintext password to PBKDF2 on successful login.
    Returns user info dict if valid, else None.
    """
    uname = username.strip().lower()
    if not uname or not password:
        return None

    con = get_connection(db_path)
    try:
        row = con.execute(
            "SELECT username, password, role, full_name, email, is_active "
            "FROM users WHERE username = ?",
            (uname,),
        ).fetchone()
        if not row or not row["is_active"]:
            return None
        if not verify_password(password, row["password"]):
            return None

        if not is_hashed_password(row["password"]):
            con.execute(
                "UPDATE users SET password = ? WHERE username = ?",
                (hash_password(password), uname),
            )
            con.commit()

        return {
            "username": row["username"],
            "role": row["role"],
            "full_name": row["full_name"],
            "email": row["email"],
        }
    finally:
        con.close()


def register_user(
    username: str,
    password: str,
    role: str,
    full_name: str,
    email: str = "",
    db_path: Path | str | None = None,
) -> tuple[bool, str]:
    """Create a new user account with a hashed password."""
    uname = username.strip().lower()
    if not uname:
        return False, "Username cannot be empty."
    if " " in uname:
        return False, "Username cannot contain spaces."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    hashed_pw = hash_password(password)
    now_str = _now_iso()
    con = get_connection(db_path)
    try:
        con.execute(
            """
            INSERT INTO users (username, password, role, full_name, email, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (uname, hashed_pw, role, full_name.strip(), email.strip(), now_str),
        )
        if role == "Field Inspector":
            con.execute(
                """
                INSERT OR IGNORE INTO inspectors (username, badge_number, zone, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (uname, f"INSP-{uname[:6].upper()}", "Zone-1", now_str),
            )
        con.commit()
        return True, "Account created successfully. Please sign in."
    except sqlite3.IntegrityError:
        return False, f"Username '{uname}' is already taken. Choose another."
    finally:
        con.close()


def get_user(username: str, db_path: Path | str | None = None) -> dict | None:
    """Fetch a user profile (without password hash)."""
    con = get_connection(db_path)
    try:
        row = con.execute(
            "SELECT username, role, full_name, email, phone, is_active, created_at "
            "FROM users WHERE username = ?",
            (username.strip().lower(),),
        ).fetchone()
        return dict(row) if row else None
    finally:
        con.close()


def list_users(db_path: Path | str | None = None) -> list[dict]:
    """List all users (excluding password hashes)."""
    con = get_connection(db_path)
    try:
        rows = con.execute(
            "SELECT username, role, full_name, email, is_active, created_at "
            "FROM users ORDER BY created_at DESC, username ASC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def insert_detection(
    *,
    timestamp: str,
    confidence: float,
    severity: str,
    bbox_area: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    source: str,
    snapshot_path: str | None = None,
    severity_score: float = 0.0,
    risk_category: str = "",
    repair_priority: str = "",
    severity_explanation: str = "",
    bbox_area_ratio: float = 0.0,
    latitude: float | None = None,
    longitude: float | None = None,
    address: str = "",
    is_simulated_location: int = 0,
    track_id: str = "",
    frame_number: int | None = None,
    image_path: str = "",
    created_by: str = "",
    damage_class: str = "pothole",
    unified_class_id: int = 0,
    source_model: str = "pothole_1class",
    db_path: Path | str | None = None,
) -> int:
    """Insert a detection record (and severity assessment when scored) and return its row ID."""
    con = get_connection(db_path)
    try:
        cur = con.execute(
            """
            INSERT INTO detections (
                timestamp, confidence, severity, bbox_area, x1, y1, x2, y2,
                source, snapshot_path, severity_score, risk_category,
                repair_priority, severity_explanation, latitude, longitude,
                address, is_simulated_location, track_id, frame_number,
                image_path, created_by, damage_class, unified_class_id, source_model
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                round(float(confidence), 4),
                severity,
                round(float(bbox_area), 1),
                round(float(x1), 1),
                round(float(y1), 1),
                round(float(x2), 1),
                round(float(y2), 1),
                source,
                snapshot_path,
                round(float(severity_score), 2),
                risk_category,
                repair_priority,
                severity_explanation,
                latitude,
                longitude,
                address,
                int(is_simulated_location),
                track_id,
                frame_number,
                image_path,
                created_by,
                (damage_class or "pothole").strip().lower(),
                int(unified_class_id),
                (source_model or "pothole_1class").strip(),
            ),
        )
        detection_id = int(cur.lastrowid)

        if severity_explanation or severity_score > 0:
            con.execute(
                """
                INSERT INTO severity_assessments (
                    detection_id, score, severity_level, risk_category,
                    repair_priority, bbox_area_ratio, confidence, explanation, assessed_at, damage_class
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detection_id,
                    round(float(severity_score), 2),
                    severity,
                    risk_category or "Unclassified",
                    repair_priority or "P4 - Routine Monitoring",
                    round(float(bbox_area_ratio), 5),
                    round(float(confidence), 4),
                    severity_explanation or f"Severity {severity}",
                    timestamp,
                    (damage_class or "pothole").strip().lower(),
                ),
            )

        if latitude is not None and longitude is not None:
            _upsert_pothole_location_tx(
                con,
                latitude=float(latitude),
                longitude=float(longitude),
                address=address,
                is_simulated=int(is_simulated_location),
                severity=severity,
                severity_score=float(severity_score),
                timestamp=timestamp,
            )

        con.commit()
        return detection_id
    finally:
        con.close()


def _upsert_pothole_location_tx(
    con: sqlite3.Connection,
    *,
    latitude: float,
    longitude: float,
    address: str,
    is_simulated: int,
    severity: str,
    severity_score: float,
    timestamp: str,
    cluster_radius_m: float = 25.0,
) -> int:
    """Cluster nearby GPS detections into pothole_locations within cluster_radius_m."""
    from services.geolocation import haversine_meters
    from services.severity import SEVERITY_LEVELS, normalize_severity_label

    sev_rank = {lvl: idx for idx, lvl in enumerate(SEVERITY_LEVELS)}
    norm_sev = normalize_severity_label(severity)

    existing = con.execute(
        "SELECT id, latitude, longitude, address, is_simulated, detection_count, "
        "max_severity, avg_severity_score "
        "FROM pothole_locations WHERE is_simulated = ?",
        (int(is_simulated),),
    ).fetchall()

    matched = None
    for row in existing:
        if haversine_meters(latitude, longitude, row["latitude"], row["longitude"]) <= cluster_radius_m:
            matched = row
            break

    if matched is None:
        cur = con.execute(
            """
            INSERT INTO pothole_locations (
                latitude, longitude, address, is_simulated, detection_count,
                max_severity, avg_severity_score, first_reported_at, last_reported_at
            )
            VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?)
            """,
            (
                round(latitude, 6),
                round(longitude, 6),
                address,
                int(is_simulated),
                norm_sev,
                round(severity_score, 2),
                timestamp,
                timestamp,
            ),
        )
        return int(cur.lastrowid)

    old_n = int(matched["detection_count"])
    new_n = old_n + 1
    new_lat = round((float(matched["latitude"]) * old_n + latitude) / new_n, 6)
    new_lon = round((float(matched["longitude"]) * old_n + longitude) / new_n, 6)
    new_avg = round((float(matched["avg_severity_score"]) * old_n + severity_score) / new_n, 2)
    old_sev = normalize_severity_label(matched["max_severity"])
    new_max_sev = norm_sev if sev_rank[norm_sev] > sev_rank[old_sev] else old_sev
    new_addr = matched["address"] or address

    con.execute(
        """
        UPDATE pothole_locations
        SET latitude = ?, longitude = ?, address = ?, detection_count = ?,
            max_severity = ?, avg_severity_score = ?, last_reported_at = ?
        WHERE id = ?
        """,
        (new_lat, new_lon, new_addr, new_n, new_max_sev, new_avg, timestamp, matched["id"]),
    )
    return int(matched["id"])


def load_pothole_locations_df(db_path: Path | str | None = None) -> pd.DataFrame:
    """Load clustered pothole_locations records."""
    con = get_connection(db_path)
    try:
        return pd.read_sql_query(
            """
            SELECT id, latitude, longitude, address, road_name, ward,
                   is_simulated, detection_count, max_severity, avg_severity_score,
                   risk_score, risk_level, first_reported_at, last_reported_at
            FROM pothole_locations
            ORDER BY last_reported_at DESC, id DESC
            """,
            con,
        )
    finally:
        con.close()


def load_detections_df(db_path: Path | str | None = None) -> pd.DataFrame:
    """Load all detection records ordered newest-first as a pandas DataFrame."""
    con = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT id, timestamp, confidence, severity, bbox_area,
                   x1, y1, x2, y2, source, snapshot_path,
                   severity_score, risk_category, repair_priority,
                   severity_explanation, latitude, longitude, address,
                   is_simulated_location, track_id, frame_number,
                   image_path, status, created_by,
                   damage_class, unified_class_id, source_model
            FROM detections
            ORDER BY id DESC
            """,
            con,
        )
        return df
    finally:
        con.close()


def clear_detections(db_path: Path | str | None = None) -> None:
    """Delete all detection records and clustered location entries."""
    con = get_connection(db_path)
    try:
        con.execute("DELETE FROM detections")
        con.execute("DELETE FROM pothole_locations")
        con.commit()
    finally:
        con.close()
