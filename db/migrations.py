"""Non-destructive, versioned database migrations preserving existing users and detections."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from db.connection import get_connection
from services.auth import hash_password, is_hashed_password


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _get_table_columns(con: sqlite3.Connection, table_name: str) -> set[str]:
    rows = con.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] for row in rows}


def _add_column_if_missing(
    con: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_def: str,
) -> None:
    cols = _get_table_columns(con, table_name)
    if column_name not in cols:
        con.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}")


def _migration_001_preserve_and_upgrade_core(con: sqlite3.Connection) -> None:
    """
    Ensure legacy users and detections tables exist, add new columns safely,
    migrate any plaintext passwords to PBKDF2 hashes, and seed default accounts
    without overwriting existing accounts or detection records.
    """
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            username  TEXT PRIMARY KEY,
            password  TEXT NOT NULL,
            role      TEXT NOT NULL,
            full_name TEXT NOT NULL DEFAULT ''
        )
        """
    )

    _add_column_if_missing(con, "users", "email", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(con, "users", "phone", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(con, "users", "is_active", "INTEGER NOT NULL DEFAULT 1")
    _add_column_if_missing(con, "users", "created_at", "TEXT NOT NULL DEFAULT ''")

    # Safely migrate any existing plaintext passwords in place
    existing_users = con.execute("SELECT username, password, created_at FROM users").fetchall()
    now_str = _now_iso()
    for user in existing_users:
        if not is_hashed_password(user["password"]):
            hashed = hash_password(user["password"])
            con.execute(
                "UPDATE users SET password = ? WHERE username = ?",
                (hashed, user["username"]),
            )
        if not user["created_at"]:
            con.execute(
                "UPDATE users SET created_at = ? WHERE username = ?",
                (now_str, user["username"]),
            )

    # Seed default accounts only if missing (INSERT OR IGNORE never overwrites existing records)
    defaults = [
        ("admin", "roadsafety2026", "Municipality Admin", "Platform Administrator"),
        ("inspector", "inspect123", "Field Inspector", "Default Inspector"),
    ]
    for username, raw_pw, role, full_name in defaults:
        con.execute(
            """
            INSERT OR IGNORE INTO users (username, password, role, full_name, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (username, hash_password(raw_pw), role, full_name, now_str),
        )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS detections (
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

    # Add enhanced detection columns non-destructively
    _add_column_if_missing(con, "detections", "severity_score", "REAL NOT NULL DEFAULT 0.0")
    _add_column_if_missing(con, "detections", "risk_category", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(con, "detections", "repair_priority", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(con, "detections", "severity_explanation", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(con, "detections", "latitude", "REAL")
    _add_column_if_missing(con, "detections", "longitude", "REAL")
    _add_column_if_missing(con, "detections", "address", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(con, "detections", "is_simulated_location", "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(con, "detections", "track_id", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(con, "detections", "frame_number", "INTEGER")
    _add_column_if_missing(con, "detections", "image_path", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(con, "detections", "status", "TEXT NOT NULL DEFAULT 'Open'")
    _add_column_if_missing(con, "detections", "created_by", "TEXT NOT NULL DEFAULT ''")


def _migration_002_smart_road_safety_tables(con: sqlite3.Connection) -> None:
    """Create normalized tables for locations, severity, complaints, inspectors, repairs, and notifications."""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS pothole_locations (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            latitude          REAL    NOT NULL,
            longitude         REAL    NOT NULL,
            address           TEXT    NOT NULL DEFAULT '',
            road_name         TEXT    NOT NULL DEFAULT '',
            ward              TEXT    NOT NULL DEFAULT '',
            is_simulated      INTEGER NOT NULL DEFAULT 0,
            detection_count   INTEGER NOT NULL DEFAULT 1,
            max_severity      TEXT    NOT NULL DEFAULT 'LOW',
            avg_severity_score REAL   NOT NULL DEFAULT 0.0,
            risk_score        REAL    NOT NULL DEFAULT 0.0,
            risk_level        TEXT    NOT NULL DEFAULT 'Low',
            first_reported_at TEXT    NOT NULL,
            last_reported_at  TEXT    NOT NULL
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS severity_assessments (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            detection_id    INTEGER NOT NULL,
            score           REAL    NOT NULL,
            severity_level  TEXT    NOT NULL,
            risk_category   TEXT    NOT NULL,
            repair_priority TEXT    NOT NULL,
            bbox_area_ratio REAL    NOT NULL DEFAULT 0.0,
            confidence      REAL    NOT NULL DEFAULT 0.0,
            explanation     TEXT    NOT NULL,
            assessed_at     TEXT    NOT NULL,
            FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE CASCADE
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS inspectors (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            username           TEXT    NOT NULL UNIQUE,
            badge_number       TEXT    NOT NULL DEFAULT '',
            zone               TEXT    NOT NULL DEFAULT 'Central',
            phone              TEXT    NOT NULL DEFAULT '',
            availability_status TEXT   NOT NULL DEFAULT 'Available',
            created_at         TEXT    NOT NULL,
            FOREIGN KEY (username) REFERENCES users(username) ON DELETE CASCADE
        )
        """
    )

    # Register existing Field Inspector accounts in inspectors table if not present
    now_str = _now_iso()
    inspector_rows = con.execute(
        "SELECT username, phone FROM users WHERE role = 'Field Inspector'"
    ).fetchall()
    for idx, row in enumerate(inspector_rows, start=1):
        con.execute(
            """
            INSERT OR IGNORE INTO inspectors (username, badge_number, zone, phone, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (row["username"], f"INSP-{idx:03d}", "Zone-1", row["phone"], now_str),
        )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS citizen_complaints (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_code        TEXT    NOT NULL UNIQUE,
            citizen_username      TEXT    NOT NULL,
            title                 TEXT    NOT NULL,
            description           TEXT    NOT NULL,
            photo_path            TEXT    NOT NULL DEFAULT '',
            annotated_photo_path  TEXT    NOT NULL DEFAULT '',
            latitude              REAL,
            longitude             REAL,
            address               TEXT    NOT NULL DEFAULT '',
            is_simulated_location INTEGER NOT NULL DEFAULT 0,
            ai_detected_count     INTEGER NOT NULL DEFAULT 0,
            severity_level        TEXT    NOT NULL DEFAULT 'MODERATE',
            severity_score        REAL    NOT NULL DEFAULT 0.0,
            status                TEXT    NOT NULL DEFAULT 'Submitted'
                CHECK (status IN (
                    'Submitted', 'Under Review', 'Verified',
                    'Repair Assigned', 'In Progress', 'Resolved', 'Rejected'
                )),
            assigned_inspector    TEXT    NOT NULL DEFAULT '',
            admin_notes           TEXT    NOT NULL DEFAULT '',
            created_at            TEXT    NOT NULL,
            updated_at            TEXT    NOT NULL,
            FOREIGN KEY (citizen_username) REFERENCES users(username) ON DELETE CASCADE
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS repair_records (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_id       INTEGER,
            detection_id       INTEGER,
            location_id        INTEGER,
            assigned_inspector TEXT    NOT NULL DEFAULT '',
            repair_priority    TEXT    NOT NULL DEFAULT 'Medium',
            estimated_cost     REAL    NOT NULL DEFAULT 0.0,
            cost_currency      TEXT    NOT NULL DEFAULT 'INR',
            cost_assumptions   TEXT    NOT NULL DEFAULT '',
            repair_status      TEXT    NOT NULL DEFAULT 'Pending',
            start_date         TEXT    NOT NULL DEFAULT '',
            completion_date    TEXT    NOT NULL DEFAULT '',
            before_photo_path  TEXT    NOT NULL DEFAULT '',
            after_photo_path   TEXT    NOT NULL DEFAULT '',
            verified_by        TEXT    NOT NULL DEFAULT '',
            verified_at        TEXT    NOT NULL DEFAULT '',
            notes              TEXT    NOT NULL DEFAULT '',
            created_at         TEXT    NOT NULL,
            updated_at         TEXT    NOT NULL,
            FOREIGN KEY (complaint_id) REFERENCES citizen_complaints(id) ON DELETE SET NULL,
            FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE SET NULL,
            FOREIGN KEY (location_id) REFERENCES pothole_locations(id) ON DELETE SET NULL
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS notifications (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            recipient_username  TEXT    NOT NULL DEFAULT '',
            recipient_email     TEXT    NOT NULL DEFAULT '',
            channel             TEXT    NOT NULL DEFAULT 'in_app',
            event_type          TEXT    NOT NULL,
            subject             TEXT    NOT NULL,
            message             TEXT    NOT NULL,
            status              TEXT    NOT NULL DEFAULT 'logged',
            related_entity_type TEXT    NOT NULL DEFAULT '',
            related_entity_id   INTEGER,
            error_message       TEXT    NOT NULL DEFAULT '',
            created_at          TEXT    NOT NULL
        )
        """
    )

    con.execute(
        """
        CREATE TABLE IF NOT EXISTS notification_settings (
            id                            INTEGER PRIMARY KEY CHECK (id = 1),
            email_enabled                 INTEGER NOT NULL DEFAULT 0,
            alert_recipient               TEXT    NOT NULL DEFAULT 'grievance@municipalcorp.gov.in',
            notify_critical_pothole       INTEGER NOT NULL DEFAULT 1,
            notify_complaint_verified     INTEGER NOT NULL DEFAULT 1,
            notify_repair_status_change   INTEGER NOT NULL DEFAULT 1,
            notify_unresolved_high_priority INTEGER NOT NULL DEFAULT 1,
            unresolved_sla_hours          INTEGER NOT NULL DEFAULT 48,
            updated_at                    TEXT    NOT NULL
        )
        """
    )

    con.execute(
        """
        INSERT OR IGNORE INTO notification_settings (id, updated_at)
        VALUES (1, ?)
        """,
        (now_str,),
    )

    con.execute("CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections(timestamp)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_detections_severity ON detections(severity)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_complaints_status ON citizen_complaints(status)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_complaints_citizen ON citizen_complaints(citizen_username)")


def _migration_003_repair_cost_settings(con: sqlite3.Connection) -> None:
    """Create configurable repair cost estimation assumptions table."""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS repair_cost_settings (
            id                    INTEGER PRIMARY KEY CHECK (id = 1),
            currency              TEXT    NOT NULL DEFAULT 'INR',
            base_mobilization     REAL    NOT NULL DEFAULT 1500.0,
            low_patch_cost        REAL    NOT NULL DEFAULT 2000.0,
            moderate_patch_cost   REAL    NOT NULL DEFAULT 4500.0,
            high_patch_cost       REAL    NOT NULL DEFAULT 9000.0,
            critical_patch_cost   REAL    NOT NULL DEFAULT 16000.0,
            contingency_pct       REAL    NOT NULL DEFAULT 15.0,
            updated_at            TEXT    NOT NULL
        )
        """
    )
    con.execute(
        """
        INSERT OR IGNORE INTO repair_cost_settings (id, updated_at)
        VALUES (1, ?)
        """,
        (_now_iso(),),
    )


def _migration_004_dual_model_damage_classes(con: sqlite3.Connection) -> None:
    """Add unified dual-model class metadata columns non-destructively (preserving existing rows)."""
    _add_column_if_missing(con, "detections", "damage_class", "TEXT NOT NULL DEFAULT 'pothole'")
    _add_column_if_missing(con, "detections", "unified_class_id", "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(con, "detections", "source_model", "TEXT NOT NULL DEFAULT 'pothole_1class'")
    _add_column_if_missing(con, "severity_assessments", "damage_class", "TEXT NOT NULL DEFAULT 'pothole'")


MIGRATIONS: list[tuple[int, str, callable]] = [
    (1, "preserve_and_upgrade_core", _migration_001_preserve_and_upgrade_core),
    (2, "smart_road_safety_tables", _migration_002_smart_road_safety_tables),
    (3, "repair_cost_settings", _migration_003_repair_cost_settings),
    (4, "dual_model_damage_classes", _migration_004_dual_model_damage_classes),
]


def run_migrations(db_path: Path | str | None = None) -> list[int]:
    """Execute any pending database migrations safely and idempotently."""
    con = get_connection(db_path)
    applied_now: list[int] = []
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version    INTEGER PRIMARY KEY,
                name       TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        existing_versions = {
            row["version"]
            for row in con.execute("SELECT version FROM schema_migrations").fetchall()
        }

        for version, name, fn in MIGRATIONS:
            if version not in existing_versions:
                fn(con)
                con.execute(
                    "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                    (version, name, _now_iso()),
                )
                applied_now.append(version)

        con.commit()
        return applied_now
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db(db_path: Path | str | None = None) -> list[int]:
    """Initialize database and run all pending migrations."""
    return run_migrations(db_path)
