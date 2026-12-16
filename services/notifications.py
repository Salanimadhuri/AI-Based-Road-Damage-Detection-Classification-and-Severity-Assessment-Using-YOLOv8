"""Smart Notifications service (SMTP email via .env + persistent SQLite alert log)."""

from __future__ import annotations

import smtplib
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import pandas as pd

import config
from db.connection import get_connection
from services.severity import normalize_severity_label


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def is_smtp_configured() -> bool:
    """Return True when SMTP host, user, and password are supplied via environment."""
    return bool(config.SMTP_HOST and config.SMTP_USER and config.SMTP_PASSWORD)


def get_notification_settings(db_path: Path | str | None = None) -> dict[str, Any]:
    """Load persisted notification preferences."""
    con = get_connection(db_path)
    try:
        row = con.execute("SELECT * FROM notification_settings WHERE id = 1").fetchone()
        if row:
            return dict(row)
        return {
            "id": 1,
            "email_enabled": 0,
            "alert_recipient": config.ALERT_RECIPIENT,
            "notify_critical_pothole": 1,
            "notify_complaint_verified": 1,
            "notify_repair_status_change": 1,
            "notify_unresolved_high_priority": 1,
            "unresolved_sla_hours": 48,
        }
    finally:
        con.close()


def update_notification_settings(
    *,
    email_enabled: bool,
    alert_recipient: str,
    notify_critical_pothole: bool,
    notify_complaint_verified: bool,
    notify_repair_status_change: bool,
    notify_unresolved_high_priority: bool,
    unresolved_sla_hours: int,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Persist notification configuration settings."""
    con = get_connection(db_path)
    try:
        now_str = _now_iso()
        con.execute(
            """
            UPDATE notification_settings
            SET email_enabled = ?,
                alert_recipient = ?,
                notify_critical_pothole = ?,
                notify_complaint_verified = ?,
                notify_repair_status_change = ?,
                notify_unresolved_high_priority = ?,
                unresolved_sla_hours = ?,
                updated_at = ?
            WHERE id = 1
            """,
            (
                int(email_enabled),
                alert_recipient.strip() or config.ALERT_RECIPIENT,
                int(notify_critical_pothole),
                int(notify_complaint_verified),
                int(notify_repair_status_change),
                int(notify_unresolved_high_priority),
                max(1, int(unresolved_sla_hours)),
                now_str,
            ),
        )
        con.commit()
    finally:
        con.close()
    return get_notification_settings(db_path=db_path)


def send_smtp_email(recipient_email: str, subject: str, body: str) -> tuple[bool, str]:
    """
    Send an email using SMTP credentials loaded strictly from environment variables.
    Returns (success, status_or_error_message).
    """
    if not is_smtp_configured():
        return False, "SMTP credentials not configured in environment (.env)."
    if not recipient_email or "@" not in recipient_email:
        return False, "Valid recipient email address is required."

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = config.SMTP_FROM_EMAIL or config.SMTP_USER
    msg["To"] = recipient_email
    msg.set_content(body)

    try:
        with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=15) as server:
            if config.SMTP_USE_TLS:
                server.starttls()
            server.login(config.SMTP_USER, config.SMTP_PASSWORD)
            server.send_message(msg)
        return True, "sent"
    except Exception as exc:
        return False, f"SMTP error: {exc}"


def dispatch_notification(
    *,
    event_type: str,
    subject: str,
    message: str,
    recipient_username: str = "",
    recipient_email: str = "",
    related_entity_type: str = "",
    related_entity_id: int | None = None,
    force_email: bool = False,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Log a notification in SQLite and optionally dispatch an SMTP email if enabled
    and configured via environment variables.
    """
    settings = get_notification_settings(db_path=db_path)
    target_email = recipient_email.strip() or settings.get("alert_recipient") or config.ALERT_RECIPIENT
    should_email = bool(settings.get("email_enabled")) or force_email

    channel = "in_app"
    status = "logged"
    error_message = ""

    if should_email:
        if is_smtp_configured():
            ok, detail = send_smtp_email(target_email, subject, message)
            channel = "email+in_app"
            status = "sent" if ok else "failed"
            error_message = "" if ok else detail
        else:
            channel = "in_app"
            status = "logged_smtp_unconfigured"
            error_message = "SMTP credentials not set in environment."

    now_str = _now_iso()
    con = get_connection(db_path)
    try:
        cur = con.execute(
            """
            INSERT INTO notifications (
                recipient_username, recipient_email, channel, event_type,
                subject, message, status, related_entity_type,
                related_entity_id, error_message, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recipient_username.strip().lower(),
                target_email,
                channel,
                event_type,
                subject,
                message,
                status,
                related_entity_type,
                related_entity_id,
                error_message,
                now_str,
            ),
        )
        con.commit()
        notif_id = int(cur.lastrowid)
    finally:
        con.close()

    return {
        "id": notif_id,
        "event_type": event_type,
        "subject": subject,
        "channel": channel,
        "status": status,
        "recipient_email": target_email,
        "error_message": error_message,
        "created_at": now_str,
    }


def notify_critical_pothole_if_enabled(
    *,
    detection_id: int,
    severity: str,
    severity_score: float,
    address: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Trigger an alert notification when a CRITICAL pothole is detected."""
    if normalize_severity_label(severity) != "CRITICAL":
        return None
    settings = get_notification_settings(db_path=db_path)
    if not settings.get("notify_critical_pothole", 1):
        return None

    loc_info = address or (
        f"{latitude:.5f}, {longitude:.5f}" if latitude is not None and longitude is not None else "Coordinates not attached"
    )
    subject = f"[CRITICAL POTHOLE ALERT] Detection #{detection_id} (Score {severity_score:.1f}/100)"
    message = (
        f"A CRITICAL road hazard (Detection #{detection_id}) was detected with severity score "
        f"{severity_score:.1f}/100.\nLocation: {loc_info}\nImmediate inspection and dispatch recommended."
    )
    return dispatch_notification(
        event_type="critical_pothole",
        subject=subject,
        message=message,
        recipient_username="admin",
        related_entity_type="detection",
        related_entity_id=detection_id,
        db_path=db_path,
    )


def notify_complaint_status_event(
    *,
    complaint_id: int,
    complaint_code: str,
    citizen_username: str,
    new_status: str,
    admin_notes: str = "",
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Notify citizen & log alert when complaint is Verified or repair status changes."""
    settings = get_notification_settings(db_path=db_path)

    if new_status == "Verified":
        if not settings.get("notify_complaint_verified", 1):
            return None
        event_type = "complaint_verified"
        subject = f"[Complaint Verified] {complaint_code}"
        msg = f"Your complaint {complaint_code} has been verified by municipal staff."
    elif new_status in {"Repair Assigned", "In Progress", "Resolved", "Rejected"}:
        if not settings.get("notify_repair_status_change", 1):
            return None
        event_type = "repair_status_change"
        subject = f"[Status Update: {new_status}] {complaint_code}"
        msg = f"Complaint {complaint_code} status changed to '{new_status}'."
    else:
        return None

    if admin_notes:
        msg += f"\nNotes: {admin_notes}"

    citizen_email = ""
    con = get_connection(db_path)
    try:
        row = con.execute(
            "SELECT email FROM users WHERE username = ?",
            (citizen_username.strip().lower(),),
        ).fetchone()
        if row and row["email"]:
            citizen_email = row["email"]
    finally:
        con.close()

    return dispatch_notification(
        event_type=event_type,
        subject=subject,
        message=msg,
        recipient_username=citizen_username,
        recipient_email=citizen_email,
        related_entity_type="citizen_complaint",
        related_entity_id=complaint_id,
        db_path=db_path,
    )


def check_unresolved_high_priority_alerts(
    db_path: Path | str | None = None,
    emit_notifications: bool = False,
) -> pd.DataFrame:
    """
    Find unresolved HIGH/CRITICAL citizen complaints older than configured SLA hours.
    Optionally emits SLA alert notifications without duplicating recent alerts.
    """
    settings = get_notification_settings(db_path=db_path)
    sla_hours = int(settings.get("unresolved_sla_hours", 48))
    cutoff = (datetime.now() - timedelta(hours=sla_hours)).strftime("%Y-%m-%d %H:%M:%S")

    con = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT id, complaint_code, citizen_username, title, severity_level,
                   severity_score, status, address, created_at
            FROM citizen_complaints
            WHERE status NOT IN ('Resolved', 'Rejected')
              AND UPPER(severity_level) IN ('HIGH', 'CRITICAL')
              AND created_at <= ?
            ORDER BY created_at ASC
            """,
            con,
            params=(cutoff,),
        )
    finally:
        con.close()

    if emit_notifications and not df.empty and settings.get("notify_unresolved_high_priority", 1):
        con = get_connection(db_path)
        try:
            existing_alerted = {
                int(r["related_entity_id"])
                for r in con.execute(
                    "SELECT related_entity_id FROM notifications "
                    "WHERE event_type = 'unresolved_high_priority_sla' AND related_entity_id IS NOT NULL"
                ).fetchall()
            }
        finally:
            con.close()

        for _, row in df.iterrows():
            cid = int(row["id"])
            if cid in existing_alerted:
                continue
            dispatch_notification(
                event_type="unresolved_high_priority_sla",
                subject=f"[SLA Overdue > {sla_hours}h] {row['complaint_code']} ({row['severity_level']})",
                message=(
                    f"High-priority complaint {row['complaint_code']} ('{row['title']}') "
                    f"has remained unresolved in status '{row['status']}' since {row['created_at']}."
                ),
                recipient_username="admin",
                related_entity_type="citizen_complaint",
                related_entity_id=cid,
                db_path=db_path,
            )

    return df


def list_notifications(limit: int = 100, db_path: Path | str | None = None) -> pd.DataFrame:
    """Load persisted notifications ordered newest-first."""
    con = get_connection(db_path)
    try:
        return pd.read_sql_query(
            """
            SELECT id, event_type, subject, message, channel, status,
                   recipient_username, recipient_email, related_entity_type,
                   related_entity_id, error_message, created_at
            FROM notifications
            ORDER BY id DESC
            LIMIT ?
            """,
            con,
            params=(int(limit),),
        )
    finally:
        con.close()
