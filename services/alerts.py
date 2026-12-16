"""Incident summary, session alert dispatch, and browser speech alert helpers."""

from __future__ import annotations

from datetime import datetime
import pandas as pd
import streamlit as st

import config
from services.severity import normalize_severity_label


def generate_alert_summary(high_df: pd.DataFrame) -> str:
    """Build a formatted text incident report for High/Critical detections."""
    lines = [
        "POTHOLE INCIDENT REPORT",
        "=" * 40,
        f"Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Recipient  : {config.ALERT_RECIPIENT}",
        f"Total High/Critical Incidents: {len(high_df)}",
        "",
        "Incident Details",
        "-" * 40,
    ]
    for _, row in high_df.iterrows():
        score_str = (
            f"Score {row['severity_score']:.1f}/100  |  "
            if "severity_score" in row and pd.notna(row["severity_score"]) and row["severity_score"] > 0
            else ""
        )
        lines.append(
            f"  #{row['id']:>4}  |  {row['timestamp']}  |  {row['severity']}  |  "
            f"{score_str}Conf {row['confidence'] * 100:.1f}%  |  "
            f"Area {row['bbox_area']:,.0f} px²  |  Source: {row['source']}"
        )
    lines += [
        "",
        "Action Required: Immediate road-surface inspection and repair.",
        "=" * 40,
    ]
    return "\n".join(lines)


def dispatch_alert(summary: str, db_path=None) -> dict:
    """Persist alert in notification log, attempt SMTP if configured, and store in session."""
    from services.notifications import dispatch_notification

    st.session_state["last_alert_summary"] = summary
    st.session_state["last_alert_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return dispatch_notification(
        event_type="municipal_urgent_notice",
        subject="Urgent Municipal Pothole Incident Report",
        message=summary,
        recipient_username="admin",
        recipient_email=config.ALERT_RECIPIENT,
        force_email=True,
        db_path=db_path,
    )


def voice_alert_js(message: str) -> str:
    """Return HTML+JS triggering the browser Web Speech API (no external requests)."""
    safe_msg = message.replace("'", "\\'")
    return f"""
<script>
(function() {{
    if (!window.speechSynthesis) return;
    var u = new SpeechSynthesisUtterance('{safe_msg}');
    u.rate  = 0.95;
    u.pitch = 1.05;
    u.volume = 1.0;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(u);
}})();
</script>
"""


def inject_voice_alert_if_high(detections: list) -> None:
    """Trigger a rate-limited spoken browser alert if any detection is HIGH or CRITICAL."""
    severities = {
        normalize_severity_label(d.get("severity"))
        if d.get("severity")
        else ("CRITICAL" if d.get("confidence", 0) >= 0.85 else "HIGH" if d.get("confidence", 0) >= 0.75 else "LOW")
        for d in detections
    }
    has_severe = bool(severities & {"HIGH", "CRITICAL"})
    if not has_severe:
        st.session_state["voice_alert_counter"] = 0
        return

    counter = st.session_state.get("voice_alert_counter", 0)
    if counter % 30 == 0:
        msg = (
            "Warning: Critical pothole hazard detected ahead"
            if "CRITICAL" in severities
            else "Caution: Severe pothole detected ahead"
        )
        st.markdown(voice_alert_js(msg), unsafe_allow_html=True)
    st.session_state["voice_alert_counter"] = counter + 1
