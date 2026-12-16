"""Rule-based AI Road Inspector assistant grounded in SQLite detection logs."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import pandas as pd

from db.connection import get_connection
from db.repositories import load_detections_df
from services.severity import deduplicate_detection_records, normalize_severity_label

ASSISTANT_PERSONA = (
    "You are a local rule-based AI Road Safety Decision-Support Assistant grounded "
    "strictly in SQLite detection logs, verified GPS coordinates, citizen complaints, "
    "and repair work orders (no external LLM API required)."
)


def _norm_series(df: pd.DataFrame) -> pd.Series:
    return df["severity"].apply(normalize_severity_label)


def _load_ops_counts(db_path: Path | str | None = None) -> dict[str, int]:
    """Query actual SQLite counts for complaints and repairs safely."""
    counts = {
        "unresolved_complaints": 0,
        "total_complaints": 0,
        "pending_repairs": 0,
        "completed_repairs": 0,
    }
    try:
        con = get_connection(db_path)
        try:
            counts["total_complaints"] = int(
                con.execute("SELECT COUNT(*) FROM citizen_complaints").fetchone()[0]
            )
            counts["unresolved_complaints"] = int(
                con.execute(
                    "SELECT COUNT(*) FROM citizen_complaints WHERE status NOT IN ('Resolved', 'Rejected')"
                ).fetchone()[0]
            )
            counts["pending_repairs"] = int(
                con.execute(
                    "SELECT COUNT(*) FROM repair_records WHERE repair_status NOT IN ('Completed', 'Verified', 'Rejected')"
                ).fetchone()[0]
            )
            counts["completed_repairs"] = int(
                con.execute(
                    "SELECT COUNT(*) FROM repair_records WHERE repair_status IN ('Completed', 'Verified')"
                ).fetchone()[0]
            )
        finally:
            con.close()
    except Exception:
        pass
    return counts


def build_log_context(df: pd.DataFrame, db_path: Path | str | None = None) -> str:
    """Serialise actual SQLite detection, GPS, complaint, and repair summaries."""
    ops = _load_ops_counts(db_path=db_path)
    if df.empty:
        return (
            "Detection log is currently empty — no potholes have been recorded yet. "
            f"Complaints: {ops['unresolved_complaints']} unresolved / {ops['total_complaints']} total; "
            f"Repairs: {ops['pending_repairs']} pending / {ops['completed_repairs']} completed."
        )

    gps_df = df.dropna(subset=["latitude", "longitude"]) if {"latitude", "longitude"}.issubset(df.columns) else pd.DataFrame()
    gps_count = len(gps_df)
    unique_count = len(deduplicate_detection_records(df))
    cls_counts = (
        df["damage_class"].fillna("pothole").astype(str).str.lower().value_counts().to_dict()
        if "damage_class" in df.columns
        else {"pothole": len(df)}
    )
    cls_summary = ", ".join(f"{k}: {v}" for k, v in cls_counts.items())

    today_str = date.today().isoformat()
    today_df = df[df["timestamp"].astype(str).str.startswith(today_str)]
    header_ops = (
        f"Damage classes: [{cls_summary}]. "
        f"GPS-tagged detections: {gps_count}/{len(df)} (unique visual signatures: {unique_count}). "
        f"Complaints: {ops['unresolved_complaints']} unresolved ({ops['total_complaints']} total). "
        f"Repairs: {ops['pending_repairs']} pending, {ops['completed_repairs']} completed/verified."
    )
    if today_df.empty:
        total_rows = len(df)
        return (
            f"No detections recorded today. {header_ops} "
            f"All-time log contains {total_rows} entries. "
            f"Most recent: {df.iloc[0]['timestamp']} — "
            f"Severity {df.iloc[0]['severity']}, "
            f"Conf {df.iloc[0]['confidence'] * 100:.1f}%."
        )

    sev_norm = _norm_series(today_df)
    crit = int((sev_norm == "CRITICAL").sum())
    high = int((sev_norm == "HIGH").sum())
    mod = int((sev_norm == "MODERATE").sum())
    low = int((sev_norm == "LOW").sum())
    lines = [
        f"Today ({today_str}): {len(today_df)} detection(s) — "
        f"CRITICAL: {crit}, HIGH: {high}, MODERATE: {mod}, LOW: {low}. {header_ops}",
        "Recent entries (newest first):",
    ]
    for _, row in today_df.head(8).iterrows():
        score = row.get("severity_score", 0.0)
        loc_txt = str(row.get("address") or "").strip() or "Location unavailable"
        dmg_cls = str(row.get("damage_class") or "pothole")
        lines.append(
            f"  [{row['timestamp']}] {dmg_cls} · {normalize_severity_label(row['severity'])} "
            f"({float(score):.1f}/100) — conf {row['confidence'] * 100:.1f}%, "
            f"area {row['bbox_area']:,.0f} px², source: {row['source']}, location: {loc_txt}"
        )
    return "\n".join(lines)


def ai_respond(user_msg: str, log_context: str, db_path: Path | str | None = None) -> str:
    """Local rule-based decision-support responder grounded strictly in SQLite logs."""
    q = user_msg.lower()
    ops = _load_ops_counts(db_path=db_path)

    if any(kw in q for kw in ("summar", "today", "overview", "report")):
        return (
            f"**Road Safety Operational Summary (Local Rule-Based Analysis)**\n\n"
            f"{log_context}\n\n"
            "_All counts above are queried directly from SQLite; no external AI API or synthetic estimates are used._"
        )

    if any(kw in q for kw in ("complaint", "citizen", "gps", "location", "map")):
        df = load_detections_df(db_path=db_path)
        gps_df = df.dropna(subset=["latitude", "longitude"]) if not df.empty and {"latitude", "longitude"}.issubset(df.columns) else pd.DataFrame()
        addrs = sorted({str(a).strip() for a in gps_df["address"].tolist() if str(a).strip()}) if not gps_df.empty else []
        addr_line = ", ".join(addrs[:5]) if addrs else "No verified GPS addresses recorded yet"
        return (
            f"**GPS Locations, Complaints & Repair Queue**\n\n"
            f"- **Verified GPS Detections:** {len(gps_df)} of {len(df)} detection record(s)\n"
            f"- **Recorded Locations:** {addr_line}\n"
            f"- **Unresolved Complaints:** {ops['unresolved_complaints']} of {ops['total_complaints']} total\n"
            f"- **Pending Repairs:** {ops['pending_repairs']} active · **Completed/Verified:** {ops['completed_repairs']}"
        )

    if any(kw in q for kw in ("repair", "fix", "action", "urgent", "immediate", "priority")):
        df = load_detections_df(db_path=db_path)
        if df.empty:
            return (
                f"The detection log is empty. Pending repairs: {ops['pending_repairs']}, "
                f"unresolved complaints: {ops['unresolved_complaints']}."
            )
        sev_norm = _norm_series(df)
        severe_df = df[sev_norm.isin(["CRITICAL", "HIGH"])]
        if severe_df.empty:
            return (
                "No CRITICAL or HIGH-severity potholes are currently logged. "
                f"Pending repairs: {ops['pending_repairs']}; unresolved complaints: {ops['unresolved_complaints']}."
            )
        count = len(severe_df)
        unique_sev = len(deduplicate_detection_records(severe_df))
        latest = severe_df.iloc[0]
        return (
            f"**Immediate Repair Required**\n\n"
            f"- **{count}** Critical/High-severity detection record(s) ({unique_sev} unique visual signature(s)).\n"
            f"- **Unresolved Complaints:** {ops['unresolved_complaints']} · **Pending Repair Work Orders:** {ops['pending_repairs']}\n"
            f"- Most recent: `{latest['timestamp']}` — "
            f"{normalize_severity_label(latest['severity'])} "
            f"(score {float(latest.get('severity_score', 0.0)):.1f}/100, "
            f"conf {latest['confidence'] * 100:.1f}%, "
            f"bbox area {latest['bbox_area']:,.0f} px²).\n\n"
            f"**Suggested inspection actions:**\n"
            f"1. Verify coordinates and dispatch field inspection to P1/P2 hazards.\n"
            f"2. Place temporary warning signage if verified on-site.\n"
            f"3. Record repair assignment and verify completion with post-repair photography."
        )

    if any(kw in q for kw in ("severity", "breakdown", "distribution", "count", "how many", "class")):
        df = load_detections_df(db_path=db_path)
        if df.empty:
            return "The detection log is empty. No severity data available yet."
        sev_norm = _norm_series(df)
        crit = int((sev_norm == "CRITICAL").sum())
        high = int((sev_norm == "HIGH").sum())
        mod = int((sev_norm == "MODERATE").sum())
        low = int((sev_norm == "LOW").sum())
        total = len(df)
        cls_counts = (
            df["damage_class"].fillna("pothole").astype(str).str.lower().value_counts().to_dict()
            if "damage_class" in df.columns
            else {"pothole": total}
        )
        cls_lines = "\n".join(f"- **{k.title()}**: {v}" for k, v in cls_counts.items())
        clean = max(0, 100 - int(crit * 20 + high * 12 + mod * 5 + low * 1))
        return (
            f"**All-time Severity & Damage-Class Breakdown**\n\n"
            f"| Severity | Count | Share |\n"
            f"|----------|-------|-------|\n"
            f"| 🔴 CRITICAL | {crit} | {crit / total * 100:.1f}% |\n"
            f"| 🟠 HIGH | {high} | {high / total * 100:.1f}% |\n"
            f"| 🟡 MODERATE | {mod} | {mod / total * 100:.1f}% |\n"
            f"| 🟢 LOW | {low} | {low / total * 100:.1f}% |\n\n"
            f"**Damage Categories Logged:**\n{cls_lines}\n\n"
            f"**Estimated Clean Road Score: {clean}/100**"
        )

    if any(kw in q for kw in ("safe", "risk", "danger", "condition")):
        df = load_detections_df(db_path=db_path)
        if df.empty:
            return (
                "No detections logged yet (unverified — empty logs do not confirm the "
                "road is hazard-free). Run image/video detection or visual inspection."
            )
        sev_norm = _norm_series(df)
        crit_cnt = int((sev_norm == "CRITICAL").sum())
        high_cnt = int((sev_norm == "HIGH").sum())
        if crit_cnt == 0 and high_cnt == 0:
            return (
                "Current road condition: **Acceptable**. "
                "No CRITICAL or HIGH-severity potholes on record."
            )
        return (
            f"Current road condition: **⚠️ At Risk**. "
            f"{crit_cnt} CRITICAL and {high_cnt} HIGH-severity pothole(s) logged. "
            "Recommend immediate inspection and driver advisories."
        )

    if any(kw in q for kw in ("help", "what can", "capabilit", "do you")):
        return (
            "I'm your **AI Urban Infrastructure Specialist**. I can help you with:\n\n"
            '- 📊 *Summarise today\'s road damage* — try: *"Summarize today\'s detections"*\n'
            '- 🔧 *Repair recommendations* — try: *"What repairs are urgent?"*\n'
            '- 📈 *Severity breakdown* — try: *"Show severity distribution"*\n'
            '- 🛡️ *Safety assessment* — try: *"Is the road safe?"*\n'
            '- 🗺️ *Log context* — try: *"What was detected recently?"*'
        )

    if any(kw in q for kw in ("recent", "latest", "last", "detect")):
        return f"**Recent Detection Log Context**\n\n{log_context}"

    return (
        f'I understand you\'re asking about: *"{user_msg}"*\n\n'
        f"Here's the current log context to help:\n\n{log_context}\n\n"
        "Try asking me to *summarise detections*, *list urgent repairs*, "
        "or *show the severity breakdown*."
    )
