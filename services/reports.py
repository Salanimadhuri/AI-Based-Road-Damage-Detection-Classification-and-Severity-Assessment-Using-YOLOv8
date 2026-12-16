"""Downloadable PDF Road Safety Inspection Report generator (fpdf2)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from services.analytics import build_full_analytics_bundle
from services.risk_model import PROTOTYPE_DISCLAIMER


def _safe_text(value: object, max_len: int | None = None) -> str:
    """Sanitize Unicode strings for built-in PDF Latin-1 core fonts."""
    text = str(value or "")
    replacements = {
        "—": "-",
        "–": "-",
        "·": "|",
        "•": "*",
        "²": "^2",
        "≥": ">=",
        "≤": "<=",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "₹": "INR ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = text.encode("latin-1", errors="ignore").decode("latin-1")
    if max_len is not None and len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


class _RoadSafetyPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(45, 55, 72)
        self.cell(
            0,
            8,
            "AI Smart Road Safety & Pothole Inspection Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="L",
        )
        self.set_draw_color(190, 195, 205)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 128, 140)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def _section_title(pdf: FPDF, title: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 41, 59)
    pdf.set_fill_color(238, 242, 255)
    pdf.cell(0, 8, _safe_text(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
    pdf.ln(2)


def generate_inspection_pdf_report(
    *,
    generated_by: str = "admin",
    granularity: str = "Daily",
    include_snapshots: bool = True,
    db_path: Path | str | None = None,
) -> bytes:
    """Build a multi-section PDF inspection report and return raw PDF bytes."""
    bundle = build_full_analytics_bundle(granularity=granularity, db_path=db_path)
    det_df = bundle["detections_df"]
    sev_df = bundle["severity_dist"]
    loc_df = bundle["location_stats"]
    risk_df = bundle["risk_df"]
    cmp_stats = bundle["complaint_stats"]
    rep_stats = bundle["repair_cost_stats"]

    pdf = _RoadSafetyPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Title block
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        0,
        10,
        "Municipal Road Safety & Pothole Inspection Report",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(71, 85, 105)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.cell(
        0,
        6,
        _safe_text(f"Generated: {now_str} | Prepared By: {generated_by} | Trend View: {granularity} | UN SDG 11"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    # 1. Executive Summary
    _section_title(pdf, "1. Executive Summary")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 41, 59)
    crit_high = int(sev_df[sev_df["severity"].isin(["CRITICAL", "HIGH"])]["count"].sum())
    summary_lines = [
        f"Total Road-Damage Records Logged: {len(det_df)} (Unique Visual Signatures: {bundle.get('unique_detections_count', len(det_df))}, Critical & High: {crit_high})",
        f"Verified GPS-Tagged Hazards: {bundle.get('verified_gps_count', 0)}",
        f"Citizen Complaints: {cmp_stats['total']} (Resolved: {cmp_stats['resolved']}, Pending: {cmp_stats['pending']}, Resolution Rate: {cmp_stats['resolution_rate_pct']}%)",
        f"Repair Work Orders: {rep_stats['total_repairs']} (Completed/Verified: {rep_stats['completed_verified']})",
        f"Approximate Estimated Repair Cost: {rep_stats['currency']} {rep_stats['total_approx_cost']:,.2f} (Avg: {rep_stats['currency']} {rep_stats['avg_approx_cost']:,.2f})",
    ]
    for line in summary_lines:
        pdf.cell(0, 6, _safe_text(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if "damage_class_dist" in bundle:
        cls_parts = [
            f"{r['damage_class']}: {int(r['count'])}"
            for _, r in bundle["damage_class_dist"].iterrows()
            if int(r["count"]) > 0
        ]
        cls_text = ", ".join(cls_parts) if cls_parts else "None logged"
        pdf.cell(0, 6, _safe_text(f"7-Class Breakdown: {cls_text}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(0, 5, _safe_text(f"Cost Note: {rep_stats['disclaimer']}"))

    # 2. Severity Distribution
    _section_title(pdf, "2. Pothole Severity Distribution")
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.cell(50, 7, "Severity Level", border=1)
    pdf.cell(40, 7, "Count", border=1)
    pdf.cell(40, 7, "Share (%)", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    for _, r in sev_df.iterrows():
        pdf.cell(50, 6.5, _safe_text(r["severity"]), border=1)
        pdf.cell(40, 6.5, str(r["count"]), border=1)
        pdf.cell(40, 6.5, f"{r['share_pct']:.1f}%", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # 3. Location-wise Damage Statistics
    _section_title(pdf, "3. Location-Wise Road Damage & Complaints (Top 10)")
    if loc_df.empty:
        pdf.set_font("Helvetica", "I", 9.5)
        pdf.cell(0, 6, "No location-tagged records available yet.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(85, 7, "Location / Address", border=1)
        pdf.cell(25, 7, "Detections", border=1)
        pdf.cell(28, 7, "High/Crit", border=1)
        pdf.cell(25, 7, "Avg Score", border=1)
        pdf.cell(25, 7, "Complaints", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 8.5)
        for _, r in loc_df.head(10).iterrows():
            pdf.cell(85, 6.5, _safe_text(r["location"], max_len=44), border=1)
            pdf.cell(25, 6.5, str(r["detections"]), border=1)
            pdf.cell(28, 6.5, str(r["high_critical"]), border=1)
            pdf.cell(25, 6.5, f"{r['avg_severity_score']:.1f}", border=1)
            pdf.cell(25, 6.5, str(r["complaints"]), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # 4. Road Risk Analysis (Prototype ML)
    _section_title(pdf, "4. Road Risk Analysis (Prototype ML)")
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(0, 5, _safe_text(PROTOTYPE_DISCLAIMER))
    pdf.set_text_color(30, 41, 59)
    if risk_df.empty:
        pdf.set_font("Helvetica", "I", 9.5)
        pdf.cell(0, 6, "No road segments aggregated yet.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    else:
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(75, 7, "Road Segment", border=1)
        pdf.cell(25, 7, "Risk Score", border=1)
        pdf.cell(30, 7, "Risk Class", border=1)
        pdf.cell(58, 7, "Inspection Priority", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 8.5)
        for _, r in risk_df.head(8).iterrows():
            pdf.cell(75, 6.5, _safe_text(r["segment_label"], max_len=38), border=1)
            pdf.cell(25, 6.5, f"{r['road_risk_score']:.1f}/100", border=1)
            pdf.cell(30, 6.5, _safe_text(r["risk_class"]), border=1)
            pdf.cell(58, 6.5, _safe_text(r["inspection_priority"], max_len=30), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # 5. Hazard Snapshot Evidence (if available)
    if include_snapshots and not det_df.empty and "snapshot_path" in det_df.columns:
        valid_snaps = [
            (r["id"], r["severity"], r["snapshot_path"])
            for _, r in det_df.iterrows()
            if r["snapshot_path"] and Path(str(r["snapshot_path"])).exists()
        ][:4]
        if valid_snaps:
            _section_title(pdf, "5. High/Critical Pothole Snapshot Evidence")
            x_positions = [12, 108]
            y_start = pdf.get_y()
            for idx, (det_id, sev, spath) in enumerate(valid_snaps):
                col = idx % 2
                if idx > 0 and col == 0:
                    y_start += 56
                    if y_start > 235:
                        pdf.add_page()
                        y_start = pdf.get_y()
                x = x_positions[col]
                try:
                    pdf.image(str(spath), x=x, y=y_start, w=82, h=46)
                    pdf.set_xy(x, y_start + 47)
                    pdf.set_font("Helvetica", "", 8)
                    pdf.cell(82, 5, _safe_text(f"Detection #{det_id} ({sev})"))
                except Exception:
                    continue

    return bytes(pdf.output())
