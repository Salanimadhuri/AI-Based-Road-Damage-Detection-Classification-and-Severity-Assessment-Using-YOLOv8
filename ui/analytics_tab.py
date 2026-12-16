"""Advanced Analytics & Downloadable CSV/PDF Reports UI (Module 10)."""

from __future__ import annotations

import os
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from db.repositories import clear_detections
from services.analytics import build_full_analytics_bundle
from services.reports import generate_inspection_pdf_report
from services.severity import normalize_severity_label


def _dark_plotly_layout(fig, height: int = 330):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=12, r=12, t=42, b=12),
    )
    return fig


def render_analytics_tab() -> None:
    """Render comprehensive Analytics, Plotly Visualizations, CSV & PDF Reports."""
    st.subheader("📊 Advanced Analytics & Inspection Reports")

    granularity = st.radio(
        "Detection Report Granularity:",
        ["Daily", "Weekly", "Monthly"],
        horizontal=True,
        key="analytics_granularity",
    )

    bundle = build_full_analytics_bundle(granularity=granularity)
    det_df = bundle["detections_df"]
    comp_df = bundle["complaints_df"]
    rep_df = bundle["repairs_df"]
    risk_df = bundle["risk_df"]
    trends_df = bundle["period_trends"]
    sev_df = bundle["severity_dist"]
    cls_df = bundle.get("damage_class_dist")
    loc_df = bundle["location_stats"]
    cmp_stats = bundle["complaint_stats"]
    rep_stats = bundle["repair_cost_stats"]

    # ── Top KPIs ─────────────────────────────────────────────────────────────
    crit_high_cnt = int(sev_df[sev_df["severity"].isin(["CRITICAL", "HIGH"])]["count"].sum())
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Detections", len(det_df))
    k2.metric("Unique Inspections (Est.)", bundle.get("unique_detections_count", len(det_df)))
    k3.metric("Critical & High", crit_high_cnt)
    k4.metric("Verified Geolocated", bundle.get("verified_gps_count", 0))
    k5.metric("Pending Repairs", bundle.get("pending_repairs_count", 0))
    k6.metric(
        "Resolution Rate",
        f"{cmp_stats['resolution_rate_pct']:.1f} %",
        help=f"Citizen Complaints: {cmp_stats['total']} | {rep_stats['disclaimer']}",
    )

    st.markdown("---")

    # ── Export Downloads (CSV + PDF) ─────────────────────────────────────────
    st.markdown("### 📥 Export Reports (CSV & PDF)")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(
            "⬇️ Detections CSV",
            data=det_df.to_csv(index=False).encode("utf-8"),
            file_name="pothole_detections.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=det_df.empty,
        )
    with d2:
        st.download_button(
            "⬇️ Complaints CSV",
            data=comp_df.to_csv(index=False).encode("utf-8"),
            file_name="citizen_complaints.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=comp_df.empty,
        )
    with d3:
        st.download_button(
            "⬇️ Repairs & Costs CSV",
            data=rep_df.to_csv(index=False).encode("utf-8"),
            file_name="repair_records.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=rep_df.empty,
        )
    with d4:
        with st.spinner("Preparing PDF report..."):
            pdf_bytes = generate_inspection_pdf_report(
                generated_by=st.session_state.get("username", "admin"),
                granularity=granularity,
            )
        st.download_button(
            "📄 PDF Inspection Report",
            data=pdf_bytes,
            file_name=f"road_safety_inspection_{granularity.lower()}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

    if det_df.empty and comp_df.empty and rep_df.empty:
        st.info("No detection, complaint, or repair data logged yet. Run detections or submit complaints to populate charts.")
        return

    st.markdown("---")

    # ── Period Trends & Severity Distribution ────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"### 📅 {granularity} Detection Report")
        if trends_df.empty:
            st.info("No timestamped detections available yet.")
        else:
            melted = trends_df.melt(
                id_vars=["period"],
                value_vars=["critical_high", "moderate_low"],
                var_name="Category",
                value_name="Detections",
            )
            melted["Category"] = melted["Category"].map(
                {"critical_high": "Critical / High", "moderate_low": "Moderate / Low"}
            )
            fig_trend = px.bar(
                melted,
                x="period",
                y="Detections",
                color="Category",
                barmode="stack",
                color_discrete_map={"Critical / High": "#ef4444", "Moderate / Low": "#22c55e"},
                title=f"{granularity} Pothole Detections",
            )
            st.plotly_chart(_dark_plotly_layout(fig_trend), use_container_width=True)

    with c2:
        st.markdown("### 🎯 Severity Distribution")
        fig_sev = px.pie(
            sev_df,
            names="severity",
            values="count",
            hole=0.48,
            color="severity",
            color_discrete_map={
                "LOW": "#22c55e",
                "MODERATE": "#facc15",
                "HIGH": "#f97316",
                "CRITICAL": "#ef4444",
            },
            title="4-Tier Severity Breakdown",
        )
        st.plotly_chart(_dark_plotly_layout(fig_sev), use_container_width=True)

    if cls_df is not None and not cls_df.empty:
        st.markdown("### 🛣️ Unified 7-Class Road-Damage Distribution")
        fig_cls = px.bar(
            cls_df,
            x="damage_class",
            y="count",
            color="damage_class",
            title="Detections Across Unified 7-Class Taxonomy (0–6)",
            labels={"damage_class": "Damage Class", "count": "Detections"},
        )
        st.plotly_chart(_dark_plotly_layout(fig_cls, height=300), use_container_width=True)

    st.markdown("---")

    # ── Location-wise Damage & Road Risk Analysis ────────────────────────────
    l_col, r_col = st.columns(2)
    with l_col:
        st.markdown("### 📍 Location-Wise Damage Statistics")
        if loc_df.empty:
            st.info("No location statistics yet.")
        else:
            fig_loc = px.bar(
                loc_df.head(10),
                x="detections",
                y="location",
                color="avg_severity_score",
                orientation="h",
                color_continuous_scale="YlOrRd",
                title="Top Locations by Detection Count",
            )
            fig_loc.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(_dark_plotly_layout(fig_loc), use_container_width=True)
            st.dataframe(loc_df, use_container_width=True, hide_index=True)

    with r_col:
        st.markdown("### 🛣️ Road Risk Analysis (Prototype ML)")
        if risk_df.empty:
            st.info("No road risk segments computed yet.")
        else:
            risk_counts = risk_df["risk_class"].value_counts().reset_index()
            risk_counts.columns = ["Risk Class", "Segments"]
            fig_risk = px.bar(
                risk_counts,
                x="Risk Class",
                y="Segments",
                color="Risk Class",
                color_discrete_map={
                    "Low-risk": "#22c55e",
                    "Medium-risk": "#facc15",
                    "High-risk": "#ef4444",
                },
                title="Road Segments by Predicted Risk Class (Prototype)",
            )
            st.plotly_chart(_dark_plotly_layout(fig_risk), use_container_width=True)
            st.dataframe(
                risk_df[["segment_label", "road_risk_score", "risk_class", "inspection_priority"]].head(10),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("---")

    # ── Complaint Resolution & Repair Cost Analysis ──────────────────────────
    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("### 📣 Complaint Resolution Statistics")
        if cmp_stats["total"] == 0:
            st.info("No citizen complaints submitted yet.")
        else:
            fig_cmp = px.bar(
                cmp_stats["by_status"],
                x="status",
                y="count",
                color="status",
                title=f"Complaints by Status (Resolution Rate: {cmp_stats['resolution_rate_pct']}%)",
            )
            st.plotly_chart(_dark_plotly_layout(fig_cmp), use_container_width=True)

    with cc2:
        st.markdown("### 💰 Repair Cost Analysis (Approximate)")
        if rep_stats["total_repairs"] == 0:
            st.info("No repair work orders recorded yet.")
        else:
            st.caption(rep_stats["disclaimer"])
            fig_cost = px.bar(
                rep_stats["by_status"],
                x="repair_status",
                y="approx_cost",
                text_auto=".0f",
                title=f"Approximate Cost by Repair Status ({rep_stats['currency']})",
            )
            st.plotly_chart(_dark_plotly_layout(fig_cost), use_container_width=True)

    # ── Detection Log & Snapshot Gallery ─────────────────────────────────────
    if not det_df.empty:
        st.markdown("---")
        st.subheader("📄 Detailed Detection Log")
        disp = det_df[
            [
                "id",
                "timestamp",
                "damage_class",
                "confidence",
                "severity",
                "severity_score",
                "bbox_area",
                "source",
                "address",
                "track_id",
            ]
        ].copy()
        disp["damage_class"] = disp["damage_class"].fillna("pothole").astype(str).str.title()
        disp["severity"] = disp["severity"].apply(normalize_severity_label)
        disp["confidence"] = disp["confidence"].apply(lambda v: f"{v * 100:.1f} %")
        disp["severity_score"] = disp["severity_score"].apply(lambda v: f"{float(v or 0):.1f}/100")
        disp["bbox_area"] = disp["bbox_area"].apply(lambda v: f"{v:,.0f} px²")
        disp["address"] = disp["address"].fillna("").replace("", "—")
        disp.columns = [
            "ID",
            "Timestamp",
            "Damage Class",
            "Confidence",
            "Severity",
            "Score",
            "BBox Area",
            "Source",
            "Location / Address",
            "Track ID",
        ]
        st.dataframe(disp, use_container_width=True, hide_index=True)

        snap_files = []
        if config.SNAPSHOT_DIR.is_dir():
            snap_files = sorted(
                [f for f in os.listdir(config.SNAPSHOT_DIR) if f.lower().endswith(".jpg")],
                reverse=True,
            )

        if snap_files:
            st.markdown("---")
            st.subheader(f"🖼️ High & Critical Snapshots ({len(snap_files)} archived)")
            cols = st.columns(4)
            for i, fname in enumerate(snap_files[:12]):
                with cols[i % 4]:
                    fpath = config.SNAPSHOT_DIR / fname
                    st.image(str(fpath), caption=fname, use_container_width=True)

    if st.session_state.get("role") == "Municipality Admin" and not det_df.empty:
        st.markdown("---")
        if st.button("🗑️ Clear Detection Log", type="secondary"):
            clear_detections()
            st.success("Detection log cleared.")
            st.rerun()
