"""Municipal Admin & Operations Dashboard UI (Module 7)."""

from __future__ import annotations

from pathlib import Path

import plotly.express as px
import streamlit as st

from db.repositories import load_detections_df
from services.complaints import (
    COMPLAINT_STATUSES,
    get_admin_dashboard_summary,
    list_complaints,
    list_inspectors,
    update_complaint_status,
)
from services.severity import compute_road_condition_score, format_severity_badge


def render_admin_dashboard_tab() -> None:
    """Render the Municipal Admin / Field Operations Dashboard."""
    role = st.session_state.get("role", "")
    username = st.session_state.get("username", "")

    if role not in {"Municipality Admin", "Field Inspector"}:
        st.error("Access denied. Administrator or Field Inspector credentials required.")
        return

    st.subheader("🏛️ Municipal Road Safety Operations Dashboard")
    summary = get_admin_dashboard_summary()

    # ── KPIs (Section 15: Detection, RCI, Complaints, Repairs & Map) ─────────
    rci = summary["rci"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Detection Records", summary["total_potholes"])
    k2.metric("Unique Inspections (Est.)", summary["unique_inspections"])
    k3.metric("High & Critical", summary["high_critical_potholes"])
    k4.metric(
        "Road Condition Index (RCI)",
        f"{rci['display_value']} ({rci['rci_category']})"
        if rci["condition_score"] is not None
        else "Unassessed",
        help=rci["explanation"],
    )

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Pending Complaints", summary["pending_complaints"])
    k6.metric("Repairs In Progress", summary["repairs_in_progress"])
    k7.metric("Completed / Verified Repairs", summary["repairs_completed"])
    k8.metric("Verified Mapped Hazards", summary["verified_mapped_hazards"])

    # ── Immediate Detection Severity Warning (separate from Prototype ML) ────
    if summary["high_critical_potholes"] > 0:
        st.error(
            f"🚨 **Immediate Detection Severity Warning:** {summary['high_critical_potholes']} "
            f"High/Critical pothole detection(s) logged (Road Condition Score: "
            f"**{rci['display_value']} / 100 — {rci['rci_category']}**). "
            "Immediate surface inspection is advised based on AI visual severity, "
            "independent of the long-term Prototype ML segment risk model."
        )
    elif summary["total_potholes"] > 0:
        st.warning(
            f"⚠️ **Detection Severity Status:** {summary['total_potholes']} detection(s) logged "
            f"(Road Condition Score: **{rci['display_value']} / 100 — {rci['rci_category']}**)."
        )

    cls_counts = rci.get("damage_class_counts") or {}
    if summary["total_potholes"] > 0 and cls_counts:
        cls_badges = " · ".join(f"**{k.title()}**: {v}" for k, v in cls_counts.items() if v > 0)
        if cls_badges:
            st.caption(f"🏷️ **Logged Damage Classes:** {cls_badges}")

    st.markdown("---")

    # ── Road Risk Stats & Detection Trends ───────────────────────────────────
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("### 📈 Detection Trends Over Time")
        trends_df = summary["detection_trends"]
        if trends_df.empty:
            st.info("No detection trend data yet.")
        else:
            fig = px.area(
                trends_df,
                x="date",
                y="detections",
                markers=True,
                title="Daily Pothole Detections",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)

    with c_right:
        st.markdown("### 🛣️ Road Risk Statistics (Prototype ML)")
        rs = summary["risk_stats"]
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Segments", rs["total_segments"])
        r2.metric("High-Risk", rs["high_risk"])
        r3.metric("Medium-Risk", rs["medium_risk"])
        r4.metric("Avg Score", f"{rs['avg_risk_score']:.1f}")

        st.markdown("### 📍 Location-Wise Reports")
        loc_df = summary["location_reports"]
        if loc_df.empty:
            st.info("No location-wise reports yet.")
        else:
            disp_loc = loc_df.copy()
            disp_loc.columns = ["Location", "Detections", "High/Critical", "Avg Score", "Complaints"]
            st.dataframe(disp_loc, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Complaint Management & Inspector Assignment ──────────────────────────
    st.markdown("### 📋 Complaint Triage, Inspector Assignment & Status Updates")

    f1, f2 = st.columns([2, 2])
    with f1:
        status_filter = st.multiselect(
            "Filter complaints by status:",
            COMPLAINT_STATUSES,
            default=COMPLAINT_STATUSES,
            key="adm_status_filter",
        )
    with f2:
        search_q = st.text_input(
            "Search complaint code, title, citizen, or address:",
            placeholder="CMP-2026... or MG Road",
            key="adm_search_q",
        )

    inspector_filter = username if role == "Field Inspector" else None
    if role == "Field Inspector":
        only_mine = st.checkbox("Show only complaints assigned to me", value=False, key="insp_only_mine")
        inspector_filter = username if only_mine else None

    comp_df = list_complaints(
        assigned_inspector=inspector_filter,
        status_filter=status_filter,
        search_query=search_q,
    )

    if comp_df.empty:
        st.info("No citizen complaints match the current filter.")
        return

    show_tbl = comp_df[
        [
            "id",
            "complaint_code",
            "citizen_username",
            "title",
            "severity_level",
            "severity_score",
            "status",
            "assigned_inspector",
            "address",
            "created_at",
        ]
    ].copy()
    show_tbl.columns = [
        "ID",
        "Code",
        "Citizen",
        "Title",
        "Severity",
        "Score",
        "Status",
        "Inspector",
        "Address",
        "Submitted",
    ]
    st.dataframe(show_tbl, use_container_width=True, hide_index=True)

    # Action panel for selected complaint
    st.markdown("#### 🛠️ Manage Selected Complaint")
    options = {
        f"#{r['id']} · {r['complaint_code']} — {r['title']} [{r['status']}]": int(r["id"])
        for _, r in comp_df.iterrows()
    }
    selected_label = st.selectbox("Select complaint to manage:", list(options.keys()), key="adm_sel_cmp")
    selected_id = options[selected_label]
    selected_row = comp_df[comp_df["id"] == selected_id].iloc[0]

    d1, d2 = st.columns([1.4, 1])
    with d1:
        st.markdown(
            f"**Complaint:** `{selected_row['complaint_code']}` · "
            f"**Severity:** {format_severity_badge(selected_row['severity_level'])} "
            f"({float(selected_row['severity_score']):.1f}/100)",
            unsafe_allow_html=True,
        )
        st.write(f"**Citizen:** `{selected_row['citizen_username']}` · **Title:** {selected_row['title']}")
        st.write(f"**Description:** {selected_row['description']}")
        if selected_row["address"]:
            st.write(f"**Address:** {selected_row['address']}")
        if selected_row["photo_path"] and Path(selected_row["photo_path"]).exists():
            st.image(selected_row["photo_path"], caption="Submitted Evidence Photo", width=360)

    with d2:
        inspectors = list_inspectors()
        insp_names = [""] + [i["username"] for i in inspectors]
        curr_insp = str(selected_row["assigned_inspector"] or "")
        insp_idx = insp_names.index(curr_insp) if curr_insp in insp_names else 0

        new_status = st.selectbox(
            "Update Status:",
            COMPLAINT_STATUSES,
            index=COMPLAINT_STATUSES.index(selected_row["status"]),
            key=f"adm_status_{selected_id}",
        )

        if role == "Municipality Admin":
            assigned_insp = st.selectbox(
                "Assign Field Inspector:",
                insp_names,
                index=insp_idx,
                format_func=lambda x: "(Unassigned)" if not x else x,
                key=f"adm_insp_{selected_id}",
            )
        else:
            assigned_insp = curr_insp
            st.text_input("Assigned Inspector", value=curr_insp or "(Unassigned)", disabled=True)

        det_df_link = load_detections_df()
        det_link_choices = {"(Do not change / None)": None}
        if not det_df_link.empty:
            for _, dr in det_df_link.head(50).iterrows():
                d_cls = str(dr.get("damage_class") or "pothole")
                det_link_choices[
                    f"Det #{int(dr['id'])} · {d_cls} · {dr['severity']} ({dr['timestamp']})"
                ] = int(dr["id"])
        linked_det_lbl = st.selectbox(
            "Link Detection Record (optional):",
            list(det_link_choices.keys()),
            key=f"adm_link_det_{selected_id}",
        )
        linked_det_id = det_link_choices[linked_det_lbl]

        admin_notes = st.text_area(
            "Municipal / Inspection Notes:",
            value=str(selected_row["admin_notes"] or ""),
            key=f"adm_notes_{selected_id}",
        )

        if st.button("💾 Save Complaint Update", type="primary", use_container_width=True):
            updated = update_complaint_status(
                selected_id,
                new_status=new_status,
                admin_notes=admin_notes,
                assigned_inspector=assigned_insp,
                linked_detection_id=linked_det_id,
            )
            st.success(
                f"Updated `{updated['complaint_code']}` → Status: **{updated['status']}**"
                + (f" · Inspector: `{updated['assigned_inspector']}`" if updated["assigned_inspector"] else "")
            )
            st.rerun()
