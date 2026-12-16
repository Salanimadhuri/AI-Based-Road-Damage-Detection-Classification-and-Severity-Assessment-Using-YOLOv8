"""Repair Management, Approximate Cost Estimation & Smart Notifications UI (Modules 8 & 9)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from db.repositories import load_detections_df
from services.complaints import list_complaints, list_inspectors
from services.detection import validate_upload_size
from services.notifications import (
    check_unresolved_high_priority_alerts,
    get_notification_settings,
    is_smtp_configured,
    list_notifications,
    update_notification_settings,
)
from services.repairs import (
    REPAIR_PRIORITIES,
    REPAIR_STATUSES,
    create_repair_record,
    estimate_repair_cost,
    get_cost_settings,
    list_repair_records,
    update_cost_settings,
    update_repair_record,
)
from services.severity import SEVERITY_LEVELS


def _safe_load_repair_photo(uploaded_file, label: str) -> Image.Image | None:
    """Validate file size and safely decode an uploaded repair verification photograph."""
    if uploaded_file is None:
        return None
    validate_upload_size(uploaded_file.getvalue(), config.MAX_IMAGE_UPLOAD_MB, label=label)
    raw_img = Image.open(uploaded_file)
    raw_img.load()
    return ImageOps.exif_transpose(raw_img).convert("RGB")


def render_repairs_and_notifications_tab() -> None:
    """Render Repair Management, Cost Estimation, and Smart Notifications workspace."""
    role = st.session_state.get("role", "")
    username = st.session_state.get("username", "")

    if role not in {"Municipality Admin", "Field Inspector"}:
        st.error("Access denied. Administrator or Field Inspector role required.")
        return

    st.subheader("🔧 Repair Management, Cost Estimation & Smart Alerts")
    overdue_sla = check_unresolved_high_priority_alerts(emit_notifications=False)
    if not overdue_sla.empty:
        st.error(
            f"⏰ **High-Priority Unresolved SLA Alert:** {len(overdue_sla)} HIGH/CRITICAL complaint(s) "
            "remain unresolved beyond SLA threshold — prioritize work order dispatch."
        )
    t_repairs, t_cost, t_notifs = st.tabs(
        [
            "🛠️ Repair Work Orders & History",
            "💰 Approximate Cost Estimator & Assumptions",
            "🔔 Smart Notifications & SLA Alerts",
        ]
    )

    # ── Sub-tab 1: Repair Work Orders, Before/After & Verification ───────────
    with t_repairs:
        st.info(
            "💡 **Note:** All repair cost values shown are **approximate estimates** computed from "
            "configurable municipal assumptions until finalized by contractor inspection."
        )

        rep_df = list_repair_records()
        total_rep = len(rep_df)
        completed_cnt = (
            int(rep_df["repair_status"].isin(["Completed", "Verified"]).sum()) if total_rep else 0
        )
        verified_cnt = int((rep_df["repair_status"] == "Verified").sum()) if total_rep else 0
        total_est_cost = float(rep_df["estimated_cost"].sum()) if total_rep else 0.0
        cost_cfg = get_cost_settings()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Work Orders", total_rep)
        m2.metric("Completed / Verified", completed_cnt)
        m3.metric("Verified Repairs", verified_cnt)
        m4.metric("Approx. Est. Total", f"{cost_cfg['currency']} {total_est_cost:,.0f}")

        st.markdown("---")
        with st.expander("➕ Create New Repair Assignment", expanded=(total_rep == 0)):
            inspectors = list_inspectors()
            insp_options = [""] + [i["username"] for i in inspectors]
            comp_df = list_complaints()
            det_df = load_detections_df()

            c1, c2 = st.columns(2)
            with c1:
                comp_choices = {"(None)": None}
                if not comp_df.empty:
                    for _, cr in comp_df.iterrows():
                        comp_choices[f"#{cr['id']} · {cr['complaint_code']} ({cr['status']})"] = int(cr["id"])
                sel_comp_lbl = st.selectbox("Link Citizen Complaint (optional)", list(comp_choices.keys()))
                sel_comp_id = comp_choices[sel_comp_lbl]

                det_choices = {"(None)": None}
                if not det_df.empty:
                    for _, dr in det_df.head(50).iterrows():
                        d_cls = str(dr.get("damage_class") or "pothole")
                        det_choices[f"Det #{dr['id']} · {d_cls} · {dr['severity']} ({dr['timestamp']})"] = int(dr["id"])
                sel_det_lbl = st.selectbox("Link Detection (optional)", list(det_choices.keys()))
                sel_det_id = det_choices[sel_det_lbl]

                sev_choice = st.selectbox("Hazard Severity", list(SEVERITY_LEVELS), index=2)
                p_count = st.number_input("Potholes in Work Order", min_value=1, max_value=50, value=1)

            with c2:
                est_preview = estimate_repair_cost(sev_choice, pothole_count=int(p_count), settings=cost_cfg)
                st.metric(
                    "Approximate Cost Estimate",
                    f"{est_preview['currency']} {est_preview['approximate_cost']:,.2f}",
                    help=est_preview["assumptions"]["disclaimer"],
                )
                st.caption(f"Recommended Priority: `{est_preview['recommended_priority']}`")
                assigned_insp = st.selectbox(
                    "Assign Inspector",
                    insp_options,
                    format_func=lambda x: "(Pending Assignment)" if not x else x,
                    key="new_rep_insp",
                )
                s_date = st.date_input("Planned Start Date", value=date.today(), key="new_rep_start")
                exp_date = st.date_input("Expected Completion Date", value=date.today(), key="new_rep_exp")
                dept_team = st.text_input(
                    "Assigned Department / Crew (optional)",
                    placeholder="e.g. Ward-14 Asphalt Crew",
                    key="new_rep_team",
                )
                before_up = st.file_uploader(
                    "Before-Repair Photo (optional)",
                    type=["jpg", "jpeg", "png"],
                    key="new_rep_before",
                )

            notes_new = st.text_area("Work Order Notes", key="new_rep_notes")
            if st.button("📌 Create Repair Work Order", type="primary"):
                try:
                    before_pil = _safe_load_repair_photo(before_up, "before photo")
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    st.error(f"⚠️ Invalid before-repair image ({exc}). Please upload a valid JPG/PNG.")
                    return
                meta_parts = []
                if dept_team.strip():
                    meta_parts.append(f"Team: {dept_team.strip()}")
                meta_parts.append(f"Expected Completion: {exp_date.isoformat()}")
                if notes_new.strip():
                    meta_parts.append(notes_new.strip())
                created = create_repair_record(
                    severity=sev_choice,
                    pothole_count=int(p_count),
                    complaint_id=sel_comp_id,
                    detection_id=sel_det_id,
                    assigned_inspector=assigned_insp,
                    start_date=s_date.isoformat(),
                    notes=" | ".join(meta_parts),
                    before_image=before_pil,
                )
                st.success(
                    f"✅ Repair Work Order **#{created['id']}** created "
                    f"(Approx. {created['cost_currency']} {created['estimated_cost']:,.2f})."
                )
                st.rerun()

        st.markdown("---")
        st.markdown("### 📋 Maintenance History & Repair Verification")
        if rep_df.empty:
            st.info("No repair work orders created yet.")
        else:
            disp = rep_df[
                [
                    "id",
                    "complaint_code",
                    "assigned_inspector",
                    "repair_priority",
                    "repair_status",
                    "estimated_cost",
                    "cost_currency",
                    "start_date",
                    "completion_date",
                    "verified_by",
                ]
            ].copy()
            disp.columns = [
                "Repair ID",
                "Complaint",
                "Inspector",
                "Priority",
                "Status",
                "Approx. Cost",
                "Currency",
                "Start Date",
                "Completion Date",
                "Verified By",
            ]
            st.dataframe(disp, use_container_width=True, hide_index=True)

            rep_labels = {
                f"Repair #{r['id']} · {r['repair_status']} · {r['repair_priority']}": int(r["id"])
                for _, r in rep_df.iterrows()
            }
            sel_rep_lbl = st.selectbox("Select repair record to update / verify:", list(rep_labels.keys()))
            sel_rep_id = rep_labels[sel_rep_lbl]
            rec = rep_df[rep_df["id"] == sel_rep_id].iloc[0]

            u1, u2 = st.columns(2)
            with u1:
                inspectors = list_inspectors()
                insp_names = [""] + [i["username"] for i in inspectors]
                curr_insp = str(rec["assigned_inspector"] or "")
                insp_idx = insp_names.index(curr_insp) if curr_insp in insp_names else 0

                upd_status = st.selectbox(
                    "Repair Status",
                    REPAIR_STATUSES,
                    index=REPAIR_STATUSES.index(rec["repair_status"])
                    if rec["repair_status"] in REPAIR_STATUSES
                    else 0,
                    key=f"upd_stat_{sel_rep_id}",
                )
                upd_insp = st.selectbox(
                    "Assigned Inspector",
                    insp_names,
                    index=insp_idx,
                    format_func=lambda x: "(Unassigned)" if not x else x,
                    key=f"upd_insp_{sel_rep_id}",
                )
                upd_prio = st.selectbox(
                    "Repair Priority",
                    REPAIR_PRIORITIES,
                    index=REPAIR_PRIORITIES.index(rec["repair_priority"])
                    if rec["repair_priority"] in REPAIR_PRIORITIES
                    else 2,
                    key=f"upd_prio_{sel_rep_id}",
                )
                upd_cost = st.number_input(
                    f"Approximate Cost ({rec['cost_currency']})",
                    min_value=0.0,
                    value=float(rec["estimated_cost"] or 0.0),
                    step=100.0,
                    key=f"upd_cost_{sel_rep_id}",
                )
                upd_start = st.text_input(
                    "Start Date (YYYY-MM-DD)",
                    value=str(rec["start_date"] or ""),
                    key=f"upd_start_{sel_rep_id}",
                )
                upd_comp = st.text_input(
                    "Completion Date (YYYY-MM-DD)",
                    value=str(rec["completion_date"] or ""),
                    key=f"upd_comp_{sel_rep_id}",
                )
                upd_notes = st.text_area(
                    "Maintenance Notes",
                    value=str(rec["notes"] or ""),
                    key=f"upd_notes_{sel_rep_id}",
                )

            with u2:
                st.markdown("**Before & After Repair Verification Photos**")
                before_new = st.file_uploader(
                    "Upload / Replace Before Photo",
                    type=["jpg", "jpeg", "png"],
                    key=f"upd_before_{sel_rep_id}",
                )
                after_new = st.file_uploader(
                    "Upload After-Repair Photo (for verification)",
                    type=["jpg", "jpeg", "png"],
                    key=f"upd_after_{sel_rep_id}",
                )
                p1, p2 = st.columns(2)
                if rec["before_photo_path"] and Path(rec["before_photo_path"]).exists():
                    p1.image(rec["before_photo_path"], caption="Before Repair", use_container_width=True)
                if rec["after_photo_path"] and Path(rec["after_photo_path"]).exists():
                    p2.image(rec["after_photo_path"], caption="After Repair", use_container_width=True)

                if rec["verified_by"]:
                    st.success(f"✅ Verified by `{rec['verified_by']}` at `{rec['verified_at']}`")

            if st.button("💾 Save Repair Update", type="primary"):
                try:
                    b_img = _safe_load_repair_photo(before_new, "before photo")
                    a_img = _safe_load_repair_photo(after_new, "after photo")
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    st.error(f"⚠️ Invalid repair verification image ({exc}).")
                    return
                update_repair_record(
                    sel_rep_id,
                    repair_status=upd_status,
                    assigned_inspector=upd_insp,
                    repair_priority=upd_prio,
                    start_date=upd_start,
                    completion_date=upd_comp,
                    estimated_cost=upd_cost,
                    before_image=b_img,
                    after_image=a_img,
                    verified_by=username if upd_status == "Verified" else None,
                    notes=upd_notes,
                )
                st.success(f"Repair #{sel_rep_id} updated to **{upd_status}**.")
                st.rerun()

    # ── Sub-tab 2: Configurable Approximate Cost Assumptions ─────────────────
    with t_cost:
        st.markdown("### 💰 Configurable Repair Cost Assumptions (Approximate)")
        st.warning(
            "Cost estimates are **approximate** planning figures calculated as: "
            "`(Base Mobilization + Unit Patch Cost × Pothole Count) × (1 + Contingency %)`."
        )
        cfg = get_cost_settings()
        with st.form("cost_settings_form"):
            cc1, cc2 = st.columns(2)
            with cc1:
                currency = st.text_input("Currency Code", value=cfg["currency"])
                base_mob = st.number_input("Base Mobilization Cost", min_value=0.0, value=float(cfg["base_mobilization"]), step=100.0)
                low_c = st.number_input("LOW Severity Patch Cost", min_value=0.0, value=float(cfg["low_patch_cost"]), step=100.0)
                mod_c = st.number_input("MODERATE Severity Patch Cost", min_value=0.0, value=float(cfg["moderate_patch_cost"]), step=100.0)
            with cc2:
                high_c = st.number_input("HIGH Severity Patch Cost", min_value=0.0, value=float(cfg["high_patch_cost"]), step=100.0)
                crit_c = st.number_input("CRITICAL Severity Patch Cost", min_value=0.0, value=float(cfg["critical_patch_cost"]), step=100.0)
                cont_pct = st.number_input("Contingency (%)", min_value=0.0, max_value=100.0, value=float(cfg["contingency_pct"]), step=1.0)

            save_cost_btn = st.form_submit_button("💾 Save Cost Assumptions", disabled=(role != "Municipality Admin"))
            if save_cost_btn:
                update_cost_settings(
                    currency=currency,
                    base_mobilization=base_mob,
                    low_patch_cost=low_c,
                    moderate_patch_cost=mod_c,
                    high_patch_cost=high_c,
                    critical_patch_cost=crit_c,
                    contingency_pct=cont_pct,
                )
                st.success("Approximate cost assumptions updated.")
                st.rerun()

    # ── Sub-tab 3: Smart Notifications & SLA Alerts ──────────────────────────
    with t_notifs:
        st.markdown("### 🔔 Smart Notification Settings & Alert Center")
        if is_smtp_configured():
            st.success("✉️ SMTP email credentials detected from environment variables (`.env`).")
        else:
            st.info(
                "ℹ️ SMTP credentials (`SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`) are not set in `.env`. "
                "Notifications are logged reliably in-app without hardcoded credentials."
            )

        n_cfg = get_notification_settings()
        with st.form("notif_settings_form"):
            nc1, nc2 = st.columns(2)
            with nc1:
                email_enabled = st.checkbox("Enable SMTP Email Dispatch", value=bool(n_cfg["email_enabled"]))
                recipient = st.text_input("Default Municipal Alert Recipient", value=n_cfg["alert_recipient"])
                sla_hours = st.number_input("High-Priority Unresolved SLA (hours)", min_value=1, max_value=720, value=int(n_cfg["unresolved_sla_hours"]))
            with nc2:
                n_crit = st.checkbox("Alert on Critical Pothole Detections", value=bool(n_cfg["notify_critical_pothole"]))
                n_ver = st.checkbox("Notify Citizen When Complaint Verified", value=bool(n_cfg["notify_complaint_verified"]))
                n_rep = st.checkbox("Notify on Repair Status Changes", value=bool(n_cfg["notify_repair_status_change"]))
                n_sla = st.checkbox("Alert on Unresolved High-Priority SLA", value=bool(n_cfg["notify_unresolved_high_priority"]))

            if st.form_submit_button("💾 Save Notification Settings", disabled=(role != "Municipality Admin")):
                update_notification_settings(
                    email_enabled=email_enabled,
                    alert_recipient=recipient,
                    notify_critical_pothole=n_crit,
                    notify_complaint_verified=n_ver,
                    notify_repair_status_change=n_rep,
                    notify_unresolved_high_priority=n_sla,
                    unresolved_sla_hours=int(sla_hours),
                )
                st.success("Notification settings saved.")
                st.rerun()

        st.markdown("---")
        st.markdown("#### ⏱️ Unresolved High-Priority Complaints (SLA Watch)")
        overdue_df = check_unresolved_high_priority_alerts(emit_notifications=False)
        if overdue_df.empty:
            st.success(f"No unresolved HIGH/CRITICAL complaints older than {n_cfg['unresolved_sla_hours']} hours.")
        else:
            st.warning(f"⚠️ {len(overdue_df)} high-priority complaint(s) exceeded the {n_cfg['unresolved_sla_hours']}h SLA.")
            st.dataframe(overdue_df, use_container_width=True, hide_index=True)
            if st.button("📢 Emit SLA Escalation Alerts"):
                check_unresolved_high_priority_alerts(emit_notifications=True)
                st.success("SLA escalation alerts logged/dispatched.")
                st.rerun()

        st.markdown("---")
        st.markdown("#### 📜 Notification Log")
        notif_df = list_notifications(limit=50)
        if notif_df.empty:
            st.info("No notifications recorded yet.")
        else:
            st.dataframe(
                notif_df[
                    ["id", "created_at", "event_type", "subject", "channel", "status", "recipient_email"]
                ],
                use_container_width=True,
                hide_index=True,
            )
