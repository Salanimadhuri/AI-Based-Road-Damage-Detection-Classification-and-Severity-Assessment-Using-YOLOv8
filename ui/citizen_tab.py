"""Citizen Complaint Portal UI (Module 6)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from services.complaints import (
    COMPLAINT_STATUSES,
    STATUS_BADGE_COLORS,
    list_complaints,
    submit_complaint,
)
from services.detection import load_model, run_detection, validate_upload_size
from services.dual_detector import get_dual_model_status, load_secondary_model, run_dual_detection
from services.geolocation import reverse_geocode
from services.severity import format_severity_badge
from ui.gps_widget import render_gps_selector


def _status_badge_html(status: str) -> str:
    col = STATUS_BADGE_COLORS.get(status, "#94a3b8")
    return (
        f'<span style="display:inline-block;padding:3px 10px;border-radius:12px;'
        f'font-size:0.78rem;font-weight:700;color:{col};background:{col}22;'
        f'border:1px solid {col}55;">{status}</span>'
    )


def render_citizen_portal_tab(
    conf_threshold: float,
    on_metrics_changed: Callable[[], None] | None = None,
) -> None:
    """Render the Citizen Complaint Submission and Status Tracking Portal."""
    st.subheader("📣 Citizen Road Hazard Complaint Portal")
    st.markdown(
        "Report potholes with photographic evidence and GPS location, and track municipal repair progress."
    )

    username = st.session_state.get("username", "")
    sub_tab, hist_tab = st.tabs(["📝 Submit Complaint", "📋 My Complaint History & Tracking"])

    with sub_tab:
        title = st.text_input(
            "Complaint Title",
            placeholder="e.g. Deep pothole near school crossing on MG Road",
            key="cmp_title",
        )
        road_name = st.text_input(
            "Road / Street Name (optional)",
            placeholder="e.g. MG Road, Outer Ring Road",
            key="cmp_road_name",
        )
        description = st.text_area(
            "Describe Road Damage",
            placeholder="Describe hazard size, lane impact, waterlogging, or traffic risk...",
            key="cmp_desc",
        )
        photo_file = st.file_uploader(
            "Upload Pothole Photograph (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            key="cmp_photo",
        )
        run_ai_scan = st.checkbox(
            "Run YOLOv8 AI Verification & Severity Assessment on uploaded photo",
            value=True,
            key="cmp_ai_scan",
        )

        orig_img = None
        raw_exif_img = None
        annotated_img = None
        detections: list[dict] = []
        photo_invalid = False

        if photo_file is not None:
            try:
                validate_upload_size(photo_file.getvalue(), config.MAX_IMAGE_UPLOAD_MB, label="photo")
                raw_exif_img = Image.open(photo_file)
                raw_exif_img.load()
                orig_img = ImageOps.exif_transpose(raw_exif_img).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                photo_invalid = True
                orig_img = None
                raw_exif_img = None
                st.error(
                    f"⚠️ Uploaded file is not a valid or supported image ({exc}). "
                    "Please upload a valid JPG, JPEG, or PNG photo."
                )

            if orig_img is not None:
                if run_ai_scan:
                    try:
                        model = load_model()
                        dual_info = get_dual_model_status()
                        distress_model = (
                            load_secondary_model()
                            if (dual_info["secondary_available"] and st.session_state.get("use_dual_model", True))
                            else None
                        )
                        with st.spinner("🔍 Running AI verification on uploaded photo..."):
                            if distress_model is not None:
                                dual_res = run_dual_detection(
                                    orig_img,
                                    model,
                                    distress_model=distress_model,
                                    pothole_conf=conf_threshold,
                                    distress_conf=conf_threshold,
                                )
                                annotated_img = dual_res["annotated_image"]
                                detections = dual_res["detections"]
                            else:
                                annotated_img, detections = run_detection(orig_img, model, conf_threshold)
                        c1, c2 = st.columns(2)
                        with c1:
                            st.image(orig_img, caption="Uploaded Photo", use_container_width=True)
                        with c2:
                            st.image(annotated_img, caption="AI Verification Preview", use_container_width=True)

                        if detections:
                            peak = max(detections, key=lambda d: d["severity_score"])
                            st.success(
                                f"AI detected **{len(detections)}** hazard(s) — "
                                f"Peak Severity: **{peak['severity']} ({peak['severity_score']}/100)**"
                            )
                        else:
                            st.warning(
                                "AI detected 0 potholes at current threshold (this does not certify the road is safe). "
                                "You can lower the confidence threshold or submit for manual review."
                            )
                    except Exception as exc:
                        st.error(f"❌ AI verification failed: {exc}")
                        st.image(orig_img, caption="Uploaded Photo (AI Preview Unavailable)", use_container_width=True)
                else:
                    st.image(orig_img, caption="Uploaded Photo", use_container_width=True)

        lat, lon, address, is_sim = render_gps_selector("cmp_gps", uploaded_image=raw_exif_img)

        if st.button("📨 Submit Complaint", type="primary", use_container_width=True, disabled=photo_invalid):
            try:
                resolved_addr = address
                if lat is not None and lon is not None and not resolved_addr:
                    resolved_addr = reverse_geocode(lat, lon, is_simulated=bool(is_sim))["address"]
                if road_name.strip():
                    resolved_addr = (
                        f"{road_name.strip()} — {resolved_addr}" if resolved_addr else road_name.strip()
                    )

                created = submit_complaint(
                    citizen_username=username,
                    title=title,
                    description=description,
                    original_image=orig_img,
                    annotated_image=annotated_img,
                    detections=detections,
                    latitude=lat,
                    longitude=lon,
                    address=resolved_addr,
                    is_simulated_location=is_sim,
                    also_log_detections=True,
                )
                if detections and on_metrics_changed is not None:
                    on_metrics_changed()
                st.success(
                    f"✅ Complaint **{created['complaint_code']}** submitted successfully! "
                    f"Initial Status: **{created['status']}**."
                )
            except ValueError as exc:
                st.error(str(exc))

    with hist_tab:
        role = st.session_state.get("role", "")
        view_user = None if role == "Municipality Admin" else username
        status_sel = st.multiselect(
            "Filter by status:",
            COMPLAINT_STATUSES,
            default=COMPLAINT_STATUSES,
            key="cmp_hist_status",
        )
        comp_df = list_complaints(citizen_username=view_user, status_filter=status_sel)

        if comp_df.empty:
            st.info("No complaints found matching your filters.")
            return

        st.markdown(f"**{len(comp_df)}** complaint(s) found.")
        for _, row in comp_df.iterrows():
            header = (
                f"{row['complaint_code']} · {row['title']} · "
                f"[{row['status']}] · {row['created_at']}"
            )
            with st.expander(header, expanded=False):
                st.markdown(
                    f"**Status:** {_status_badge_html(row['status'])} &nbsp;&nbsp; "
                    f"**AI Severity:** {format_severity_badge(row['severity_level'])} "
                    f"({float(row['severity_score']):.1f}/100)",
                    unsafe_allow_html=True,
                )
                # Lifecycle progress bar for non-rejected complaints
                if row["status"] != "Rejected":
                    track_order = [s for s in COMPLAINT_STATUSES if s != "Rejected"]
                    idx = track_order.index(row["status"]) if row["status"] in track_order else 0
                    st.progress((idx + 1) / len(track_order), text=f"Stage {idx + 1}/{len(track_order)}: {row['status']}")

                st.write(f"**Description:** {row['description']}")
                loc_tag = "🧪 SIMULATED TEST" if int(row["is_simulated_location"] or 0) == 1 else "📍 GPS"
                if row["latitude"] is not None and row["longitude"] is not None:
                    st.write(
                        f"**Location ({loc_tag}):** `{row['latitude']:.5f}, {row['longitude']:.5f}` — "
                        f"{row['address'] or 'Address not provided'}"
                    )
                elif row["address"]:
                    st.write(f"**Address:** {row['address']}")

                if row["assigned_inspector"]:
                    st.write(f"**Assigned Inspector:** `{row['assigned_inspector']}`")
                if row["admin_notes"]:
                    st.info(f"**Municipal Notes:** {row['admin_notes']}")

                ic1, ic2 = st.columns(2)
                if row["photo_path"] and Path(row["photo_path"]).exists():
                    ic1.image(row["photo_path"], caption="Citizen Photo", use_container_width=True)
                if row["annotated_photo_path"] and Path(row["annotated_photo_path"]).exists():
                    ic2.image(row["annotated_photo_path"], caption="AI Annotated Photo", use_container_width=True)
