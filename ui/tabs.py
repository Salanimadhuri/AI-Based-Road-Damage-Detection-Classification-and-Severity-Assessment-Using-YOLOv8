"""Main dashboard tabs (Phase 3: Real GPS tagging, reverse geocoding & Smart Road Map)."""

from __future__ import annotations

import hashlib
import io
import tempfile
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from streamlit_folium import st_folium

import config
from db.repositories import load_detections_df
from services.alerts import inject_voice_alert_if_high
from services.camera import read_camera_frame, release_camera
from services.detection import (
    compute_upload_signature,
    get_inference_error_verdict,
    get_safety_verdict,
    load_model,
    log_detection,
    log_detections_for_frame,
    probe_low_confidence_candidates,
    run_detection,
    should_log_upload_inspection,
    summarize_frame_detections,
    validate_upload_size,
)
from services.dual_detector import (
    UNIFIED_DUAL_CLASSES,
    get_dual_model_status,
    load_secondary_model,
    run_dual_detection,
)
from services.inspector_ai import ai_respond, build_log_context
from services.geolocation import (
    assess_video_telemetry_sync,
    cluster_nearby_detections,
    parse_video_gps_telemetry,
    reverse_geocode,
)
from services.mapping import build_severity_map, filter_detections_for_map
from services.severity import (
    SEVERITY_RESPONSE_TIMES,
    UNIFIED_DAMAGE_CLASSES,
    assess_image_road_condition,
    compute_road_condition_score,
    format_severity_badge,
    normalize_severity_label,
)
from services.video_tracker import PotholeTracker, process_video_file
from ui.gps_widget import render_gps_selector


def _format_record_ids(record_ids: list[int]) -> str:
    """Format SQLite detection row IDs cleanly for inline UI feedback."""
    return ", ".join(f"#{int(rid)}" for rid in record_ids)


def render_top_metrics(placeholder=None, db_path: Path | str | None = None) -> dict:
    """Render top-level summary cards into an optional placeholder and return RCI metrics."""
    dash_df = load_detections_df(db_path=db_path)
    rci = compute_road_condition_score(dash_df)
    total = rci["verified_detection_count"]
    unique_cnt = rci.get("unique_inspection_count", total)
    severe_cnt = rci["critical_high_count"]
    clean_display = rci["display_value"]
    rci_cat = rci.get("rci_category", rci["condition_label"])
    dedup_disp = rci.get("dedup_display_value", clean_display)
    rci_sub = f"{rci_cat} · {unique_cnt} unique" if total > 0 else "Unassessed"

    target = placeholder.container() if placeholder is not None else st.container()
    with target:
        mc1, mc2, mc3 = st.columns(3)
        mc1.markdown(
            f'<div class="metric-card metric-total">'
            f'<div class="metric-value">{total}</div>'
            f'<div class="metric-label">Total Detected ({unique_cnt} Unique)</div></div>',
            unsafe_allow_html=True,
        )
        mc2.markdown(
            f'<div class="metric-card metric-high">'
            f'<div class="metric-value">{severe_cnt}</div>'
            f'<div class="metric-label">High &amp; Critical</div></div>',
            unsafe_allow_html=True,
        )
        mc3.markdown(
            f'<div class="metric-card metric-clean">'
            f'<div class="metric-value">{clean_display}</div>'
            f'<div class="metric-label">Road Condition ({rci_sub} · Dedup {dedup_disp})</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
    return rci


def _resolve_active_detectors():
    """Safely load primary best.pt and optional 6-class model when enabled & installed."""
    pothole_model = load_model()
    dual_status = get_dual_model_status()
    use_dual = bool(st.session_state.get("use_dual_model", True))
    distress_model = load_secondary_model() if (use_dual and dual_status["secondary_available"]) else None
    return pothole_model, distress_model, dual_status


def _render_detection_assessment_details(detections: list[dict]) -> None:
    """Render structured severity scores, unified classes, priorities, response times, and explanations."""
    if not detections:
        return

    st.markdown("---")
    st.subheader("📊 Intelligent Severity & Unified 7-Class Details")
    df_rows = []
    for i, d in enumerate(detections, start=1):
        resp_time = d.get("response_time") or SEVERITY_RESPONSE_TIMES.get(
            normalize_severity_label(d["severity"]), "Routine monitoring cycle"
        )
        cls_name = str(d.get("damage_class") or d.get("label") or "pothole")
        uid = d.get("unified_class_id", 0 if cls_name == "pothole" else "")
        src_mdl = d.get("source_model", "pothole_1class")
        df_rows.append(
            {
                "No.": i,
                "Class ID": uid,
                "Damage Class": cls_name.title(),
                "Source Model": src_mdl,
                "Confidence": f"{d['confidence'] * 100:.1f} %",
                "Severity": d["severity"],
                "Score (0-100)": d["severity_score"],
                "Risk Category": d["risk_category"],
                "Inspection Priority": d["repair_priority"],
                "Suggested Response": resp_time,
                "Area (px²)": f"{d['bbox_area']:,.0f}",
                "Frame Share": f"{d['bbox_area_ratio'] * 100:.2f} %",
            }
        )
    st.dataframe(pd.DataFrame(df_rows), use_container_width=True, hide_index=True)

    with st.expander("🔍 Severity Score Explanations (Configurable Uncalibrated Heuristic)", expanded=True):
        st.caption(
            "Configurable image-space heuristic only — detection confidence is not severity, "
            "and bounding-box area is not an engineering-calibrated physical or structural risk rating."
        )
        for i, d in enumerate(detections, start=1):
            resp_time = d.get("response_time") or SEVERITY_RESPONSE_TIMES.get(
                normalize_severity_label(d["severity"]), "Routine monitoring cycle"
            )
            cls_name = str(d.get("damage_class") or d.get("label") or "pothole").title()
            st.markdown(
                f"**#{i} [{cls_name}]** {format_severity_badge(d['severity'])} "
                f"— **Score: {d['severity_score']}/100** · `{d['repair_priority']}` · Response: **{resp_time}**",
                unsafe_allow_html=True,
            )
            st.caption(d["explanation"])


def render_live_detection_tab(
    conf_threshold: float,
    on_metrics_changed: Callable[[], None] | None = None,
) -> None:
    """Render Tab 1: Image upload, Video upload (with GPS telemetry), & Live Camera."""
    dual_status = get_dual_model_status()
    if dual_status["secondary_available"] and st.session_state.get("use_dual_model", True):
        st.caption(
            "🤖 **Active Models:** Dual-Model Enabled (`best.pt` pothole + 6-class road damage across IDs `0–6`)."
        )
    else:
        st.caption(f"🤖 **Model Status:** {dual_status['status_message']}")

    mode = st.radio(
        "Select detection mode:",
        ["📁 Upload Image", "🎬 Upload Video", "📷 Live Camera"],
        horizontal=True,
        help=(
            "Upload Image: analyse a saved photo. "
            "Upload Video: frame-by-frame detection with cross-frame deduplication & GPS telemetry. "
            "Live Camera: continuous webcam detection."
        ),
    )
    st.markdown("---")

    # ── Mode 1: Upload Image ─────────────────────────────────────────────────
    if mode == "📁 Upload Image":
        uploaded_file = st.file_uploader(
            "Upload a road image to analyse",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, PNG",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            try:
                validate_upload_size(file_bytes, config.MAX_IMAGE_UPLOAD_MB, label="image")
                raw_pil_for_exif = Image.open(uploaded_file)
                raw_pil_for_exif.load()
                original_image = ImageOps.exif_transpose(raw_pil_for_exif).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"⚠️ Could not read uploaded image — Inspection failed – No record saved ({exc})")
                return

            lat, lon, address, is_sim = render_gps_selector(
                "img", uploaded_image=raw_pil_for_exif
            )

            if lat is not None and lon is not None and not address:
                address = reverse_geocode(lat, lon, is_simulated=bool(is_sim))["address"]

            opt_col1, opt_col2 = st.columns([3, 1])
            with opt_col1:
                use_tta = st.checkbox(
                    "Enhanced Multi-Scale Detection (TTA — recommended for water-filled or angled potholes)",
                    value=False,
                    key="img_use_tta",
                )
            with opt_col2:
                if st.button(
                    "🔁 Log New Inspection",
                    key="img_new_inspection_btn",
                    help="Start an intentional new logged inspection for this same image.",
                    use_container_width=True,
                ):
                    st.session_state["img_inspection_nonce"] = (
                        int(st.session_state.get("img_inspection_nonce", 0)) + 1
                    )

            imgsz = int(st.session_state.get("yolo_imgsz", 640))
            try:
                model, distress_model, _ = _resolve_active_detectors()
                img_digest = hashlib.sha256(file_bytes).hexdigest()
                infer_cache_key = (
                    img_digest,
                    round(float(conf_threshold), 4),
                    imgsz,
                    bool(use_tta),
                    bool(distress_model is not None),
                )
                cached_infer = st.session_state.get("last_upload_infer_cache")
                if isinstance(cached_infer, dict) and cached_infer.get("key") == infer_cache_key:
                    annotated_image = cached_infer["annotated"]
                    detections = cached_infer["detections"]
                    low_candidates = cached_infer["low_candidates"]
                else:
                    with st.spinner("🔍 Analysing image & computing severity assessments..."):
                        if distress_model is not None:
                            dual_out = run_dual_detection(
                                original_image,
                                model,
                                distress_model=distress_model,
                                pothole_conf=conf_threshold,
                                distress_conf=conf_threshold,
                                imgsz=imgsz,
                                augment=use_tta,
                            )
                            annotated_image = dual_out["annotated_image"]
                            detections = dual_out["detections"]
                        else:
                            annotated_image, detections = run_detection(
                                original_image,
                                model,
                                conf_threshold,
                                imgsz=imgsz,
                                augment=use_tta,
                            )
                        low_candidates = (
                            probe_low_confidence_candidates(
                                original_image, model, conf_threshold, use_tta=True
                            )
                            if not detections
                            else []
                        )
                    st.session_state["last_upload_infer_cache"] = {
                        "key": infer_cache_key,
                        "annotated": annotated_image,
                        "detections": detections,
                        "low_candidates": low_candidates,
                    }
            except Exception as exc:
                err_verdict = get_inference_error_verdict(str(exc))
                st.error(
                    f"{err_verdict['emoji']} **{err_verdict['level']}** — "
                    f"Inspection failed – No record saved ({err_verdict['message']})"
                )
                st.image(original_image, caption="Uploaded Image (Detection Failed)", use_container_width=True)
                return

            nonce = int(st.session_state.get("img_inspection_nonce", 0))
            upload_sig = compute_upload_signature(file_bytes, inspection_nonce=nonce)
            prior_same_sig_zero = (
                st.session_state.get("last_logged_upload_sig") == upload_sig
                and not bool(st.session_state.get("last_logged_upload_had_dets", False))
            )
            if should_log_upload_inspection(st.session_state, upload_sig, detections):
                logged_ids = log_detections_for_frame(
                    detections,
                    original_image,
                    source="upload",
                    created_by=st.session_state.get("username", ""),
                    save_annotated_frame_image=bool(detections),
                    annotated_frame=annotated_image,
                    latitude=lat,
                    longitude=lon,
                    address=address,
                    is_simulated_location=is_sim,
                    min_log_conf=conf_threshold,
                )
                st.session_state["last_logged_upload_sig"] = upload_sig
                st.session_state["last_logged_upload_had_dets"] = bool(logged_ids)
                if logged_ids:
                    st.session_state["last_logged_upload_ids"] = list(logged_ids)
                    if on_metrics_changed is not None:
                        on_metrics_changed()
                    id_summary = _format_record_ids(logged_ids)
                    threshold_note = (
                        " (revealed after lowering confidence threshold from a 0-detection pass)"
                        if prior_same_sig_zero
                        else ""
                    )
                    st.success(
                        f"✅ **Logged new inspection – Record {id_summary}** "
                        f"(Record ID(s): {id_summary}){threshold_note}."
                    )
                    st.toast(f"Logged {len(logged_ids)} detection(s) ({id_summary}) to database.")
                else:
                    st.session_state.pop("last_logged_upload_ids", None)
                    st.info("ℹ️ **No potholes detected – No detection record created** at current threshold.")
            else:
                if detections or st.session_state.get("last_logged_upload_had_dets", False):
                    prev_ids = st.session_state.get("last_logged_upload_ids") or []
                    prev_suffix = f"record {_format_record_ids(prev_ids)}; " if prev_ids else ""
                    st.info(
                        f"ℹ️ **Already logged – No new record created** ({prev_suffix}"
                        "no new record was inserted on rerun). "
                        "Click **🔁 Log New Inspection** to record another inspection of this image."
                    )
                else:
                    st.info("ℹ️ **No potholes detected – No detection record created** at current threshold.")

            col_left, col_right = st.columns(2)
            with col_left:
                st.subheader("📷 Original Image")
                st.image(original_image, use_container_width=True)
            with col_right:
                st.subheader("🔎 Detection Result")
                st.image(annotated_image, use_container_width=True)
                ev_buf = io.BytesIO()
                annotated_image.save(ev_buf, format="PNG")
                st.download_button(
                    "⬇️ Download Annotated Evidence (PNG)",
                    data=ev_buf.getvalue(),
                    file_name="pothole_detection_evidence.png",
                    mime="image/png",
                    use_container_width=True,
                )

            if lat is not None and lon is not None:
                badge = "🧪 SIMULATED TEST" if is_sim else "📍 GPS Tagged"
                st.info(f"**{badge}:** `{lat:.6f}, {lon:.6f}` — {address}")
            else:
                st.caption("📍 GPS Coordinates: Location unavailable (optional — does not affect AI detection).")

            st.markdown("---")
            verdict = get_safety_verdict(detections, low_conf_candidates=low_candidates)
            img_summary = summarize_frame_detections(
                detections, original_image.width, original_image.height
            )
            img_cond = assess_image_road_condition(
                detections, original_image.width, original_image.height
            )
            st.subheader("🛡️ Road Safety Risk Assessment")
            vcol, mcol, scol, ccol = st.columns([2, 1, 1, 1])
            with vcol:
                msg = f"{verdict['emoji']}  **{verdict['level']}** — {verdict['message']}"
                if verdict["color"] == "success":
                    st.success(msg)
                elif verdict["color"] == "warning":
                    st.warning(msg)
                else:
                    st.error(msg)
            with mcol:
                st.metric("Hazards Detected", img_summary["hazard_count"])
            with scol:
                st.metric("Peak Severity Score", f"{img_summary['peak_severity_score']:.1f}/100")
            with ccol:
                cond_val = (
                    f"{img_cond['condition_score']:.1f}/100"
                    if img_cond["condition_score"] is not None
                    else "Unverified"
                )
                st.metric(
                    "Frame Road Condition",
                    cond_val,
                    help=f"Damage coverage: {img_summary['total_frame_coverage_pct']:.2f}% of frame",
                )

            if detections:
                top_det = max(detections, key=lambda d: d["severity_score"])
                st.info(
                    f"🔧 **Repair Recommendation:** `{top_det['repair_priority']}` — "
                    f"{top_det['risk_category']} (Peak Severity: **{top_det['severity']}**, "
                    f"Confidence: **{top_det['confidence'] * 100:.1f}%**)."
                )
            elif low_candidates:
                st.warning(
                    "🔧 **Repair Recommendation:** Manual surface inspection recommended — "
                    "borderline road-damage candidate(s) were detected below the active confidence threshold."
                )
            else:
                st.info(
                    "🔧 **Repair Recommendation:** Manual visual verification recommended if waterlogging, "
                    "glare, or heavy shadow is present before certifying the road as hazard-free."
                )

            _render_detection_assessment_details(detections)

            st.markdown("---")
            st.info(
                "🌍 **SDG 11:** Early detection of road damage enables faster "
                "infrastructure repairs, reducing accidents and improving urban mobility."
            )
        else:
            st.session_state.pop("last_logged_upload_sig", None)
            st.session_state.pop("last_logged_upload_had_dets", None)
            st.session_state.pop("last_logged_upload_ids", None)
            st.session_state.pop("last_upload_infer_cache", None)
            st.markdown("### 👆 Upload a road image above to get started")
            st.markdown(
                "The AI model will detect potholes, compute 4-tier severity scores, "
                "capture GPS/EXIF location, reverse-geocode the address, and log results."
            )

    # ── Mode 2: Upload Video ─────────────────────────────────────────────────
    elif mode == "🎬 Upload Video":
        uploaded_video = st.file_uploader(
            "Upload a road survey video",
            type=["mp4", "avi", "mov", "mkv"],
            help="Supported formats: MP4, AVI, MOV, MKV",
        )
        telemetry_file = st.file_uploader(
            "Optional: Upload video GPS telemetry (CSV, JSON, or GPX)",
            type=["csv", "json", "gpx"],
            help="Map video frame numbers or timestamp_sec to real GPS coordinates.",
        )

        gps_telemetry = None
        if telemetry_file is not None:
            try:
                gps_telemetry = parse_video_gps_telemetry(
                    telemetry_file.getvalue(), telemetry_file.name
                )
                st.success(
                    f"📡 Loaded **{len(gps_telemetry)}** GPS telemetry point(s) from `{telemetry_file.name}`."
                )
            except Exception as exc:
                st.error(f"Could not parse GPS telemetry file: {exc}")

        lat, lon, address, is_sim = render_gps_selector("vid")

        vc1, vc2 = st.columns(2)
        with vc1:
            frame_stride = st.slider(
                "Analyze every Nth frame",
                min_value=1,
                max_value=10,
                value=3,
                help="Higher values process faster; tracker deduplicates across consecutive sampled frames.",
            )
        with vc2:
            min_frames_seen = st.slider(
                "Minimum frames to confirm pothole",
                min_value=1,
                max_value=5,
                value=1,
                help="Filter out single-frame transient false positives.",
            )

        if uploaded_video is not None:
            if st.button("🚀 Analyze Video & Track Unique Potholes", type="primary"):
                vid_bytes = uploaded_video.getvalue()
                try:
                    validate_upload_size(vid_bytes, config.MAX_VIDEO_UPLOAD_MB, label="video")
                except ValueError as exc:
                    st.error(f"⚠️ {exc}")
                    return
                suffix = Path(uploaded_video.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(vid_bytes)
                    tmp_path = Path(tmp.name)

                progress_bar = st.progress(0.0, text="Processing video frames...")

                def _on_progress(curr: int, total: int) -> None:
                    frac = min(1.0, max(0.0, curr / max(1, total)))
                    progress_bar.progress(frac, text=f"Analysing frame {curr}/{total}...")

                try:
                    if gps_telemetry:
                        import cv2
                        _cap_probe = cv2.VideoCapture(str(tmp_path))
                        _v_fps = float(_cap_probe.get(cv2.CAP_PROP_FPS) or 24.0)
                        _v_frames = int(_cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                        _cap_probe.release()
                        sync_info = assess_video_telemetry_sync(gps_telemetry, _v_fps, _v_frames)
                        for warn_msg in sync_info.get("warnings", []):
                            st.warning(f"📡 Telemetry Sync Note: {warn_msg}")
                    model, distress_model, _ = _resolve_active_detectors()
                    imgsz = int(st.session_state.get("yolo_imgsz", 640))
                    if lat is not None and lon is not None and not address:
                        address = reverse_geocode(lat, lon, is_simulated=bool(is_sim))["address"]
                    result = process_video_file(
                        tmp_path,
                        model,
                        conf_threshold,
                        frame_stride=frame_stride,
                        min_frames_seen=min_frames_seen,
                        save_annotated_video=True,
                        log_to_db=True,
                        created_by=st.session_state.get("username", ""),
                        gps_telemetry=gps_telemetry,
                        fallback_latitude=lat,
                        fallback_longitude=lon,
                        fallback_address=address,
                        is_simulated_location=is_sim,
                        progress_callback=_on_progress,
                        distress_model=distress_model,
                        imgsz=imgsz,
                    )
                    progress_bar.progress(1.0, text="Video analysis complete!")
                    st.session_state["last_video_result"] = result
                    if result.logged_ids and on_metrics_changed is not None:
                        on_metrics_changed()
                except Exception as exc:
                    progress_bar.empty()
                    st.error(f"❌ Video detection failed: {exc}")
                finally:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

            result = st.session_state.get("last_video_result")
            if result is not None:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Frames Processed", result.frames_processed)
                m2.metric("Raw Frame Detections", result.raw_frame_detections)
                m3.metric("Unique Potholes", len(result.unique_tracks))
                dedup_saved = max(0, result.raw_frame_detections - len(result.unique_tracks))
                m4.metric("Duplicates Prevented", dedup_saved)
                if result.logged_ids:
                    st.success(
                        f"✅ Logged {len(result.logged_ids)} unique tracked pothole(s) — "
                        f"**Record ID(s): {_format_record_ids(result.logged_ids)}**."
                    )

                if result.output_video_path and Path(result.output_video_path).exists():
                    st.subheader("🎥 Annotated Survey Video")
                    video_bytes = Path(result.output_video_path).read_bytes()
                    st.video(video_bytes)
                    st.download_button(
                        "⬇️ Download Annotated Video (MP4)",
                        data=video_bytes,
                        file_name=Path(result.output_video_path).name,
                        mime="video/mp4",
                    )

                if result.unique_tracks:
                    st.markdown("---")
                    st.subheader("📋 Unique Tracked Potholes (Deduplicated Across Frames)")
                    rows = []
                    for trk in result.unique_tracks:
                        det = trk.best_detection
                        rows.append(
                            {
                                "Track ID": trk.track_id,
                                "Damage Class": str(det.get("damage_class") or det.get("label") or "pothole").title(),
                                "Frames": f"{trk.first_frame}–{trk.last_frame} ({trk.frames_seen} hits)",
                                "Severity": det.get("severity", "LOW"),
                                "Score (0-100)": det.get("severity_score", 0.0),
                                "Confidence": f"{det.get('confidence', 0.0) * 100:.1f} %",
                                "Repair Priority": det.get("repair_priority", ""),
                                "Explanation": det.get("explanation", ""),
                            }
                        )
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No potholes confirmed in this video with current settings.")

    # ── Mode 3: Live Camera ──────────────────────────────────────────────────
    elif mode == "📷 Live Camera":
        lat, lon, address, is_sim = render_gps_selector("cam")

        if "camera_running" not in st.session_state:
            st.session_state.camera_running = False

        ctrl1, ctrl2, _ = st.columns([1, 1, 4])
        with ctrl1:
            if st.button(
                "▶ Start Camera",
                disabled=st.session_state.camera_running,
                use_container_width=True,
            ):
                if lat is not None and lon is not None and not address:
                    address = reverse_geocode(lat, lon, is_simulated=bool(is_sim))["address"]
                st.session_state["cam_resolved_addr"] = address
                st.session_state.camera_running = True
                st.session_state.camera_tracker = PotholeTracker(
                    iou_threshold=0.25, max_missed_frames=12
                )
                st.session_state.camera_frame_idx = 0
                st.rerun()
        with ctrl2:
            if st.button(
                "⏹ Stop Camera",
                disabled=not st.session_state.camera_running,
                use_container_width=True,
            ):
                st.session_state.camera_running = False
                release_camera()
                for key in (
                    "frame_placeholder",
                    "verdict_placeholder",
                    "metric_placeholder",
                    "map_placeholder",
                    "camera_tracker",
                    "camera_frame_idx",
                    "cam_cached_map",
                ):
                    st.session_state.pop(key, None)
                st.rerun()

        st.markdown("---")

        if st.session_state.camera_running:
            try:
                model, distress_model, _ = _resolve_active_detectors()
                imgsz = int(st.session_state.get("yolo_imgsz", 640))
            except Exception as exc:
                release_camera()
                st.session_state.camera_running = False
                st.error(f"❌ Failed to load detection model: {exc}")
                return

            if "frame_placeholder" not in st.session_state:
                st.session_state.frame_placeholder = st.empty()
                st.session_state.verdict_placeholder = st.empty()
                st.session_state.metric_placeholder = st.empty()
                st.session_state.map_placeholder = st.empty()
            if "camera_tracker" not in st.session_state:
                st.session_state.camera_tracker = PotholeTracker(
                    iou_threshold=0.25, max_missed_frames=12
                )
                st.session_state.camera_frame_idx = 0

            frame_ph = st.session_state.frame_placeholder
            verdict_ph = st.session_state.verdict_placeholder
            metric_ph = st.session_state.metric_placeholder

            try:
                annotated_frame, detections = read_camera_frame(
                    conf_threshold,
                    model,
                    distress_model=distress_model,
                    imgsz=imgsz,
                )
            except Exception as exc:
                annotated_frame, detections = None, []
                st.error(f"❌ Webcam detection error: {exc}")

            if annotated_frame is None:
                release_camera()
                st.session_state.camera_running = False
                for key in (
                    "frame_placeholder",
                    "verdict_placeholder",
                    "metric_placeholder",
                    "map_placeholder",
                    "camera_tracker",
                    "camera_frame_idx",
                    "cam_cached_map",
                ):
                    st.session_state.pop(key, None)
                st.error(
                    "⚠️ Could not read from webcam. "
                    "Ensure the camera is connected and not used by another app."
                )
            else:
                st.session_state.camera_frame_idx = st.session_state.get("camera_frame_idx", 0) + 1
                f_idx = st.session_state.camera_frame_idx
                tracker: PotholeTracker = st.session_state.camera_tracker
                tracked_dets, newly_created_ids = tracker.update(
                    detections,
                    frame_index=f_idx,
                    frame_size=annotated_frame.size,
                    raw_frame=annotated_frame,
                )

                new_id_set = set(newly_created_ids)
                cam_addr = st.session_state.get("cam_resolved_addr", address)
                logged_new = False
                for det in tracked_dets:
                    if det.get("track_id") in new_id_set:
                        rid = log_detection(
                            det,
                            annotated_frame,
                            source="camera",
                            created_by=st.session_state.get("username", ""),
                            track_id=det.get("track_id", ""),
                            frame_number=f_idx,
                            latitude=lat,
                            longitude=lon,
                            address=cam_addr,
                            is_simulated_location=is_sim,
                            min_log_conf=conf_threshold,
                        )
                        if rid is not None:
                            logged_new = True
                if logged_new and on_metrics_changed is not None:
                    on_metrics_changed()

                inject_voice_alert_if_high(tracked_dets)

                frame_ph.image(
                    annotated_frame,
                    caption="📷 Live Camera Feed — bounding boxes drawn by best.pt",
                    use_container_width=True,
                )
                metric_ph.metric(
                    label="Potholes Detected (this frame)",
                    value=len(tracked_dets),
                )

                verdict = get_safety_verdict(tracked_dets)
                msg = f"{verdict['emoji']}  **{verdict['level']}** — {verdict['message']}"
                with verdict_ph.container():
                    st.subheader("🛡️ Road Safety Verdict")
                    if verdict["color"] == "success":
                        st.success(msg)
                    elif verdict["color"] == "warning":
                        st.warning(msg)
                    else:
                        st.error(msg)

                # Only query DB and rebuild Folium map on first frame or when a new pothole is logged
                if f_idx == 1 or logged_new or "cam_cached_map" not in st.session_state:
                    live_log = load_detections_df()
                    st.session_state["cam_cached_map"] = (
                        build_severity_map(live_log) if not live_log.empty else None
                    )

                cached_map = st.session_state.get("cam_cached_map")
                if cached_map is not None:
                    with st.session_state.map_placeholder.container():
                        st.subheader("🗺️ Live Severity Map")
                        st.caption(
                            "🟢 LOW &nbsp;|&nbsp; 🟡 MODERATE &nbsp;|&nbsp; 🟠 HIGH &nbsp;|&nbsp; 🔴 CRITICAL"
                        )
                        st_folium(
                            cached_map,
                            use_container_width=True,
                            height=380,
                            returned_objects=[],
                        )

                st.markdown("---")
                st.info(
                    "🌍 **SDG 11:** Early detection of road damage enables faster "
                    "infrastructure repairs, reducing accidents and improving urban mobility."
                )
                st.rerun()
        else:
            st.markdown("### 👆 Click **▶ Start Camera** to begin live detection")
            st.markdown(
                "Your webcam will continuously detect potholes in real time, deduplicate "
                "stationary hazards across frames, and trigger voice alerts for High/Critical detections."
            )


def render_hazard_map_tab() -> None:
    """Render Tab 2: Interactive Smart Road Map with filters, HeatMap, and clustering."""
    st.subheader("🗺️ Interactive Smart Road Map")
    st.markdown(
        "Explore GPS-tagged pothole hazards, density heatmaps, and clustered duplicate reports. "
        "🟢 **LOW** (Green) · 🟡 **MODERATE** (Yellow) · 🟠 **HIGH** (Orange) · 🔴 **CRITICAL** (Red)"
    )

    map_df = load_detections_df()
    if map_df.empty:
        st.info("No detections logged yet. Run detection to populate the map.")
        return

    has_any_gps = bool(
        {"latitude", "longitude"}.issubset(map_df.columns)
        and map_df["latitude"].notna().any()
        and map_df["longitude"].notna().any()
    )

    # ── Filters ──────────────────────────────────────────────────────────────
    f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
    with f1:
        sev_filter = st.multiselect(
            "Filter by severity:",
            ["CRITICAL", "HIGH", "MODERATE", "LOW"],
            default=["CRITICAL", "HIGH", "MODERATE", "LOW"],
        )
    with f2:
        cls_filter = st.multiselect(
            "Filter by damage class:",
            list(UNIFIED_DAMAGE_CLASSES),
            default=list(UNIFIED_DAMAGE_CLASSES),
        )
    with f3:
        location_query = st.text_input(
            "Search by location / address / coordinates:",
            placeholder="e.g. MG Road, Bengaluru, 12.97",
        )
    with f4:
        parsed_dates = pd.to_datetime(map_df["timestamp"], errors="coerce").dt.date.dropna()
        min_d = parsed_dates.min() if not parsed_dates.empty else date.today()
        max_d = parsed_dates.max() if not parsed_dates.empty else date.today()
        date_range = st.date_input(
            "Date range:",
            value=(min_d, max_d),
        )

    start_d = date_range[0] if isinstance(date_range, (tuple, list)) and len(date_range) >= 1 else None
    end_d = date_range[1] if isinstance(date_range, (tuple, list)) and len(date_range) >= 2 else start_d

    o1, o2, o3 = st.columns(3)
    with o1:
        show_heatmap = st.checkbox("Concentration Heatmap", value=True)
    with o2:
        use_cluster = st.checkbox("Cluster Map Pins", value=True)
    with o3:
        dedup_nearby = st.checkbox("Merge Nearby (25m)", value=True)

    filtered_df = filter_detections_for_map(
        map_df,
        severities=sev_filter,
        damage_classes=cls_filter,
        location_query=location_query,
        start_date=start_d,
        end_date=end_d,
        include_unlocated=False,
    )
    unlocated_cnt = (
        int((map_df["latitude"].isna() | map_df["longitude"].isna()).sum())
        if {"latitude", "longitude"}.issubset(map_df.columns)
        else len(map_df)
    )
    if unlocated_cnt > 0:
        st.info(
            f"📍 **Location unavailable** for **{unlocated_cnt}** detection record(s) without valid GPS coordinates — "
            "omitted from map so no fabricated locations are plotted."
        )

    if filtered_df.empty:
        st.warning("No GPS-verified detections match the selected map filters.")
        return

    st_folium(
        build_severity_map(
            filtered_df,
            show_heatmap=show_heatmap,
            use_marker_cluster=use_cluster,
            deduplicate_nearby=dedup_nearby,
        ),
        use_container_width=True,
        height=540,
        returned_objects=[],
    )

    gps_subset = filtered_df.dropna(subset=["latitude", "longitude"])
    clusters_df = cluster_nearby_detections(gps_subset, radius_m=25.0) if not gps_subset.empty else pd.DataFrame()

    st.markdown("---")
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Matching Detections", len(filtered_df))
    mc2.metric("GPS-Tagged Locations", len(clusters_df) if dedup_nearby else len(gps_subset))
    sim_cnt = int((filtered_df["is_simulated_location"].fillna(0).astype(int) == 1).sum())
    mc3.metric("Simulated Test Records", sim_cnt)

    if not clusters_df.empty:
        with st.expander("📍 Clustered Pothole Locations Table", expanded=False):
            disp_cols = [
                "cluster_id",
                "severity",
                "severity_score",
                "report_count",
                "latitude",
                "longitude",
                "address",
                "timestamp",
                "is_simulated_location",
            ]
            show_cl = clusters_df[disp_cols].copy()
            show_cl["is_simulated_location"] = show_cl["is_simulated_location"].map(
                {1: "SIMULATED TEST", 0: "Recorded GPS"}
            )
            show_cl.columns = [
                "Cluster ID",
                "Max Severity",
                "Peak Score",
                "Reports",
                "Latitude",
                "Longitude",
                "Address",
                "Latest Report",
                "Location Type",
            ]
            st.dataframe(show_cl, use_container_width=True, hide_index=True)


def render_ai_inspector_tab() -> None:
    """Render Tab 3: AI Road Inspector chat assistant."""
    st.subheader("🤖 AI Road Inspector")
    st.markdown(
        '<div class="glass-card">'
        "<b>AI Urban Infrastructure Specialist</b> — Ask me anything about the current "
        "detection log, required repairs, severity breakdowns, or road-safety assessments. "
        "I have real-time access to all logged pothole data."
        "</div>",
        unsafe_allow_html=True,
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I'm your **AI Urban Infrastructure Specialist**. "
                    "I can analyse your pothole detection log and help you prioritise "
                    "road repairs, generate damage summaries, and assess safety risks.\n\n"
                    "Try asking:\n"
                    '- *"Summarize today\'s road damage"*\n'
                    '- *"What immediate repairs are required?"*\n'
                    '- *"Show the severity breakdown"*\n'
                    '- *"Is the road safe?"*'
                ),
            }
        ]

    for msg in st.session_state.chat_history:
        with st.chat_message(
            msg["role"],
            avatar="🤖" if msg["role"] == "assistant" else "👤",
        ):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask the AI Road Inspector…")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        log_ctx = build_log_context(load_detections_df())
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Analysing log data…"):
                response = ai_respond(user_input, log_ctx)
            st.markdown(response)

        st.session_state.chat_history.append({"role": "assistant", "content": response})

    if st.button("🗑️ Clear Chat", type="secondary"):
        st.session_state.chat_history = []
        st.rerun()
