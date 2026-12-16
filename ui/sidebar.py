"""Sidebar navigation, model settings, and municipal alert controls."""

import pandas as pd
import streamlit as st

import config
from db.repositories import load_detections_df
from services.alerts import dispatch_alert, generate_alert_summary
from services.camera import release_camera
from services.dual_detector import get_dual_model_status


def render_sidebar() -> float:
    """Render sidebar controls and return selected YOLO confidence threshold."""
    with st.sidebar:
        st.markdown(
            f'<div class="user-badge">👤 {st.session_state.username} '
            f'<span style="color:#64748b;font-weight:400;">·</span> '
            f'{st.session_state.role}</div>',
            unsafe_allow_html=True,
        )
        if st.button("🚪 Log Out", use_container_width=True):
            release_camera()
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

        st.markdown("---")
        st.markdown("### 🌍 SDG 11 – Sustainable Cities")
        st.info(
            "This platform supports **UN SDG 11** — making cities inclusive, "
            "safe, resilient, and sustainable by identifying road hazards early."
        )

        st.markdown("---")
        st.markdown("### ⚙️ Model Settings")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.20,
            step=0.05,
            help="Show and log detections above this confidence level. Lower to 0.10–0.15 for water-filled or shadowed potholes.",
        )
        st.selectbox(
            "Inference Image Size (px)",
            options=[416, 640, 960, 1280],
            index=1,
            key="yolo_imgsz",
            help="Higher resolution (960/1280 px) improves small/distant pothole recall at slightly higher latency.",
        )

        dual_status = get_dual_model_status()
        if dual_status["secondary_available"]:
            st.success(f"🤖 {dual_status['status_message']}")
            st.checkbox(
                "Enable 6-Class Road Damage Model",
                value=True,
                key="use_dual_model",
                help="Uncheck to run original pothole-only best.pt independently.",
            )
        else:
            st.info(f"ℹ️ {dual_status['status_message']}")
            st.session_state["use_dual_model"] = False

        st.markdown("---")
        role = st.session_state.get("role", "")
        if role in {"Municipality Admin", "Field Inspector"}:
            st.markdown("### 🚨 Alert Municipality")
            st.caption(f"Recipient: `{config.ALERT_RECIPIENT}`")

            alert_df = load_detections_df()
            high_df = (
                alert_df[alert_df["severity"].isin(["High", "HIGH", "CRITICAL"])]
                if not alert_df.empty
                else pd.DataFrame()
            )
            high_count = len(high_df)

            if high_count == 0:
                st.info("No High/Critical potholes logged yet.")
            else:
                st.warning(f"⚠️ {high_count} High/Critical incident(s) pending.")

            if st.button(
                "🚨 Send Urgent Notice to Road Authority",
                disabled=(high_count == 0),
                use_container_width=True,
                type="primary",
            ):
                receipt = dispatch_alert(generate_alert_summary(high_df))
                if receipt.get("status") == "sent":
                    st.success("✅ Alert emailed & logged!")
                else:
                    st.success("✅ Alert logged in Notification Center (configure .env SMTP to send email).")

            if "last_alert_summary" in st.session_state:
                with st.expander("📄 Last dispatch receipt", expanded=False):
                    st.code(st.session_state["last_alert_summary"], language="text")
                    st.caption(
                        f"Sent {st.session_state.get('last_alert_time', '—')} "
                        f"→ `{config.ALERT_RECIPIENT}`"
                    )
        else:
            st.markdown("### 📣 Citizen Services")
            st.info(
                "Use the **Citizen Portal** tab to report road hazards, upload photos, "
                "and track repair status updates."
            )

        st.markdown("---")
        st.caption("Smart Road Safety Platform · YOLOv8s · Apache-2.0")

    return conf_threshold
