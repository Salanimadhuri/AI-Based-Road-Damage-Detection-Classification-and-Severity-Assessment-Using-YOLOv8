"""Entry point for the AI Road Safety & Pothole Detection Streamlit application."""

import streamlit as st

st.set_page_config(
    page_title="AI Pothole Detection Platform",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="expanded",
)

from db.migrations import init_db
from ui.admin_tab import render_admin_dashboard_tab
from ui.analytics_tab import render_analytics_tab
from ui.auth_views import render_login_view
from ui.citizen_tab import render_citizen_portal_tab
from ui.repairs_tab import render_repairs_and_notifications_tab
from ui.risk_tab import render_road_risk_tab
from ui.sidebar import render_sidebar
from ui.styles import inject_global_css, render_platform_header
from ui.tabs import (
    render_ai_inspector_tab,
    render_hazard_map_tab,
    render_live_detection_tab,
    render_top_metrics,
)


def main() -> None:
    """Initialize database, enforce auth gate, and render role-based workspace."""
    inject_global_css()
    init_db()

    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if not st.session_state.authenticated:
        render_login_view()
        st.stop()

    conf_threshold = render_sidebar()
    render_platform_header()
    top_metrics_ph = st.empty()

    def _refresh_top_metrics() -> None:
        render_top_metrics(placeholder=top_metrics_ph)

    _refresh_top_metrics()

    role = st.session_state.get("role", "Citizen Reporter")

    if role == "Citizen Reporter":
        t_citizen, t_live, t_map, t_ai = st.tabs(
            [
                "📣 Citizen Portal",
                "📷 Live Detection",
                "🗺️ Hazard Map",
                "🤖 AI Road Inspector",
            ]
        )
        with t_citizen:
            render_citizen_portal_tab(conf_threshold, on_metrics_changed=_refresh_top_metrics)
        with t_live:
            render_live_detection_tab(conf_threshold, on_metrics_changed=_refresh_top_metrics)
        with t_map:
            render_hazard_map_tab()
        with t_ai:
            render_ai_inspector_tab()
        return

    if role == "Field Inspector":
        t_live, t_map, t_ops, t_repairs, t_risk, t_ai, t_analytics = st.tabs(
            [
                "📷 Live Detection",
                "🗺️ Hazard Map",
                "🏛️ Municipal Operations",
                "🔧 Repairs & Alerts",
                "🛣️ Road Risk Prediction",
                "🤖 AI Road Inspector",
                "📊 Analytics & Reports",
            ]
        )
        with t_live:
            render_live_detection_tab(conf_threshold, on_metrics_changed=_refresh_top_metrics)
        with t_map:
            render_hazard_map_tab()
        with t_ops:
            render_admin_dashboard_tab()
        with t_repairs:
            render_repairs_and_notifications_tab()
        with t_risk:
            render_road_risk_tab()
        with t_ai:
            render_ai_inspector_tab()
        with t_analytics:
            render_analytics_tab()
        return

    # Municipality Admin
    t_admin, t_repairs, t_live, t_map, t_risk, t_citizen, t_ai, t_analytics = st.tabs(
        [
            "🏛️ Admin Dashboard",
            "🔧 Repairs & Alerts",
            "📷 Live Detection",
            "🗺️ Hazard Map",
            "🛣️ Road Risk Prediction",
            "📣 Citizen Portal",
            "🤖 AI Road Inspector",
            "📊 Analytics & Reports",
        ]
    )
    with t_admin:
        render_admin_dashboard_tab()
    with t_repairs:
        render_repairs_and_notifications_tab()
    with t_live:
        render_live_detection_tab(conf_threshold, on_metrics_changed=_refresh_top_metrics)
    with t_map:
        render_hazard_map_tab()
    with t_risk:
        render_road_risk_tab()
    with t_citizen:
        render_citizen_portal_tab(conf_threshold, on_metrics_changed=_refresh_top_metrics)
    with t_ai:
        render_ai_inspector_tab()
    with t_analytics:
        render_analytics_tab()


if __name__ == "__main__":
    main()
