"""Global CSS styling and header helpers for Streamlit."""

import streamlit as st


def inject_global_css() -> None:
    """Apply the dark glassmorphism dashboard theme."""
    st.markdown(
        """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 50%, #0f1117 100%);
    min-height: 100vh;
}
[data-testid="stSidebar"] {
    background: rgba(15, 17, 23, 0.95) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}

.glass-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 20px 24px;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    margin-bottom: 16px;
}

.platform-header {
    background: linear-gradient(90deg, rgba(99,102,241,0.25), rgba(139,92,246,0.15));
    border: 1px solid rgba(99,102,241,0.4);
    border-radius: 16px;
    padding: 20px 28px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.platform-title {
    font-size: 1.9rem;
    font-weight: 800;
    background: linear-gradient(90deg, #818cf8, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
}
.platform-sub {
    color: #94a3b8;
    font-size: 0.85rem;
    margin-top: 4px;
}
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(34,197,94,0.15);
    border: 1px solid rgba(34,197,94,0.4);
    border-radius: 20px;
    padding: 5px 14px;
    color: #4ade80;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
}
.status-dot {
    width: 7px; height: 7px;
    background: #4ade80;
    border-radius: 50%;
    animation: pulse 1.8s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.35; }
}

.metric-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 14px;
    padding: 18px 22px;
    text-align: center;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: rgba(129,140,248,0.5); }
.metric-value {
    font-size: 2.1rem;
    font-weight: 800;
    line-height: 1.1;
}
.metric-label {
    font-size: 0.75rem;
    color: #94a3b8;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.metric-total  .metric-value { color: #818cf8; }
.metric-high   .metric-value { color: #f87171; }
.metric-clean  .metric-value { color: #4ade80; }

.login-wrap {
    max-width: 420px;
    margin: 60px auto 0;
}
.login-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #e2e8f0;
    text-align: center;
    margin-bottom: 6px;
}
.login-sub {
    color: #64748b;
    text-align: center;
    font-size: 0.85rem;
    margin-bottom: 26px;
}

[data-testid="stChatMessage"] {
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    background: rgba(255,255,255,0.03) !important;
    margin-bottom: 8px !important;
}

.user-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 20px;
    padding: 5px 14px;
    color: #a5b4fc;
    font-size: 0.82rem;
    font-weight: 600;
    margin-bottom: 8px;
}

button[data-baseweb="tab"] {
    font-size: 0.88rem !important;
    font-weight: 600 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #818cf8 !important;
    border-bottom-color: #818cf8 !important;
}

/* Mobile-friendly responsive adjustments */
@media (max-width: 768px) {
    .platform-header {
        flex-direction: column;
        align-items: flex-start;
        gap: 10px;
        padding: 16px 18px;
    }
    .platform-title {
        font-size: 1.4rem;
    }
    .metric-card {
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .metric-value {
        font-size: 1.6rem;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )


def render_platform_header() -> None:
    """Render the top platform banner."""
    st.markdown(
        """
<div class="platform-header">
  <div>
    <p class="platform-title">🚧 AI Road Safety Platform</p>
    <p class="platform-sub">
      YOLOv8s · peterhdd/pothole-detection-yolov8 · Apache-2.0 &nbsp;|&nbsp; SDG 11
    </p>
  </div>
  <div class="status-badge">
    <div class="status-dot"></div> System Online
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
