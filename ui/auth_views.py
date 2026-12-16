"""Authentication views for Sign In and Account Registration."""

import streamlit as st

import config
from db.repositories import authenticate_user, register_user


def render_login_view() -> None:
    """Render the Sign In / Create Account gate."""
    st.markdown(
        '<div class="login-wrap">'
        '<p class="login-title">🚧 Road Safety Platform</p>'
        '<p class="login-sub">AI-Powered Pothole Detection &amp; Municipal Response</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    _, col, _ = st.columns([1, 2, 1])
    with col:
        auth_mode = st.radio(
            "auth_mode",
            ["🔑 Sign In", "📝 Create Account"],
            horizontal=True,
            label_visibility="collapsed",
        )
        st.markdown("")

        if auth_mode == "🔑 Sign In":
            with st.form("signin_form", clear_on_submit=False):
                st.markdown("#### Sign in to continue")
                username = st.text_input("Username", placeholder="admin  or  inspector")
                password = st.text_input("Password", type="password", placeholder="••••••••••••")
                submitted = st.form_submit_button(
                    "Sign In", use_container_width=True, type="primary"
                )
                if submitted:
                    user = authenticate_user(username, password)
                    if user:
                        st.session_state.authenticated = True
                        st.session_state.username = user["username"]
                        st.session_state.role = user["role"]
                        st.session_state.full_name = user["full_name"]
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

            st.caption(
                "**Demo credentials** · "
                "`admin / roadsafety2026` (Municipality Admin) · "
                "`inspector / inspect123` (Field Inspector)"
            )
        else:
            with st.form("signup_form", clear_on_submit=True):
                st.markdown("#### Create a new account")
                full_name = st.text_input("Full Name", placeholder="e.g. Jane Smith")
                new_user = st.text_input("Username", placeholder="lowercase, no spaces")
                email = st.text_input("Email (optional)", placeholder="jane@example.com")
                new_pass = st.text_input(
                    "Password", type="password", placeholder="min. 6 characters"
                )
                new_role = st.selectbox("Role", config.SIGNUP_ROLES)
                submitted = st.form_submit_button(
                    "Create Account", use_container_width=True, type="primary"
                )
                if submitted:
                    ok, msg = register_user(new_user, new_pass, new_role, full_name, email=email)
                    if ok:
                        st.success(f"✅ {msg}")
                    else:
                        st.error(msg)

            st.caption("After creating your account, switch to **🔑 Sign In** to log in.")
