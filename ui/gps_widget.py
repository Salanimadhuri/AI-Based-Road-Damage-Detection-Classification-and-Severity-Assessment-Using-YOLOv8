"""Reusable GPS selector widget for image, video, live camera, and citizen complaints."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from services.geolocation import (
    SIMULATED_TEST_LOCATIONS,
    browser_geolocation_html,
    extract_exif_gps,
    reverse_geocode,
    validate_coordinates,
)


def render_gps_selector(
    key_prefix: str,
    uploaded_image: Image.Image | None = None,
) -> tuple[float | None, float | None, str, int]:
    """Render reusable GPS location controls (Device/Manual, Photo EXIF, Simulated Test, None)."""
    with st.expander("📍 Location & GPS Tagging", expanded=True):
        options = [
            "Manual / Device GPS",
            "Simulated Test Location (Demo Only)",
            "Do Not Tag Location",
        ]
        if uploaded_image is not None:
            options.insert(0, "Auto-Read Photo EXIF GPS")

        loc_mode = st.radio(
            "Location source:",
            options,
            horizontal=True,
            key=f"{key_prefix}_loc_mode",
        )

        if loc_mode == "Do Not Tag Location":
            st.caption("No GPS coordinates will be attached (random coordinates are never generated).")
            return None, None, "", 0

        if loc_mode == "Auto-Read Photo EXIF GPS" and uploaded_image is not None:
            exif_coords = extract_exif_gps(uploaded_image)
            if exif_coords is not None:
                lat, lon = exif_coords
                geo = reverse_geocode(lat, lon, is_simulated=False)
                st.success(f"📷 EXIF GPS extracted: `{lat:.6f}, {lon:.6f}` — {geo['address']}")
                return lat, lon, geo["address"], 0
            st.info(
                "No GPS EXIF metadata found in this image. Switch to **Manual / Device GPS** "
                "or **Simulated Test Location** if you want to tag coordinates."
            )
            return None, None, "", 0

        if loc_mode == "Simulated Test Location (Demo Only)":
            st.warning(
                "🧪 **Simulated Test Mode:** Selected coordinates are explicitly labeled "
                "`[SIMULATED TEST]` in the database and map."
            )
            preset_name = st.selectbox(
                "Choose simulated test corridor:",
                list(SIMULATED_TEST_LOCATIONS.keys()),
                key=f"{key_prefix}_sim_preset",
            )
            preset = SIMULATED_TEST_LOCATIONS[preset_name]
            st.caption(
                f"Coordinates: `{preset['latitude']}, {preset['longitude']}` · {preset['address']}"
            )
            return preset["latitude"], preset["longitude"], preset["address"], 1

        components.html(browser_geolocation_html(), height=64)
        qp_lat = st.query_params.get("gps_lat")
        qp_lon = st.query_params.get("gps_lon")
        default_lat = float(qp_lat) if qp_lat else None
        default_lon = float(qp_lon) if qp_lon else None

        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            lat = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=default_lat,
                placeholder="Enter lat (-90 to 90)",
                format="%.6f",
                key=f"{key_prefix}_lat",
            )
        with c2:
            lon = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=default_lon,
                placeholder="Enter lon (-180 to 180)",
                format="%.6f",
                key=f"{key_prefix}_lon",
            )
        with c3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔄 Lookup Address", key=f"{key_prefix}_revgeo", use_container_width=True):
                ok, err = validate_coordinates(lat, lon)
                if ok and lat is not None and lon is not None:
                    geo = reverse_geocode(lat, lon, is_simulated=False)
                    st.session_state[f"{key_prefix}_addr_val"] = geo["address"]
                else:
                    st.error(err)

        ok_coords, _ = validate_coordinates(lat, lon)
        if not ok_coords or lat is None or lon is None:
            st.caption("📍 Location unavailable until valid coordinates are entered or read from Device/EXIF GPS.")
            return None, None, "", 0

        coord_source = "Browser Device GPS" if (qp_lat and qp_lon) else "Manual GPS Entry"
        addr_default = st.session_state.get(f"{key_prefix}_addr_val", "")
        address = st.text_input(
            f"Address ({coord_source} — click 'Lookup Address' or enter street/road name)",
            value=addr_default,
            placeholder="Click 'Lookup Address' or type street / road name",
            key=f"{key_prefix}_addr_input",
        )
        return float(lat), float(lon), address.strip(), 0
