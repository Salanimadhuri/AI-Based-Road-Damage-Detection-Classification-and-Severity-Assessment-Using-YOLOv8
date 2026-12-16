"""Interactive Smart Road Map service with 4-color pins, clustering, HeatMap, and filters."""

from __future__ import annotations

from datetime import date
import html as html_lib

import folium
from folium.plugins import HeatMap, MarkerCluster
import pandas as pd

from services.geolocation import cluster_nearby_detections, validate_coordinates
from services.severity import SEVERITY_COLORS, normalize_severity_label

TRUE_PIN_COLORS = {
    "LOW": "#22c55e",       # Green
    "MODERATE": "#facc15",  # Yellow
    "HIGH": "#f97316",      # Orange
    "CRITICAL": "#ef4444",  # Red
}


def _has_valid_gps(row) -> bool:
    lat_val = row.get("latitude") if "latitude" in row else None
    lon_val = row.get("longitude") if "longitude" in row else None
    if pd.isna(lat_val) or pd.isna(lon_val):
        return False
    return validate_coordinates(float(lat_val), float(lon_val))[0]


def filter_detections_for_map(
    df: pd.DataFrame,
    *,
    severities: list[str] | None = None,
    damage_classes: list[str] | None = None,
    location_query: str = "",
    start_date: date | None = None,
    end_date: date | None = None,
    include_unlocated: bool = False,
    exclude_simulated: bool = False,
) -> pd.DataFrame:
    """Filter detections by severity, damage class, location search text, date range, and GPS."""
    if df.empty:
        return df.copy()

    filtered = df.copy()
    filtered["norm_severity"] = filtered["severity"].apply(normalize_severity_label)

    if severities is not None:
        norm_allowed = {normalize_severity_label(s) for s in severities}
        filtered = filtered[filtered["norm_severity"].isin(norm_allowed)]

    if damage_classes is not None and "damage_class" in filtered.columns:
        cls_allowed = {str(c).strip().lower() for c in damage_classes}
        filtered = filtered[
            filtered["damage_class"].fillna("pothole").astype(str).str.lower().isin(cls_allowed)
        ]

    if not include_unlocated and {"latitude", "longitude"}.issubset(filtered.columns):
        filtered = filtered[filtered.apply(_has_valid_gps, axis=1)]

    if exclude_simulated and "is_simulated_location" in filtered.columns:
        filtered = filtered[filtered["is_simulated_location"].fillna(0).astype(int) == 0]

    if start_date is not None or end_date is not None:
        ts_dates = pd.to_datetime(filtered["timestamp"], errors="coerce").dt.date
        if start_date is not None:
            filtered = filtered[ts_dates >= start_date]
            ts_dates = pd.to_datetime(filtered["timestamp"], errors="coerce").dt.date
        if end_date is not None:
            filtered = filtered[ts_dates <= end_date]

    query = location_query.strip().lower()
    if query:
        addr_match = (
            filtered["address"].fillna("").astype(str).str.lower().str.contains(query, regex=False)
            if "address" in filtered.columns
            else pd.Series(False, index=filtered.index)
        )
        coord_str = (
            filtered["latitude"].fillna("").astype(str)
            + ","
            + filtered["longitude"].fillna("").astype(str)
        ).str.lower()
        coord_match = coord_str.str.contains(query, regex=False)
        filtered = filtered[addr_match | coord_match]

    return filtered


def _make_pin_div_icon(severity: str, count: int = 1) -> folium.DivIcon:
    """Create a crisp HTML/SVG pin colored Green / Yellow / Orange / Red."""
    norm = normalize_severity_label(severity)
    fill = TRUE_PIN_COLORS[norm]
    text_color = "#111827" if norm == "MODERATE" else "#ffffff"
    badge = str(count) if count > 1 else ""
    pin_html = f"""
    <div style="position:relative;width:28px;height:34px;">
      <svg viewBox="0 0 24 30" width="28" height="34" style="filter:drop-shadow(0 2px 3px rgba(0,0,0,0.45));">
        <path d="M12 1C6.5 1 2 5.5 2 11c0 7.2 10 18 10 18s10-10.8 10-18c0-5.5-4.5-10-10-10z"
              fill="{fill}" stroke="#ffffff" stroke-width="1.8"/>
        <circle cx="12" cy="11" r="4.2" fill="#0f172a" fill-opacity="0.22"/>
      </svg>
      {f'<span style="position:absolute;top:4px;left:0;right:0;text-align:center;font-size:10px;font-weight:800;color:{text_color};">{badge}</span>' if badge else ''}
    </div>
    """
    return folium.DivIcon(
        html=pin_html,
        icon_size=(28, 34),
        icon_anchor=(14, 34),
        popup_anchor=(0, -30),
    )


def build_severity_map(
    df: pd.DataFrame,
    *,
    show_heatmap: bool = True,
    use_marker_cluster: bool = True,
    deduplicate_nearby: bool = True,
    cluster_radius_m: float = 25.0,
) -> folium.Map:
    """
    Build an interactive Folium Smart Road Map displaying ONLY valid geolocated records.

    - True Green (LOW), Yellow (MODERATE), Orange (HIGH), Red (CRITICAL) pins
    - Spatial deduplication of nearby GPS detections (within cluster_radius_m)
    - Toggleable MarkerCluster and severity-weighted HeatMap layer
    - Unlocated detections (missing/invalid GPS) are never plotted at fabricated offsets;
      instead an explicit 'Location unavailable' summary banner is embedded on the map.
    """
    default_lat, default_lon = 20.5937, 78.9629

    raw_df = df.copy() if df is not None else pd.DataFrame()
    if raw_df.empty:
        valid_df = raw_df
        unlocated_df = raw_df
    else:
        valid_mask = raw_df.apply(_has_valid_gps, axis=1)
        valid_df = raw_df[valid_mask].copy()
        unlocated_df = raw_df[~valid_mask].copy()

    has_gps = not valid_df.empty
    plot_df = valid_df
    if has_gps and deduplicate_nearby:
        plot_df = cluster_nearby_detections(valid_df, radius_m=cluster_radius_m)

    if has_gps:
        center_lat = float(plot_df["latitude"].mean())
        center_lon = float(plot_df["longitude"].mean())
        zoom_start = 13
    else:
        center_lat, center_lon = default_lat, default_lon
        zoom_start = 5

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
    )

    marker_layer = folium.FeatureGroup(name="Pothole Markers", show=True)
    target_container = MarkerCluster(name="Clustered Pins").add_to(marker_layer) if use_marker_cluster else marker_layer

    heat_points: list[list[float]] = []

    for _, row in plot_df.iterrows():
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        is_sim = int(row.get("is_simulated_location") or 0) == 1
        coord_note = "SIMULATED TEST LOCATION" if is_sim else "Verified / Recorded GPS"

        norm_sev = normalize_severity_label(str(row.get("severity", "LOW")))
        dmg_cls = html_lib.escape(str(row.get("damage_class") or "pothole").title())
        score_val = float(row.get("severity_score") or 0.0)
        report_count = int(row.get("report_count") or 1)
        address_str = html_lib.escape(str(row.get("address") or "Not specified"))
        priority_str = html_lib.escape(str(row.get("repair_priority") or "N/A"))
        source_str = html_lib.escape(str(row.get("source") or "upload"))
        ts_str = html_lib.escape(str(row.get("timestamp") or ""))
        conf_val = float(row.get("confidence") or 0.0)
        badge_hex = TRUE_PIN_COLORS[norm_sev]

        popup_html = (
            f"<div style='font-family:sans-serif;font-size:12.5px;line-height:1.45;'>"
            f"<div style='font-weight:700;margin-bottom:4px;'>"
            f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
            f"background:{badge_hex};margin-right:6px;'></span>"
            f"{dmg_cls} — {norm_sev} ({score_val:.1f}/100)</div>"
            f"<b>Damage Class:</b> {dmg_cls}<br>"
            f"<b>Reports Merged:</b> {report_count}<br>"
            f"<b>Confidence:</b> {conf_val * 100:.1f}%<br>"
            f"<b>Priority:</b> {priority_str}<br>"
            f"<b>Address:</b> {address_str}<br>"
            f"<b>Coordinates:</b> {lat:.5f}, {lon:.5f}<br>"
            f"<b>Timestamp:</b> {ts_str}<br>"
            f"<b>Source:</b> {source_str}<br>"
            f"<b>Location Type:</b> {coord_note}"
            f"</div>"
        )

        folium.Marker(
            location=[lat, lon],
            icon=_make_pin_div_icon(norm_sev, count=report_count),
            popup=folium.Popup(popup_html, max_width=310),
            tooltip=f"{dmg_cls} · {norm_sev} ({score_val:.0f}/100) · {report_count} report(s) · {coord_note}",
        ).add_to(target_container)

        weight = max(0.25, min(1.0, (score_val / 100.0) if score_val > 0 else 0.5))
        heat_points.append([lat, lon, weight])

    marker_layer.add_to(fmap)

    if show_heatmap and heat_points:
        heat_layer = folium.FeatureGroup(name="Pothole Density Heatmap", show=True)
        HeatMap(
            heat_points,
            radius=22,
            blur=16,
            max_zoom=16,
            min_opacity=0.35,
        ).add_to(heat_layer)
        heat_layer.add_to(fmap)

    if not unlocated_df.empty:
        sev_summary = ", ".join(
            sorted({normalize_severity_label(str(s)) for s in unlocated_df["severity"].tolist()})
        )
        notice_html = (
            f'<div style="position:fixed;bottom:14px;left:14px;z-index:999;'
            f'background:rgba(15,23,42,0.88);color:#f8fafc;padding:8px 12px;'
            f'border-radius:8px;font-family:sans-serif;font-size:12px;'
            f'border:1px solid rgba(148,163,184,0.35);">'
            f'Location unavailable for {len(unlocated_df)} unlocated detection(s) '
            f'({html_lib.escape(sev_summary)}) — omitted from map (no fabricated GPS).</div>'
        )
        fmap.get_root().html.add_child(folium.Element(notice_html))

    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap
