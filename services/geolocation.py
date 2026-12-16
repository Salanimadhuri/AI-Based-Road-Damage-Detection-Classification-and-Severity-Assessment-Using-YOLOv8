"""Real GPS tracking, EXIF GPS extraction, video telemetry, reverse geocoding, and spatial clustering."""

from __future__ import annotations

import csv
import io
import json
import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Any

import pandas as pd
import requests
from PIL import ExifTags, Image

import config
from services.severity import SEVERITY_LEVELS, normalize_severity_label

EARTH_RADIUS_M = 6_371_000.0

SIMULATED_TEST_LOCATIONS: dict[str, dict[str, Any]] = {
    "[SIMULATED TEST] MG Road Corridor, Bengaluru": {
        "latitude": 12.9756,
        "longitude": 77.6066,
        "address": "[SIMULATED TEST] MG Road, Bengaluru, Karnataka",
        "road_name": "MG Road",
        "ward": "Shanthala Nagar (Simulated)",
    },
    "[SIMULATED TEST] Connaught Place Outer Circle, New Delhi": {
        "latitude": 28.6315,
        "longitude": 77.2167,
        "address": "[SIMULATED TEST] Connaught Place, New Delhi",
        "road_name": "Outer Circle",
        "ward": "NDMC Zone (Simulated)",
    },
    "[SIMULATED TEST] Anna Salai Stretch, Chennai": {
        "latitude": 13.0604,
        "longitude": 80.2496,
        "address": "[SIMULATED TEST] Anna Salai, Chennai, Tamil Nadu",
        "road_name": "Anna Salai",
        "ward": "Zone 9 (Simulated)",
    },
}


def validate_coordinates(latitude: float | None, longitude: float | None) -> tuple[bool, str]:
    """Validate WGS84 latitude and longitude bounds."""
    if latitude is None or longitude is None:
        return False, "Latitude and longitude are required."
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return False, "Latitude and longitude must be numeric."
    if math.isnan(lat) or math.isnan(lon):
        return False, "Coordinates cannot be NaN."
    if not (-90.0 <= lat <= 90.0):
        return False, "Latitude must be between -90.0 and 90.0."
    if not (-180.0 <= lon <= 180.0):
        return False, "Longitude must be between -180.0 and 180.0."
    return True, "Valid coordinates."


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in meters between two WGS84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _dms_to_decimal(dms: Any, ref: str) -> float | None:
    """Convert EXIF DMS tuple/sequence to signed decimal degrees."""
    try:
        deg = float(dms[0])
        minutes = float(dms[1])
        seconds = float(dms[2])
        val = deg + (minutes / 60.0) + (seconds / 3600.0)
        if str(ref).strip().upper() in {"S", "W"}:
            val = -val
        return round(val, 6)
    except Exception:
        return None


def extract_exif_gps(pil_image: Image.Image) -> tuple[float, float] | None:
    """Extract decimal (latitude, longitude) from image EXIF GPS tags if present."""
    try:
        exif = pil_image.getexif()
        if not exif:
            return None

        gps_ifd = None
        if hasattr(ExifTags, "IFD") and hasattr(ExifTags.IFD, "GPSInfo"):
            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
        if not gps_ifd:
            gps_raw = exif.get(34853)
            if isinstance(gps_raw, dict):
                gps_ifd = gps_raw
        if not gps_ifd:
            return None

        gps_named = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat_dms = gps_named.get("GPSLatitude")
        lat_ref = gps_named.get("GPSLatitudeRef", "N")
        lon_dms = gps_named.get("GPSLongitude")
        lon_ref = gps_named.get("GPSLongitudeRef", "E")

        if lat_dms is None or lon_dms is None:
            return None
        lat = _dms_to_decimal(lat_dms, lat_ref)
        lon = _dms_to_decimal(lon_dms, lon_ref)
        ok, _ = validate_coordinates(lat, lon)
        return (lat, lon) if ok and lat is not None and lon is not None else None
    except Exception:
        return None


def parse_video_gps_telemetry(file_bytes: bytes, filename: str) -> list[dict]:
    """
    Parse optional video GPS telemetry from CSV, JSON, or GPX.

    CSV expected columns: frame (or timestamp_sec), latitude (or lat), longitude (or lon)
    JSON expected: list of objects with frame/timestamp_sec and latitude/longitude
    GPX expected: <trkpt lat="..." lon="..."> elements
    """
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    points: list[dict] = []

    if ext == "csv":
        text = file_bytes.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        for idx, row in enumerate(reader):
            norm = {str(k).strip().lower(): v for k, v in row.items() if k}
            lat_raw = norm.get("latitude") or norm.get("lat")
            lon_raw = norm.get("longitude") or norm.get("lon") or norm.get("lng")
            if lat_raw is None or lon_raw is None:
                continue
            lat, lon = float(lat_raw), float(lon_raw)
            ok, _ = validate_coordinates(lat, lon)
            if not ok:
                continue
            frame_val = norm.get("frame") or norm.get("frame_number")
            ts_val = norm.get("timestamp_sec") or norm.get("time_sec") or norm.get("sec")
            points.append(
                {
                    "frame": int(float(frame_val)) if frame_val not in (None, "") else None,
                    "timestamp_sec": float(ts_val) if ts_val not in (None, "") else float(idx),
                    "latitude": lat,
                    "longitude": lon,
                }
            )
    elif ext == "json":
        data = json.loads(file_bytes.decode("utf-8", errors="replace"))
        if isinstance(data, dict):
            data = data.get("points") or data.get("telemetry") or []
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            lat = float(item.get("latitude", item.get("lat", 999)))
            lon = float(item.get("longitude", item.get("lon", 999)))
            ok, _ = validate_coordinates(lat, lon)
            if not ok:
                continue
            points.append(
                {
                    "frame": int(item["frame"]) if item.get("frame") is not None else None,
                    "timestamp_sec": (
                        float(item["timestamp_sec"])
                        if item.get("timestamp_sec") is not None
                        else float(idx)
                    ),
                    "latitude": lat,
                    "longitude": lon,
                }
            )
    elif ext == "gpx":
        root = ET.fromstring(file_bytes.decode("utf-8", errors="replace"))
        idx = 0
        for elem in root.iter():
            if elem.tag.endswith("trkpt"):
                lat = float(elem.attrib.get("lat", 999))
                lon = float(elem.attrib.get("lon", 999))
                ok, _ = validate_coordinates(lat, lon)
                if ok:
                    points.append(
                        {
                            "frame": None,
                            "timestamp_sec": float(idx),
                            "latitude": lat,
                            "longitude": lon,
                        }
                    )
                    idx += 1

    return points


def lookup_gps_for_frame(
    telemetry: list[dict],
    frame_number: int,
    fps: float = 24.0,
) -> tuple[float, float] | None:
    """Resolve (latitude, longitude) for a video frame using exact match or linear interpolation."""
    if not telemetry:
        return None

    frame_pts = [p for p in telemetry if p.get("frame") is not None]
    if frame_pts:
        frame_pts.sort(key=lambda p: p["frame"])
        if frame_number <= frame_pts[0]["frame"]:
            return frame_pts[0]["latitude"], frame_pts[0]["longitude"]
        if frame_number >= frame_pts[-1]["frame"]:
            return frame_pts[-1]["latitude"], frame_pts[-1]["longitude"]
        for a, b in zip(frame_pts, frame_pts[1:]):
            if a["frame"] <= frame_number <= b["frame"]:
                span = max(1, b["frame"] - a["frame"])
                t = (frame_number - a["frame"]) / span
                lat = a["latitude"] + t * (b["latitude"] - a["latitude"])
                lon = a["longitude"] + t * (b["longitude"] - a["longitude"])
                return round(lat, 6), round(lon, 6)

    target_sec = max(0.0, (frame_number - 1) / max(1.0, fps))
    ts_pts = sorted(telemetry, key=lambda p: float(p.get("timestamp_sec", 0.0)))
    if target_sec <= ts_pts[0]["timestamp_sec"]:
        return ts_pts[0]["latitude"], ts_pts[0]["longitude"]
    if target_sec >= ts_pts[-1]["timestamp_sec"]:
        return ts_pts[-1]["latitude"], ts_pts[-1]["longitude"]
    for a, b in zip(ts_pts, ts_pts[1:]):
        if a["timestamp_sec"] <= target_sec <= b["timestamp_sec"]:
            span = max(1e-6, b["timestamp_sec"] - a["timestamp_sec"])
            t = (target_sec - a["timestamp_sec"]) / span
            lat = a["latitude"] + t * (b["latitude"] - a["latitude"])
            lon = a["longitude"] + t * (b["longitude"] - a["longitude"])
            return round(lat, 6), round(lon, 6)
    return None


def assess_video_telemetry_sync(
    telemetry: list[dict],
    fps: float,
    total_frames: int,
) -> dict[str, Any]:
    """
    Validate alignment between loaded GPS telemetry and actual video properties.

    Reports whether frame-index mapping is available, whether timestamp_sec spans
    diverge from total_frames/fps (e.g. 24-frame 12 FPS video with 0..1s CSV timestamps),
    and whether coordinates match built-in simulated corridor coordinates.
    """
    if not telemetry:
        return {"has_telemetry": False, "sync_mode": "none", "is_simulated_sample": False, "warnings": []}

    frame_pts = [p for p in telemetry if p.get("frame") is not None]
    sync_mode = "frame_index" if frame_pts else "timestamp_sec"
    warnings_list: list[str] = []

    video_dur = (float(total_frames) / max(1.0, float(fps))) if total_frames > 0 else 0.0
    ts_vals = [float(p["timestamp_sec"]) for p in telemetry if p.get("timestamp_sec") is not None]
    if ts_vals and video_dur > 0:
        max_ts = max(ts_vals)
        if abs(max_ts - video_dur) > max(0.4, 0.25 * video_dur):
            warnings_list.append(
                f"Telemetry timestamps end at {max_ts:.2f}s while video duration is {video_dur:.2f}s "
                f"({fps:.1f} FPS, {total_frames} frames). Using `{sync_mode}` lookup priority."
            )

    sim_ref = next(iter(SIMULATED_TEST_LOCATIONS.values()))
    first_lat = float(telemetry[0]["latitude"])
    first_lon = float(telemetry[0]["longitude"])
    is_sim_sample = haversine_meters(first_lat, first_lon, sim_ref["latitude"], sim_ref["longitude"]) < 500.0
    if is_sim_sample:
        warnings_list.append(
            "Telemetry coordinates match the bundled sample corridor (Bengaluru test route) — label as [SIMULATED TEST] if testing."
        )

    return {
        "has_telemetry": True,
        "point_count": len(telemetry),
        "sync_mode": sync_mode,
        "is_simulated_sample": is_sim_sample,
        "warnings": warnings_list,
    }


@lru_cache(maxsize=512)
def _cached_nominatim_lookup(lat_key: float, lon_key: float, timeout: float = 4.0) -> dict:
    """Query Nominatim reverse geocoding API with caching and safe fallback."""
    url = "https://nominatim.openstreetmap.org/reverse"
    params = {
        "lat": lat_key,
        "lon": lon_key,
        "format": "jsonv2",
        "addressdetails": 1,
    }
    headers = {"User-Agent": config.GEOCODING_USER_AGENT}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        addr_obj = payload.get("address") or {}
        road = (
            addr_obj.get("road")
            or addr_obj.get("pedestrian")
            or addr_obj.get("highway")
            or ""
        )
        ward = (
            addr_obj.get("suburb")
            or addr_obj.get("neighbourhood")
            or addr_obj.get("city_district")
            or addr_obj.get("city")
            or addr_obj.get("town")
            or ""
        )
        display_name = payload.get("display_name") or f"Lat {lat_key:.5f}, Lon {lon_key:.5f}"
        return {
            "address": display_name,
            "road_name": road,
            "ward": ward,
            "provider": "nominatim",
        }
    except Exception:
        return {
            "address": f"Lat {lat_key:.5f}, Lon {lon_key:.5f} (Address lookup offline)",
            "road_name": "",
            "ward": "",
            "provider": "offline_fallback",
        }


def reverse_geocode(
    latitude: float,
    longitude: float,
    is_simulated: bool = False,
    timeout: float = 4.0,
) -> dict:
    """Convert WGS84 coordinates into a readable address via reverse geocoding."""
    ok, msg = validate_coordinates(latitude, longitude)
    if not ok:
        raise ValueError(msg)

    lat_key = round(float(latitude), 5)
    lon_key = round(float(longitude), 5)
    result = dict(_cached_nominatim_lookup(lat_key, lon_key, timeout=timeout))
    if is_simulated and not result["address"].startswith("[SIMULATED TEST]"):
        result["address"] = f"[SIMULATED TEST] {result['address']}"
    return result


def cluster_nearby_detections(
    df: pd.DataFrame,
    radius_m: float = 25.0,
) -> pd.DataFrame:
    """
    Cluster nearby GPS-tagged detections within `radius_m` meters to avoid
    duplicate pothole reports on the map and analytics.
    """
    if df.empty or "latitude" not in df.columns or "longitude" not in df.columns:
        return pd.DataFrame()

    gps_df = df.dropna(subset=["latitude", "longitude"]).copy()
    if gps_df.empty:
        return pd.DataFrame()

    sev_rank = {level: idx for idx, level in enumerate(SEVERITY_LEVELS)}
    clusters: list[dict] = []

    for _, row in gps_df.iterrows():
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        norm_sev = normalize_severity_label(str(row.get("severity", "LOW")))
        score = float(row.get("severity_score") or 0.0)
        sim_flag = int(row.get("is_simulated_location") or 0)

        matched_cluster = None
        for cl in clusters:
            if cl["is_simulated_location"] != sim_flag:
                continue
            if haversine_meters(lat, lon, cl["latitude"], cl["longitude"]) <= radius_m:
                matched_cluster = cl
                break

        if matched_cluster is None:
            clusters.append(
                {
                    "cluster_id": f"LOC-{len(clusters) + 1:04d}",
                    "latitude": lat,
                    "longitude": lon,
                    "address": str(row.get("address") or ""),
                    "report_count": 1,
                    "max_severity": norm_sev,
                    "max_score": score,
                    "scores": [score],
                    "confidences": [float(row.get("confidence") or 0.0)],
                    "latest_timestamp": str(row.get("timestamp") or ""),
                    "sources": {str(row.get("source") or "")},
                    "is_simulated_location": sim_flag,
                    "detection_ids": [int(row["id"])] if "id" in row else [],
                    "repair_priority": str(row.get("repair_priority") or ""),
                }
            )
        else:
            n = matched_cluster["report_count"]
            matched_cluster["latitude"] = (matched_cluster["latitude"] * n + lat) / (n + 1)
            matched_cluster["longitude"] = (matched_cluster["longitude"] * n + lon) / (n + 1)
            matched_cluster["report_count"] = n + 1
            matched_cluster["scores"].append(score)
            matched_cluster["confidences"].append(float(row.get("confidence") or 0.0))
            if not matched_cluster["address"] and row.get("address"):
                matched_cluster["address"] = str(row.get("address"))
            if sev_rank[norm_sev] > sev_rank[matched_cluster["max_severity"]]:
                matched_cluster["max_severity"] = norm_sev
                matched_cluster["repair_priority"] = str(row.get("repair_priority") or "")
            if score > matched_cluster["max_score"]:
                matched_cluster["max_score"] = score
            ts = str(row.get("timestamp") or "")
            if ts > matched_cluster["latest_timestamp"]:
                matched_cluster["latest_timestamp"] = ts
            matched_cluster["sources"].add(str(row.get("source") or ""))
            if "id" in row:
                matched_cluster["detection_ids"].append(int(row["id"]))

    records = []
    for cl in clusters:
        avg_score = sum(cl["scores"]) / len(cl["scores"])
        avg_conf = sum(cl["confidences"]) / len(cl["confidences"])
        records.append(
            {
                "cluster_id": cl["cluster_id"],
                "latitude": round(cl["latitude"], 6),
                "longitude": round(cl["longitude"], 6),
                "address": cl["address"] or f"Lat {cl['latitude']:.5f}, Lon {cl['longitude']:.5f}",
                "report_count": cl["report_count"],
                "severity": cl["max_severity"],
                "severity_score": round(cl["max_score"], 1),
                "avg_severity_score": round(avg_score, 1),
                "confidence": round(avg_conf, 3),
                "timestamp": cl["latest_timestamp"],
                "source": ", ".join(sorted(s for s in cl["sources"] if s)),
                "is_simulated_location": cl["is_simulated_location"],
                "repair_priority": cl["repair_priority"],
                "detection_ids": cl["detection_ids"],
            }
        )

    return pd.DataFrame(records)


def browser_geolocation_html() -> str:
    """Return an HTML5 Geolocation helper widget for capturing device GPS in-browser."""
    return """
<div style="font-family:sans-serif;padding:10px 12px;border-radius:10px;
            background:rgba(255,255,255,0.06);border:1px solid rgba(129,140,248,0.35);color:#e2e8f0;">
  <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
    <button id="gps-btn" onclick="fetchGps()"
      style="background:#6366f1;color:white;border:none;border-radius:8px;
             padding:7px 14px;font-weight:600;cursor:pointer;">
      📡 Read Device GPS
    </button>
    <span id="gps-status" style="font-size:0.84rem;color:#cbd5e1;">
      Click to read browser GPS coordinates (requires location permission).
    </span>
  </div>
</div>
<script>
function fetchGps() {
  var status = document.getElementById('gps-status');
  if (!navigator.geolocation) {
    status.textContent = 'Geolocation API is not supported by this browser.';
    return;
  }
  status.textContent = 'Requesting device GPS...';
  navigator.geolocation.getCurrentPosition(
    function(pos) {
      var lat = pos.coords.latitude.toFixed(6);
      var lon = pos.coords.longitude.toFixed(6);
      var acc = Math.round(pos.coords.accuracy);
      status.innerHTML = '<b>Detected:</b> Lat <code>' + lat + '</code>, Lon <code>' + lon + '</code> (±' + acc + ' m) — enter these in the GPS fields below.';
      try {
        var url = new URL(window.parent.location.href);
        url.searchParams.set('gps_lat', lat);
        url.searchParams.set('gps_lon', lon);
        window.parent.history.replaceState({}, '', url.toString());
      } catch (e) {}
    },
    function(err) {
      status.textContent = 'GPS unavailable (' + err.message + '). Use Manual GPS entry.';
    },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
  );
}
</script>
"""
