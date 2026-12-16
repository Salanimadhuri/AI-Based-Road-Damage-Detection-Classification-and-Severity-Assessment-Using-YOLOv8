"""Phase 3 verification suite: GPS tracking, EXIF, telemetry, reverse geocoding, clustering & smart map."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from db.migrations import init_db
from db.repositories import insert_detection, load_detections_df, load_pothole_locations_df
from services.geolocation import (
    cluster_nearby_detections,
    extract_exif_gps,
    haversine_meters,
    lookup_gps_for_frame,
    parse_video_gps_telemetry,
    reverse_geocode,
    validate_coordinates,
)
from services.mapping import build_severity_map, filter_detections_for_map
from services.video_tracker import process_video_file


def test_coordinate_validation_and_haversine():
    assert validate_coordinates(12.9716, 77.5946)[0] is True
    assert validate_coordinates(95.0, 77.5946)[0] is False
    assert validate_coordinates(12.9716, -190.0)[0] is False
    assert validate_coordinates(float("nan"), 77.0)[0] is False

    d_same = haversine_meters(12.9716, 77.5946, 12.9716, 77.5946)
    assert d_same == 0.0
    d_near = haversine_meters(12.9716, 77.5946, 12.9717, 77.5946)
    assert 10.0 < d_near < 13.0


def test_exif_gps_extraction_from_image():
    import io

    img = Image.new("RGB", (100, 100), color=(120, 120, 120))
    exif = Image.Exif()
    # Tag 34853 = GPSInfo IFD: 1=LatRef, 2=LatDMS, 3=LonRef, 4=LonDMS
    exif[34853] = {
        1: "N",
        2: (12.0, 58.0, 17.76),
        3: "E",
        4: (77.0, 35.0, 40.56),
    }
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    reopened = Image.open(buf)

    coords = extract_exif_gps(reopened)
    assert coords is not None
    lat, lon = coords
    assert abs(lat - 12.9716) < 0.001
    assert abs(lon - 77.5946) < 0.001


def test_video_telemetry_parsing_and_interpolation():
    csv_bytes = (
        b"frame,latitude,longitude\n"
        b"1,12.9700,77.5900\n"
        b"11,12.9800,77.6000\n"
    )
    pts = parse_video_gps_telemetry(csv_bytes, "track.csv")
    assert len(pts) == 2
    mid = lookup_gps_for_frame(pts, frame_number=6, fps=24.0)
    assert mid is not None
    assert abs(mid[0] - 12.975) < 1e-5
    assert abs(mid[1] - 77.595) < 1e-5

    gpx_bytes = (
        b'<gpx version="1.1"><trk><trkseg>'
        b'<trkpt lat="13.0604" lon="80.2496"></trkpt>'
        b"</trkseg></trk></gpx>"
    )
    gpx_pts = parse_video_gps_telemetry(gpx_bytes, "route.gpx")
    assert len(gpx_pts) == 1
    assert abs(gpx_pts[0]["latitude"] - 13.0604) < 1e-4


def test_reverse_geocoding_online_and_offline_fallback():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "display_name": "MG Road, Bengaluru, Karnataka, India",
        "address": {"road": "MG Road", "suburb": "Shanthala Nagar"},
    }
    mock_resp.raise_for_status.return_value = None

    with patch("services.geolocation.requests.get", return_value=mock_resp):
        res = reverse_geocode(12.97561, 77.60661, is_simulated=False)
        assert "MG Road" in res["address"]
        assert res["provider"] == "nominatim"

        sim_res = reverse_geocode(12.97562, 77.60662, is_simulated=True)
        assert sim_res["address"].startswith("[SIMULATED TEST]")

    with patch("services.geolocation.requests.get", side_effect=OSError("offline")):
        offline_res = reverse_geocode(19.07601, 72.87771, is_simulated=False)
        assert offline_res["provider"] == "offline_fallback"
        assert "19.07601" in offline_res["address"]


def test_spatial_clustering_and_location_db_deduplication(tmp_path: Path):
    db_path = tmp_path / "gps.db"
    init_db(db_path)

    # Two detections ~11 meters apart -> should merge into 1 cluster in pothole_locations
    insert_detection(
        timestamp="2026-12-14 10:00:00",
        confidence=0.82,
        severity="MODERATE",
        severity_score=45.0,
        bbox_area=4000.0,
        x1=10, y1=10, x2=70, y2=70,
        source="upload",
        latitude=12.97160,
        longitude=77.59460,
        address="MG Road A",
        db_path=db_path,
    )
    insert_detection(
        timestamp="2026-12-14 10:05:00",
        confidence=0.91,
        severity="CRITICAL",
        severity_score=84.0,
        bbox_area=18000.0,
        x1=20, y1=20, x2=200, y2=120,
        source="upload",
        latitude=12.97168,
        longitude=77.59462,
        address="MG Road A",
        db_path=db_path,
    )
    # Third detection ~500m away -> separate cluster
    insert_detection(
        timestamp="2026-12-14 11:00:00",
        confidence=0.70,
        severity="LOW",
        severity_score=25.0,
        bbox_area=1500.0,
        x1=10, y1=10, x2=50, y2=45,
        source="upload",
        latitude=12.97600,
        longitude=77.59800,
        address="Cubbon Park Rd",
        db_path=db_path,
    )

    locs = load_pothole_locations_df(db_path=db_path)
    assert len(locs) == 2
    merged = locs[locs["detection_count"] == 2].iloc[0]
    assert merged["max_severity"] == "CRITICAL"

    det_df = load_detections_df(db_path=db_path)
    clusters = cluster_nearby_detections(det_df, radius_m=25.0)
    assert len(clusters) == 2


def test_smart_map_colors_heatmap_clusters_and_filters(tmp_path: Path):
    db_path = tmp_path / "map3.db"
    init_db(db_path)

    rows = [
        ("2026-12-10 09:00:00", "LOW", 22.0, 12.9710, 77.5910, "Indiranagar 100ft Rd", 0),
        ("2026-12-11 10:00:00", "MODERATE", 44.0, 12.9725, 77.5930, "MG Road Junction", 0),
        ("2026-12-12 11:00:00", "HIGH", 66.0, 12.9740, 77.5950, "Brigade Road", 0),
        ("2026-12-14 12:00:00", "CRITICAL", 88.0, 12.9760, 77.5970, "[SIMULATED TEST] Trinity Circle", 1),
    ]
    for ts, sev, score, lat, lon, addr, sim in rows:
        insert_detection(
            timestamp=ts,
            confidence=0.85,
            severity=sev,
            severity_score=score,
            bbox_area=5000.0,
            x1=10, y1=10, x2=80, y2=80,
            source="upload",
            latitude=lat,
            longitude=lon,
            address=addr,
            is_simulated_location=sim,
            db_path=db_path,
        )

    df = load_detections_df(db_path=db_path)
    fmap = build_severity_map(df, show_heatmap=True, use_marker_cluster=True, deduplicate_nearby=True)
    rendered = fmap.get_root().render()
    for hex_color in ("#22c55e", "#facc15", "#f97316", "#ef4444"):
        assert hex_color in rendered
    assert "Pothole Density Heatmap" in rendered
    assert "SIMULATED TEST LOCATION" in rendered

    # Test filtering by location search, severity, and date range
    by_loc = filter_detections_for_map(df, location_query="Brigade")
    assert len(by_loc) == 1
    assert by_loc.iloc[0]["severity"] == "HIGH"

    by_date = filter_detections_for_map(
        df, start_date=date(2026, 12, 12), end_date=date(2026, 12, 14)
    )
    assert len(by_date) == 2

    no_sim = filter_detections_for_map(df, exclude_simulated=True)
    assert len(no_sim) == 3


def test_video_processing_with_gps_telemetry(tmp_path: Path):
    db_path = tmp_path / "vid_gps.db"
    snap_dir = tmp_path / "vid_gps_snaps"
    vid_path = tmp_path / "gps_survey.mp4"
    init_db(db_path)

    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(6):
        writer.write(np.full((240, 320, 3), 100, dtype=np.uint8))
    writer.release()

    class _FakeTensor:
        def __init__(self, vals):
            self._vals = np.array(vals, dtype=float)

        def tolist(self):
            return self._vals.tolist()

        def __float__(self):
            return float(self._vals)

        def __int__(self):
            return int(self._vals)

    class _FakeBox:
        def __init__(self, coords, conf):
            self.cls = _FakeTensor(0)
            self.conf = _FakeTensor(conf)
            self.xyxy = [_FakeTensor(coords)]

    fake_model = MagicMock()
    fake_model.names = {0: "pothole"}

    def _pred(*args, **kwargs):
        res = MagicMock()
        res.plot.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        res.boxes = [_FakeBox([60, 80, 180, 180], 0.89)]
        res.masks = None
        return [res]

    fake_model.predict.side_effect = _pred

    telemetry = [
        {"frame": 1, "timestamp_sec": 0.0, "latitude": 12.9716, "longitude": 77.5946},
        {"frame": 6, "timestamp_sec": 0.5, "latitude": 12.9720, "longitude": 77.5950},
    ]

    with patch("services.geolocation.reverse_geocode", return_value={"address": "MG Road Test", "provider": "mock"}):
        res = process_video_file(
            vid_path,
            fake_model,
            0.25,
            frame_stride=2,
            gps_telemetry=telemetry,
            resolve_addresses=True,
            db_path=db_path,
            snapshot_dir=snap_dir,
        )

    assert len(res.logged_ids) == 1
    df = load_detections_df(db_path=db_path)
    assert pd.notna(df.iloc[0]["latitude"])
    assert df.iloc[0]["address"] == "MG Road Test"
