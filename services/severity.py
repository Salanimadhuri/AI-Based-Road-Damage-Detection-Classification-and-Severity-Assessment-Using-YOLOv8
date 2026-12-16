"""Intelligent 4-tier pothole severity assessment module.

Computes a 0–100 severity score, severity level (LOW / MODERATE / HIGH / CRITICAL),
risk category, repair priority, and a transparent human-readable explanation.

Important: From standard uncalibrated RGB images/videos, this module uses only
image-space visual measurements (relative bounding-box or segmentation area,
detection confidence, vertical road-foreground prominence, and multi-hazard
density). It never fabricates physical depth or physical cm/mm dimensions unless
calibrated measurements are explicitly supplied.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


SEVERITY_LEVELS = ("LOW", "MODERATE", "HIGH", "CRITICAL")

SEVERITY_DISPLAY_NAMES = {
    "LOW": "LOW",
    "MODERATE": "MEDIUM (MODERATE)",
    "HIGH": "HIGH",
    "CRITICAL": "CRITICAL",
}

SEVERITY_RESPONSE_TIMES = {
    "LOW": "Routine monitoring cycle",
    "MODERATE": "Within 14 days",
    "HIGH": "48–72 hours",
    "CRITICAL": "Immediate (<24 hrs)",
}

UNIFIED_DAMAGE_CLASSES = (
    "pothole",
    "alligator cracking",
    "edge cracking",
    "longitudinal cracking",
    "patching",
    "rutting",
    "transverse cracking",
)

# Configurable uncalibrated heuristic class-risk offsets (0 for pothole preserves exact baseline scoring).
DEFAULT_CLASS_HEURISTIC_MODIFIERS: dict[str, float] = {
    "pothole": 0.0,
    "alligator cracking": 4.0,
    "rutting": 3.0,
    "edge cracking": -2.0,
    "transverse cracking": -4.0,
    "longitudinal cracking": -5.0,
    "patching": -8.0,
}

SEVERITY_COLORS = {
    "LOW": {"hex": "#22c55e", "bg": "rgba(34,197,94,0.16)", "folium": "green", "emoji": "🟢"},
    "MODERATE": {"hex": "#eab308", "bg": "rgba(234,179,8,0.18)", "folium": "beige", "emoji": "🟡"},
    "HIGH": {"hex": "#f97316", "bg": "rgba(249,115,22,0.18)", "folium": "orange", "emoji": "🟠"},
    "CRITICAL": {"hex": "#ef4444", "bg": "rgba(239,68,68,0.20)", "folium": "red", "emoji": "🔴"},
}


@dataclass(frozen=True)
class SeverityAssessment:
    score: float
    severity_level: str
    risk_category: str
    repair_priority: str
    bbox_area: float
    bbox_area_ratio: float
    confidence: float
    explanation: str
    measurement_basis: str
    score_breakdown: dict[str, float] | None = None
    response_time: str = ""

    def __post_init__(self) -> None:
        if not self.response_time:
            object.__setattr__(
                self,
                "response_time",
                SEVERITY_RESPONSE_TIMES.get(normalize_severity_label(self.severity_level), "Routine monitoring cycle"),
            )

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_severity_label(severity: str | None) -> str:
    """Normalize legacy (Low/Medium/High) and 4-tier severity labels."""
    val = (severity or "").strip().upper()
    mapping = {
        "LOW": "LOW",
        "MEDIUM": "MODERATE",
        "MODERATE": "MODERATE",
        "HIGH": "HIGH",
        "CRITICAL": "CRITICAL",
    }
    return mapping.get(val, "LOW")


def assess_pothole_severity(
    *,
    box: list[float] | tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    confidence: float,
    frame_detection_count: int = 1,
    segmentation_area: float | None = None,
    calibrated_px_per_cm: float | None = None,
    measured_depth_cm: float | None = None,
    damage_class: str = "pothole",
    class_modifiers: dict[str, float] | None = None,
) -> SeverityAssessment:
    """
    Assess road-damage severity using configurable uncalibrated image-space heuristics
    across all 7 unified classes (no engineering-calibrated physical severity claimed).

    Scoring breakdown (0–100):
    - Visual area coverage (0–45 pts): concave scaling of bbox/mask area vs frame area
    - Model confidence (0–25 pts): scaled detection confidence
    - Foreground road prominence (0–15 pts): lower-frame proximity to vehicle path
    - Multi-hazard frame density (0–15 pts): co-occurring detections in the same frame
    - Configurable heuristic class offset (`0` for pothole, adjustable for distress classes)
    """
    x1, y1, x2, y2 = [float(v) for v in box]
    safe_w = max(1, int(frame_width))
    safe_h = max(1, int(frame_height))
    frame_area = float(safe_w * safe_h)

    bbox_area = max(0.0, (x2 - x1) * (y2 - y1))
    effective_area = (
        float(segmentation_area)
        if segmentation_area is not None and segmentation_area > 0
        else bbox_area
    )
    area_ratio = min(1.0, max(0.0, effective_area / frame_area))
    conf_clamped = min(1.0, max(0.0, float(confidence)))

    area_pts = 45.0 * min(1.0, (area_ratio / 0.12) ** 0.55)
    conf_pts = 25.0 * conf_clamped

    center_y_norm = min(1.0, max(0.0, ((y1 + y2) / 2.0) / safe_h))
    prominence_pts = 15.0 * center_y_norm

    density_pts = min(15.0, max(0, int(frame_detection_count) - 1) * 5.0)

    norm_class = (damage_class or "pothole").strip().lower()
    modifiers = class_modifiers if class_modifiers is not None else DEFAULT_CLASS_HEURISTIC_MODIFIERS
    class_offset = float(modifiers.get(norm_class, 0.0))

    total_score = area_pts + conf_pts + prominence_pts + density_pts + class_offset

    basis_notes = [
        f"class '{norm_class}'" + (f" (heuristic offset {class_offset:+.1f} pts)" if class_offset else ""),
        f"relative {'mask' if segmentation_area else 'bbox'} area {area_ratio * 100:.2f}% "
        f"({effective_area:,.0f} px² of {safe_w}x{safe_h})",
        f"confidence {conf_clamped * 100:.1f}%",
        f"vertical frame position {center_y_norm * 100:.0f}%",
        f"{max(1, int(frame_detection_count))} hazard(s) in frame",
    ]

    calibrated_parts = []
    if calibrated_px_per_cm is not None and calibrated_px_per_cm > 0:
        est_width_cm = max(0.0, x2 - x1) / calibrated_px_per_cm
        est_height_cm = max(0.0, y2 - y1) / calibrated_px_per_cm
        calibrated_parts.append(f"calibrated span ~{est_width_cm:.1f}x{est_height_cm:.1f} cm")
    if measured_depth_cm is not None and measured_depth_cm >= 0:
        depth_bonus = min(10.0, measured_depth_cm * 1.2)
        total_score = min(100.0, total_score + depth_bonus)
        calibrated_parts.append(f"measured depth {measured_depth_cm:.1f} cm (+{depth_bonus:.1f} pts)")

    score = round(min(100.0, max(0.0, total_score)), 1)

    if score >= 75.0:
        level = "CRITICAL"
        risk_cat = "Critical Safety Emergency"
        priority = "P1 - Immediate Dispatch (<24 hrs)"
    elif score >= 55.0:
        level = "HIGH"
        risk_cat = "High Structural Hazard"
        priority = "P2 - Urgent Repair (48–72 hrs)"
    elif score >= 35.0:
        level = "MODERATE"
        risk_cat = "Moderate Pavement Distress"
        priority = "P3 - Scheduled Patching (14 days)"
    else:
        level = "LOW"
        risk_cat = "Minor Surface Wear"
        priority = "P4 - Routine Monitoring"
    response_time = SEVERITY_RESPONSE_TIMES[level]

    if calibrated_parts:
        measurement_basis = "Calibrated visual + sensor input: " + "; ".join(calibrated_parts)
    else:
        measurement_basis = (
            "Uncalibrated image-space metrics only (no physical depth or cm dimensions claimed)"
        )

    explanation = (
        f"Scored {score}/100 ({level}) from "
        f"area coverage ({area_pts:.1f}/45), confidence ({conf_pts:.1f}/25), "
        f"road prominence ({prominence_pts:.1f}/15), and multi-hazard density ({density_pts:.1f}/15). "
        f"Inputs: {', '.join(basis_notes)}. {measurement_basis}."
    )

    return SeverityAssessment(
        score=score,
        severity_level=level,
        risk_category=risk_cat,
        repair_priority=priority,
        bbox_area=round(bbox_area, 1),
        bbox_area_ratio=round(area_ratio, 5),
        confidence=round(conf_clamped, 4),
        explanation=explanation,
        measurement_basis=measurement_basis,
        score_breakdown={
            "area_coverage": round(area_pts, 1),
            "confidence": round(conf_pts, 1),
            "road_prominence": round(prominence_pts, 1),
            "multi_hazard_density": round(density_pts, 1),
        },
        response_time=response_time,
    )


def deduplicate_detection_records(detections_df):
    """
    Collapse identifiable repeat upload/track records so repeated test uploads
    do not distort unique-inspection metrics or deduplicated RCI calculations.
    Rows without geometry/track fields are preserved individually.
    """
    if detections_df is None or detections_df.empty:
        return detections_df

    seen_keys: set[tuple] = set()
    keep_indices = []
    for idx, row in detections_df.iterrows():
        src = str(row.get("source") or "upload").strip().lower()
        track_id = str(row.get("track_id") or "").strip()
        norm_cls = str(row.get("damage_class") or row.get("label") or "pothole").strip().lower()
        if src in {"video", "camera"} and track_id:
            key = ("track", src, track_id, norm_cls, str(row.get("address") or ""))
        elif {"x1", "y1", "x2", "y2"}.issubset(detections_df.columns) and all(
            row.get(c) is not None and str(row.get(c)) != "nan" for c in ("x1", "y1", "x2", "y2")
        ):
            key = (
                "geom",
                src,
                norm_cls,
                round(float(row.get("x1") or 0.0), 1),
                round(float(row.get("y1") or 0.0), 1),
                round(float(row.get("x2") or 0.0), 1),
                round(float(row.get("y2") or 0.0), 1),
                round(float(row.get("confidence") or 0.0), 3),
                normalize_severity_label(str(row.get("severity") or "")),
                str(row.get("address") or ""),
            )
        else:
            key = ("row", str(idx), str(row.get("id") or idx))

        if key not in seen_keys:
            seen_keys.add(key)
            keep_indices.append(idx)
    return detections_df.loc[keep_indices].copy()


def _map_rci_category(condition_score: float) -> str:
    """Map 0-100 condition score (higher = better) to Good / Fair / Poor / Hazardous."""
    if condition_score >= 75.0:
        return "Good"
    if condition_score >= 55.0:
        return "Fair"
    if condition_score >= 35.0:
        return "Poor"
    return "Hazardous"


def compute_road_condition_score(detections_df) -> dict:
    """
    Compute a verified Road Condition Index (0-100, higher = better surface condition)
    strictly from logged detection records.

    Returns condition_score=None and label='Unassessed' when no verified detections
    exist, preventing empty logs from reporting a misleading 100/100 score.
    """
    if detections_df is None or detections_df.empty:
        return {
            "condition_score": None,
            "display_value": "Unassessed",
            "condition_label": "Unassessed",
            "rci_category": "Unassessed",
            "verified_detection_count": 0,
            "unique_inspection_count": 0,
            "dedup_condition_score": None,
            "dedup_display_value": "Unassessed",
            "dedup_rci_category": "Unassessed",
            "critical_high_count": 0,
            "severity_counts": {"LOW": 0, "MODERATE": 0, "HIGH": 0, "CRITICAL": 0},
            "damage_class_counts": {c: 0 for c in UNIFIED_DAMAGE_CLASSES},
            "mean_severity_score": 0.0,
            "explanation": "No verified AI detections logged yet; road condition is unassessed.",
        }

    total = len(detections_df)
    sev_norm = detections_df["severity"].apply(normalize_severity_label)
    crit_cnt = int((sev_norm == "CRITICAL").sum())
    high_cnt = int((sev_norm == "HIGH").sum())
    mod_cnt = int((sev_norm == "MODERATE").sum())
    low_cnt = int((sev_norm == "LOW").sum())

    fallback_scores = {"LOW": 25.0, "MODERATE": 45.0, "HIGH": 65.0, "CRITICAL": 85.0}
    raw_scores = detections_df["severity_score"] if "severity_score" in detections_df.columns else [0.0] * total
    eff_scores = [
        float(s) if (s is not None and float(s) > 0.0) else fallback_scores[sev]
        for s, sev in zip(raw_scores, sev_norm)
    ]
    mean_sev = sum(eff_scores) / len(eff_scores)
    peak_sev = max(eff_scores)

    # Combine average logged severity (55%), peak severity burden (25%), and severe share (20%)
    severe_share = (crit_cnt * 1.0 + high_cnt * 0.75 + mod_cnt * 0.35 + low_cnt * 0.1) / total
    hazard_burden = min(100.0, (0.55 * mean_sev) + (0.25 * peak_sev) + (20.0 * severe_share))
    condition_score = round(max(0.0, min(100.0, 100.0 - hazard_burden)), 1)

    if condition_score < 40.0 or crit_cnt > 0:
        label = "Poor / Hazardous"
    elif condition_score < 70.0 or high_cnt > 0:
        label = "Fair / Caution"
    else:
        label = "Monitored (Minor Wear)"

    dedup_df = deduplicate_detection_records(detections_df)
    unique_count = len(dedup_df)
    if unique_count == total:
        dedup_score = condition_score
    else:
        d_norm = dedup_df["severity"].apply(normalize_severity_label)
        d_raw = dedup_df["severity_score"] if "severity_score" in dedup_df.columns else [0.0] * unique_count
        d_scores = [
            float(s) if (s is not None and float(s) > 0.0) else fallback_scores[sev]
            for s, sev in zip(d_raw, d_norm)
        ]
        d_mean = sum(d_scores) / len(d_scores)
        d_peak = max(d_scores)
        d_share = (
            int((d_norm == "CRITICAL").sum()) * 1.0
            + int((d_norm == "HIGH").sum()) * 0.75
            + int((d_norm == "MODERATE").sum()) * 0.35
            + int((d_norm == "LOW").sum()) * 0.1
        ) / unique_count
        d_burden = min(100.0, (0.55 * d_mean) + (0.25 * d_peak) + (20.0 * d_share))
        dedup_score = round(max(0.0, min(100.0, 100.0 - d_burden)), 1)

    return {
        "condition_score": condition_score,
        "display_value": f"{condition_score:.1f}",
        "condition_label": label,
        "rci_category": _map_rci_category(condition_score),
        "verified_detection_count": total,
        "unique_inspection_count": unique_count,
        "dedup_condition_score": dedup_score,
        "dedup_display_value": f"{dedup_score:.1f}",
        "dedup_rci_category": _map_rci_category(dedup_score),
        "critical_high_count": crit_cnt + high_cnt,
        "severity_counts": {
            "LOW": low_cnt,
            "MODERATE": mod_cnt,
            "HIGH": high_cnt,
            "CRITICAL": crit_cnt,
        },
        "damage_class_counts": (
            detections_df["damage_class"].fillna("pothole").astype(str).str.lower().value_counts().to_dict()
            if "damage_class" in detections_df.columns
            else {"pothole": total}
        ),
        "mean_severity_score": round(mean_sev, 1),
        "explanation": (
            f"Derived from {total} logged record(s) ({unique_count} unique visual signature(s)): "
            f"mean severity {mean_sev:.1f}/100, peak severity {peak_sev:.1f}/100, "
            f"{crit_cnt} CRITICAL / {high_cnt} HIGH."
        ),
    }


def assess_image_road_condition(
    detections: list[dict],
    frame_width: int,
    frame_height: int,
) -> dict:
    """Summarize verified image-level road condition from actual detection bounding boxes."""
    if not detections:
        return {
            "condition_score": None,
            "condition_label": "Unverified (0 AI detections)",
            "total_damage_coverage_pct": 0.0,
            "mean_severity_score": 0.0,
            "peak_severity_score": 0.0,
        }

    frame_area = float(max(1, frame_width) * max(1, frame_height))
    total_box_area = sum(float(d.get("bbox_area", 0.0)) for d in detections)
    coverage_pct = min(100.0, (total_box_area / frame_area) * 100.0)
    sev_scores = [float(d.get("severity_score", 0.0)) for d in detections]
    mean_sev = sum(sev_scores) / len(sev_scores)
    peak_sev = max(sev_scores)

    burden = min(100.0, 0.50 * peak_sev + 0.35 * mean_sev + min(15.0, coverage_pct * 0.8))
    score = round(max(0.0, 100.0 - burden), 1)
    label = "Hazardous" if score < 45.0 else "Caution" if score < 75.0 else "Minor Distress"

    return {
        "condition_score": score,
        "condition_label": label,
        "total_damage_coverage_pct": round(coverage_pct, 2),
        "mean_severity_score": round(mean_sev, 1),
        "peak_severity_score": round(peak_sev, 1),
    }


def format_severity_badge(severity: str) -> str:
    """Return an HTML badge styled consistently by 4-tier severity."""
    norm = normalize_severity_label(severity)
    meta = SEVERITY_COLORS[norm]
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:12px;'
        f'font-size:0.78rem;font-weight:700;color:{meta["hex"]};'
        f'background:{meta["bg"]};border:1px solid {meta["hex"]}55;">'
        f'{meta["emoji"]} {norm}</span>'
    )
