"""Advanced analytics aggregation for detections, risk, complaints, and repair costs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from db.repositories import load_detections_df
from services.complaints import COMPLAINT_STATUSES, PENDING_COMPLAINT_STATUSES, list_complaints
from services.repairs import get_cost_settings, list_repair_records
from services.risk_model import aggregate_road_segments_from_db
from services.severity import (
    SEVERITY_LEVELS,
    UNIFIED_DAMAGE_CLASSES,
    deduplicate_detection_records,
    normalize_severity_label,
)


def compute_period_detection_trends(
    det_df: pd.DataFrame,
    granularity: str = "Daily",
) -> pd.DataFrame:
    """Aggregate pothole detections by Daily, Weekly, or Monthly period."""
    cols = ["period", "total_detections", "critical_high", "moderate_low"]
    if det_df.empty:
        return pd.DataFrame(columns=cols)

    df = det_df.copy()
    df["dt"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["dt"])
    if df.empty:
        return pd.DataFrame(columns=cols)

    df["norm_sev"] = df["severity"].apply(normalize_severity_label)
    df["is_severe"] = df["norm_sev"].isin(["CRITICAL", "HIGH"]).astype(int)
    df["is_minor"] = (~df["norm_sev"].isin(["CRITICAL", "HIGH"])).astype(int)

    gran = granularity.strip().lower()
    if gran == "weekly":
        df["period"] = df["dt"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))
    elif gran == "monthly":
        df["period"] = df["dt"].dt.to_period("M").astype(str)
    else:
        df["period"] = df["dt"].dt.strftime("%Y-%m-%d")

    grouped = (
        df.groupby("period", as_index=False)
        .agg(
            total_detections=("id", "count"),
            critical_high=("is_severe", "sum"),
            moderate_low=("is_minor", "sum"),
        )
        .sort_values("period")
        .reset_index(drop=True)
    )
    return grouped


def compute_severity_distribution(det_df: pd.DataFrame) -> pd.DataFrame:
    """Return 4-tier severity counts and percentage shares."""
    if det_df.empty:
        return pd.DataFrame(
            [{"severity": lvl, "count": 0, "share_pct": 0.0} for lvl in reversed(SEVERITY_LEVELS)]
        )
    norm = det_df["severity"].apply(normalize_severity_label)
    total = len(norm)
    ordered = ["CRITICAL", "HIGH", "MODERATE", "LOW"]
    counts = norm.value_counts().reindex(ordered, fill_value=0)
    return pd.DataFrame(
        [
            {
                "severity": lvl,
                "count": int(counts[lvl]),
                "share_pct": round(float(counts[lvl]) / total * 100.0, 1) if total else 0.0,
            }
            for lvl in ordered
        ]
    )


def compute_damage_class_distribution(det_df: pd.DataFrame) -> pd.DataFrame:
    """Return detection counts and shares across all 7 unified road-damage classes."""
    if det_df.empty:
        return pd.DataFrame(
            [{"damage_class": cls, "count": 0, "share_pct": 0.0} for cls in UNIFIED_DAMAGE_CLASSES]
        )
    col = (
        det_df["damage_class"].fillna("pothole").astype(str).str.strip().str.lower()
        if "damage_class" in det_df.columns
        else pd.Series(["pothole"] * len(det_df))
    )
    total = len(col)
    counts = col.value_counts().reindex(list(UNIFIED_DAMAGE_CLASSES), fill_value=0)
    return pd.DataFrame(
        [
            {
                "damage_class": cls,
                "count": int(counts[cls]),
                "share_pct": round(float(counts[cls]) / total * 100.0, 1) if total else 0.0,
            }
            for cls in UNIFIED_DAMAGE_CLASSES
        ]
    )


def compute_location_damage_stats(
    det_df: pd.DataFrame,
    comp_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate damage counts, peak/average severity, and complaints by location."""
    cols = ["location", "detections", "high_critical", "avg_severity_score", "complaints"]
    if det_df.empty and comp_df.empty:
        return pd.DataFrame(columns=cols)

    d_grp = pd.DataFrame(columns=["location", "detections", "high_critical", "avg_severity_score"])
    if not det_df.empty:
        d_tmp = det_df.assign(
            location=det_df["address"].fillna("").replace("", "Unspecified Location"),
            norm_sev=det_df["severity"].apply(normalize_severity_label),
        )
        d_grp = d_tmp.groupby("location", as_index=False).agg(
            detections=("id", "count"),
            high_critical=("norm_sev", lambda s: int(s.isin(["HIGH", "CRITICAL"]).sum())),
            avg_severity_score=("severity_score", "mean"),
        )

    c_grp = pd.DataFrame(columns=["location", "complaints"])
    if not comp_df.empty:
        c_tmp = comp_df.assign(
            location=comp_df["address"].fillna("").replace("", "Unspecified Location")
        )
        c_grp = c_tmp.groupby("location", as_index=False).agg(complaints=("id", "count"))

    merged = pd.merge(d_grp, c_grp, on="location", how="outer")
    for col in ("detections", "high_critical", "complaints"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0).astype(int)
    merged["avg_severity_score"] = (
        pd.to_numeric(merged["avg_severity_score"], errors="coerce").fillna(0.0).round(1)
    )
    merged["total_events"] = merged["detections"] + merged["complaints"]
    merged = merged.sort_values("total_events", ascending=False).drop(columns=["total_events"]).reset_index(drop=True)
    return merged[cols]


def compute_complaint_resolution_stats(comp_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize citizen complaint volume, status distribution, and resolution rate."""
    if comp_df.empty:
        by_status = pd.DataFrame([{"status": s, "count": 0} for s in COMPLAINT_STATUSES])
        return {
            "total": 0,
            "resolved": 0,
            "rejected": 0,
            "pending": 0,
            "resolution_rate_pct": 0.0,
            "by_status": by_status,
        }

    total = len(comp_df)
    resolved = int((comp_df["status"] == "Resolved").sum())
    rejected = int((comp_df["status"] == "Rejected").sum())
    pending = int(comp_df["status"].isin(PENDING_COMPLAINT_STATUSES).sum())
    closed_den = max(1, total - rejected)
    res_rate = round((resolved / closed_den) * 100.0, 1) if (total - rejected) > 0 else 0.0

    counts = comp_df["status"].value_counts().reindex(COMPLAINT_STATUSES, fill_value=0)
    by_status = pd.DataFrame([{"status": s, "count": int(counts[s])} for s in COMPLAINT_STATUSES])

    return {
        "total": total,
        "resolved": resolved,
        "rejected": rejected,
        "pending": pending,
        "resolution_rate_pct": res_rate,
        "by_status": by_status,
    }


def compute_repair_cost_analysis(
    rep_df: pd.DataFrame,
    currency: str = "INR",
) -> dict[str, Any]:
    """Summarize approximate repair costs by status and priority."""
    disclaimer = "All cost totals are approximate planning estimates based on configurable unit assumptions."
    if rep_df.empty:
        return {
            "total_repairs": 0,
            "completed_verified": 0,
            "total_approx_cost": 0.0,
            "avg_approx_cost": 0.0,
            "currency": currency,
            "is_approximate": True,
            "disclaimer": disclaimer,
            "by_status": pd.DataFrame(columns=["repair_status", "count", "approx_cost"]),
            "by_priority": pd.DataFrame(columns=["repair_priority", "count", "approx_cost"]),
        }

    df = rep_df.copy()
    df["estimated_cost"] = pd.to_numeric(df["estimated_cost"], errors="coerce").fillna(0.0)
    total_cost = round(float(df["estimated_cost"].sum()), 2)
    avg_cost = round(float(df["estimated_cost"].mean()), 2)
    completed_verified = int(df["repair_status"].isin(["Completed", "Verified"]).sum())

    by_status = df.groupby("repair_status", as_index=False).agg(
        count=("id", "count"),
        approx_cost=("estimated_cost", "sum"),
    )
    by_priority = df.groupby("repair_priority", as_index=False).agg(
        count=("id", "count"),
        approx_cost=("estimated_cost", "sum"),
    )
    active_currency = str(df["cost_currency"].iloc[0] or currency)

    return {
        "total_repairs": len(df),
        "completed_verified": completed_verified,
        "total_approx_cost": total_cost,
        "avg_approx_cost": avg_cost,
        "currency": active_currency,
        "is_approximate": True,
        "disclaimer": disclaimer,
        "by_status": by_status,
        "by_priority": by_priority,
    }


def build_full_analytics_bundle(
    granularity: str = "Daily",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Gather all analytics datasets and summaries for dashboards and PDF exports."""
    det_df = load_detections_df(db_path=db_path)
    comp_df = list_complaints(db_path=db_path)
    rep_df = list_repair_records(db_path=db_path)
    cost_cfg = get_cost_settings(db_path=db_path)
    risk_df = aggregate_road_segments_from_db(db_path=db_path)

    unique_det_df = deduplicate_detection_records(det_df) if not det_df.empty else det_df
    verified_gps_count = (
        int(det_df.dropna(subset=["latitude", "longitude"]).shape[0])
        if not det_df.empty and {"latitude", "longitude"}.issubset(det_df.columns)
        else 0
    )
    pending_repairs_count = (
        int((~rep_df["repair_status"].isin(["Completed", "Verified", "Rejected"])).sum())
        if not rep_df.empty
        else 0
    )

    return {
        "detections_df": det_df,
        "unique_detections_count": len(unique_det_df),
        "verified_gps_count": verified_gps_count,
        "pending_repairs_count": pending_repairs_count,
        "complaints_df": comp_df,
        "repairs_df": rep_df,
        "risk_df": risk_df,
        "period_trends": compute_period_detection_trends(det_df, granularity=granularity),
        "severity_dist": compute_severity_distribution(det_df),
        "damage_class_dist": compute_damage_class_distribution(det_df),
        "location_stats": compute_location_damage_stats(det_df, comp_df),
        "complaint_stats": compute_complaint_resolution_stats(comp_df),
        "repair_cost_stats": compute_repair_cost_analysis(rep_df, currency=cost_cfg["currency"]),
    }
