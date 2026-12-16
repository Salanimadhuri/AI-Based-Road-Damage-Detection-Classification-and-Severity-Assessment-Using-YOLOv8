"""ML-based Smart Road Risk Prediction service (Prototype).

Predicts road-segment risk score (0-100), risk classification (Low-risk,
Medium-risk, High-risk), maintenance priority, and inspection schedule using
scikit-learn RandomForest models trained on a documented road-segment dataset.

Note: Because validated multi-year municipal pavement maintenance records are not
included in the local repository, the baseline model is explicitly labeled as a
prototype trained on documented synthetic road-segment data.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

import config
from db.connection import get_connection
from db.repositories import load_detections_df
from services.geolocation import cluster_nearby_detections
from services.severity import normalize_severity_label

RISK_FEATURE_COLUMNS = [
    "pothole_count",
    "avg_severity_score",
    "max_severity_score",
    "damage_density",
    "repeat_reports",
    "hazard_concentration",
    "historical_repairs",
    "days_since_last_repair",
]

RISK_CLASSES = ["Low-risk", "Medium-risk", "High-risk"]

PROTOTYPE_DISCLAIMER = (
    "Prototype ML prediction – trained on synthetic/demo data; not validated for real-world "
    "road-risk decisions. Uses a documented 600-segment synthetic road-segment dataset because "
    "validated multi-year municipal maintenance records are not yet populated locally."
)


def validate_and_prepare_risk_features(features: dict[str, Any]) -> dict[str, float]:
    """Sanitize, bounds-check, and enforce consistency across all 8 risk features."""
    bounds = {
        "pothole_count": (0.0, 200.0),
        "avg_severity_score": (0.0, 100.0),
        "max_severity_score": (0.0, 100.0),
        "damage_density": (0.0, 100.0),
        "repeat_reports": (0.0, 200.0),
        "hazard_concentration": (0.0, 100.0),
        "historical_repairs": (0.0, 100.0),
        "days_since_last_repair": (0.0, 3650.0),
    }
    clean: dict[str, float] = {}
    for col, (lo, hi) in bounds.items():
        raw = features.get(col, 0.0)
        try:
            val = float(raw) if raw is not None else 0.0
        except (TypeError, ValueError):
            val = 0.0
        if not np.isfinite(val):
            val = 0.0
        clean[col] = round(min(hi, max(lo, val)), 4)

    if clean["pothole_count"] <= 0:
        clean["pothole_count"] = 0.0
        clean["avg_severity_score"] = 0.0
        clean["max_severity_score"] = 0.0
        clean["damage_density"] = 0.0
        clean["hazard_concentration"] = 0.0
    elif clean["max_severity_score"] < clean["avg_severity_score"]:
        clean["max_severity_score"] = clean["avg_severity_score"]

    clean["pothole_count"] = int(round(clean["pothole_count"]))
    clean["repeat_reports"] = int(round(clean["repeat_reports"]))
    clean["historical_repairs"] = int(round(clean["historical_repairs"]))
    clean["days_since_last_repair"] = int(round(clean["days_since_last_repair"]))
    return clean


def _priority_recommendations(risk_class: str, risk_score: float) -> tuple[str, str]:
    """Map predicted risk class & score to maintenance and inspection priorities."""
    if risk_class == "High-risk" or risk_score >= 67.0:
        return (
            "P1 - Immediate Emergency Maintenance",
            "Urgent Inspection (Within 24 Hours)",
        )
    if risk_class == "Medium-risk" or risk_score >= 35.0:
        return (
            "P2 - Scheduled Corrective Resurfacing",
            "Priority Inspection (Within 7 Days)",
        )
    return (
        "P3 - Routine Preventive Maintenance",
        "Standard Inspection (Monthly Cycle)",
    )


def generate_prototype_dataset(
    n_samples: int = 600,
    seed: int = 42,
    output_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Generate a reproducible, documented road-segment dataset incorporating all
    six required risk dimensions across low, moderate, and severe road regimes.
    """
    rng = np.random.default_rng(seed)

    # Sample across three road-condition regimes so all three risk classes are well represented
    regimes = rng.choice([0, 1, 2], size=n_samples, p=[0.34, 0.34, 0.32])

    pothole_count = np.where(
        regimes == 0,
        rng.integers(0, 4, size=n_samples),
        np.where(regimes == 1, rng.integers(3, 11, size=n_samples), rng.integers(9, 26, size=n_samples)),
    )
    base_sev = np.where(
        regimes == 0,
        rng.uniform(12.0, 42.0, size=n_samples),
        np.where(regimes == 1, rng.uniform(35.0, 66.0, size=n_samples), rng.uniform(58.0, 92.0, size=n_samples)),
    )
    avg_severity_score = np.where(pothole_count == 0, 0.0, np.round(base_sev, 1))
    max_severity_score = np.where(
        pothole_count == 0,
        0.0,
        np.round(np.clip(avg_severity_score + rng.uniform(0.0, 18.0, size=n_samples), 0.0, 100.0), 1),
    )
    damage_density = np.where(
        pothole_count == 0,
        0.0,
        np.round(
            np.clip(
                pothole_count * rng.uniform(0.4, 2.5, size=n_samples)
                + avg_severity_score * 0.06,
                0.1,
                100.0,
            ),
            2,
        ),
    )
    repeat_reports = np.where(
        regimes == 0,
        rng.integers(0, 3, size=n_samples),
        np.where(regimes == 1, rng.integers(1, 7, size=n_samples), rng.integers(4, 16, size=n_samples)),
    )
    hazard_concentration = np.where(
        pothole_count == 0,
        0.0,
        np.round(np.clip(pothole_count * rng.uniform(0.5, 1.4, size=n_samples), 0.2, 40.0), 2),
    )
    historical_repairs = np.where(
        regimes == 0,
        rng.integers(1, 6, size=n_samples),
        rng.integers(0, 4, size=n_samples),
    )
    days_since_last_repair = np.where(
        regimes == 0,
        rng.integers(5, 220, size=n_samples),
        np.where(regimes == 1, rng.integers(60, 420, size=n_samples), rng.integers(180, 730, size=n_samples)),
    )

    # Underlying domain risk relationship + realistic observational noise
    raw_risk = (
        1.70 * np.minimum(pothole_count, 20)
        + 0.35 * avg_severity_score
        + 0.20 * max_severity_score
        + 0.30 * np.minimum(damage_density, 50.0)
        + 1.35 * np.minimum(repeat_reports, 12)
        + 0.65 * np.minimum(hazard_concentration, 25.0)
        + 0.015 * np.minimum(days_since_last_repair, 500)
        - 2.1 * np.minimum(historical_repairs, 4)
        + rng.normal(0.0, 3.2, size=n_samples)
    )
    road_risk_score = np.round(np.clip(raw_risk, 0.0, 100.0), 1)

    risk_class = np.where(
        road_risk_score >= 67.0,
        "High-risk",
        np.where(road_risk_score >= 35.0, "Medium-risk", "Low-risk"),
    )

    df = pd.DataFrame(
        {
            "segment_id": [f"SEG-{i + 1:04d}" for i in range(n_samples)],
            "pothole_count": pothole_count.astype(int),
            "avg_severity_score": avg_severity_score,
            "max_severity_score": max_severity_score,
            "damage_density": damage_density,
            "repeat_reports": repeat_reports.astype(int),
            "hazard_concentration": hazard_concentration,
            "historical_repairs": historical_repairs.astype(int),
            "days_since_last_repair": days_since_last_repair.astype(int),
            "road_risk_score": road_risk_score,
            "risk_class": risk_class,
        }
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


def train_and_evaluate_risk_model(
    dataset_path: Path | str | None = None,
    model_path: Path | str | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train and evaluate RandomForest classification & regression models on the
    documented road-segment dataset and persist the model bundle.
    """
    ds_path = Path(dataset_path) if dataset_path is not None else config.RISK_DATASET_PATH
    if not ds_path.exists():
        df = generate_prototype_dataset(n_samples=600, seed=random_state, output_path=ds_path)
    else:
        df = pd.read_csv(ds_path)

    X = df[RISK_FEATURE_COLUMNS]
    y_cls = df["risk_class"]
    y_reg = df["road_risk_score"]

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X,
        y_cls,
        y_reg,
        test_size=test_size,
        random_state=random_state,
        stratify=y_cls,
    )

    clf = RandomForestClassifier(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
    )
    clf.fit(X_train, y_cls_train)

    reg = RandomForestRegressor(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=2,
        random_state=random_state,
    )
    reg.fit(X_train, y_reg_train)

    y_cls_pred = clf.predict(X_test)
    y_reg_pred = reg.predict(X_test)

    cm = confusion_matrix(y_cls_test, y_cls_pred, labels=RISK_CLASSES)
    importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(RISK_FEATURE_COLUMNS, clf.feature_importances_)
    }

    metrics = {
        "accuracy": round(float(accuracy_score(y_cls_test, y_cls_pred)), 4),
        "macro_f1": round(float(f1_score(y_cls_test, y_cls_pred, average="macro", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_cls_test, y_cls_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_cls_test, y_cls_pred, average="macro", zero_division=0)), 4),
        "reg_mae": round(float(mean_absolute_error(y_reg_test, y_reg_pred)), 3),
        "reg_r2": round(float(r2_score(y_reg_test, y_reg_pred)), 4),
        "confusion_matrix": cm.tolist(),
        "labels": RISK_CLASSES,
        "feature_importances": importances,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "dataset_path": str(ds_path),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    bundle = {
        "classifier": clf,
        "regressor": reg,
        "metrics": metrics,
        "feature_columns": RISK_FEATURE_COLUMNS,
        "is_prototype": True,
        "prototype_notice": PROTOTYPE_DISCLAIMER,
    }

    mdl_path = Path(model_path) if model_path is not None else config.RISK_MODEL_PATH
    mdl_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, mdl_path)
    return bundle


def load_or_train_risk_model(
    model_path: Path | str | None = None,
    dataset_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load persisted road risk ML bundle or train it if absent."""
    mdl_path = Path(model_path) if model_path is not None else config.RISK_MODEL_PATH
    if mdl_path.exists():
        try:
            bundle = joblib.load(mdl_path)
            if isinstance(bundle, dict) and "classifier" in bundle and "regressor" in bundle:
                return bundle
        except Exception:
            pass
    return train_and_evaluate_risk_model(dataset_path=dataset_path, model_path=mdl_path)


def predict_road_risk(
    features: dict[str, Any],
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict road risk score, classification, feature explanations, and priority."""
    mdl = bundle or load_or_train_risk_model()
    clf: RandomForestClassifier = mdl["classifier"]
    reg: RandomForestRegressor = mdl["regressor"]

    clean_features = validate_and_prepare_risk_features(features)
    row_df = pd.DataFrame(
        [{col: float(clean_features[col]) for col in RISK_FEATURE_COLUMNS}]
    )

    risk_score = round(float(np.clip(reg.predict(row_df)[0], 0.0, 100.0)), 1)
    risk_class = str(clf.predict(row_df)[0])
    probs_arr = clf.predict_proba(row_df)[0]
    class_probs = {
        str(cls_name): round(float(prob), 4)
        for cls_name, prob in zip(clf.classes_, probs_arr)
    }

    importances = (mdl.get("metrics") or {}).get("feature_importances") or {}
    sorted_drivers = sorted(
        RISK_FEATURE_COLUMNS,
        key=lambda c: float(importances.get(c, 0.0)),
        reverse=True,
    )[:4]
    driver_summary = [
        f"{col}={clean_features[col]} (model weight {float(importances.get(col, 0.0)) * 100:.1f}%)"
        for col in sorted_drivers
    ]

    maint_priority, insp_priority = _priority_recommendations(risk_class, risk_score)

    return {
        "road_risk_score": risk_score,
        "risk_class": risk_class,
        "class_probabilities": class_probs,
        "probability_note": "Prototype RandomForest tree-vote proportions on synthetic data (not calibrated real-world probability).",
        "validated_features": clean_features,
        "feature_explanation": "Top prototype model factors: " + "; ".join(driver_summary),
        "maintenance_priority": maint_priority,
        "inspection_priority": insp_priority,
        "is_prototype": True,
        "prototype_notice": PROTOTYPE_DISCLAIMER,
    }


def compute_segment_damage_density(
    pothole_count: int,
    mean_area_ratio: float,
    avg_severity_score: float,
) -> float:
    """
    Compute damage_density within [0.0, 100.0] compatible with the prototype
    training feature definition using verified frame-area ratios.
    """
    if pothole_count <= 0:
        return 0.0
    clamped_ratio = min(1.0, max(0.0, float(mean_area_ratio)))
    coverage_factor = 0.4 + 2.1 * min(1.0, clamped_ratio / 0.25)
    raw_density = (float(pothole_count) * coverage_factor) + (float(avg_severity_score) * 0.06)
    return round(min(100.0, max(0.1, raw_density)), 2)


def _resolve_detection_area_ratios(
    sub_df: pd.DataFrame,
    assessed_ratios: dict[int, float],
) -> pd.Series:
    """
    Resolve actual bbox_area_ratio (in [0, 1]) per detection using:
    1) stored severity_assessments.bbox_area_ratio (computed from actual image WxH),
    2) saved image dimensions on disk if available, or
    3) clamped fallback against 640x480 for legacy rows.
    """
    from PIL import Image

    ratios: list[float] = []
    for _, row in sub_df.iterrows():
        det_id = int(row["id"]) if "id" in row and pd.notna(row["id"]) else -1
        if det_id in assessed_ratios and assessed_ratios[det_id] > 0.0:
            ratios.append(min(1.0, max(0.0, float(assessed_ratios[det_id]))))
            continue

        bbox_area = float(row.get("bbox_area") or 0.0)
        img_path_str = str(row.get("image_path") or "").strip()
        resolved_ratio: float | None = None
        if img_path_str and Path(img_path_str).is_file():
            try:
                with Image.open(img_path_str) as im:
                    w, h = im.size
                if w > 0 and h > 0:
                    resolved_ratio = min(1.0, max(0.0, bbox_area / float(w * h)))
            except Exception:
                resolved_ratio = None

        if resolved_ratio is None:
            resolved_ratio = min(1.0, max(0.0, bbox_area / (640.0 * 480.0)))
        ratios.append(resolved_ratio)
    return pd.Series(ratios, index=sub_df.index, dtype=float)


def _build_segment_features_and_prediction(
    *,
    sub_df: pd.DataFrame,
    assessed_ratios: dict[int, float],
    repeat_reports: int,
    hazard_concentration: float,
    historical_repairs: int,
    days_since_last: int,
    mdl: dict[str, Any],
    segment_label: str,
    latitude: float | None,
    longitude: float | None,
    is_simulated: bool,
) -> dict[str, Any]:
    """Compute segment features from actual detections and run prototype ML prediction."""
    p_count = int(len(sub_df))
    scores = pd.to_numeric(sub_df["severity_score"], errors="coerce").fillna(0.0)
    fallback_map = {"LOW": 25.0, "MODERATE": 45.0, "HIGH": 65.0, "CRITICAL": 85.0}
    eff_scores = [
        float(s) if s > 0 else fallback_map[normalize_severity_label(sev)]
        for s, sev in zip(scores, sub_df["severity"])
    ]
    avg_sev = float(np.mean(eff_scores)) if eff_scores else 0.0
    max_sev = float(np.max(eff_scores)) if eff_scores else 0.0
    area_ratios = _resolve_detection_area_ratios(sub_df, assessed_ratios)
    dmg_density = compute_segment_damage_density(p_count, float(area_ratios.mean()), avg_sev)

    features = {
        "pothole_count": p_count,
        "avg_severity_score": round(avg_sev, 1),
        "max_severity_score": round(max_sev, 1),
        "damage_density": dmg_density,
        "repeat_reports": int(repeat_reports),
        "hazard_concentration": round(float(hazard_concentration), 2),
        "historical_repairs": int(historical_repairs),
        "days_since_last_repair": int(days_since_last),
    }
    pred = predict_road_risk(features, bundle=mdl)
    return {
        "segment_label": segment_label,
        "latitude": latitude,
        "longitude": longitude,
        "is_simulated": is_simulated,
        **features,
        "road_risk_score": pred["road_risk_score"],
        "risk_class": pred["risk_class"],
        "maintenance_priority": pred["maintenance_priority"],
        "inspection_priority": pred["inspection_priority"],
        "model_status": "Prototype ML",
    }


def aggregate_road_segments_from_db(
    db_path: Path | str | None = None,
    bundle: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Aggregate logged detections, repeated citizen reports, and historical repair
    records by road location/corridor and predict ML road risk for each segment.
    """
    det_df = load_detections_df(db_path=db_path)
    if det_df.empty:
        return pd.DataFrame()

    con = get_connection(db_path)
    try:
        complaints_cnt = int(con.execute("SELECT COUNT(*) FROM citizen_complaints").fetchone()[0])
        repair_rows = con.execute(
            "SELECT repair_status, completion_date, created_at FROM repair_records"
        ).fetchall()
        completed_repairs = [
            r for r in repair_rows if str(r["repair_status"]).lower() in {"completed", "verified", "resolved"}
        ]
        sa_rows = con.execute(
            "SELECT detection_id, bbox_area_ratio FROM severity_assessments"
        ).fetchall()
        assessed_ratios = {
            int(r["detection_id"]): float(r["bbox_area_ratio"])
            for r in sa_rows
            if r["bbox_area_ratio"] is not None
        }
    finally:
        con.close()

    days_since_last = 365
    if completed_repairs:
        dates = []
        for r in completed_repairs:
            raw_dt = r["completion_date"] or r["created_at"]
            parsed = pd.to_datetime(raw_dt, errors="coerce")
            if pd.notna(parsed):
                dates.append(parsed)
        if dates:
            days_since_last = max(0, int((pd.Timestamp.now() - max(dates)).days))

    mdl = bundle or load_or_train_risk_model()
    segments: list[dict[str, Any]] = []

    gps_df = det_df.dropna(subset=["latitude", "longitude"]).copy()
    if not gps_df.empty:
        clusters = cluster_nearby_detections(gps_df, radius_m=100.0)
        total_gps_reports = len(gps_df)
        for _, cl in clusters.iterrows():
            det_ids = cl.get("detection_ids") or []
            sub = gps_df[gps_df["id"].isin(det_ids)] if det_ids else gps_df
            p_count = int(len(sub))
            segments.append(
                _build_segment_features_and_prediction(
                    sub_df=sub,
                    assessed_ratios=assessed_ratios,
                    repeat_reports=max(0, p_count - 1) + (1 if complaints_cnt > 0 else 0),
                    hazard_concentration=p_count + (total_gps_reports / max(1, len(clusters))),
                    historical_repairs=len(completed_repairs),
                    days_since_last=days_since_last,
                    mdl=mdl,
                    segment_label=cl["address"] or cl["cluster_id"],
                    latitude=cl["latitude"],
                    longitude=cl["longitude"],
                    is_simulated=bool(cl["is_simulated_location"]),
                )
            )

    unlocated_df = det_df[det_df["latitude"].isna() | det_df["longitude"].isna()]
    if not unlocated_df.empty:
        p_count = int(len(unlocated_df))
        segments.append(
            _build_segment_features_and_prediction(
                sub_df=unlocated_df,
                assessed_ratios=assessed_ratios,
                repeat_reports=max(0, p_count - 1),
                hazard_concentration=float(p_count),
                historical_repairs=len(completed_repairs),
                days_since_last=days_since_last,
                mdl=mdl,
                segment_label="Unlocated Detections (No GPS)",
                latitude=None,
                longitude=None,
                is_simulated=False,
            )
        )

    out_df = pd.DataFrame(segments)
    if not out_df.empty:
        out_df = out_df.sort_values("road_risk_score", ascending=False).reset_index(drop=True)
    return out_df
