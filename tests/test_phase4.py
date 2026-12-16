"""Phase 4 verification suite: ML road risk dataset, training, prediction & segment aggregation."""

from __future__ import annotations

from pathlib import Path

import config
from db.connection import get_connection
from db.migrations import init_db
from db.repositories import insert_detection
from services.risk_model import (
    RISK_FEATURE_COLUMNS,
    aggregate_road_segments_from_db,
    generate_prototype_dataset,
    load_or_train_risk_model,
    predict_road_risk,
    train_and_evaluate_risk_model,
)


def test_documented_dataset_and_model_files_exist():
    assert config.RISK_DATASET_PATH.exists()
    assert (config.BASE_DIR / "data" / "ROAD_RISK_DATASET.md").exists()
    assert config.RISK_MODEL_PATH.exists()


def test_dataset_generation_and_model_evaluation(tmp_path: Path):
    ds_path = tmp_path / "risk_data.csv"
    mdl_path = tmp_path / "risk_model.joblib"

    df = generate_prototype_dataset(n_samples=300, seed=7, output_path=ds_path)
    assert len(df) == 300
    assert set(RISK_FEATURE_COLUMNS).issubset(df.columns)
    assert set(df["risk_class"]) == {"Low-risk", "Medium-risk", "High-risk"}

    bundle = train_and_evaluate_risk_model(dataset_path=ds_path, model_path=mdl_path)
    assert mdl_path.exists()
    assert bundle["is_prototype"] is True
    assert bundle["metrics"]["accuracy"] > 0.80
    assert bundle["metrics"]["reg_r2"] > 0.80

    loaded = load_or_train_risk_model(model_path=mdl_path, dataset_path=ds_path)
    assert loaded["metrics"]["accuracy"] == bundle["metrics"]["accuracy"]


def test_road_risk_predictions_and_prototype_labeling():
    bundle = load_or_train_risk_model()

    low_vec = {
        "pothole_count": 1,
        "avg_severity_score": 18.0,
        "max_severity_score": 20.0,
        "damage_density": 0.6,
        "repeat_reports": 0,
        "hazard_concentration": 0.8,
        "historical_repairs": 3,
        "days_since_last_repair": 30,
    }
    low_pred = predict_road_risk(low_vec, bundle=bundle)
    assert low_pred["risk_class"] == "Low-risk"
    assert low_pred["road_risk_score"] < 35.0
    assert low_pred["is_prototype"] is True
    assert "prototype" in low_pred["prototype_notice"].lower()

    high_vec = {
        "pothole_count": 18,
        "avg_severity_score": 82.0,
        "max_severity_score": 96.0,
        "damage_density": 38.0,
        "repeat_reports": 11,
        "hazard_concentration": 22.0,
        "historical_repairs": 0,
        "days_since_last_repair": 540,
    }
    high_pred = predict_road_risk(high_vec, bundle=bundle)
    assert high_pred["risk_class"] == "High-risk"
    assert high_pred["road_risk_score"] >= 67.0
    assert "P1" in high_pred["maintenance_priority"]
    assert "24 Hours" in high_pred["inspection_priority"]


def test_aggregate_road_segments_from_db(tmp_path: Path):
    db_path = tmp_path / "risk_db.db"
    init_db(db_path)

    # Cluster 1: severe corridor with multiple potholes
    for i in range(4):
        insert_detection(
            timestamp="2026-12-14 10:00:00",
            confidence=0.90,
            severity="CRITICAL",
            severity_score=85.0,
            bbox_area=18000.0,
            x1=10, y1=10, x2=190, y2=110,
            source="upload",
            latitude=12.9756 + i * 0.00005,
            longitude=77.6066,
            address="MG Road Corridor",
            db_path=db_path,
        )

    # Cluster 2: minor single pothole + historical repair record
    insert_detection(
        timestamp="2026-12-14 11:00:00",
        confidence=0.55,
        severity="LOW",
        severity_score=20.0,
        bbox_area=1200.0,
        x1=10, y1=10, x2=50, y2=40,
        source="upload",
        latitude=12.9850,
        longitude=77.6200,
        address="Quiet Side Street",
        db_path=db_path,
    )

    con = get_connection(db_path)
    con.execute(
        """
        INSERT INTO repair_records (
            assigned_inspector, repair_priority, estimated_cost,
            repair_status, completion_date, created_at, updated_at
        )
        VALUES ('inspector', 'P4', 2500.0, 'Completed', '2026-11-30', '2026-11-28', '2026-11-30')
        """
    )
    con.commit()
    con.close()

    seg_df = aggregate_road_segments_from_db(db_path=db_path)
    assert len(seg_df) == 2
    assert seg_df.iloc[0]["road_risk_score"] > seg_df.iloc[1]["road_risk_score"]
    assert all(seg_df["model_status"] == "Prototype ML")
