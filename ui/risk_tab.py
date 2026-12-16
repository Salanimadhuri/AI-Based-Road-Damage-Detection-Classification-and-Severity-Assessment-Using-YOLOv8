"""Road Risk Prediction tab (Module 5: ML-based prototype road risk assessment)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from db.repositories import load_detections_df
from services.risk_model import (
    PROTOTYPE_DISCLAIMER,
    RISK_CLASSES,
    aggregate_road_segments_from_db,
    load_or_train_risk_model,
    predict_road_risk,
    train_and_evaluate_risk_model,
)
from services.severity import compute_road_condition_score


def render_road_risk_tab() -> None:
    """Render Tab: Smart Road Risk Prediction (Prototype ML)."""
    st.subheader("🛣️ Smart Road Risk Prediction (ML Prototype)")
    st.warning(f"🧪 **Prototype Notice:** {PROTOTYPE_DISCLAIMER}")

    det_df = load_detections_df()
    rci = compute_road_condition_score(det_df)
    if rci["critical_high_count"] > 0:
        st.error(
            f"🚨 **Immediate Detection Severity Warning (Non-ML):** {rci['critical_high_count']} "
            f"High/Critical pothole detection(s) on record (Road Condition Score: "
            f"**{rci['display_value']}/100 — {rci['condition_label']}**). "
            "Visual severity alerts are tracked separately from Prototype ML corridor risk predictions below."
        )

    bundle = load_or_train_risk_model()
    metrics = bundle["metrics"]

    # ── 1. Live Road Segments from Logged Data ───────────────────────────────
    st.markdown("### 📍 Live Road Segment Risk Assessment")
    segments_df = aggregate_road_segments_from_db(bundle=bundle)

    if segments_df.empty:
        st.info(
            "No detections logged yet to aggregate road segments. "
            "Upload images/videos or use the Interactive Risk Simulator below."
        )
    else:
        high_cnt = int((segments_df["risk_class"] == "High-risk").sum())
        med_cnt = int((segments_df["risk_class"] == "Medium-risk").sum())
        low_cnt = int((segments_df["risk_class"] == "Low-risk").sum())
        avg_risk = float(segments_df["road_risk_score"].mean())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("High-Risk Segments", high_cnt)
        k2.metric("Medium-Risk Segments", med_cnt)
        k3.metric("Low-Risk Segments", low_cnt)
        k4.metric("Avg Risk Score", f"{avg_risk:.1f} / 100")

        disp = segments_df[
            [
                "segment_label",
                "road_risk_score",
                "risk_class",
                "pothole_count",
                "avg_severity_score",
                "repeat_reports",
                "historical_repairs",
                "maintenance_priority",
                "inspection_priority",
                "model_status",
            ]
        ].copy()
        disp.columns = [
            "Road Segment / Location",
            "Risk Score (0-100)",
            "Risk Class",
            "Potholes",
            "Avg Severity",
            "Repeat Reports",
            "Past Repairs",
            "Maintenance Priority",
            "Inspection Priority",
            "Model Label",
        ]
        st.dataframe(disp, use_container_width=True, hide_index=True)

        fig_seg = px.bar(
            segments_df.head(12),
            x="road_risk_score",
            y="segment_label",
            color="risk_class",
            orientation="h",
            color_discrete_map={
                "Low-risk": "#22c55e",
                "Medium-risk": "#facc15",
                "High-risk": "#ef4444",
            },
            title="Predicted Road Risk Score by Location Segment (Prototype ML)",
            labels={"road_risk_score": "Risk Score (0-100)", "segment_label": "Segment"},
        )
        fig_seg.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(fig_seg, use_container_width=True)

    st.markdown("---")

    # ── 2. Interactive What-If Road Risk Simulator ───────────────────────────
    st.markdown("### 🎛️ Interactive Road Segment Risk Simulator")
    st.caption("Adjust road-condition and maintenance parameters to run live ML risk prediction.")

    sc1, sc2 = st.columns(2)
    with sc1:
        pothole_count = st.slider("Number of Potholes", 0, 25, 6, key="sim_pcount")
        avg_sev = st.slider("Average Severity Score (0–100)", 0.0, 100.0, 58.0, 1.0, key="sim_avgsev")
        max_sev = st.slider(
            "Max Severity Score (0–100)",
            min_value=float(avg_sev),
            max_value=100.0,
            value=max(float(avg_sev), 74.0),
            step=1.0,
            key="sim_maxsev",
        )
        dmg_density = st.slider("Road Damage Density Index", 0.0, 60.0, 14.5, 0.5, key="sim_density")
    with sc2:
        repeat_reports = st.slider("Repeated Citizen / Sensor Reports", 0, 20, 4, key="sim_rep")
        hazard_conc = st.slider("Location Hazard Concentration", 0.0, 35.0, 8.0, 0.5, key="sim_conc")
        hist_repairs = st.slider("Historical Repair Records", 0, 6, 1, key="sim_hist")
        days_since = st.slider("Days Since Last Repair", 5, 730, 240, 5, key="sim_days")

    sim_features = {
        "pothole_count": pothole_count,
        "avg_severity_score": avg_sev,
        "max_severity_score": max_sev,
        "damage_density": dmg_density,
        "repeat_reports": repeat_reports,
        "hazard_concentration": hazard_conc,
        "historical_repairs": hist_repairs,
        "days_since_last_repair": days_since,
    }
    sim_pred = predict_road_risk(sim_features, bundle=bundle)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Predicted Risk Score (Prototype)", f"{sim_pred['road_risk_score']:.1f} / 100")
    r2.metric("Risk Classification", sim_pred["risk_class"])
    r3.metric("Maintenance Priority", sim_pred["maintenance_priority"].split(" - ")[0])
    r4.metric("Inspection Priority", sim_pred["inspection_priority"])

    probs_df = pd.DataFrame(
        [
            {"Class": cls, "Probability": sim_pred["class_probabilities"].get(cls, 0.0) * 100.0}
            for cls in RISK_CLASSES
        ]
    )
    st.caption(
        f"**Recommended Action:** {sim_pred['maintenance_priority']} · "
        f"**Inspection:** {sim_pred['inspection_priority']}"
    )
    st.info(f"🧠 {sim_pred['feature_explanation']}\n\n_{sim_pred['probability_note']}_")
    st.dataframe(
        probs_df.assign(Probability=probs_df["Probability"].map(lambda v: f"{v:.1f} %")),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # ── 3. Model Evaluation & Feature Importance ─────────────────────────────
    st.markdown("### 📈 Model Evaluation Metrics (80/20 Holdout Split)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Classifier Accuracy", f"{metrics['accuracy'] * 100:.1f} %")
    m2.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    m3.metric("Precision (Macro)", f"{metrics['precision_macro']:.3f}")
    m4.metric("Regressor MAE", f"{metrics['reg_mae']:.2f} pts")
    m5.metric("Regressor R²", f"{metrics['reg_r2']:.3f}")

    ec1, ec2 = st.columns(2)
    with ec1:
        imp_df = pd.DataFrame(
            [
                {"Feature": k, "Importance": v}
                for k, v in metrics["feature_importances"].items()
            ]
        ).sort_values("Importance", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="RandomForest Feature Importances",
        )
        fig_imp.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with ec2:
        st.markdown("**Confusion Matrix (Test Set)**")
        cm_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=[f"Actual: {c}" for c in metrics["labels"]],
            columns=[f"Pred: {c}" for c in metrics["labels"]],
        )
        st.dataframe(cm_df, use_container_width=True)
        st.caption(
            f"Train samples: {metrics['train_samples']} · "
            f"Test samples: {metrics['test_samples']} · "
            f"Trained at: {metrics['trained_at']}"
        )
        if st.button("🔄 Retrain & Re-evaluate Prototype Model"):
            with st.spinner("Training RandomForest models on documented dataset..."):
                train_and_evaluate_risk_model()
            st.success("Model retrained and evaluated.")
            st.rerun()
