# 🚧 AI-Powered Intelligent Road Safety Monitoring & Predictive Maintenance System

> **Final-Year CSE Data Science / Smart City Infrastructure Project**  
> Built with **Python**, **YOLOv8s (`best.pt`)**, **OpenCV**, **Scikit-learn**, **Folium**, **Plotly**, **FPDF2**, **SQLite / SQLAlchemy**, and **Streamlit**  
> Aligned with **UN Sustainable Development Goal 11: Sustainable Cities and Communities**

---

## 📋 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [System Architecture & Workflow Diagrams](#4-system-architecture--workflow-diagrams)
5. [Technologies Used](#5-technologies-used)
6. [Module Descriptions](#6-module-descriptions)
7. [Installation Instructions](#7-installation-instructions)
8. [How to Run the Application](#8-how-to-run-the-application)
9. [Database Structure](#9-database-structure)
10. [Model Information](#10-model-information)
11. [Dataset Limitations](#11-dataset-limitations)
12. [GPS & Hazard Map Limitations](#12-gps--hazard-map-limitations)
13. [Severity & Road Condition Index (RCI) Methodology](#13-severity--road-condition-index-rci-methodology)
14. [Road Risk Prediction Limitations](#14-road-risk-prediction-limitations)
15. [Testing Instructions](#15-testing-instructions)
16. [Future Enhancements](#16-future-enhancements)

---

## 1. Project Overview

This system is an end-to-end **AI-Powered Intelligent Road Safety Monitoring and Predictive Maintenance Platform** that detects road potholes from images, videos, and live webcam streams; scores image-space severity; records verifiable GPS metadata; maps verified hazard coordinates; manages citizen complaints and municipal repair work orders; and provides analytics, PDF inspection reports, and a clearly labeled prototype ML road-risk model.

## 2. Problem Statement

Manual road inspections are slow, reactive, and lack unified prioritization between field detection, citizen grievances, and municipal repair tracking. Naive automation prototypes often suffer from unverified "100% safe" defaults on missed detections, fabricated map locations for unlocated images, duplicate database entries on UI reruns, and overstated physical depth or AI accuracy claims.

## 3. Objectives

- Deliver reliable **YOLOv8s** pothole detection across uploaded images, videos (with cross-frame tracking), and webcam feeds without duplicate rerun logging.
- Compute transparent, non-fabricated 4-tier visual severity scores and image/database Road Condition Index (RCI) metrics.
- Enforce strict GPS integrity (EXIF, browser geolocation, manual entry, or frame-synchronized telemetry — never random coordinates).
- Unify **Citizen Portal**, **Municipal Admin Dashboard**, **Repair Work Order Tracking**, **Smart Notifications**, and **Analytics/PDF Reporting** over a versioned SQLite database.
- Keep pre-trained weights (`best.pt`, SHA-256 `AF2AC6CE7BFEC72E71643659AC946CAF80CED84869E526A60135C457ABFBB200`) and historical records intact.

---

## 4. System Architecture & Workflow Diagrams

### End-to-End Operational Workflow

```mermaid
flowchart LR
    A["Road Image / Video / Webcam"] --> B["YOLOv8s Object Detection (best.pt)"]
    B --> C["4-Tier Severity Assessment (LOW / MODERATE / HIGH / CRITICAL)"]
    C --> D["Evidence Storage (Annotated Frame + Crop Snapshots)"]
    D --> E["GPS / Location Verification (EXIF / Browser / Manual / Telemetry)"]
    E --> F["Hazard Map (Valid WGS84 Pins Only)"]
    E --> G["Citizen Complaint Portal"]
    G --> H["Municipal Verification & Detection Linking"]
    H --> I["Repair Assignment & Before/After Tracking"]
    I --> J["Analytics, CSV/PDF Reports & Prototype ML Risk"]
```

### Modular Software Architecture

```mermaid
flowchart TD
    UI["Streamlit UI Layer: app.py + ui/* (tabs, sidebar, citizen, admin, repairs, risk, analytics, gps_widget)"]
    SVC["Service Layer: services/* (detection, severity, video_tracker, geolocation, mapping, risk_model, complaints, repairs, notifications, inspector_ai, analytics, reports)"]
    DB["Persistence Layer: db/* (connection.py, versioned migrations.py, repositories.py)"]
    RES["Local Assets: best.pt (YOLOv8s), detections.db (SQLite), detected_potholes/, data/, models/, sample_data/"]
    UI --> SVC
    SVC --> DB
    SVC --> RES
```

---

## 5. Technologies Used

- **AI / Computer Vision**: Python 3.13, Ultralytics YOLOv8s (`best.pt`), OpenCV (`cv2`), PyTorch, Pillow
- **Web Dashboard & Visualization**: Streamlit (`1.55+`), Folium + `streamlit-folium`, Plotly, `fpdf2`
- **Data & Prototype ML**: Pandas, NumPy, Scikit-learn (`RandomForestClassifier`, `RandomForestRegressor`), Joblib
- **Storage & Security**: SQLite3, SQLAlchemy (MySQL/PostgreSQL portability), PBKDF2-HMAC-SHA256 auth (`services/auth.py`), `python-dotenv`
- **Testing**: `pytest`, `streamlit.testing.v1.AppTest`

---

## 6. Module Descriptions

| Module | Files | Capabilities |
|---|---|---|
| **Live Pothole Detection** | `services/detection.py`, `services/video_tracker.py`, `services/camera.py`, `ui/tabs.py` | Image upload (`JPG/JPEG/PNG`), configurable confidence & `imgsz` (`416–1280px`), TTA, annotated evidence download (PNG), video tracking (`PotholeTracker`), DirectShow webcam feed, SHA-256 + nonce deduplication, immediate KPI placeholder refresh |
| **Severity & RCI** | `services/severity.py` | 4-tier visual severity (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`), 0–100 score, response time, inspection priority, deduplicated RCI (`Good` / `Fair` / `Poor` / `Hazardous` / `Unassessed`) |
| **GPS & Hazard Map** | `services/geolocation.py`, `services/mapping.py`, `ui/gps_widget.py` | EXIF GPS, browser geolocation, manual lat/lon validation, Nominatim reverse geocoding (with offline fallback), video telemetry sync validation, Folium 4-color pins, `HeatMap`, `MarkerCluster`, 25 m spatial clustering (omits unlocated rows with explicit `Location unavailable` notice) |
| **Citizen Portal** | `services/complaints.py`, `ui/citizen_tab.py` | Registration/login, optional AI pre-scan, road name + GPS attachment, duplicate active-complaint guard, 7-stage status tracking |
| **Admin Dashboard** | `ui/admin_tab.py` | Detection & unique-inspection KPIs, RCI summary, complaint triage, inspector assignment, optional linking of complaints to detection IDs, separate immediate severity warning vs Prototype ML stats |
| **Repairs & Alerts** | `services/repairs.py`, `services/notifications.py`, `ui/repairs_tab.py` | Repair statuses (`Reported`, `Pending`, `Verified`, `Assigned`, `In Progress`, `Completed`, `Rejected`), team/dates/notes, before/after photos, configurable **approximate** costs, SMTP email + in-app SLA alerts |
| **Road Risk ML (Prototype)** | `services/risk_model.py`, `ui/risk_tab.py` | Input sanitization/bounds validation, 600-row synthetic RandomForest prototype classifier & regressor, what-if simulator with feature drivers |
| **AI Road Inspector** | `services/inspector_ai.py`, `ui/tabs.py` | Local rule-based Q&A grounded in actual SQLite counts (detections, verified GPS, complaints, repairs) — no fabricated data |
| **Analytics & Reports** | `services/analytics.py`, `services/reports.py`, `ui/analytics_tab.py` | Daily/Weekly/Monthly trends, severity/location/complaint/cost charts, CSV exports & downloadable PDF reports |

---

## 7. Installation Instructions

1. Open `Ai-pothole-detection` in VS Code and launch a PowerShell terminal (`Ctrl + ~`).
2. Create and activate the virtual environment (skip `venv` creation if `.\venv` already exists):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   *(If script execution is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.)*
3. Install dependencies:
   ```powershell
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
4. Configure optional `.env` variables:
   ```powershell
   Copy-Item .env.example .env
   ```

---

## 8. How to Run the Application

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### Default Accounts (Pre-seeded on Empty Accounts)
| Username | Password | Role |
|---|---|---|
| `admin` | `roadsafety2026` | `Municipality Admin` |
| `inspector` | `inspect123` | `Field Inspector` |
| *Register via UI* | *(user-chosen)* | `Citizen Reporter` / `Field Inspector` |

*(Optional demo seeding: `.\venv\Scripts\python.exe sample_data/seed_demo_data.py` inserts clearly labeled `[SIMULATED TEST]` records.)*

---

## 9. Database Structure

`db/migrations.py` applies idempotent schema migrations (preserving all pre-existing users and detection rows):
- **`users`**: PBKDF2-HMAC-SHA256 credentials, role, contact details, active status.
- **`detections`**: Timestamp, confidence, severity, `severity_score`, bounding box, `bbox_area`, priority, GPS (`latitude`, `longitude`, `address`, `is_simulated_location`), `track_id`, paths, `created_by`.
- **`severity_assessments`**: Foreign key to `detections(id)`, `bbox_area_ratio`, factor explanation, timestamp.
- **`pothole_locations`**: 25 m spatially clustered coordinates, counts, max severity.
- **`citizen_complaints`**: Tracking code, citizen user, photos, GPS, AI summary, 7-stage status (`Submitted` → `Resolved` / `Rejected`), assigned inspector, admin notes.
- **`repair_records`**: Linked complaint/detection/location IDs, priority, approximate cost + JSON assumptions, status, dates, before/after photos, verifier audit fields.
- **`notifications` & `notification_settings`**: Persistent alert audit log and SMTP trigger configuration.
- **`repair_cost_settings`**: Configurable unit patch cost, mobilization, and contingency assumptions.

---

## 10. Dual-Model Architecture & Model Information

The application supports a **two-model architecture** via [services/dual_detector.py](services/dual_detector.py) without modifying original pothole weights:

- **Model 1 — Pothole Detector (Active)**: Original YOLOv8s weights (`best.pt`, SHA-256: `AF2AC6CE7BFEC72E71643659AC946CAF80CED84869E526A60135C457ABFBB200`), detecting class `0: pothole` (`10.89 FPS` / `91.79 ms` mean on CPU at `imgsz=640`, PyTorch `2.15.0+cpu`, no local CUDA GPU). Can always run independently.
- **Model 2 — 6-Class Road Damage Detector (Active on 26-Epoch Local Checkpoint)**: Loaded from `SIX_CLASS_MODEL_PATH` (`runs/detect/road_damage_6class/weights/best.pt`, currently holding the recovered 26-epoch checkpoint with epoch 25 best validation metrics: Precision `0.6977`, Recall `0.6423`, `mAP@0.5 = 0.6909`, `mAP@0.5:0.95 = 0.4680`, SHA-256 `CAA9ED09FD450BC1C229707E247636EA2C6CF432758FF97202095B48EC0BDB23`; `6.27 FPS` / `159.61 ms` mean on CPU; combined dual-model `4.01 FPS` / `249.16 ms`). Supports classes `1: alligator cracking`, `2: edge cracking`, `3: longitudinal cracking`, `4: patching`, `5: rutting`, `6: transverse cracking`.
- **Upgrading Model 2 Weights**: To activate a newer Colab-trained checkpoint (e.g., if `Road_Damage_Training_Results/YOLOv8s_6Class/weights/best.pt` is downloaded from Google Drive), copy it to `runs/detect/road_damage_6class/weights/best.pt` (or set `SIX_CLASS_MODEL_PATH` in `.env`) without touching root `best.pt`.
- **Graceful Fallback & Isolation**: When Model 2 weights are absent or disabled in the sidebar, the app runs seamlessly with `best.pt` and displays `"Pothole model active; six-class model not yet installed."` Overlapping predictions between both models are deduplicated via IoU while preserving class IDs `0–6`, confidence scores, and bounding boxes.

### Service Architecture Notes (Streamlit Monolith)

All application workflows run inside a modular **Streamlit** service architecture (`app.py` → `ui/*` → `services/*` → `db/*`) with SQLite (`detections.db`) persistence and SQLAlchemy configuration support (`DATABASE_URL` / `DB_BACKEND`); there is no separate FastAPI/REST server process to start or configure for CORS.

### External GPU Training Requirement for Model 2

This workstation uses CPU-only PyTorch (`2.15.0+cpu`, no NVIDIA CUDA GPU). Measured YOLOv8s batch(`8`, `640×640`) throughput on CPU is `19.57 s/batch` (`~4.8 hours/epoch` / `~239 hours` for 50 epochs on `7,041` training images). Therefore, **6-class training should be run on an external CUDA GPU (e.g., Google Colab / Kaggle T4 GPU)** using the leakage-controlled split `dataset_multiclass_clean/` (`data_road_damage_6class_clean.yaml`), then copying the trained weights to `runs/detect/road_damage_6class/weights/best.pt`:

```powershell
# Validate the leakage-controlled 6-class dataset locally before uploading to Colab/GPU:
.\venv\Scripts\python.exe train.py --data data_road_damage_6class_clean.yaml --validate-only

# Run on GPU (Colab / CUDA workstation):
python train.py --weights yolov8s.pt --data data_road_damage_6class_clean.yaml --epochs 50 --imgsz 640 --batch 16 --project runs/detect --name road_damage_6class
```

---

## 11. Dataset Status & Leakage Control

- **Original Dataset (`dataset_multiclass/`)**: Roboflow Version 4 (`8,214` train / `783` valid / `391` test images across 6 non-pothole classes) had **82.1% valid** and **77.7% test** `.rf.` source-stem overlap with `train`. Preserved untouched.
- **Leakage-Controlled Split (`dataset_multiclass_clean/`, seed `42`)**: Created via `services/dataset_splitter.py` keeping all `.rf.` source variants in a single split (`7,041` train / `1,408` valid / `939` test, `0` cross-split stem overlap). Note that `pothole` is absent from this 6-class dataset, so Model 1 (`best.pt`) remains essential for pothole detection.
- `data/road_risk_training_data.csv` contains **600 synthetic tabular road-segment rows** documented in `data/ROAD_RISK_DATASET.md` for demonstrating the Road Risk ML module.

---

## 12. GPS & Hazard Map Limitations

- Random GPS coordinates are **never generated**.
- Unlocated detections (missing/invalid coordinates) show **`Location unavailable`** and are **excluded** from Folium markers rather than plotted at fake offsets.
- Manual entry requires explicit coordinate entry (never silently submitting hidden default coordinates); simulated presets carry explicit `[SIMULATED TEST]` labels.
- **Sample Video Telemetry Note**: `sample_data/sample_survey_video.mp4` is `12.0 FPS` (`24` frames, `2.0 s`), whereas `sample_data/sample_video_gps_telemetry.csv` has `frame` `1..24`, `timestamp_sec` `0.00..1.00`, and simulated Bengaluru test coordinates (`12.9756, 77.6066`). `lookup_gps_for_frame()` prioritizes `frame` index alignment and `assess_video_telemetry_sync()` surfaces timestamp/sample warnings in the UI.

---

## 13. Severity & Road Condition Index (RCI) Methodology

- **Image-Space Severity Score (0–100)**: Configurable heuristic combining relative bounding-box/mask area (`0–45 pts`), confidence (`0–25 pts`), vertical foreground prominence (`0–15 pts`), co-occurring hazards (`0–15 pts`), and configurable class heuristic offsets (`DEFAULT_CLASS_HEURISTIC_MODIFIERS` across all 7 unified classes; `0.0` for `pothole`), plus calibrated depth/scale only if explicitly supplied. **Not an engineering-calibrated structural severity measurement.**
- **Road Condition Index (0–100, higher = better)**: `100 - hazard_burden` derived from mean severity, peak severity, and severe share (`CRITICAL`/`HIGH`), mapped to `Good` (`>=75`), `Fair` (`55–74.9`), `Poor` (`35–54.9`), `Hazardous` (`<35`), or `Unassessed` when 0 detections exist. Both total historical detections and deduplicated unique-signature metrics are shown.

---

## 14. Road Risk Prediction Limitations

All outputs from `services/risk_model.py` and `ui/risk_tab.py` carry the explicit label:  
> **Prototype ML prediction – trained on synthetic/demo data; not validated for real-world road-risk decisions.**

Feature sanitization prevents NaN/out-of-range inputs (`validate_and_prepare_risk_features()`), and tree-vote proportions are clearly labeled as uncalibrated prototype scores. Immediate visual severity warnings remain visually separate from prototype corridor risk predictions.

---

## 15. Testing Instructions

```powershell
# Run complete automated regression suite
.\venv\Scripts\python.exe -m pytest -v

# Compilation check
.\venv\Scripts\python.exe -m compileall app.py config.py db services ui train.py
```

---

## 16. Future Enhancements

- Collect and label a genuine multi-class road-damage YOLO dataset (`crack`, `rutting`, `alligator_crack`, `pothole`) and fine-tune via `train.py --data data_multiclass.example.yaml`.
- Integrate calibrated stereo/LiDAR depth sensors or camera intrinsics for physical pothole volume estimation.
- Replace synthetic tabular risk data (`data/road_risk_training_data.csv`) with multi-year municipal pavement maintenance logs and switch `DB_BACKEND` / `DATABASE_URL` to PostgreSQL/MySQL in production.
