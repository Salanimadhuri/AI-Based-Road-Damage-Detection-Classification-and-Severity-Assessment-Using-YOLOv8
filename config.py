"""Centralized configuration for the AI Road Safety & Pothole Detection System."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback if python-dotenv missing
    load_dotenv = None

BASE_DIR: Path = Path(__file__).resolve().parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")


def resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve a path relative to BASE_DIR when not already absolute."""
    path = Path(raw_path)
    resolved = path if path.is_absolute() else (BASE_DIR / path)
    return resolved.resolve(strict=False)


def _is_dir_usable(directory: Path) -> bool:
    """Return True if `directory` and its settings.json (if present) are accessible."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        settings_file = directory / "settings.json"
        if settings_file.exists():
            with open(settings_file, "r", encoding="utf-8"):
                pass
        probe = directory / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except (PermissionError, OSError):
        return False


def ensure_yolo_config_dir() -> Path:
    """
    Ensure YOLO_CONFIG_DIR points to a writable directory without overwriting an
    existing user-configured directory or settings file unnecessarily.
    """
    explicit = os.getenv("YOLO_CONFIG_DIR", "").strip()
    if explicit:
        explicit_path = Path(explicit)
        if _is_dir_usable(explicit_path):
            return explicit_path

    if os.name == "nt":
        appdata = os.getenv("APPDATA", "").strip()
        default_root = Path(appdata) if appdata else Path.home()
        default_dir = default_root / "Ultralytics"
    else:
        default_dir = Path.home() / ".config" / "Ultralytics"

    if _is_dir_usable(default_dir):
        return default_dir

    for candidate in (BASE_DIR / ".ultralytics", Path(tempfile.gettempdir()) / "road_safety_ultralytics"):
        if _is_dir_usable(candidate):
            os.environ["YOLO_CONFIG_DIR"] = str(candidate)
            return candidate

    return default_dir


YOLO_CONFIG_DIR: Path = ensure_yolo_config_dir()


DB_BACKEND: str = os.getenv("DB_BACKEND", "sqlite").strip().lower()
DB_PATH: Path = resolve_project_path(os.getenv("DB_PATH", "detections.db"))
DATABASE_URL: str = os.getenv("DATABASE_URL", "").strip()

MODEL_PATH: Path = resolve_project_path(os.getenv("MODEL_PATH", "best.pt"))
SIX_CLASS_MODEL_PATH: Path = resolve_project_path(
    os.getenv("SIX_CLASS_MODEL_PATH", "runs/detect/road_damage_6class/weights/best.pt")
)
SNAPSHOT_DIR: Path = resolve_project_path(os.getenv("SNAPSHOT_DIR", "detected_potholes"))

LOG_CONF_THRESHOLD: float = float(os.getenv("LOG_CONF_THRESHOLD", "0.20"))
MAX_IMAGE_UPLOAD_MB: int = int(os.getenv("MAX_IMAGE_UPLOAD_MB", "25"))
MAX_VIDEO_UPLOAD_MB: int = int(os.getenv("MAX_VIDEO_UPLOAD_MB", "250"))
ALERT_RECIPIENT: str = os.getenv("ALERT_RECIPIENT", "grievance@municipalcorp.gov.in")

SMTP_HOST: str = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER: str = os.getenv("SMTP_USER", "").strip()
SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "").strip()
SMTP_USE_TLS: bool = os.getenv("SMTP_USE_TLS", "true").strip().lower() in {"1", "true", "yes"}
SMTP_FROM_EMAIL: str = os.getenv("SMTP_FROM_EMAIL", "").strip() or SMTP_USER

GEOCODING_USER_AGENT: str = os.getenv("GEOCODING_USER_AGENT", "smart-road-safety-system")

RISK_DATASET_PATH: Path = resolve_project_path(
    os.getenv("RISK_DATASET_PATH", "data/road_risk_training_data.csv")
)
RISK_MODEL_PATH: Path = resolve_project_path(
    os.getenv("RISK_MODEL_PATH", "models/road_risk_model.joblib")
)

SIGNUP_ROLES: list[str] = ["Field Inspector", "Citizen Reporter"]
ALL_ROLES: list[str] = ["Municipality Admin", "Field Inspector", "Citizen Reporter"]
