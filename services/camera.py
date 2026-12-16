"""Webcam capture helpers (DirectShow backend on Windows)."""

from __future__ import annotations

import logging
import os

import cv2
import streamlit as st
from PIL import Image

from services.detection import run_detection

logger = logging.getLogger(__name__)


def get_camera() -> cv2.VideoCapture | None:
    """
    Return an opened shared VideoCapture stored in session_state.
    CAP_DSHOW avoids the multi-second MSMF freeze on Windows.
    Returns None and cleans up if the camera fails to open.
    """
    cam = st.session_state.get("camera")
    if cam is not None and cam.isOpened():
        return cam

    if cam is not None:
        try:
            cam.release()
        except Exception:
            pass
        st.session_state.camera = None

    try:
        new_cam = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        if new_cam is None or not new_cam.isOpened():
            if new_cam is not None:
                new_cam.release()
            logger.warning("Could not open webcam device (index 0).")
            st.session_state.camera = None
            return None
        st.session_state.camera = new_cam
        return new_cam
    except Exception as exc:
        logger.warning("Webcam initialization error: %s", exc)
        st.session_state.camera = None
        return None


def release_camera() -> None:
    """Release active webcam handle stored in Streamlit session_state."""
    cam = st.session_state.get("camera")
    if cam is not None:
        try:
            cam.release()
        except Exception as exc:
            logger.warning("Error releasing webcam handle: %s", exc)
        finally:
            st.session_state.camera = None


def read_camera_frame(
    conf_threshold: float,
    model,
    distress_model=None,
    imgsz: int = 640,
    augment: bool = False,
):
    """Capture one webcam frame, run single or dual YOLOv8 inference, and release camera on read failure."""
    cam = get_camera()
    if cam is None:
        release_camera()
        return None, []

    try:
        ok, bgr_frame = cam.read()
        if not ok or bgr_frame is None or getattr(bgr_frame, "size", 0) == 0:
            release_camera()
            return None, []
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(rgb_frame)
        if distress_model is not None:
            from services.dual_detector import run_dual_detection

            dual_out = run_dual_detection(
                pil_frame,
                model,
                distress_model=distress_model,
                pothole_conf=conf_threshold,
                distress_conf=conf_threshold,
                imgsz=imgsz,
                augment=augment,
            )
            return dual_out["annotated_image"], dual_out["detections"]
        return run_detection(pil_frame, model, conf_threshold, imgsz=imgsz, augment=augment)
    except Exception as exc:
        logger.warning("Camera frame capture/detection failed: %s", exc)
        release_camera()
        raise
