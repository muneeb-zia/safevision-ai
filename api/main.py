import sys
import os
from pathlib import Path

# Add parent directory to path so we can import from core/
sys.path.append(str(Path(__file__).parent.parent))

import cv2
import base64
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import threading
import time

from core.detector import SafeVisionDetector
from core.logger import ViolationLogger
from core.zone_manager import ZoneManager

# ============================================================
# SAFEVISION AI — FastAPI Backend
# REST API that wraps our detection engine
# ============================================================

app = FastAPI(
    title="SafeVision AI API",
    description="Dual-mode intelligent safety monitoring system",
    version="1.0.0",
)

# Allow Streamlit frontend to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global instances ──────────────────────────────────────
MODEL_PATH = str(Path(__file__).parent.parent / "models" / "safevision_v1.pt")

detector = SafeVisionDetector(MODEL_PATH, mode="construction")
logger = ViolationLogger()
zone_manager = ZoneManager()

# Webcam state
camera = None
camera_active = False
camera_thread = None
latest_frame = None
latest_violations = []
frame_lock = threading.Lock()


# ── Pydantic Models (request/response schemas) ────────────
class ModeRequest(BaseModel):
    mode: str  # "construction" or "campus"

class ZoneRequest(BaseModel):
    name: str
    points: List[List[int]]  # [[x1,y1], [x2,y2], [x3,y3]]

class ConfidenceRequest(BaseModel):
    confidence: float


# ── Helper Functions ──────────────────────────────────────
def frame_to_base64(frame):
    """Convert OpenCV frame to base64 string for API response"""
    _, buffer = cv2.imencode(".jpg", frame)
    return base64.b64encode(buffer).decode("utf-8")


def process_frame(frame):
    """Run full detection pipeline on a single frame"""
    global latest_violations

    # Run YOLO detection
    detections, annotated_frame, violations = detector.detect(frame)

    # Check zone intrusions
    intrusions = zone_manager.check_intrusions(detections)
    violations.extend(intrusions)

    # Draw zones on frame
    annotated_frame = zone_manager.draw_zones(annotated_frame)

    # Log violations to database
    for violation in violations:
        logger.log_violation(violation, annotated_frame, detector.mode)

    latest_violations = violations
    return annotated_frame, violations


def webcam_loop():
    """Runs in background thread — continuously reads webcam frames"""
    global camera, camera_active, latest_frame

    camera = cv2.VideoCapture(0)  # 0 = default webcam

    if not camera.isOpened():
        print("❌ Could not open webcam")
        camera_active = False
        return

    print("📷 Webcam started")

    while camera_active:
        ret, frame = camera.read()
        if not ret:
            break

        annotated_frame, violations = process_frame(frame)

        # Thread-safe frame update
        with frame_lock:
            latest_frame = annotated_frame

        time.sleep(0.03)  # ~30 FPS cap

    camera.release()
    print("📷 Webcam stopped")


# ── API Routes ────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "system": "SafeVision AI",
        "version": "1.0.0",
        "status": "running",
        "mode": detector.mode,
    }


@app.post("/mode")
def set_mode(request: ModeRequest):
    """Switch between construction and campus mode"""
    detector.set_mode(request.mode)
    return {"message": f"Mode switched to {request.mode}", "mode": request.mode}


@app.post("/confidence")
def set_confidence(request: ConfidenceRequest):
    """Adjust detection confidence threshold"""
    if not 0 < request.confidence < 1:
        raise HTTPException(status_code=400, detail="Confidence must be between 0 and 1")
    detector.confidence = request.confidence
    return {"message": f"Confidence set to {request.confidence}"}


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """
    Run detection on an uploaded image file
    Returns annotated image as base64 + list of violations
    """
    # Read uploaded file bytes
    contents = await file.read()

    # Convert bytes to numpy array then to OpenCV frame
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    annotated_frame, violations = process_frame(frame)

    return {
        "violations_count": len(violations),
        "violations": [
            {
                "class_name": v["class_name"],
                "message": v["message"],
                "severity": v["severity"],
                "confidence": round(v["confidence"], 3),
            }
            for v in violations
        ],
        "annotated_image": frame_to_base64(annotated_frame),
    }


@app.post("/webcam/start")
def start_webcam():
    """Start webcam detection in background thread"""
    global camera_active, camera_thread

    if camera_active:
        return {"message": "Webcam already running"}

    camera_active = True
    camera_thread = threading.Thread(target=webcam_loop, daemon=True)
    camera_thread.start()

    return {"message": "Webcam started"}


@app.post("/webcam/stop")
def stop_webcam():
    """Stop webcam detection"""
    global camera_active
    camera_active = False
    return {"message": "Webcam stopped"}


@app.get("/webcam/frame")
def get_latest_frame():
    """Get the latest annotated webcam frame as base64"""
    global latest_frame

    with frame_lock:
        if latest_frame is None:
            raise HTTPException(status_code=404, detail="No frame available. Start webcam first.")
        frame_b64 = frame_to_base64(latest_frame)

    return {
        "frame": frame_b64,
        "violations_count": len(latest_violations),
        "active_violations": [
            {
                "class_name": v["class_name"],
                "message": v["message"],
                "severity": v["severity"],
            }
            for v in latest_violations
        ],
    }


@app.post("/zones/add")
def add_zone(request: ZoneRequest):
    """Add a restricted zone"""
    points = [tuple(p) for p in request.points]
    zone = zone_manager.add_zone(request.name, points)
    return {"message": f"Zone '{request.name}' added", "zone_id": zone.id}


@app.delete("/zones/clear")
def clear_zones():
    """Remove all restricted zones"""
    zone_manager.clear_zones()
    return {"message": "All zones cleared"}


@app.get("/zones")
def get_zones():
    """Get all active zones"""
    return {"zones": zone_manager.get_zones_info()}


@app.get("/violations")
def get_violations(limit: int = 100):
    """Get recent violations from database"""
    violations = logger.get_all_violations(limit=limit)
    return {"violations": violations, "count": len(violations)}


@app.get("/violations/stats")
def get_stats():
    """Get violation statistics for dashboard"""
    return logger.get_violation_stats()


@app.delete("/violations/clear")
def clear_violations():
    """Clear all violations from database"""
    logger.clear_all()
    return {"message": "All violations cleared"}