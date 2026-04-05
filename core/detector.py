import cv2
import torch
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from datetime import datetime
import os

# ============================================================
# SAFEVISION AI — Core Detection Engine
# Loads our trained model and runs inference on video frames
# ============================================================

# Class names must match our training order exactly
CLASS_NAMES = [
    "person",              # 0
    "helmet",              # 1
    "head",                # 2 - bare head = violation
    "with_vest",           # 3
    "no_vest",             # 4 - violation
    "normal-action",       # 5
    "suspicious-suspect",  # 6 - violation
    "victim",              # 7 - violation
    "weapon",              # 8 - violation
]

# Which classes are violations and their severity
VIOLATIONS = {
    "head":                {"message": "NO HELMET DETECTED",       "color": (0, 0, 255),   "severity": "HIGH"},
    "no_vest":             {"message": "NO SAFETY VEST DETECTED",  "color": (0, 165, 255), "severity": "HIGH"},
    "suspicious-suspect":  {"message": "SUSPICIOUS PERSON",        "color": (0, 0, 255),   "severity": "CRITICAL"},
    "victim":              {"message": "VICTIM DETECTED",          "color": (0, 0, 255),   "severity": "CRITICAL"},
    "weapon":              {"message": "WEAPON DETECTED",          "color": (0, 0, 139),   "severity": "CRITICAL"},
}

# Color for each class bounding box (BGR format for OpenCV)
CLASS_COLORS = {
    "person":             (255, 255, 0),   # cyan
    "helmet":             (0, 255, 0),     # green
    "head":               (0, 0, 255),     # red
    "with_vest":          (0, 255, 0),     # green
    "no_vest":            (0, 165, 255),   # orange
    "normal-action":      (0, 255, 0),     # green
    "suspicious-suspect": (0, 0, 255),     # red
    "victim":             (0, 0, 255),     # red
    "weapon":             (0, 0, 139),     # dark red
}


class SafeVisionDetector:
    def __init__(self, model_path: str, mode: str = "construction", confidence: float = 0.5):
        """
        Initialize the detector

        Args:
            model_path: path to our trained best.pt file
            mode: "construction" or "campus" — filters which violations to show
            confidence: minimum confidence score to count as a detection (0-1)
        """
        self.model_path = model_path
        self.mode = mode
        self.confidence = confidence
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"🚀 Loading SafeVision model from {model_path}")
        print(f"   Device: {self.device}")
        print(f"   Mode: {self.mode}")
        print(f"   Confidence threshold: {self.confidence}")

        # Load our trained YOLO model
        self.model = YOLO(model_path)
        self.model.to(self.device)

        # Define which classes are active per mode
        # Construction mode focuses on PPE violations
        # Campus mode focuses on behavioral/security violations
        self.mode_classes = {
            "construction": ["person", "helmet", "head", "with_vest", "no_vest"],
            "campus": ["person", "normal-action", "suspicious-suspect", "victim", "weapon"],
        }

        print(f"✅ Model loaded! Active classes: {self.mode_classes[self.mode]}")

    def detect(self, frame: np.ndarray):
        """
        Run detection on a single frame

        Args:
            frame: numpy array (H, W, 3) — a single video frame from OpenCV

        Returns:
            detections: list of dicts with detection info
            annotated_frame: frame with boxes drawn on it
            violations_found: list of violations detected in this frame
        """
        # Run YOLO inference on the frame
        # verbose=False stops it from printing every detection to terminal
        results = self.model(frame, conf=self.confidence, verbose=False)

        detections = []
        violations_found = []

        # results[0] = first (and only) image result
        # .boxes = all detected bounding boxes
        for box in results[0].boxes:
            # Extract detection data from the tensor
            class_id = int(box.cls[0])           # which class (0-8)
            confidence = float(box.conf[0])       # how confident (0-1)
            class_name = CLASS_NAMES[class_id]    # human readable name

            # Skip classes not relevant to current mode
            if class_name not in self.mode_classes[self.mode]:
                continue

            # Get bounding box coordinates (x1, y1, x2, y2)
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detection = {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "bbox": (x1, y1, x2, y2),
                "is_violation": class_name in VIOLATIONS,
                "timestamp": datetime.now().isoformat(),
            }

            detections.append(detection)

            # Track violations separately
            if class_name in VIOLATIONS:
                violation = {
                    **detection,
                    **VIOLATIONS[class_name],  # add message, color, severity
                }
                violations_found.append(violation)

        # Draw boxes on the frame
        annotated_frame = self.draw_detections(frame.copy(), detections)

        return detections, annotated_frame, violations_found

    def draw_detections(self, frame: np.ndarray, detections: list):
        """
        Draw bounding boxes and labels on the frame

        Args:
            frame: original video frame
            detections: list of detection dicts from detect()

        Returns:
            frame with boxes and labels drawn
        """
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            class_name = det["class_name"]
            confidence = det["confidence"]
            color = CLASS_COLORS.get(class_name, (255, 255, 255))

            # Draw bounding box rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Build label text: "helmet 0.92"
            label = f"{class_name} {confidence:.2f}"

            # Draw label background (filled rectangle behind text)
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)

            # Draw label text
            cv2.putText(frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # If violation, draw warning text on frame
            if det["is_violation"]:
                violation_msg = VIOLATIONS[class_name]["message"]
                cv2.putText(frame, f"⚠ {violation_msg}", (x1, y2 + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Draw mode indicator on top left
        mode_text = f"MODE: {self.mode.upper()}"
        cv2.putText(frame, mode_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Draw timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return frame

    def set_mode(self, mode: str):
        """Switch between construction and campus mode"""
        if mode not in ["construction", "campus"]:
            raise ValueError("Mode must be 'construction' or 'campus'")
        self.mode = mode
        print(f"✅ Mode switched to: {self.mode}")