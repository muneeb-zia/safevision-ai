import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# ============================================================
# SAFEVISION AI — Zone Manager
# Handles restricted zone drawing and intrusion detection
# ============================================================


@dataclass
class Zone:
    """
    Represents a single restricted zone
    A zone is a polygon drawn on the video frame
    """
    id: int
    name: str
    points: List[Tuple[int, int]]   # list of (x, y) polygon vertices
    color: Tuple[int, int, int] = (0, 0, 255)  # BGR red by default
    active: bool = True


class ZoneManager:
    def __init__(self):
        self.zones: List[Zone] = []
        self.next_id = 1
        self.drawing = False        # True while user is drawing a zone
        self.current_points = []    # points being drawn right now

    def add_zone(self, name: str, points: List[Tuple[int, int]], color=(0, 0, 255)):
        """
        Add a new restricted zone

        Args:
            name: zone label e.g. "Restricted Area 1"
            points: list of (x,y) polygon corners
            color: BGR color for drawing this zone
        """
        zone = Zone(
            id=self.next_id,
            name=name,
            points=points,
            color=color,
        )
        self.zones.append(zone)
        self.next_id += 1
        print(f"✅ Zone added: {name} with {len(points)} points")
        return zone

    def is_inside_zone(self, point: Tuple[int, int], zone: Zone) -> bool:
        """
        Check if a point is inside a polygon zone
        Uses OpenCV's pointPolygonTest

        Args:
            point: (x, y) coordinate to check
            zone: Zone object to check against

        Returns:
            True if point is inside the zone polygon
        """
        if len(zone.points) < 3:
            return False  # need at least 3 points to form a polygon

        # Convert points to numpy array — required by OpenCV
        polygon = np.array(zone.points, dtype=np.float32)

        # pointPolygonTest returns:
        #  positive = inside
        #  zero     = on the edge
        #  negative = outside
        result = cv2.pointPolygonTest(polygon, point, False)
        return result >= 0

    def check_intrusions(self, detections: list) -> list:
        """
        Check if any detected person is inside a restricted zone

        Args:
            detections: list of detection dicts from detector.py

        Returns:
            list of intrusion violation dicts
        """
        intrusions = []

        for det in detections:
            # Only check persons for zone intrusion
            if det["class_name"] != "person":
                continue

            x1, y1, x2, y2 = det["bbox"]

            # Use bottom-center of bounding box as person's position
            # This is more accurate than center — represents feet position
            person_point = ((x1 + x2) // 2, y2)

            for zone in self.zones:
                if not zone.active:
                    continue

                if self.is_inside_zone(person_point, zone):
                    intrusion = {
                        "class_name": "zone_intrusion",
                        "message": f"ZONE BREACH: {zone.name}",
                        "severity": "CRITICAL",
                        "color": zone.color,
                        "confidence": det["confidence"],
                        "bbox": det["bbox"],
                        "timestamp": det["timestamp"],
                        "is_violation": True,
                        "zone_id": zone.id,
                        "zone_name": zone.name,
                    }
                    intrusions.append(intrusion)

        return intrusions

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw all active zones on the video frame

        Args:
            frame: video frame to draw on

        Returns:
            frame with zones drawn
        """
        for zone in self.zones:
            if not zone.active or len(zone.points) < 2:
                continue

            pts = np.array(zone.points, dtype=np.int32)

            # Draw semi-transparent filled polygon
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], zone.color)

            # Blend overlay with original frame (30% opacity)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

            # Draw solid polygon border
            cv2.polylines(frame, [pts], isClosed=True, color=zone.color, thickness=2)

            # Draw zone label at centroid
            if len(zone.points) >= 3:
                cx = sum(p[0] for p in zone.points) // len(zone.points)
                cy = sum(p[1] for p in zone.points) // len(zone.points)
                cv2.putText(frame, zone.name, (cx - 50, cy),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Draw currently-being-drawn zone
        if len(self.current_points) > 0:
            for pt in self.current_points:
                cv2.circle(frame, pt, 5, (0, 255, 255), -1)
            if len(self.current_points) > 1:
                cv2.polylines(frame,
                             [np.array(self.current_points, dtype=np.int32)],
                             isClosed=False, color=(0, 255, 255), thickness=2)

        return frame

    def handle_click(self, x: int, y: int, zone_name: str = None):
        """
        Handle mouse click for drawing a zone
        Each click adds a point to the current zone

        Args:
            x, y: click coordinates
            zone_name: if provided, finalize zone with this name
        """
        self.current_points.append((x, y))
        print(f"📍 Point added: ({x}, {y}) — total points: {len(self.current_points)}")

    def finalize_zone(self, zone_name: str):
        """
        Finalize the zone currently being drawn
        Called when user presses Enter or double-clicks
        """
        if len(self.current_points) < 3:
            print("⚠️ Need at least 3 points to create a zone")
            return None

        zone = self.add_zone(zone_name, self.current_points.copy())
        self.current_points = []  # reset for next zone
        return zone

    def clear_zones(self):
        """Remove all zones"""
        self.zones = []
        self.current_points = []
        self.next_id = 1
        print("🗑️ All zones cleared")

    def get_zones_info(self):
        """Return zones as list of dicts for API"""
        return [
            {
                "id": z.id,
                "name": z.name,
                "points": z.points,
                "active": z.active,
            }
            for z in self.zones
        ]