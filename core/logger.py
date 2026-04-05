import sqlite3
import os
import cv2
from datetime import datetime
from pathlib import Path

# ============================================================
# SAFEVISION AI — Violation Logger
# Saves violations to SQLite database + snapshots to disk
# ============================================================

BASE_DIR = Path(__file__).parent.parent
DB_PATH = BASE_DIR / "database" / "violations.db"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"


class ViolationLogger:
    def __init__(self):
        # Create directories if they don't exist
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)

        # Connect to SQLite database
        # This creates the .db file if it doesn't exist
        self.conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)

        # check_same_thread=False allows FastAPI (which uses threads)
        # to access the same database connection

        self.create_table()
        print(f"✅ Database initialized at {DB_PATH}")

    def create_table(self):
        """
        Create the violations table if it doesn't exist
        This runs every startup — IF NOT EXISTS means it's safe to run repeatedly
        """
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS violations (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT NOT NULL,
                mode        TEXT NOT NULL,
                class_name  TEXT NOT NULL,
                message     TEXT NOT NULL,
                severity    TEXT NOT NULL,
                confidence  REAL NOT NULL,
                bbox_x1     INTEGER,
                bbox_y1     INTEGER,
                bbox_x2     INTEGER,
                bbox_y2     INTEGER,
                snapshot    TEXT
            )
        """)
        self.conn.commit()

    def log_violation(self, violation: dict, frame, mode: str):
        """
        Log a single violation to database and save snapshot

        Args:
            violation: violation dict from detector.py
            frame: the video frame where violation was detected
            mode: current mode (construction/campus)

        Returns:
            violation_id: the database row ID of this violation
        """
        # Save snapshot image to disk
        snapshot_path = self.save_snapshot(frame, violation["class_name"])

        # Insert into database
        cursor = self.conn.execute("""
            INSERT INTO violations 
            (timestamp, mode, class_name, message, severity, confidence,
             bbox_x1, bbox_y1, bbox_x2, bbox_y2, snapshot)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            violation["timestamp"],
            mode,
            violation["class_name"],
            violation["message"],
            violation["severity"],
            round(violation["confidence"], 4),
            violation["bbox"][0],  # x1
            violation["bbox"][1],  # y1
            violation["bbox"][2],  # x2
            violation["bbox"][3],  # y2
            snapshot_path,
        ))

        self.conn.commit()
        violation_id = cursor.lastrowid
        print(f"🚨 Violation logged: {violation['message']} (ID: {violation_id})")
        return violation_id

    def save_snapshot(self, frame, class_name: str):
        """
        Save violation frame as image to snapshots folder

        Args:
            frame: numpy array video frame
            class_name: name of violation class

        Returns:
            path: string path to saved snapshot
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{class_name}_{timestamp}.jpg"
        filepath = SNAPSHOTS_DIR / filename

        # Save image using OpenCV
        cv2.imwrite(str(filepath), frame)
        return str(filepath)

    def get_all_violations(self, limit: int = 100):
        """Fetch recent violations from database"""
        cursor = self.conn.execute("""
            SELECT * FROM violations 
            ORDER BY id DESC 
            LIMIT ?
        """, (limit,))

        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()

        # Convert to list of dicts for easy use in FastAPI/Streamlit
        return [dict(zip(columns, row)) for row in rows]

    def get_violation_stats(self):
        """Get summary statistics for dashboard"""
        stats = {}

        # Total violations
        stats["total"] = self.conn.execute(
            "SELECT COUNT(*) FROM violations"
        ).fetchone()[0]

        # Violations by type
        cursor = self.conn.execute("""
            SELECT class_name, COUNT(*) as count 
            FROM violations 
            GROUP BY class_name 
            ORDER BY count DESC
        """)
        stats["by_type"] = [
            {"class_name": row[0], "count": row[1]}
            for row in cursor.fetchall()
        ]

        # Violations by severity
        cursor = self.conn.execute("""
            SELECT severity, COUNT(*) as count 
            FROM violations 
            GROUP BY severity
        """)
        stats["by_severity"] = [
            {"severity": row[0], "count": row[1]}
            for row in cursor.fetchall()
        ]

        # Violations by mode
        cursor = self.conn.execute("""
            SELECT mode, COUNT(*) as count 
            FROM violations 
            GROUP BY mode
        """)
        stats["by_mode"] = [
            {"mode": row[0], "count": row[1]}
            for row in cursor.fetchall()
        ]

        # Recent 24 hours count
        stats["last_24h"] = self.conn.execute("""
            SELECT COUNT(*) FROM violations 
            WHERE timestamp >= datetime('now', '-24 hours')
        """).fetchone()[0]

        return stats

    def clear_all(self):
        """Clear all violations — useful for testing"""
        self.conn.execute("DELETE FROM violations")
        self.conn.commit()
        print("🗑️ All violations cleared")

    def close(self):
        """Close database connection"""
        self.conn.close()