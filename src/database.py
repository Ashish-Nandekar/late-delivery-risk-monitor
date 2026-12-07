"""
Database module for prediction and feedback storage.

Uses SQLite to store predictions, feedback, and rejection counts.
"""
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import json

from src.config import DB_PATH


def init_database(db_path: Path = DB_PATH) -> None:
    """
    Initialize the database schema.
    
    Creates three tables:
      - predictions: stores prediction requests and results
      - feedback: stores ground truth outcomes
      - rejections: counts rejected requests by issue type
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Predictions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            model_version TEXT NOT NULL,
            prediction TEXT NOT NULL,
            probability REAL NOT NULL,
            distance_km REAL,
            estimated_delivery_days REAL,
            items_count INTEGER,
            freight_value REAL,
            product_category TEXT,
            customer_state TEXT,
            order_weekday INTEGER
        )
    """)
    
    # Feedback table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            prediction_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            late_delivery INTEGER NOT NULL,
            FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id)
        )
    """)
    
    # Rejections table - counts by issue type
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS rejections (
            issue_type TEXT PRIMARY KEY,
            count INTEGER NOT NULL DEFAULT 0
        )
    """)
    
    # Initialize rejection types if empty
    issue_types = [
        "missing_field",
        "wrong_type",
        "invalid_category",
        "out_of_range",
        "unexpected_field"
    ]
    
    for issue_type in issue_types:
        cursor.execute("""
            INSERT OR IGNORE INTO rejections (issue_type, count)
            VALUES (?, 0)
        """, (issue_type,))
    
    conn.commit()
    conn.close()
    
    print(f"[OK] Database initialized at {db_path}")


def save_prediction(
    prediction_id: str,
    timestamp: str,
    model_version: str,
    prediction: str,
    probability: float,
    features: Dict[str, Any],
    db_path: Path = DB_PATH
) -> None:
    """Save a prediction to the database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO predictions (
            prediction_id, timestamp, model_version, prediction, probability,
            distance_km, estimated_delivery_days, items_count, freight_value,
            product_category, customer_state, order_weekday
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        prediction_id,
        timestamp,
        model_version,
        prediction,
        probability,
        features.get("distance_km"),
        features.get("estimated_delivery_days"),
        features.get("items_count"),
        features.get("freight_value"),
        features.get("product_category"),
        features.get("customer_state"),
        features.get("order_weekday")
    ))
    
    conn.commit()
    conn.close()


def save_feedback(
    prediction_id: str,
    late_delivery: bool,
    db_path: Path = DB_PATH
) -> Optional[str]:
    """
    Save feedback for a prediction.
    
    Returns:
        None if successful
        Error message if prediction_id not found or feedback already exists
    """
    with closing(sqlite3.connect(db_path)) as conn, conn:
        cursor = conn.execute("""
            INSERT OR IGNORE INTO feedback (prediction_id, timestamp, late_delivery)
            SELECT prediction_id, ?, ? FROM predictions WHERE prediction_id = ?
        """, (datetime.now().isoformat(), int(late_delivery), prediction_id))
        if cursor.rowcount:
            return None
        if conn.execute("SELECT 1 FROM predictions WHERE prediction_id = ?", (prediction_id,)).fetchone():
            return f"Feedback for prediction ID '{prediction_id}' already exists"
        return f"Prediction ID '{prediction_id}' not found"


def increment_rejection(issue_type: str, db_path: Path = DB_PATH) -> None:
    """Increment the rejection count for a specific issue type."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        UPDATE rejections
        SET count = count + 1
        WHERE issue_type = ?
    """, (issue_type,))
    
    conn.commit()
    conn.close()


def get_rejection_counts(db_path: Path = DB_PATH) -> Dict[str, int]:
    """Get rejection counts by issue type."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("SELECT issue_type, count FROM rejections")
    counts = {row[0]: row[1] for row in cursor.fetchall()}
    
    conn.close()
    return counts


def get_all_predictions(db_path: Path = DB_PATH) -> list:
    """Get all predictions with their feedback status."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT 
            p.*,
            f.late_delivery,
            CASE WHEN f.prediction_id IS NOT NULL THEN 1 ELSE 0 END as has_feedback
        FROM predictions p
        LEFT JOIN feedback f ON p.prediction_id = f.prediction_id
        ORDER BY p.timestamp DESC
    """)
    
    rows = cursor.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]


def get_predictions_with_feedback(db_path: Path = DB_PATH, model_version: str | None = None) -> list:
    """Get only predictions that have feedback."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT 
            p.*,
            f.late_delivery
        FROM predictions p
        INNER JOIN feedback f ON p.prediction_id = f.prediction_id
        WHERE (? IS NULL OR p.model_version = ?)
        ORDER BY p.timestamp DESC
    """, (model_version, model_version))
    
    rows = cursor.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]


def get_recent_predictions(limit: int = 100, db_path: Path = DB_PATH,
                           model_version: str | None = None) -> list:
    """Get the most recent N predictions."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT 
            p.*,
            f.late_delivery,
            CASE WHEN f.prediction_id IS NOT NULL THEN 1 ELSE 0 END as has_feedback
        FROM predictions p
        LEFT JOIN feedback f ON p.prediction_id = f.prediction_id
        WHERE (? IS NULL OR p.model_version = ?)
        ORDER BY p.timestamp DESC
        LIMIT ?
    """, (model_version, model_version, limit))
    
    rows = cursor.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]


def get_prediction_stats(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Get summary statistics for predictions."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Total predictions
    cursor.execute("SELECT COUNT(*) FROM predictions")
    total_predictions = cursor.fetchone()[0]
    
    # Predictions by label
    cursor.execute("""
        SELECT prediction, COUNT(*) 
        FROM predictions 
        GROUP BY prediction
    """)
    prediction_counts = {row[0]: row[1] for row in cursor.fetchall()}
    
    # Feedback count
    cursor.execute("SELECT COUNT(*) FROM feedback")
    feedback_count = cursor.fetchone()[0]
    
    conn.close()
    
    return {
        "total_predictions": total_predictions,
        "late_risk_count": prediction_counts.get("late_risk", 0),
        "low_risk_count": prediction_counts.get("low_risk", 0),
        "feedback_count": feedback_count
    }


if __name__ == "__main__":
    print("Initializing database...")
    init_database()
    print("[OK] Database ready")
