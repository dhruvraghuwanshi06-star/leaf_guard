"""
LeafGuard Database Module

Manages the SQLite database for storing prediction history.
Uses Python's built-in sqlite3 module (no ORM needed).
"""

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def get_db_connection(db_path: str) -> sqlite3.Connection:
    """
    Create a connection to the SQLite database.

    Uses Row factory so results can be accessed by column name.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        A sqlite3 Connection object.
    """
    # Ensure the directory exists
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # Access columns by name
    return conn


def init_db(db_path: str) -> None:
    """
    Initialize the database and create tables if they don't exist.

    Creates the 'predictions' table for storing prediction history.

    Args:
        db_path: Path to the SQLite database file.
    """
    conn = get_db_connection(db_path)
    try:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                crop TEXT NOT NULL,
                disease TEXT NOT NULL,
                confidence REAL NOT NULL,
                class_name TEXT NOT NULL,
                thumbnail_path TEXT,
                top3_json TEXT,
                demo_mode INTEGER DEFAULT 0
            )
        ''')
        conn.commit()
        logger.info(f"Database initialized at '{db_path}'.")
    except sqlite3.Error as e:
        logger.error(f"Database initialization failed: {e}")
        raise
    finally:
        conn.close()


def save_prediction(db_path: str, prediction: Dict[str, Any],
                    thumbnail_path: Optional[str] = None) -> int:
    """
    Save a prediction result to the database.

    Args:
        db_path: Path to the SQLite database file.
        prediction: The prediction dictionary from the predictor.
        thumbnail_path: Optional path to the saved thumbnail image.

    Returns:
        The ID of the inserted row.
    """
    conn = get_db_connection(db_path)
    try:
        cursor = conn.execute(
            '''INSERT INTO predictions
               (timestamp, crop, disease, confidence, class_name,
                thumbnail_path, top3_json, demo_mode)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
            (
                datetime.now().isoformat(),
                prediction.get('crop', 'Unknown'),
                prediction.get('disease', 'Unknown'),
                prediction.get('confidence', 0.0),
                prediction.get('class_name', 'Unknown'),
                thumbnail_path,
                json.dumps(prediction.get('top3', [])),
                1 if prediction.get('demo_mode', False) else 0
            )
        )
        conn.commit()
        row_id = cursor.lastrowid
        logger.info(f"Prediction saved with ID {row_id}.")
        return row_id
    except sqlite3.Error as e:
        logger.error(f"Failed to save prediction: {e}")
        raise
    finally:
        conn.close()


def get_predictions(db_path: str, limit: int = 50) -> List[Dict[str, Any]]:
    """
    Retrieve recent predictions from the database.

    Args:
        db_path: Path to the SQLite database file.
        limit: Maximum number of predictions to return.

    Returns:
        A list of prediction dictionaries, newest first.
    """
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            '''SELECT id, timestamp, crop, disease, confidence,
                      class_name, thumbnail_path, top3_json, demo_mode
               FROM predictions
               ORDER BY id DESC
               LIMIT ?''',
            (limit,)
        ).fetchall()

        results = []
        for row in rows:
            result = dict(row)
            # Parse the top3 JSON string back to a list
            if result.get('top3_json'):
                try:
                    result['top3'] = json.loads(result['top3_json'])
                except json.JSONDecodeError:
                    result['top3'] = []
            else:
                result['top3'] = []
            results.append(result)

        return results
    except sqlite3.Error as e:
        logger.error(f"Failed to retrieve predictions: {e}")
        return []
    finally:
        conn.close()


def clear_predictions(db_path: str) -> int:
    """
    Delete all predictions from the database.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        The number of rows deleted.
    """
    conn = get_db_connection(db_path)
    try:
        cursor = conn.execute('DELETE FROM predictions')
        conn.commit()
        deleted = cursor.rowcount
        logger.info(f"Cleared {deleted} predictions from database.")
        return deleted
    except sqlite3.Error as e:
        logger.error(f"Failed to clear predictions: {e}")
        raise
    finally:
        conn.close()


def get_prediction_count(db_path: str) -> int:
    """
    Get the total number of predictions in the database.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        The count of predictions.
    """
    conn = get_db_connection(db_path)
    try:
        row = conn.execute('SELECT COUNT(*) as count FROM predictions').fetchone()
        return row['count'] if row else 0
    except sqlite3.Error as e:
        logger.error(f"Failed to count predictions: {e}")
        return 0
    finally:
        conn.close()

