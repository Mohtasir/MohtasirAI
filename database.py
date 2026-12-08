import sqlite3
from datetime import datetime
import pandas as pd

DB_PATH = "mohtasir_ai.db"


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            face_count INTEGER NOT NULL,
            image_path TEXT,
            ai_summary TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS qr_passes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            label TEXT NOT NULL,
            pass_type TEXT NOT NULL,
            payload TEXT UNIQUE NOT NULL,
            scan_count INTEGER DEFAULT 0,
            last_scanned TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_detection(face_count: int, image_path: str = "", ai_summary: str = "") -> int:
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute(
        "INSERT INTO detections (timestamp, face_count, image_path, ai_summary) VALUES (?, ?, ?, ?)",
        (now, face_count, image_path, ai_summary),
    )
    row_id = cur.lastrowid
    conn.commit()
    conn.close()
    return row_id


def update_detection_summary(detection_id: int, summary: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE detections SET ai_summary = ? WHERE id = ?", (summary, detection_id))
    conn.commit()
    conn.close()


def save_qr_pass(label: str, pass_type: str, payload: str):
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute(
        """
        INSERT OR IGNORE INTO qr_passes (created_at, label, pass_type, payload)
        VALUES (?, ?, ?, ?)
        """,
        (now, label, pass_type, payload),
    )
    conn.commit()
    conn.close()


def verify_and_log_qr(payload: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, label, pass_type, scan_count FROM qr_passes WHERE payload = ?", (payload,))
    row = cur.fetchone()
    if row:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur.execute(
            "UPDATE qr_passes SET scan_count = scan_count + 1, last_scanned = ? WHERE id = ?",
            (now, row[0]),
        )
        conn.commit()
        conn.close()
        return {"verified": True, "label": row[1], "pass_type": row[2], "scan_count": row[3] + 1}
    conn.close()
    return {"verified": False}


def get_detections_df() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM detections ORDER BY id DESC", conn)
    conn.close()
    return df


def get_qr_passes_df() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM qr_passes ORDER BY id DESC", conn)
    conn.close()
    return df
