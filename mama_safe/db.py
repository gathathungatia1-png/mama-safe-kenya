"""SQLite storage for demonstration assessments and referrals.

The database file lives in data/mama_safe_demo.db and is created on first run.
It holds synthetic demonstration records only. Keep it out of version control.
On Streamlit Community Cloud the file is temporary: it is recreated (and re-seeded)
whenever the app restarts.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date, datetime
from typing import Any

import pandas as pd
import streamlit as st

from mama_safe.model import PROJECT_DIR

DB_PATH = PROJECT_DIR / "data" / "mama_safe_demo.db"

PRIORITIES = ["Emergency", "Urgent", "Routine"]
FACILITIES = [
    "Level 3 health centre (demo)",
    "Level 4 sub-county hospital (demo)",
    "Level 5 county referral hospital (demo)",
    "Level 6 national referral hospital (demo)",
]
STATUSES = [
    "Awaiting arrival",
    "Arrived at facility",
    "Follow-up completed",
    "Lost to follow-up",
    "Cancelled",
]
OPEN_STATUSES = ["Awaiting arrival", "Arrived at facility"]
NEEDS_NOTE = ["Lost to follow-up", "Cancelled"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS assessments (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_ref        TEXT NOT NULL,
    assessed_at        TEXT NOT NULL,
    assessed_by        TEXT NOT NULL,
    age                REAL NOT NULL,
    systolic_bp        REAL NOT NULL,
    diastolic_bp       REAL NOT NULL,
    blood_sugar        REAL NOT NULL,
    body_temp          REAL NOT NULL,
    heart_rate         REAL NOT NULL,
    predicted_category TEXT NOT NULL,
    p_low              REAL NOT NULL,
    p_mid              REAL NOT NULL,
    p_high             REAL NOT NULL,
    high_alert         INTEGER NOT NULL,
    model_name         TEXT NOT NULL,
    notes              TEXT
);
CREATE TABLE IF NOT EXISTS referrals (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id        INTEGER NOT NULL REFERENCES assessments(id),
    patient_ref          TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    clinician            TEXT NOT NULL,
    clinician_priority   TEXT NOT NULL,
    destination_facility TEXT NOT NULL,
    referral_date        TEXT NOT NULL,
    follow_up_due        TEXT NOT NULL,
    reason               TEXT NOT NULL,
    status               TEXT NOT NULL,
    outcome_note         TEXT,
    updated_at           TEXT NOT NULL
);
"""

# Model column name -> database column name
FEATURE_COLUMNS = {
    "Age": "age",
    "SystolicBP": "systolic_bp",
    "DiastolicBP": "diastolic_bp",
    "BS": "blood_sugar",
    "BodyTemp": "body_temp",
    "HeartRate": "heart_rate",
}


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def create_schema() -> None:
    with closing(connect()) as conn:
        conn.executescript(SCHEMA)


def drop_all() -> None:
    with closing(connect()) as conn:
        conn.executescript("DROP TABLE IF EXISTS referrals; DROP TABLE IF EXISTS assessments;")
    clear_caches()


def count_assessments() -> int:
    with closing(connect()) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM assessments").fetchone()[0])


def clear_caches() -> None:
    load_assessments.clear()
    load_referrals.clear()


@st.cache_data(ttl="5m", show_spinner=False)
def load_assessments() -> pd.DataFrame:
    with closing(connect()) as conn:
        frame = pd.read_sql_query("SELECT * FROM assessments ORDER BY assessed_at DESC, id DESC", conn)
    frame["assessed_at"] = pd.to_datetime(frame["assessed_at"])
    frame["high_alert"] = frame["high_alert"].astype(bool)
    return frame


@st.cache_data(ttl="5m", show_spinner=False)
def load_referrals() -> pd.DataFrame:
    query = """
        SELECT r.*, a.predicted_category, a.high_alert, a.p_high
        FROM referrals r JOIN assessments a ON a.id = r.assessment_id
        ORDER BY r.follow_up_due ASC, r.id ASC
    """
    with closing(connect()) as conn:
        frame = pd.read_sql_query(query, conn)
    for column in ["referral_date", "follow_up_due"]:
        frame[column] = pd.to_datetime(frame[column]).dt.date
    frame["created_at"] = pd.to_datetime(frame["created_at"])
    frame["high_alert"] = frame["high_alert"].astype(bool)
    frame["overdue"] = frame["status"].isin(OPEN_STATUSES) & (frame["follow_up_due"] < date.today())
    return frame


def get_assessment(assessment_id: int) -> dict[str, Any] | None:
    frame = load_assessments()
    match = frame[frame["id"] == assessment_id]
    return None if match.empty else match.iloc[0].to_dict()


def next_patient_ref() -> str:
    with closing(connect()) as conn:
        last = conn.execute("SELECT COALESCE(MAX(id), 0) FROM assessments").fetchone()[0]
    return f"DEMO-{int(last) + 1:04d}"


def add_assessments(rows: list[dict[str, Any]]) -> list[int]:
    columns = [
        "patient_ref", "assessed_at", "assessed_by", *FEATURE_COLUMNS.values(), "predicted_category",
        "p_low", "p_mid", "p_high", "high_alert", "model_name", "notes",
    ]
    sql = f"INSERT INTO assessments ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})"
    ids = []
    with closing(connect()) as conn, conn:
        for row in rows:
            cursor = conn.execute(sql, [row.get(column) for column in columns])
            ids.append(int(cursor.lastrowid or 0))
    clear_caches()
    return ids


def add_referrals(rows: list[dict[str, Any]]) -> None:
    columns = [
        "assessment_id", "patient_ref", "created_at", "clinician", "clinician_priority",
        "destination_facility", "referral_date", "follow_up_due", "reason", "status",
        "outcome_note", "updated_at",
    ]
    sql = f"INSERT INTO referrals ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})"
    with closing(connect()) as conn, conn:
        conn.executemany(sql, [[row.get(column) for column in columns] for row in rows])
    clear_caches()


EDITABLE_REFERRAL_FIELDS = {"status", "follow_up_due", "outcome_note"}


def update_referrals(changes: dict[int, dict[str, Any]]) -> int:
    """Write status, follow-up date and outcome-note edits. Returns how many referrals changed."""
    updated = 0
    with closing(connect()) as conn, conn:
        for referral_id, fields in changes.items():
            fields = {k: v for k, v in fields.items() if k in EDITABLE_REFERRAL_FIELDS}
            if not fields:
                continue
            if isinstance(fields.get("follow_up_due"), date):
                fields["follow_up_due"] = fields["follow_up_due"].isoformat()
            assignments = ", ".join(f"{column} = ?" for column in fields)  # Column names come from the allow-list above
            conn.execute(
                f"UPDATE referrals SET {assignments}, updated_at = ? WHERE id = ?",
                [*fields.values(), now(), int(referral_id)],
            )
            updated += 1
    clear_caches()
    return updated
