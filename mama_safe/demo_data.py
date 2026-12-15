"""Synthetic demonstration records, so the dashboard and referral pages have something to show.

Every record here is invented: measurements are drawn at random from broad ranges and then
scored by the real model. They are not patients and not rows from the UCI dataset.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from mama_safe import db
from mama_safe.model import LoadedModel, load_model, predict_frame

N_ASSESSMENTS = 120
N_REFERRALS = 35
DAYS_BACK = 90
CLINICIANS = ["Demo clinician A", "Demo clinician B", "Demo nurse C"]
FOLLOW_UP_DAYS = {"Emergency": 2, "Urgent": 5, "Routine": 14}

# Three broad measurement profiles: (share, ranges for each feature)
_PROFILES = [
    (0.55, {"Age": (17, 35), "SystolicBP": (90, 125), "DiastolicBP": (60, 82), "BS": (6.0, 8.0), "BodyTemp": (98.0, 98.6), "HeartRate": (64, 84)}),
    (0.25, {"Age": (18, 42), "SystolicBP": (115, 140), "DiastolicBP": (75, 92), "BS": (6.5, 11.0), "BodyTemp": (98.0, 100.0), "HeartRate": (68, 88)}),
    (0.20, {"Age": (20, 48), "SystolicBP": (135, 160), "DiastolicBP": (88, 100), "BS": (9.0, 18.0), "BodyTemp": (98.0, 101.0), "HeartRate": (72, 90)}),
]


def _measurements(rng: np.random.Generator, n: int) -> pd.DataFrame:
    shares = [share for share, _ in _PROFILES]
    picks = rng.choice(len(_PROFILES), size=n, p=shares)
    rows = []
    for pick in picks:
        ranges = _PROFILES[pick][1]
        row = {feature: rng.uniform(low, high) for feature, (low, high) in ranges.items()}
        row["BodyTemp"] = 98.0 if rng.random() < 0.6 else row["BodyTemp"]   # Most temperatures are normal
        rows.append(row)
    frame = pd.DataFrame(rows)
    for column in ["Age", "SystolicBP", "DiastolicBP", "HeartRate"]:
        frame[column] = frame[column].round()
    frame["BS"] = frame["BS"].round(1)
    frame["BodyTemp"] = frame["BodyTemp"].round(1)
    frame["DiastolicBP"] = np.minimum(frame["DiastolicBP"], frame["SystolicBP"] - 20)
    return frame


def seed(model: LoadedModel, random_seed: int = 2026) -> None:
    rng = np.random.default_rng(random_seed)
    today = date.today()

    vitals = _measurements(rng, N_ASSESSMENTS)
    scores = predict_frame(vitals, model)
    days_ago = np.sort(rng.integers(0, DAYS_BACK, N_ASSESSMENTS))[::-1]
    assessed = [
        datetime.combine(today - timedelta(days=int(d)), time(8, 0)) + timedelta(minutes=int(rng.integers(0, 600)))
        for d in days_ago
    ]

    rows = []
    for i in range(N_ASSESSMENTS):
        rows.append({
            "patient_ref": f"DEMO-{i + 1:04d}",
            "assessed_at": assessed[i].isoformat(timespec="seconds"),
            "assessed_by": str(rng.choice(CLINICIANS)),
            **{db.FEATURE_COLUMNS[f]: float(vitals.at[i, f]) for f in model.features},
            "predicted_category": str(scores.at[i, "predicted_category"]),
            "p_low": float(scores.at[i, "p_low"]),
            "p_mid": float(scores.at[i, "p_mid"]),
            "p_high": float(scores.at[i, "p_high"]),
            "high_alert": int(scores.at[i, "high_alert"]),
            "model_name": model.config["model_name"],
            "notes": "Synthetic demonstration record",
        })
    ids = db.add_assessments(rows)

    # Clinicians refer most alerts and some mid-risk records, recent ones more often (the older
    # ones have mostly been closed). Priority is the clinician's call, not the model's.
    weight = np.where(scores["high_alert"], 4.0, np.where(scores["predicted_category"] == "mid risk", 1.0, 0.15))
    weight = weight * (1 + 2 * (DAYS_BACK - days_ago) / DAYS_BACK)
    picked = rng.choice(N_ASSESSMENTS, size=N_REFERRALS, replace=False, p=weight / weight.sum())
    chosen = scores.assign(id=ids).iloc[np.sort(picked)]

    referrals = []
    for index, record in chosen.iterrows():
        when = assessed[int(index)]
        if record["high_alert"]:
            priority = str(rng.choice(["Emergency", "Urgent", "Urgent", "Routine"]))
        else:
            priority = str(rng.choice(["Urgent", "Routine", "Routine"]))
        due = when.date() + timedelta(days=FOLLOW_UP_DAYS[priority])
        days_overdue = (today - due).days
        if days_overdue < 0:        # Not due yet
            status = str(rng.choice(["Awaiting arrival", "Arrived at facility"], p=[0.6, 0.4]))
        elif days_overdue <= 7:     # Recently due: some still open, so some are overdue
            status = str(rng.choice(["Follow-up completed", "Arrived at facility", "Awaiting arrival"], p=[0.5, 0.25, 0.25]))
        else:                       # Long past due: mostly closed
            status = str(rng.choice(
                ["Follow-up completed", "Lost to follow-up", "Awaiting arrival"], p=[0.82, 0.12, 0.06]
            ))
        note = None
        if status == "Lost to follow-up":
            note = "Could not be reached by phone after two attempts (demo)"
        elif status == "Follow-up completed":
            note = "Reviewed at receiving facility (demo)"
        referrals.append({
            "assessment_id": int(record["id"]),
            "patient_ref": f"DEMO-{int(index) + 1:04d}",
            "created_at": when.isoformat(timespec="seconds"),
            "clinician": str(rng.choice(CLINICIANS)),
            "clinician_priority": priority,
            "destination_facility": str(rng.choice(db.FACILITIES)),
            "referral_date": when.date().isoformat(),
            "follow_up_due": due.isoformat(),
            "reason": "Synthetic demonstration referral",
            "status": status,
            "outcome_note": note,
            "updated_at": when.isoformat(timespec="seconds"),
        })
    db.add_referrals(referrals)


@st.cache_resource(show_spinner="Preparing demonstration records…")
def ensure_ready() -> bool:
    """Create the tables and seed demo records on first use. Runs once per server process."""
    db.create_schema()
    if db.count_assessments() == 0:
        seed(load_model())
    return True


def reset() -> None:
    """Delete every record and start again with fresh synthetic data."""
    db.drop_all()
    db.create_schema()
    seed(load_model())
    db.clear_caches()
