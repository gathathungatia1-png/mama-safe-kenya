"""Load the trained pipeline and its configuration, check inputs, and predict.

Both files come from notebook 03 (MAMA_SAFE_Kenya_Error_Analysis_and_Tuning.ipynb):
- Outputs/mama_safe_tuned_pipeline.joblib  (imputer + scaler + model)
- Outputs/mama_safe_model_config.json      (features, units, limits, alert threshold, results)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn
import streamlit as st
from joblib import load

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "Outputs"
CONFIG_FILE = OUTPUT_DIR / "mama_safe_model_config.json"

# Plain-language names for the six dataset columns.
LABELS = {
    "Age": "Age",
    "SystolicBP": "Systolic blood pressure",
    "DiastolicBP": "Diastolic blood pressure",
    "BS": "Blood sugar",
    "BodyTemp": "Body temperature",
    "HeartRate": "Heart rate",
}


@dataclass(frozen=True)
class LoadedModel:
    pipeline: Any
    config: dict[str, Any]

    @property
    def features(self) -> list[str]:
        return self.config["features"]

    @property
    def classes(self) -> list[str]:
        return self.config["class_order"]

    @property
    def high_label(self) -> str:
        return self.config["high_risk_label"]

    @property
    def threshold(self) -> float:
        return float(self.config["alert_threshold"])

    def unit(self, feature: str) -> str:
        return self.config["units"][feature]


@st.cache_resource(show_spinner="Loading the model…")
def load_model() -> LoadedModel:
    """Load the pipeline once per server process and share it between sessions."""
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"{CONFIG_FILE.relative_to(PROJECT_DIR)} was not found. Run notebook 03 "
            "(MAMA_SAFE_Kenya_Error_Analysis_and_Tuning.ipynb) to create the model files."
        )
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    model_file = OUTPUT_DIR / config["model_file"]
    if not model_file.exists():
        raise FileNotFoundError(f"{model_file.relative_to(PROJECT_DIR)} was not found. Rerun notebook 03.")
    return LoadedModel(pipeline=load(model_file), config=config)


def version_warning(model: LoadedModel) -> str | None:
    """A model saved with one scikit-learn version may behave differently in another."""
    trained = model.config.get("versions", {}).get("scikit-learn")
    if trained and trained != sklearn.__version__:
        return (
            f"The model was trained with scikit-learn {trained}, but this app is running "
            f"{sklearn.__version__}. Set `scikit-learn=={trained}` in requirements.txt."
        )
    return None


@dataclass(frozen=True)
class InputCheck:
    errors: list[str]   # Block the assessment
    notes: list[str]    # Allow it, but flag for caution


def check_inputs(values: dict[str, float | None], model: LoadedModel) -> InputCheck:
    """Catch missing values, likely entry errors and records unlike the training data.

    The limits come from notebook 03. They catch data-entry errors; they are not clinical thresholds.
    """
    errors: list[str] = []
    notes: list[str] = []
    for feature in model.features:
        value = values.get(feature)
        unit = model.unit(feature)
        if value is None:
            errors.append(f"Enter {LABELS[feature].lower()} ({unit}).")
            continue
        low, high = model.config["hard_limits"][feature]
        if not low <= value <= high:
            errors.append(
                f"{LABELS[feature]} of {value:g} {unit} is outside the accepted range of "
                f"{low:g}–{high:g} {unit}. Check the measurement and its units."
            )
    systolic, diastolic = values.get("SystolicBP"), values.get("DiastolicBP")
    if systolic is not None and diastolic is not None and systolic <= diastolic:
        errors.append("Systolic blood pressure must be higher than diastolic. Check that they are not swapped.")
    if not errors:
        for feature, (low, high) in model.config.get("review_ranges", {}).items():
            value = values[feature]
            if value is not None and not low <= value <= high:
                notes.append(
                    f"{LABELS[feature]} of {value:g} {model.unit(feature)} is outside {low:g}–{high:g}, "
                    "where the training data has few records. Treat the result with extra caution."
                )
    return InputCheck(errors, notes)


@dataclass(frozen=True)
class Prediction:
    category: str
    probabilities: dict[str, float]   # In class order: low, mid, high
    high_alert: bool

    @property
    def p_high(self) -> float:
        return self.probabilities["high risk"]


def _probabilities(frame: pd.DataFrame, model: LoadedModel) -> pd.DataFrame:
    proba = model.pipeline.predict_proba(frame[model.features])
    return pd.DataFrame(proba, columns=model.pipeline.classes_, index=frame.index)[model.classes]


def predict_frame(frame: pd.DataFrame, model: LoadedModel) -> pd.DataFrame:
    """Predict many records at once (used for the synthetic demo records)."""
    proba = _probabilities(frame, model)
    out = pd.DataFrame(index=frame.index)
    out["predicted_category"] = model.pipeline.predict(frame[model.features])
    out["p_low"], out["p_mid"], out["p_high"] = proba.iloc[:, 0], proba.iloc[:, 1], proba.iloc[:, 2]
    out["high_alert"] = (out["predicted_category"] == model.high_label) | (out["p_high"] >= model.threshold)
    return out


def predict(values: dict[str, float], model: LoadedModel) -> Prediction:
    row = predict_frame(pd.DataFrame([values]), model).iloc[0]
    return Prediction(
        category=str(row["predicted_category"]),
        probabilities={"low risk": float(row["p_low"]), "mid risk": float(row["p_mid"]), "high risk": float(row["p_high"])},
        high_alert=bool(row["high_alert"]),
    )


def typical_values(model: LoadedModel) -> dict[str, float] | None:
    """The training-set medians the pipeline's imputer learned in notebook 03."""
    steps = getattr(model.pipeline, "named_steps", {})
    imputer = steps.get("imputer")
    if imputer is None or not hasattr(imputer, "statistics_"):
        return None
    return dict(zip(model.features, (float(v) for v in imputer.statistics_), strict=True))


def explained_category(prediction: Prediction, model: LoadedModel) -> str:
    """The category worth explaining: high risk whenever the alert fired, else the prediction."""
    return model.high_label if prediction.high_alert else prediction.category


def what_moved(values: dict[str, float], prediction: Prediction, model: LoadedModel, target: str) -> pd.DataFrame | None:
    """How each measurement moved the probability of `target`, compared with a typical record.

    For each measurement in turn, it is replaced by the training median and the record is
    re-scored. The drop in the probability of `target` is that measurement's effect: positive
    means the entered value pushed the record towards `target`. This describes how the model
    behaves; it says nothing about clinical cause.
    """
    typical = typical_values(model)
    if typical is None:
        return None
    variants = pd.DataFrame([{**values, feature: typical[feature]} for feature in model.features])
    swapped = _probabilities(variants, model)[target].to_numpy()
    base = prediction.probabilities[target]
    frame = pd.DataFrame(
        {
            "measurement": [LABELS[f] for f in model.features],
            "entered": [values[f] for f in model.features],
            "typical": [round(typical[f], 1) for f in model.features],
            "unit": [model.unit(f) for f in model.features],
            "effect": base - swapped,
        }
    )
    return frame.sort_values("effect", key=abs, ascending=True).reset_index(drop=True)
