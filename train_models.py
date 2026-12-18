"""MAMA-SAFE Kenya: train and compare the models, and show why Random Forest was chosen.

A short, readable version of notebook 03 (MAMA_SAFE_Kenya_Error_Analysis_and_Tuning.ipynb)
for running live. It uses the same data cleaning, the same split, the same repeated
cross-validation and the same selection rule, so its numbers match the notebook.

Run it from the repository folder:

    python train_models.py            # quick: compares the settings tuned in notebook 03 (under a minute)
    python train_models.py --search   # slow: re-runs the full hyperparameter search live (about 3 minutes)

It does not overwrite the app's model. Notebook 03 is what saves
Outputs/mama_safe_tuned_pipeline.joblib.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, make_scorer,
                             recall_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
RAW_FILE = HERE / "Raw_data" / "Maternal Health Risk Data Set.csv"
CONFIG_FILE = HERE / "Outputs" / "mama_safe_model_config.json"

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET = "RiskLevel"
CLASS_ORDER = ["low risk", "mid risk", "high risk"]
HIGH = "high risk"

# Values outside these ranges are treated as entry errors and set to missing (not clinical thresholds).
HARD_LIMITS = {"Age": (10, 70), "SystolicBP": (60, 250), "DiastolicBP": (30, 150),
               "BS": (1.0, 40.0), "BodyTemp": (90.0, 110.0), "HeartRate": (30, 220)}

# A tuned model must be within this much macro-F1 of the best; among those, the highest high-risk recall wins.
SELECT_TOLERANCE = 0.01


def step(n, title):
    print(f"\n{'=' * 72}\nSTEP {n}. {title}\n{'=' * 72}")


def load_and_clean():
    step(1, "Load the raw data")
    df = pd.read_csv(RAW_FILE, encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.replace("﻿", "", regex=False).str.strip()
    df = df[FEATURES + [TARGET]].copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET] = df[TARGET].astype("string").str.strip().str.lower()
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    print(f"Raw records: {len(df):,}")
    print(df[TARGET].value_counts().reindex(CLASS_ORDER).to_string())

    step(2, "Plausibility checks: impossible values become missing")
    for col, (lo, hi) in HARD_LIMITS.items():
        bad = df[col].notna() & ~df[col].between(lo, hi)
        for v in df.loc[bad, col]:
            print(f"  {col} = {v} is outside {lo}-{hi}: set to missing")
        df.loc[bad, col] = np.nan

    step(3, "Remove exact duplicates")
    dedup = df.drop_duplicates().reset_index(drop=True)
    print(f"{len(df):,} -> {len(dedup)} unique records "
          f"({len(df) - len(dedup)} exact copies removed, so one record cannot sit in both training and test sets)")

    step(4, "Conflicting labels: same six measurements, different risk label")
    key = dedup[FEATURES].astype("string").fillna("NA").agg("|".join, axis=1)
    n_labels = dedup.groupby(key)[TARGET].transform("nunique")
    conflict_sets = key[n_labels > 1].nunique()
    print(f"{conflict_sets} conflicting sets covering {(n_labels > 1).sum()} records")
    print("Decision: keep the HIGHER label (safety first: missing a high-risk mother costs more than a false alarm)")
    rank = dedup[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)})
    data = dedup.loc[sorted(rank.groupby(key).idxmax())].reset_index(drop=True)
    print(f"Records used for modelling: {len(data)}")
    print(data[TARGET].value_counts().reindex(CLASS_ORDER).to_string())
    return data


def make_pipeline(model):
    # Fill gaps with the training median, scale (needed by Logistic Regression), then the model.
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()),
                     ("model", model)])


def candidates(search):
    """The models compared. Quick mode uses the settings notebook 03's search chose."""
    if search:
        rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
        kw = dict(scoring=SCORING, refit="macro_f1", cv=rcv, n_jobs=-1)
        return {
            "Logistic Regression": GridSearchCV(
                make_pipeline(LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
                {"model__C": [0.01, 0.1, 1, 10, 100], "model__class_weight": [None, "balanced"]}, **kw),
            "Decision Tree": GridSearchCV(
                make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
                {"model__max_depth": [2, 3, 4, 5, 6, 8, None], "model__min_samples_leaf": [1, 2, 5, 10, 20],
                 "model__criterion": ["gini", "entropy"], "model__class_weight": [None, "balanced"]}, **kw),
            "Random Forest": RandomizedSearchCV(
                make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
                {"model__n_estimators": [200, 400], "model__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
                 "model__min_samples_leaf": [1, 2, 3, 5, 8, 12], "model__max_features": ["sqrt", 0.5, 0.8, None],
                 "model__class_weight": [None, "balanced", "balanced_subsample"]},
                n_iter=40, random_state=RANDOM_STATE, **kw),
        }
    return {
        "Logistic Regression": make_pipeline(LogisticRegression(
            C=0.01, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)),
        "Decision Tree": make_pipeline(DecisionTreeClassifier(
            criterion="entropy", max_depth=4, min_samples_leaf=2, random_state=RANDOM_STATE)),
        "Random Forest": make_pipeline(RandomForestClassifier(
            n_estimators=400, max_depth=6, min_samples_leaf=8, max_features="sqrt",
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=1)),
    }


high_recall = make_scorer(recall_score, labels=[HIGH], average="macro", zero_division=0)
SCORING = {"macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy",
           "high_risk_recall": high_recall, "accuracy": "accuracy"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", action="store_true",
                        help="re-run the full hyperparameter search from notebook 03 (about 3 minutes)")
    args = parser.parse_args()
    start = time.time()

    data = load_and_clean()

    step(5, "Split: 80% training, 20% test (stratified, fixed seed)")
    X, y = data[FEATURES], data[TARGET].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    print(f"Training: {len(X_train)} records | Test: {len(X_test)} records (locked away until step 8)")

    step(6, "Train and compare models with repeated cross-validation (training data only)")
    print("5-fold cross-validation repeated 3 times = 15 fits per model. Main metric: macro-F1")
    print("(treats low, mid and high risk equally). Safety metric: high-risk recall.")
    if args.search:
        print("Mode: FULL SEARCH (as in notebook 03). This takes about 3 minutes.")
    else:
        print("Mode: QUICK, using the settings notebook 03's search chose. Add --search to redo the search live.")
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)

    rows, fitted = [], {}
    references = {
        "Dummy baseline (always 'low risk')": make_pipeline(DummyClassifier(strategy="most_frequent")),
        "Random Forest, round-one settings": make_pipeline(RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
    }
    for name, est in {**candidates(args.search), **references}.items():
        t = time.time()
        print(f"  training {name} ...", end="", flush=True)
        if isinstance(est, (GridSearchCV, RandomizedSearchCV)):
            est.fit(X_train, y_train)
            res, b = est.cv_results_, est.best_index_
            scores = {m: res[f"mean_test_{m}"][b] for m in SCORING}
            sd = res["std_test_macro_f1"][b]
            fitted[name] = est.best_estimator_
            params = {k.replace("model__", ""): v for k, v in est.best_params_.items()}
        else:
            s = cross_validate(est, X_train, y_train, cv=rcv, scoring=SCORING, n_jobs=-1)
            scores = {m: s[f"test_{m}"].mean() for m in SCORING}
            sd = s["test_macro_f1"].std()
            fitted[name] = est
            params = None
        print(f" done in {time.time() - t:.0f}s")
        rows.append({"model": name, "macro_F1": scores["macro_f1"], "+/-": sd,
                     "high_risk_recall": scores["high_risk_recall"],
                     "balanced_acc": scores["balanced_accuracy"], "accuracy": scores["accuracy"],
                     "tuned": name in ("Logistic Regression", "Decision Tree", "Random Forest"),
                     "params": params})

    table = pd.DataFrame(rows).sort_values("macro_F1", ascending=False).reset_index(drop=True)
    print()
    print(table.drop(columns=["tuned", "params"]).round(3).to_string(index=False))

    step(7, "Choose the model")
    tuned = table[table["tuned"]]
    best = tuned["macro_F1"].max()
    close = tuned[tuned["macro_F1"] >= best - SELECT_TOLERANCE]
    winner = close.sort_values(["high_risk_recall", "macro_F1"], ascending=False).iloc[0]
    print(f"Rule: among tuned models within {SELECT_TOLERANCE} macro-F1 of the best ({best:.3f}),")
    print("      pick the one with the highest high-risk recall.")
    print(f"Within the tolerance: {', '.join(close['model'])}")
    print(f"CHOSEN: {winner['model']}  (macro-F1 {winner['macro_F1']:.3f} +/- {winner['+/-']:.3f}, "
          f"high-risk recall {winner['high_risk_recall']:.3f})")
    if winner["params"]:
        print(f"Settings: {winner['params']}")
    dummy = table.loc[table["model"].str.startswith("Dummy"), "macro_F1"].iloc[0]
    print(f"For scale: the dummy baseline scores {dummy:.3f}; Logistic Regression does worst of the real models "
          "because risk does not rise in a straight line with the measurements.")

    step(8, "Final check on the untouched test set (used once)")
    model = fitted[winner["model"]]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    p_high = model.predict_proba(X_test)[:, list(model.classes_).index(HIGH)]
    threshold = 0.32
    if CONFIG_FILE.exists():
        threshold = json.loads(CONFIG_FILE.read_text(encoding="utf-8")).get("alert_threshold", threshold)
    truth_high = (y_test == HIGH).to_numpy()
    alert = (y_pred == HIGH) | (p_high >= threshold)
    print(f"Macro-F1  {f1_score(y_test, y_pred, average='macro'):.3f}   (cross-validation said {winner['macro_F1']:.3f})")
    print(f"Accuracy  {accuracy_score(y_test, y_pred):.3f}")
    print(f"High-risk recall: {recall_score(truth_high, y_pred == HIGH):.3f} plain, "
          f"{recall_score(truth_high, alert):.3f} with the alert rule (P(high) >= {threshold:.2f})")
    cm = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=CLASS_ORDER),
                      index=[f"true {c}" for c in CLASS_ORDER], columns=[f"pred {c}" for c in CLASS_ORDER])
    print("\nConfusion matrix (rows = true label):")
    print(cm.to_string())
    print("\nThe test score is lower than cross-validation mostly because this 84-record split is unlucky:")
    print("over 100 random splits the typical test macro-F1 is about 0.66 +/- 0.05 (notebook 03, section 11b).")
    print(f"\nFinished in {time.time() - start:.0f}s. The app's saved model comes from notebook 03.")


if __name__ == "__main__":
    main()
