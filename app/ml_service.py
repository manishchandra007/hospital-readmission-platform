"""Loads the saved model once and makes predictions with explanations."""
import json
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from ml.features import ALL_FEATURES, FEATURE_LABELS, NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "readmission_pipeline.joblib"
REPORT_PATH = ROOT / "models" / "model_report.json"
SUMMARY_PATH = ROOT / "models" / "dataset_summary.json"


@lru_cache
def load_model():
    return joblib.load(MODEL_PATH)


@lru_cache
def load_report() -> dict:
    return json.loads(REPORT_PATH.read_text())


@lru_cache
def load_summary() -> dict:
    return json.loads(SUMMARY_PATH.read_text())


def to_frame(inputs: dict) -> pd.DataFrame:
    """One row with all 17 model columns. Anything missing becomes None (null),
    and the Pipeline's imputers fill it in."""
    row = {}
    for col in ALL_FEATURES:
        value = inputs.get(col)
        if value == "":
            value = None
        if col in NUMERIC_FEATURES:
            row[col] = float(value) if value is not None else float("nan")
        else:
            row[col] = value if value is not None else float("nan")
    df = pd.DataFrame([row], columns=ALL_FEATURES)
    # categorical columns must be "object" so the imputer treats NaN as missing
    for col in ALL_FEATURES:
        if col not in NUMERIC_FEATURES:
            df[col] = df[col].astype(object)
    return df


def risk_level(probability: float) -> str:
    t = load_report()["risk_thresholds"]
    if probability < t["low_below"]:
        return "Low"
    if probability < t["high_from"]:
        return "Medium"
    return "High"


def explain(inputs: dict, base_prob: float) -> list:
    """Top 3 reasons, model-agnostic 'what-if' method:
    for each value the patient GAVE, replace it with a typical value and see how
    much the risk changes. The biggest changes are the biggest reasons."""
    baseline = load_report()["baseline_values"]
    given = [c for c in ALL_FEATURES if inputs.get(c) not in (None, "")]
    if not given:
        return []
    rows = []
    for col in given:
        changed = dict(inputs)
        changed[col] = baseline[col]
        rows.append(to_frame(changed))
    probs = load_model().predict_proba(pd.concat(rows, ignore_index=True))[:, 1]
    effects = []
    for col, p in zip(given, probs):
        impact = base_prob - float(p)  # > 0 means this value RAISES the risk
        if abs(impact) < 0.002:
            continue
        effects.append({
            "feature": col,
            "label": FEATURE_LABELS[col],
            "value": inputs[col],
            "typical": baseline[col],
            "impact": round(impact, 4),
            "direction": "raises risk" if impact > 0 else "lowers risk",
        })
    effects.sort(key=lambda e: -e["impact"])  # biggest risk-raisers first
    raising = [e for e in effects if e["impact"] > 0][:3]
    if len(raising) < 3:  # fill up with the strongest protective factors
        lowering = sorted([e for e in effects if e["impact"] <= 0], key=lambda e: e["impact"])
        raising += lowering[: 3 - len(raising)]
    return raising


def percentile(probability: float):
    """Share of test-set patients (0-100) whose score is LOWER than this one."""
    dist = load_report().get("score_distribution")
    if not dist:
        return None
    return bisect_left(dist["percentiles"], probability)  # 101 cut points -> 0..100


def predict(inputs: dict) -> dict:
    prob = float(load_model().predict_proba(to_frame(inputs))[:, 1][0])
    provided = sum(1 for c in ALL_FEATURES if inputs.get(c) not in (None, ""))
    return {
        "probability": round(prob, 4),
        "risk_level": risk_level(prob),
        "percentile": percentile(prob),
        "reasons": explain(inputs, prob),
        "fields_provided": provided,
        "fields_total": len(ALL_FEATURES),
    }
