"""
Train the hospital readmission model (steps 1-10 of the project brief).

Run from the project folder:
    python -m ml.train

It produces:
    models/readmission_pipeline.joblib    the saved sklearn Pipeline (imputer + encoder + model)
    models/model_report.json              metrics, model comparison, risk thresholds, explanation baselines
    models/dataset_summary.json           numbers used by the government dashboard
    data/hospital_stats.csv               per-hospital, per-diagnosis readmission counts
    data/diabetic_data_with_hospitals.csv.gz   the cleaned dataset with fictional hospital + district on every row
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ml.features import (ALL_FEATURES, CATEGORICAL_FEATURES, DIAG_GROUPS, FICTIONAL_HOSPITALS,
                         NUMERIC_FEATURES, icd9_to_group)

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "diabetic_data.csv"
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42

# Discharge codes meaning the patient died or went to hospice -> cannot be readmitted
DEATH_OR_HOSPICE = {11, 13, 14, 19, 20, 21}


# ---------------------------------------------------------------------------
# Step 2 + 3: Data collection and preprocessing
# ---------------------------------------------------------------------------
def load_raw(path=DATA_FILE) -> pd.DataFrame:
    # The dataset uses "?" for missing values. keep_default_na=False stops pandas
    # from turning the real category "None" (= test not done) into a missing value.
    return pd.read_csv(path, na_values=["?"], keep_default_na=False, low_memory=False)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Columns that are mostly empty (weight ~97% missing, payer_code ~40%)
    df = df.drop(columns=["weight", "payer_code"])
    # Remove encounters that ended in death or hospice
    df = df[~df["discharge_disposition_id"].isin(DEATH_OR_HOSPICE)]
    # 3 rows have gender "Unknown/Invalid"
    df = df[df["gender"].isin(["Male", "Female"])]

    # "[70-80)" -> 75
    df["age"] = df["age"].str.extract(r"\[(\d+)-").astype(float)[0] + 5

    df["admission_type"] = df["admission_type_id"].map(
        {1: "Emergency", 2: "Urgent", 3: "Elective"}).fillna("Other")
    df["diag_group"] = df["diag_1"].apply(icd9_to_group)
    df["a1c_result"] = df["A1Cresult"].replace({"None": "Not tested", "": "Not tested"})
    df["max_glu_serum"] = df["max_glu_serum"].replace({"None": "Not tested", "": "Not tested"})
    df = df.rename(columns={"diabetesMed": "diabetes_med", "change": "med_change"})

    # Target: readmitted within 30 days (1) or not (0)
    df["readmitted_30"] = (df["readmitted"] == "<30").astype(int)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Our own idea: attach a FICTIONAL Telangana hospital + district to every row
# ---------------------------------------------------------------------------
def assign_hospitals(df: pd.DataFrame) -> pd.DataFrame:
    """Each patient (patient_nbr) is assigned to one fictional hospital.
    A hospital is more likely to get patients from its focus diagnosis groups,
    so every hospital ends up with a different case mix."""
    rng = np.random.default_rng(RANDOM_STATE)
    first_diag = df.groupby("patient_nbr")["diag_group"].first()
    names = [h["name"] for h in FICTIONAL_HOSPITALS]
    probs_by_group = {}
    for group in DIAG_GROUPS:
        w = np.array([h["weight"] * (3.0 if group in h["focus"] else 1.0) for h in FICTIONAL_HOSPITALS])
        probs_by_group[group] = w / w.sum()
    chosen = {pid: names[rng.choice(len(names), p=probs_by_group[g])] for pid, g in first_diag.items()}
    district = {h["name"]: h["district"] for h in FICTIONAL_HOSPITALS}
    df = df.copy()
    df["hospital_name"] = df["patient_nbr"].map(chosen)
    df["hospital_district"] = df["hospital_name"].map(district)
    return df


# ---------------------------------------------------------------------------
# Step 6: Model selection - one Pipeline per algorithm
# ---------------------------------------------------------------------------
def make_pipeline(model) -> Pipeline:
    """Imputers fill in anything the patient leaves blank, so the model
    can ALWAYS make a prediction - even from an empty form."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])


def candidate_models():
    # class_weight="balanced": only ~11% of patients are readmitted <30 days,
    # so we tell the model that missing a readmission is more costly.
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                                class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=20,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=RANDOM_STATE),
    }


PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "Decision Tree": {"model__max_depth": [4, 6, 8, 10], "model__min_samples_leaf": [20, 50, 100]},
    "Random Forest": {"model__n_estimators": [150, 250], "model__max_depth": [8, 12],
                      "model__min_samples_leaf": [20, 50]},
}


def split_by_patient(df: pd.DataFrame):
    """80/20 split where the SAME patient never appears in both train and test
    (otherwise the model could 'remember' a patient and look better than it is)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df, groups=df["patient_nbr"]))
    return df.iloc[train_idx], df.iloc[test_idx]


def evaluate(y_true, prob, threshold=0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def subgroup_metrics(test: pd.DataFrame, prob: np.ndarray, column: str) -> list:
    """Fairness check: does the model work equally well for each group?"""
    rows = []
    for value, part in test.assign(_p=prob).groupby(column):
        if part["readmitted_30"].nunique() < 2 or len(part) < 100:
            continue
        m = evaluate(part["readmitted_30"].values, part["_p"].values)
        rows.append({"group": str(value), "n": int(len(part)), "roc_auc": m["roc_auc"],
                     "recall": m["recall"], "f1": m["f1"],
                     "actual_rate": round(float(part["readmitted_30"].mean()), 4)})
    return rows


def compare_models(train: pd.DataFrame) -> dict:
    """Step 6: 3-fold cross-validation (grouped by patient) for each algorithm."""
    X, y, groups = train[ALL_FEATURES], train["readmitted_30"], train["patient_nbr"]
    results = {}
    for name, model in candidate_models().items():
        start = time.time()
        scores = cross_val_score(make_pipeline(model), X, y, groups=groups,
                                 cv=GroupKFold(n_splits=3), scoring="roc_auc", n_jobs=1)
        results[name] = {"cv_roc_auc_mean": round(float(scores.mean()), 4),
                         "cv_roc_auc_std": round(float(scores.std()), 4),
                         "seconds": round(time.time() - start, 1)}
        print(f"  {name:20s} CV ROC-AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")
    return results


def tune(train: pd.DataFrame, best_name: str):
    """Step 9: GridSearchCV on the best algorithm."""
    X, y, groups = train[ALL_FEATURES], train["readmitted_30"], train["patient_nbr"]
    search = GridSearchCV(make_pipeline(candidate_models()[best_name]), PARAM_GRIDS[best_name],
                          scoring="roc_auc", cv=GroupKFold(n_splits=3), n_jobs=1)
    search.fit(X, y, groups=groups)
    print(f"  Best params: {search.best_params_}  CV ROC-AUC = {search.best_score_:.4f}")
    return search


def score_distribution(test_prob: np.ndarray) -> dict:
    """How model scores are spread over the test patients.
    Used to show a patient where their score sits ("higher than 95 of 100 patients")."""
    edges = np.round(np.arange(0, 1.0001, 0.05), 2)
    counts, _ = np.histogram(test_prob, bins=edges)
    return {"bin_edges": [float(e) for e in edges],
            "share": [round(float(c) / len(test_prob), 4) for c in counts],
            "percentiles": [round(float(q), 4) for q in np.quantile(test_prob, np.linspace(0, 1, 101))]}


def dataset_summary(df: pd.DataFrame) -> dict:
    """Pre-computed numbers for the government dashboard charts."""
    def rate_table(series):
        g = df.groupby(series, observed=True)["readmitted_30"].agg(["count", "mean"])
        return [{"group": str(k), "patients": int(v["count"]), "rate": round(float(v["mean"]), 4)}
                for k, v in g.iterrows()]
    age_band = pd.cut(df["age"], bins=[0, 30, 50, 70, 120], labels=["<30", "30-50", "50-70", "70+"])
    return {
        "total_encounters": int(len(df)),
        "unique_patients": int(df["patient_nbr"].nunique()),
        "overall_rate": round(float(df["readmitted_30"].mean()), 4),
        "by_age": rate_table(age_band),
        "by_gender": rate_table(df["gender"]),
        "by_race": rate_table(df["race"].fillna("Unknown")),
        "by_diag_group": rate_table(df["diag_group"]),
        "by_hospital": rate_table(df["hospital_name"]),
        "by_district": rate_table(df["hospital_district"]),
    }


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    print("1-3. Loading and cleaning data ...")
    raw = load_raw()
    df = assign_hospitals(clean(raw))
    print(f"  raw rows = {len(raw):,}, after cleaning = {len(df):,}, "
          f"readmitted <30 days = {df['readmitted_30'].mean():.1%}")

    keep = ["encounter_id", "patient_nbr", "race"] + ALL_FEATURES + [
        "readmitted", "readmitted_30", "hospital_name", "hospital_district"]
    df[keep].to_csv(ROOT / "data" / "diabetic_data_with_hospitals.csv.gz", index=False)

    stats = (df.groupby(["hospital_name", "hospital_district", "diag_group"])["readmitted_30"]
             .agg(patients="count", readmitted="sum").reset_index())
    stats.to_csv(ROOT / "data" / "hospital_stats.csv", index=False)

    print("5. Splitting by patient (80/20) ...")
    train, test = split_by_patient(df)
    print(f"  train = {len(train):,} rows, test = {len(test):,} rows, "
          f"shared patients = {len(set(train.patient_nbr) & set(test.patient_nbr))}")

    print("6. Comparing models with 3-fold grouped cross-validation ...")
    comparison = compare_models(train)
    best_name = max(comparison, key=lambda k: comparison[k]["cv_roc_auc_mean"])
    print(f"  -> best algorithm: {best_name}")

    print("7+9. Tuning the best model with GridSearchCV ...")
    search = tune(train, best_name)
    pipeline = search.best_estimator_

    print("8. Evaluating on the held-out test set ...")
    test_prob = pipeline.predict_proba(test[ALL_FEATURES])[:, 1]
    test_metrics = evaluate(test["readmitted_30"].values, test_prob)
    print("  ", {k: v for k, v in test_metrics.items() if k != "confusion_matrix"})

    # Every model on the same test set, for the comparison table in the report
    test_comparison = {}
    for name, model in candidate_models().items():
        p = make_pipeline(model).fit(train[ALL_FEATURES], train["readmitted_30"])
        test_comparison[name] = evaluate(test["readmitted_30"].values,
                                         p.predict_proba(test[ALL_FEATURES])[:, 1])

    # Risk levels: bottom third of test patients = Low, middle = Medium, top = High
    low_cut, high_cut = np.quantile(test_prob, [1 / 3, 2 / 3])
    level = np.where(test_prob < low_cut, "Low", np.where(test_prob < high_cut, "Medium", "High"))
    level_rates = {lvl: round(float(test["readmitted_30"].values[level == lvl].mean()), 4)
                   for lvl in ["Low", "Medium", "High"]}
    print(f"  Actual readmission rate per risk level: {level_rates}")

    test_sub = test.assign(race=test["race"].fillna("Unknown"),
                           age_band=pd.cut(test["age"], bins=[0, 30, 50, 70, 120],
                                           labels=["<30", "30-50", "50-70", "70+"]).astype(str))
    # Typical values used to explain a prediction ("what if this value were typical?")
    baseline = {c: float(train[c].median()) for c in NUMERIC_FEATURES}
    baseline.update({c: str(train[c].mode()[0]) for c in CATEGORICAL_FEATURES})

    report = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "UCI Diabetes 130-US Hospitals 1999-2008 (id 296), CC BY 4.0",
        "rows_after_cleaning": int(len(df)),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "positive_rate": round(float(df["readmitted_30"].mean()), 4),
        "features": ALL_FEATURES,
        "cv_comparison": comparison,
        "test_comparison": test_comparison,
        "best_model": best_name,
        "best_params": {k: (v if isinstance(v, (int, float, str)) else str(v))
                        for k, v in search.best_params_.items()},
        "best_cv_roc_auc": round(float(search.best_score_), 4),
        "test_metrics": test_metrics,
        "risk_thresholds": {"low_below": round(float(low_cut), 4), "high_from": round(float(high_cut), 4)},
        "risk_level_actual_rates": level_rates,
        "score_distribution": score_distribution(test_prob),
        "subgroups": {"gender": subgroup_metrics(test_sub, test_prob, "gender"),
                      "age_band": subgroup_metrics(test_sub, test_prob, "age_band"),
                      "race": subgroup_metrics(test_sub, test_prob, "race")},
        "baseline_values": baseline,
    }

    print("10. Saving model and reports ...")
    joblib.dump(pipeline, MODELS_DIR / "readmission_pipeline.joblib", compress=3)
    (MODELS_DIR / "model_report.json").write_text(json.dumps(report, indent=2))
    (MODELS_DIR / "dataset_summary.json").write_text(json.dumps(dataset_summary(df), indent=2))
    print("Done.")
    return report


if __name__ == "__main__":
    main()
