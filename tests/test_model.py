"""Tests for the ML model on its own (no web server)."""
from app import ml_service
from ml.features import TELANGANA_DISTRICTS, icd9_to_group


def test_predicts_with_no_inputs_at_all():
    r = ml_service.predict({})
    assert 0 <= r["probability"] <= 1
    assert r["risk_level"] in ("Low", "Medium", "High")
    assert r["fields_provided"] == 0


def test_predicts_with_partial_inputs():
    r = ml_service.predict({"number_inpatient": 2, "diag_group": "Diabetes"})
    assert r["fields_provided"] == 2
    assert 0 <= r["probability"] <= 1


def test_more_past_admissions_means_higher_risk():
    low = ml_service.predict({"number_inpatient": 0})["probability"]
    high = ml_service.predict({"number_inpatient": 6, "number_emergency": 3})["probability"]
    assert high > low


def test_explanation_gives_at_most_three_reasons():
    r = ml_service.predict({"number_inpatient": 5, "number_emergency": 2, "insulin": "Up",
                            "time_in_hospital": 9, "diag_group": "Circulatory"})
    assert 1 <= len(r["reasons"]) <= 3
    assert r["reasons"][0]["label"] == "Past inpatient admissions in the past year"


def test_icd9_grouping():
    assert icd9_to_group("428") == "Circulatory"
    assert icd9_to_group("250.83") == "Diabetes"
    assert icd9_to_group("V57") == "Other"
    assert icd9_to_group(None) == "Other"


def test_33_telangana_districts():
    assert len(TELANGANA_DISTRICTS) == 33
    assert "Hyderabad" in TELANGANA_DISTRICTS


def test_model_report_has_metrics():
    rep = ml_service.load_report()
    assert set(rep["cv_comparison"]) == {"Logistic Regression", "Decision Tree", "Random Forest"}
    assert rep["test_metrics"]["roc_auc"] > 0.6
