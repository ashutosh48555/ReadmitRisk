import pandas as pd
import pytest

from readmitrisk import ReadmitModel, care_actions


@pytest.fixture(scope="module")
def model():
    return ReadmitModel.load()


def test_risk_is_probability_and_explained(model, patient):
    pred = model.explain(pd.DataFrame([patient]))[0]
    assert 0 < pred.risk < 1
    assert pred.tier in {"Low", "Medium", "High"}
    assert 0 <= pred.percentile <= 100
    assert pred.reasons_up, "a high-history patient should have reasons that raise risk"
    assert all(r.impact > 0 for r in pred.reasons_up)
    assert all(r.impact < 0 for r in pred.reasons_down)


def test_more_prior_stays_means_more_risk(model, patient):
    low = dict(patient, inpatient_stays_last_year=0)
    high = dict(patient, inpatient_stays_last_year=6)
    risks = model.predict_proba(pd.DataFrame([low, high]))
    assert risks[1] > risks[0]


def test_tiers_follow_cutoffs(model):
    cut = model.tiers
    assert model.tier_for(cut["high_cutoff"] + 0.01) == "High"
    assert model.tier_for(cut["medium_cutoff"] - 0.01) == "Low"


def test_high_tier_gets_phone_call_first(model, patient):
    pred = model.explain(pd.DataFrame([dict(patient, inpatient_stays_last_year=8)]))[0]
    assert pred.tier == "High"
    assert care_actions(pred)[0].startswith("Phone the patient")


def test_reported_metrics_are_honest(model):
    test = model.metrics["test"]
    assert 0.6 < test["roc_auc"] < 0.75
    assert test["high_tier"]["lift"] > 1.5


def test_race_is_not_a_model_input(model):
    assert "race" not in model.meta["features"]
    assert "race" in model.metrics["test"]["fairness"], "race is still audited"
