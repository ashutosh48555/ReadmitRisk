import json
from pathlib import Path

import numpy as np
import pandas as pd

from readmitrisk.evaluation import (baselines, bootstrap_ci, calibration_stats, capture,
                                    paired_gain, per_100)

ROOT = Path(__file__).resolve().parents[1]


def toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    stays = rng.poisson(0.6, n)
    p = 1 / (1 + np.exp(-(-2.4 + 0.5 * stays + rng.normal(0, 0.3, n))))
    y = (rng.random(n) < p).astype(int)
    X = pd.DataFrame({"inpatient_stays_last_year": stays,
                      "emergency_visits_last_year": rng.poisson(0.2, n),
                      "discharge_to": np.where(rng.random(n) < 0.7, "Home", "Care facility")})
    groups = np.arange(n) // 2  # two stays per patient
    return X, y, p, groups


def test_capture_counts_flagged_readmissions():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.05])
    c = capture(y, p, cutoff=0.5)
    assert c["flagged_share"] == 0.5 and c["recall"] == 0.5 and c["precision"] == 0.5


def test_bootstrap_range_contains_the_point_estimate():
    X, y, p, groups = toy()
    ci = bootstrap_ci(y, p, groups, high_cut=np.quantile(p, 0.8), n_boot=200)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, p)
    assert ci["roc_auc"]["low"] < auc < ci["roc_auc"]["high"]
    assert ci["roc_auc"]["high"] - ci["roc_auc"]["low"] < 0.1


def test_random_list_catches_its_share_and_a_perfect_score_wins():
    X, y, p, _ = toy()
    b = baselines(X, y, y.astype(float), share=0.2)
    assert abs(b["random_list"]["recall"] - 0.2) < 0.01
    assert b["readmitrisk"]["recall"] >= b["most_prior_stays"]["recall"]


def test_paired_gain_is_zero_against_itself():
    X, y, p, groups = toy()
    g = paired_gain(y, p, p, groups, share=0.2, n_boot=100)
    assert g["gain"] == 0 and g["low"] <= 0 <= g["high"]


def test_calibrated_scores_have_slope_near_one():
    X, y, p, _ = toy(n=20000)
    cal = calibration_stats(y, p)
    assert 0.8 < cal["slope"] < 1.2
    assert cal["ece"] < 0.02


def test_per_100_adds_up():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    tiers = np.array(["High", "High", "Medium", "Medium", "Medium", "Low", "Low", "Low", "Low", "Low"])
    out = per_100(y, tiers)
    assert out["High"]["patients"] + out["Medium"]["patients"] + out["Low"]["patients"] == 100
    assert out["all_readmitted"] == 20


def test_saved_metrics_have_the_evidence():
    t = json.loads((ROOT / "models" / "metrics.json").read_text())["test"]
    ci = t["confidence_95"]["roc_auc"]
    assert ci["low"] < t["roc_auc"] < ci["high"]
    assert t["baselines"]["readmitrisk"]["recall"] > t["baselines"]["random_list"]["recall"]
    assert t["gain_vs"]["prior_visits_and_discharge"]["low"] > 0
    assert 0.9 < t["calibration_stats"]["slope"] < 1.1
