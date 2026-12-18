"""Evidence that the test numbers are real: confidence ranges, baselines,
calibration checks and an analysis of the patients the model misses.

Everything here runs on the held-out test patients only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def _jitter(score, seed: int = 0):
    """Break ties at random (same draw every time) so a coarse rule with many equal
    scores is neither helped nor hurt by row order."""
    score = np.asarray(score, dtype=float)
    return score + np.random.default_rng(seed).random(len(score)) * 1e-6


def capture(y, p, top_share=None, cutoff=None) -> dict:
    """What happens if we flag the riskiest patients (by share or by risk cut-off)."""
    flag = p >= (np.quantile(p, 1 - top_share) if cutoff is None else cutoff)
    caught = int((flag & (y == 1)).sum())
    precision = caught / max(int(flag.sum()), 1)
    return {
        "flagged_share": float(flag.mean()),
        "recall": float(caught / max(int(y.sum()), 1)),
        "precision": float(precision),
        "lift": float(precision / y.mean()),
    }


# --------------------------------------------------------------------------- #
# Confidence ranges
# --------------------------------------------------------------------------- #
def bootstrap_ci(y, p, groups, high_cut, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% ranges by resampling *patients* (all of a patient's stays move together).

    A single test score could be lucky. Re-drawing the test set 1,000 times shows how
    much each number would move with a different sample of patients.
    """
    rng = np.random.default_rng(seed)
    patients, inverse = np.unique(groups, return_inverse=True)
    rows_of = pd.Series(np.arange(len(y))).groupby(inverse).apply(np.array).to_list()
    stats = {"roc_auc": [], "pr_auc": [], "high_tier_recall": [], "high_tier_lift": []}
    for _ in range(n_boot):
        pick = rng.integers(0, len(patients), len(patients))
        idx = np.concatenate([rows_of[i] for i in pick])
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max():
            continue
        stats["roc_auc"].append(roc_auc_score(yb, pb))
        stats["pr_auc"].append(average_precision_score(yb, pb))
        c = capture(yb, pb, cutoff=high_cut)
        stats["high_tier_recall"].append(c["recall"])
        stats["high_tier_lift"].append(c["lift"])
    return {k: {"low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5)),
                "n_boot": len(v)} for k, v in stats.items()}


# --------------------------------------------------------------------------- #
# Baselines: is the model better than what a nurse could do without it?
# --------------------------------------------------------------------------- #
def baselines(X: pd.DataFrame, y, p, share: float, baseline_lr_p=None) -> dict:
    """Compare ways of choosing the same number of patients to call.

    Every option flags the same share of patients, so the only question is which
    one puts more of the real readmissions on the list.
    """
    n_flag = int(round(share * len(y)))

    def top_k(score):
        flag = np.zeros(len(y), bool)
        flag[np.argsort(-_jitter(score), kind="stable")[:n_flag]] = True
        caught = int((flag & (y == 1)).sum())
        return {"recall": caught / int(y.sum()), "precision": caught / n_flag,
                "lift": (caught / n_flag) / y.mean()}

    out = {
        # a random list catches, on average, the same share of readmissions as patients it flags
        "random_list": {"recall": n_flag / len(y), "precision": float(y.mean()), "lift": 1.0},
        "most_prior_stays": top_k(X["inpatient_stays_last_year"]
                                  + 0.01 * X["emergency_visits_last_year"]),
        "prior_visits_and_discharge": top_k(
            X["inpatient_stays_last_year"] + 0.5 * X["emergency_visits_last_year"]
            + (X["discharge_to"] != "Home").astype(int)),
    }
    if baseline_lr_p is not None:
        out["logistic_regression"] = top_k(baseline_lr_p)
    out["readmitrisk"] = top_k(p)
    out["flagged_share"] = share
    return out


def rule_any_prior_stay(X: pd.DataFrame, y, p) -> dict:
    """The simplest rule: call everyone with a hospital stay in the past year.

    It flags its own share of patients; the model is compared at that same share.
    """
    flag = (X["inpatient_stays_last_year"] > 0).to_numpy()
    caught = int((flag & (y == 1)).sum())
    share = float(flag.mean())
    model = capture(y, p, top_share=share)
    return {"flagged_share": share,
            "rule_recall": caught / int(y.sum()),
            "rule_precision": caught / int(flag.sum()),
            "model_recall_same_share": model["recall"],
            "model_precision_same_share": model["precision"]}


# --------------------------------------------------------------------------- #
# Calibration: when the model says 20%, do about 20% come back?
# --------------------------------------------------------------------------- #
def calibration_stats(y, p) -> dict:
    """Calibration-in-the-large, slope, and expected calibration error (ECE).

    * mean predicted vs observed rate: is the overall level right?
    * slope: 1.0 is ideal; below 1 means risks are too extreme, above 1 too timid.
    * ECE: average gap between predicted and observed rate across 10 risk groups.
    """
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    fit = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    gaps = [abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean()
            for b in np.unique(bins)]
    return {"mean_predicted": float(p.mean()), "observed_rate": float(y.mean()),
            "slope": float(fit.coef_[0][0]), "intercept": float(fit.intercept_[0]),
            "ece": float(np.sum(gaps))}


# --------------------------------------------------------------------------- #
# Error analysis: who does the model miss?
# --------------------------------------------------------------------------- #
def error_analysis(X: pd.DataFrame, y, tiers) -> dict:
    """Compare readmitted patients the model caught (High) with those it missed (Low)."""
    readmit = y == 1
    groups = {"caught_high": readmit & (tiers == "High"),
              "missed_low": readmit & (tiers == "Low"),
              "all_readmitted": readmit}

    def profile(mask):
        d = X[mask]
        return {
            "patients": int(mask.sum()),
            "no_prior_stay": float((d["inpatient_stays_last_year"] == 0).mean()),
            "no_er_visit": float((d["emergency_visits_last_year"] == 0).mean()),
            "discharged_home": float(d["discharge_to"].isin(["Home"]).mean()),
            "median_days": float(d["days_in_hospital"].median()),
            "median_age": float(d["age"].median()),
            "main_diagnosis_top": d["primary_diagnosis"].value_counts(normalize=True)
                                   .head(3).round(3).to_dict(),
        }

    out = {k: profile(m) for k, m in groups.items()}
    out["share_of_readmissions_in_low_tier"] = float(groups["missed_low"].sum() / readmit.sum())
    # Of all first-time patients (no stay last year), how many come back?
    first = (X["inpatient_stays_last_year"] == 0).to_numpy()
    out["readmit_rate_no_prior_stay"] = float(y[first].mean())
    out["readmit_rate_with_prior_stay"] = float(y[~first].mean())
    return out


def per_100(y, tiers) -> dict:
    """The tiers in plain numbers: out of every 100 discharges."""
    total = len(y)
    out = {}
    for t in ("High", "Medium", "Low"):
        m = tiers == t
        out[t] = {"patients": 100 * m.sum() / total,
                  "readmitted": 100 * (m & (y == 1)).sum() / total}
    out["all_readmitted"] = 100 * y.sum() / total
    return {k: (round(v, 1) if isinstance(v, float) else
                {a: round(float(b), 1) for a, b in v.items()}) for k, v in out.items()}


def paired_gain(y, p, other, groups, share: float, n_boot: int = 1000, seed: int = 1) -> dict:
    """How many more readmissions the model catches than another list of the same size.

    Both lists are scored on the *same* bootstrap sample each time, so the range shows
    whether the gain is real or could be luck. If the range stays above zero, the model
    is genuinely better at that list size.
    """
    rng = np.random.default_rng(seed)
    p, other = _jitter(p), _jitter(other)  # same tie-break as baselines()
    patients, inverse = np.unique(groups, return_inverse=True)
    rows_of = pd.Series(np.arange(len(y))).groupby(inverse).apply(np.array).to_list()

    def recall_at(score, yy):
        k = int(round(share * len(yy)))
        top = np.argsort(-score, kind="stable")[:k]
        return yy[top].sum() / max(yy.sum(), 1)

    point = recall_at(p, y) - recall_at(other, y)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(patients), len(patients))])
        diffs.append(recall_at(p[idx], y[idx]) - recall_at(other[idx], y[idx]))
    return {"gain": float(point), "low": float(np.percentile(diffs, 2.5)),
            "high": float(np.percentile(diffs, 97.5)),
            "share_of_samples_better": float(np.mean(np.array(diffs) > 0))}
