"""Train and evaluate the ReadmitRisk model.

What this script does, in order:

1. Loads the UCI Diabetes 130-US hospitals data and drops stays that ended in
   death or hospice (they cannot be readmitted).
2. Holds out 20% of *patients* (not rows) as a final test set, so nobody in
   the test set was seen during training.
3. Runs 5-fold GroupKFold on the remaining patients for a logistic-regression
   baseline and the gradient-boosting model.
4. Picks the risk tiers from the cross-validation predictions only:
   High = top 20% of risk, Medium = next 30%, Low = bottom 50%.
5. Trains the final model, scores the untouched test patients and writes
   models/readmitrisk_model.joblib, models/metrics.json and charts in reports/.

Run:  python train.py
"""

from __future__ import annotations

import json
import platform
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from readmitrisk.features import (AUDIT_FIELDS, BOOL_FEATURES, CATEGORICAL_FEATURES,
                                  NUMERIC_FEATURES, PATIENT_FIELDS, TARGET,
                                  load_training_table, validate_patients)
from readmitrisk.evaluation import (baselines, bootstrap_ci, calibration_stats,
                                   capture, error_analysis, paired_gain,
                                   per_100, rule_any_prior_stay)
from readmitrisk.model import ReadmitModel, build_pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "diabetic_data.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42


def baseline_pipeline() -> Pipeline:
    cats = list(CATEGORICAL_FEATURES)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
        ("num", StandardScaler(), NUMERIC_FEATURES + BOOL_FEATURES),
    ])
    return Pipeline([("prep", pre), ("model", LogisticRegression(max_iter=2000))])


def summary(y, p) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "prevalence": float(y.mean()),
        "top_10pct": capture(y, p, 0.10),
        "top_20pct": capture(y, p, 0.20),
        "top_30pct": capture(y, p, 0.30),
    }


def main():
    table = load_training_table(DATA)
    X = validate_patients(table)
    y = table[TARGET].to_numpy()
    groups = table["patient_nbr"].to_numpy()
    print(f"{len(X):,} stays, {len(set(groups)):,} patients, {y.mean():.1%} readmitted <30 days")

    dev, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, groups))
    Xd, yd, gd = X.iloc[dev], y[dev], groups[dev]
    Xt, yt = X.iloc[test], y[test]
    assert not set(gd) & set(groups[test]), "patient leak between dev and test"

    cv = {"logistic_regression": [], "xgboost": []}
    oof = np.zeros(len(Xd))
    for k, (a, b) in enumerate(GroupKFold(5).split(Xd, yd, gd)):
        for name, make in [("logistic_regression", baseline_pipeline), ("xgboost", build_pipeline)]:
            m = make().fit(Xd.iloc[a], yd[a])
            p = m.predict_proba(Xd.iloc[b])[:, 1]
            cv[name].append({"roc_auc": roc_auc_score(yd[b], p),
                             "pr_auc": average_precision_score(yd[b], p)})
            if name == "xgboost":
                oof[b] = p
        print(f"fold {k + 1}: " + "  ".join(f"{n} AUC {v[-1]['roc_auc']:.3f}" for n, v in cv.items()))

    cv_summary = {
        name: {m: {"mean": float(np.mean([f[m] for f in folds])),
                   "std": float(np.std([f[m] for f in folds]))} for m in ("roc_auc", "pr_auc")}
        for name, folds in cv.items()
    }

    high_cut, med_cut = np.quantile(oof, 0.80), np.quantile(oof, 0.50)
    tier_of = lambda p: np.where(p >= high_cut, "High", np.where(p >= med_cut, "Medium", "Low"))
    oof_tiers = tier_of(oof)
    tiers = {
        "high_cutoff": float(high_cut),
        "medium_cutoff": float(med_cut),
        "observed_rate": {t: float(yd[oof_tiers == t].mean()) for t in ("High", "Medium", "Low")},
        # risk at every percentile of cross-validated predictions, to say
        # "riskier than N% of discharged patients"
        "percentiles": [float(v) for v in np.quantile(oof, np.linspace(0, 1, 101))],
    }

    final = build_pipeline().fit(Xd, yd)
    pt = final.predict_proba(Xt)[:, 1]
    test_tiers = tier_of(pt)
    test_metrics = summary(yt, pt)
    test_metrics["high_tier"] = capture(yt, pt, cutoff=high_cut)
    test_metrics["tier_readmit_rate"] = {t: float(yt[test_tiers == t].mean()) for t in ("High", "Medium", "Low")}
    bins = pd.qcut(pt, 10, labels=False, duplicates="drop")
    test_metrics["calibration"] = [
        {"predicted": float(pt[bins == b].mean()), "observed": float(yt[bins == b].mean())}
        for b in sorted(set(bins))
    ]
    baseline = baseline_pipeline().fit(Xd, yd)
    p_lr = baseline.predict_proba(Xt)[:, 1]
    test_metrics["logistic_regression_roc_auc"] = float(roc_auc_score(yt, p_lr))

    # Why the test number can be trusted (see docs/EVALUATION.md)
    gt = groups[test]
    print("Bootstrapping 95% ranges over test patients...")
    test_metrics["confidence_95"] = bootstrap_ci(yt, pt, gt, high_cut)
    test_metrics["baselines"] = baselines(Xt.reset_index(drop=True), yt, pt,
                                          share=float((pt >= high_cut).mean()), baseline_lr_p=p_lr)
    xt = Xt.reset_index(drop=True)
    best_rule = (xt["inpatient_stays_last_year"] + 0.5 * xt["emergency_visits_last_year"]
                 + (xt["discharge_to"] != "Home").astype(int)).to_numpy()
    share = float((pt >= high_cut).mean())
    test_metrics["gain_vs"] = {
        "prior_visits_and_discharge": paired_gain(yt, pt, best_rule, gt, share),
        "logistic_regression": paired_gain(yt, pt, p_lr, gt, share),
    }
    test_metrics["rule_any_prior_stay"] = rule_any_prior_stay(Xt.reset_index(drop=True), yt, pt)
    test_metrics["calibration_stats"] = calibration_stats(yt, pt)
    test_metrics["error_analysis"] = error_analysis(Xt.reset_index(drop=True), yt, test_tiers)
    test_metrics["per_100_discharges"] = per_100(yt, test_tiers)

    # Fairness audit: does the model work as well for every group?
    audit = table.iloc[test].reset_index(drop=True)
    fairness = {}
    for col in AUDIT_FIELDS:
        fairness[col] = {}
        for group in sorted(audit[col].unique()):
            mask = (audit[col] == group).to_numpy()
            if mask.sum() < 200 or yt[mask].sum() < 20:
                continue
            fairness[col][group] = {
                "stays": int(mask.sum()),
                "readmit_rate": float(yt[mask].mean()),
                "roc_auc": float(roc_auc_score(yt[mask], pt[mask])),
                "flagged_high": float((test_tiers[mask] == "High").mean()),
                "high_tier_recall": capture(yt[mask], pt[mask], cutoff=high_cut)["recall"],
            }
    test_metrics["fairness"] = fairness

    metrics = {
        "data": {"stays": int(len(X)), "patients": int(len(set(groups))),
                 "test_stays": int(len(Xt)), "test_patients": int(len(set(groups[test]))),
                 "test_readmissions": int(yt.sum())},
        "cross_validation": cv_summary,
        "test": test_metrics,
        "tiers": tiers,
    }
    meta = {"trained_on": date.today().isoformat(), "python": platform.python_version(),
            "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__,
            "features": PATIENT_FIELDS}

    MODELS.mkdir(exist_ok=True)
    bundle = {"pipeline": final, "tiers": tiers, "metrics": metrics, "meta": meta}
    joblib.dump(bundle, MODELS / "readmitrisk_model.joblib", compress=3)
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    t = test_metrics
    print(f"\nCV  XGBoost AUC {cv_summary['xgboost']['roc_auc']['mean']:.3f} "
          f"± {cv_summary['xgboost']['roc_auc']['std']:.3f} | "
          f"LogReg {cv_summary['logistic_regression']['roc_auc']['mean']:.3f}")
    print(f"TEST AUC {t['roc_auc']:.3f}  PR-AUC {t['pr_auc']:.3f}  Brier {t['brier']:.4f}")
    print(f"High tier: flags {t['high_tier']['flagged_share']:.1%}, catches "
          f"{t['high_tier']['recall']:.1%} of readmissions, lift {t['high_tier']['lift']:.2f}x")
    print("Tier readmit rates:", {k: f"{v:.1%}" for k, v in t["tier_readmit_rate"].items()})
    ci = t["confidence_95"]
    print(f"95% ranges: AUC {ci['roc_auc']['low']:.3f}-{ci['roc_auc']['high']:.3f}, "
          f"High-tier catch {ci['high_tier_recall']['low']:.1%}-{ci['high_tier_recall']['high']:.1%}")
    b = t["baselines"]
    print("Same-size call lists, readmissions caught: " + ", ".join(
        f"{k} {v['recall']:.1%}" for k, v in b.items() if isinstance(v, dict)))
    cs = t["calibration_stats"]
    print(f"Calibration: predicted {cs['mean_predicted']:.3f} vs observed {cs['observed_rate']:.3f}, "
          f"slope {cs['slope']:.2f}, ECE {cs['ece']:.4f}")

    make_charts(yt, pt, final, Xt, high_cut)
    write_sample(test)


def make_charts(y, p, pipeline, X, high_cut):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_curve, roc_curve
    except ImportError:
        print("matplotlib not installed; skipping charts")
        return
    REPORTS.mkdir(exist_ok=True)
    ink, accent, muted = "#1f2933", "#0f766e", "#9aa5b1"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": ink,
                         "ytick.color": ink})

    fig, ax = plt.subplots(figsize=(5, 4))
    order = np.argsort(-p)
    caught = np.cumsum(y[order]) / y.sum()
    share = np.arange(1, len(p) + 1) / len(p)
    ax.plot(share * 100, caught * 100, color=accent, lw=2, label="ReadmitRisk")
    ax.plot([0, 100], [0, 100], color=muted, ls="--", lw=1, label="Random list")
    high = p >= high_cut
    hx, hy = high.mean() * 100, (y[high].sum() / y.sum()) * 100
    ax.scatter([hx], [hy], color=accent, zorder=3)
    ax.annotate(f"High tier: {hx:.0f}% of patients,\n{hy:.0f}% of readmissions", (hx, hy),
                xytext=(hx + 8, hy - 16), color=ink)
    ax.set_xlabel("% of discharged patients flagged (highest risk first)")
    ax.set_ylabel("% of 30-day readmissions caught")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(REPORTS / "capture_curve.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(fpr, tpr, color=accent, lw=2)
    axes[0].plot([0, 1], [0, 1], color=muted, ls="--", lw=1)
    axes[0].set_title(f"ROC (AUC {roc_auc_score(y, p):.3f})", color=ink)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    prec, rec, _ = precision_recall_curve(y, p)
    axes[1].plot(rec, prec, color=accent, lw=2)
    axes[1].axhline(y.mean(), color=muted, ls="--", lw=1)
    axes[1].set_title(f"Precision-recall (PR-AUC {average_precision_score(y, p):.3f})", color=ink)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    fig.tight_layout(); fig.savefig(REPORTS / "roc_pr.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    pm = [p[bins == b].mean() for b in sorted(set(bins))]
    om = [y[bins == b].mean() for b in sorted(set(bins))]
    lim = max(max(pm), max(om)) * 1.1
    ax.plot([0, lim], [0, lim], color=muted, ls="--", lw=1)
    ax.plot(pm, om, "o-", color=accent)
    ax.set_xlabel("Predicted risk (decile average)"); ax.set_ylabel("Observed readmission rate")
    ax.set_title("Calibration on test patients", color=ink)
    fig.tight_layout(); fig.savefig(REPORTS / "calibration.png", dpi=160); plt.close(fig)

    from readmitrisk.features import LABELS
    model = ReadmitModel({"pipeline": pipeline, "tiers": {"high_cutoff": 1, "medium_cutoff": 1,
                                                          "observed_rate": {}}})
    contrib = model.contributions(X).abs().mean().sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([LABELS[c] for c in contrib.index], contrib.values, color=accent)
    ax.set_xlabel("Average impact on predicted risk (|SHAP|, log-odds)")
    ax.set_title("What drives the score", color=ink)
    fig.tight_layout(); fig.savefig(REPORTS / "feature_importance.png", dpi=160); plt.close(fig)
    print("Charts written to", REPORTS)


def write_sample(test_idx):
    """25 test-set stays in the hospital export format, for the app's batch page."""
    raw = pd.read_csv(DATA, low_memory=False)
    from readmitrisk.features import EXPIRED_OR_HOSPICE
    raw = raw[~pd.to_numeric(raw["discharge_disposition_id"], errors="coerce").isin(EXPIRED_OR_HOSPICE)]
    raw = raw.reset_index(drop=True).iloc[test_idx]
    sample = raw.sample(25, random_state=SEED).drop(columns=["readmitted"])
    (ROOT / "data").mkdir(exist_ok=True)
    sample.to_csv(ROOT / "data" / "sample_discharge_list.csv", index=False)


if __name__ == "__main__":
    main()
