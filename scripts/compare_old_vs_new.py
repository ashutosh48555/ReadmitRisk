"""Reproduce the numbers in docs/IMPROVEMENTS.md.

Re-runs the ORIGINAL coursework pipeline (label encoding, random row split,
SMOTE before cross-validation, 0.5 threshold) next to the fixes, on the same data,
and writes reports/old_vs_new.json.

Run:  python scripts/compare_old_vs_new.py      (about 10 minutes on a laptop)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "diabetic_data.csv"
OUT = ROOT / "reports" / "old_vs_new.json"

OLD_FEATURES = [
    "race", "gender", "age", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_diagnoses", "number_outpatient", "number_emergency",
    "number_inpatient", "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult",
    "metformin", "insulin", "glyburide", "glipizide", "glimepiride", "change", "diabetesMed",
]


def old_preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    """The original notebook's cleaning: drop >50%-missing columns, ICD codes as integers,
    label-encode everything else."""
    df = raw.replace({"?": np.nan})
    df = df.drop(columns=df.columns[df.isnull().mean() > 0.5])
    for col in ["diag_1", "diag_2", "diag_3"]:
        s = df[col].astype(str).str.replace("V", "900").str.replace("E", "800").str.split(".").str[0]
        df[col] = pd.to_numeric(s, errors="coerce").fillna(0).astype(int)
    df["y"] = (df["readmitted"] == "<30").astype(int)
    feats = [c for c in OLD_FEATURES if c in df.columns]
    for col in feats:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    return df[feats + ["y", "patient_nbr"]]


def old_ensemble():
    return VotingClassifier([
        ("rf", RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=20,
                                      random_state=42, class_weight="balanced", n_jobs=-1)),
        ("xgb", XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6,
                              random_state=42, eval_metric="logloss", n_jobs=4)),
        ("lr", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")),
    ], voting="soft")


def fit_score(X_tr, y_tr, X_te):
    scaler = StandardScaler().fit(X_tr)
    model = old_ensemble().fit(scaler.transform(X_tr), y_tr)
    return model.predict_proba(scaler.transform(X_te))[:, 1]


def main():
    raw = pd.read_csv(DATA)
    df = old_preprocess(raw)
    feats = [c for c in df.columns if c not in ("y", "patient_nbr")]
    X, y, groups = df[feats], df["y"].values, df["patient_nbr"].values
    out = {"stays": len(df), "patients": int(pd.Series(groups).nunique())}
    print(out, flush=True)

    # 1. Random row split (old) vs patient split (new)
    tr_i, te_i = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42, stratify=y)
    shared = len(set(groups[tr_i]) & set(groups[te_i]))
    p = fit_score(X.iloc[tr_i], y[tr_i], X.iloc[te_i])
    out["random_row_split"] = {"test_patients": int(len(set(groups[te_i]))),
                               "test_patients_also_in_training": shared,
                               "roc_auc": roc_auc_score(y[te_i], p)}
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, groups))
    p = fit_score(X.iloc[tr], y[tr], X.iloc[te])
    yt = y[te]
    out["patient_split"] = {"roc_auc": roc_auc_score(yt, p), "pr_auc": average_precision_score(yt, p)}
    print("split", out["random_row_split"], out["patient_split"], flush=True)

    # 2. Fixed 0.5 threshold (old) vs ranking the top 20% (new)
    flagged = p >= 0.5
    out["threshold_0.5"] = {"share_flagged": float(flagged.mean()),
                            "readmissions_caught": recall_score(yt, flagged)}
    top = p >= np.quantile(p, 0.8)
    out["top_20pct"] = {"readmissions_caught": recall_score(yt, top),
                        "lift": precision_score(yt, top) / yt.mean()}
    print("threshold", out["threshold_0.5"], out["top_20pct"], flush=True)

    # 3. SMOTE before cross-validation (old) vs inside each fold
    rf = lambda: RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=20,
                                        random_state=42, n_jobs=-1)
    X_tr, y_tr = X.iloc[tr], y[tr]
    X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_tr, y_tr)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    before = cross_val_score(rf(), X_sm, y_sm, cv=cv, scoring="roc_auc").mean()
    inside = cross_val_score(ImbPipeline([("smote", SMOTE(random_state=42)), ("rf", rf())]),
                             X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
    test = roc_auc_score(yt, rf().fit(X_sm, y_sm).predict_proba(X.iloc[te])[:, 1])
    out["smote"] = {"cv_auc_smote_before_cv": before, "cv_auc_smote_inside_cv": inside,
                    "test_auc_with_smote": test}
    print("smote", out["smote"], flush=True)

    # 4. Lab results the old pipeline threw away
    out["missing_share"] = {c: float(raw[c].isna().mean()) for c in ["A1Cresult", "max_glu_serum"]}
    exp = raw["discharge_disposition_id"].isin({11, 13, 14, 19, 20, 21})
    out["expired_or_hospice"] = {"stays": int(exp.sum()),
                                 "readmit_rate": float((raw.loc[exp, "readmitted"] == "<30").mean())}

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
