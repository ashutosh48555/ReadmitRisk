"""
Rebuild the model artifacts used by app.py.

This script reproduces the training pipeline from ReadmitRisk_Main_Notebook.ipynb
(cleaning -> label encoding -> 80/20 stratified split -> StandardScaler ->
soft-voting ensemble of Random Forest + XGBoost + Logistic Regression) so the
saved .pkl files always match the library versions in requirements.txt.

Run:  python train.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "diabetic_data.csv"
MODELS = ROOT / "models"

FEATURES = [
    "race", "gender", "age",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_diagnoses",
    "number_outpatient", "number_emergency", "number_inpatient",
    "diag_1", "diag_2", "diag_3",
    "max_glu_serum", "A1Cresult",
    "metformin", "insulin", "glyburide", "glipizide", "glimepiride",
    "change", "diabetesMed",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.replace({"?": np.nan, "": np.nan, " ": np.nan})
    df = df.drop(columns=["encounter_id", "patient_nbr"], errors="ignore")

    missing_pct = df.isnull().mean() * 100
    df = df.drop(columns=missing_pct[missing_pct > 50].index.tolist(), errors="ignore")
    df = df.drop(columns=["payer_code", "medical_specialty"], errors="ignore")

    # ICD-9 codes -> integer (V-codes -> 900..., E-codes -> 800..., drop decimals)
    for col in ["diag_1", "diag_2", "diag_3"]:
        s = df[col].astype(str).str.replace("V", "900", regex=False)
        s = s.str.replace("E", "800", regex=False).str.split(".").str[0]
        df[col] = pd.to_numeric(s, errors="coerce").fillna(0).astype(int)

    df["readmitted_binary"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])

    for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].mode()[0]).astype(int)

    for col in ["time_in_hospital", "num_lab_procedures", "num_procedures",
                "num_medications", "number_diagnoses", "number_outpatient",
                "number_emergency", "number_inpatient"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median()).astype(int)

    return df.dropna(subset=["age", "gender"])


def encode(df: pd.DataFrame):
    features = [c for c in FEATURES if c in df.columns]
    df = df[features + ["readmitted_binary"]].copy()
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]

    encoders = {}
    for col in categorical:
        values = df[col].astype(object).where(df[col].notna(), "Unknown").astype(str)
        values = values.replace("nan", "Unknown")
        le = LabelEncoder()
        df[col] = le.fit_transform(values)
        encoders[col] = le
    return df, features, encoders


def metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_prob),
    }


def main():
    df, features, encoders = encode(clean(pd.read_csv(DATA)))
    X, y = df[features], df["readmitted_binary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=features)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=features)

    rf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=20,
                                random_state=42, class_weight="balanced", n_jobs=-1)
    xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6,
                        random_state=42, eval_metric="logloss")
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    ensemble = VotingClassifier([("rf", rf), ("xgb", xgb), ("lr", lr)], voting="soft")

    results = {}
    for name, model in [("Random Forest", rf), ("XGBoost", xgb),
                        ("Logistic Regression", lr), ("Voting Ensemble", ensemble)]:
        model.fit(X_train_s, y_train)
        results[name] = metrics(y_test, model.predict_proba(X_test_s)[:, 1])
        print(f"{name:20s} " + "  ".join(f"{k}={v:.4f}" for k, v in results[name].items()))

    MODELS.mkdir(exist_ok=True)
    joblib.dump(ensemble, MODELS / "best_readmission_model.pkl", compress=3)
    joblib.dump(scaler, MODELS / "scaler.pkl")
    joblib.dump(encoders, MODELS / "label_encoders.pkl")
    joblib.dump(features, MODELS / "feature_names.pkl")
    pd.DataFrame(results).T.sort_values("AUC", ascending=False).to_csv(
        MODELS / "model_performance_summary.csv")
    print("Saved artifacts to", MODELS)


if __name__ == "__main__":
    main()
