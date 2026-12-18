"""Model building, loading, scoring and per-patient explanations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from .features import (BOOL_FEATURES, CATEGORICAL_FEATURES, LABELS,
                       NUMERIC_FEATURES, PATIENT_FIELDS, validate_patients)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "readmitrisk_model.joblib"

XGB_PARAMS = dict(
    n_estimators=400, learning_rate=0.03, max_depth=4, min_child_weight=5,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
    eval_metric="logloss", tree_method="hist", n_jobs=4, random_state=42,
)


def build_pipeline(**overrides) -> Pipeline:
    """One-hot the categories, pass numbers through, then gradient boosting.

    Everything lives in one scikit-learn Pipeline, so the exact same
    preprocessing runs in training, cross-validation, the app and the API.
    """
    cats = list(CATEGORICAL_FEATURES)
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(categories=[CATEGORICAL_FEATURES[c] for c in cats],
                                  handle_unknown="ignore", sparse_output=False), cats),
            ("num", "passthrough", NUMERIC_FEATURES + BOOL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", pre), ("model", XGBClassifier(**{**XGB_PARAMS, **overrides}))])


def _column_owner(pipe: Pipeline) -> list[str]:
    """For every transformed column, the patient field it came from."""
    owners = []
    for col in CATEGORICAL_FEATURES:
        owners += [col] * len(CATEGORICAL_FEATURES[col])
    owners += NUMERIC_FEATURES + BOOL_FEATURES
    n_out = len(pipe.named_steps["prep"].get_feature_names_out())
    assert len(owners) == n_out, "feature layout changed"
    return owners


@dataclass
class Reason:
    field: str
    label: str
    value: str
    impact: float  # change in log-odds; > 0 raises risk


@dataclass
class Prediction:
    risk: float
    tier: str
    tier_readmit_rate: float
    percentile: int = 0
    reasons_up: list[Reason] = field(default_factory=list)
    reasons_down: list[Reason] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "risk": round(self.risk, 4),
            "tier": self.tier,
            "tier_readmit_rate": round(self.tier_readmit_rate, 4),
            "riskier_than_pct_of_patients": self.percentile,
            "reasons_up": [r.__dict__ for r in self.reasons_up],
            "reasons_down": [r.__dict__ for r in self.reasons_down],
        }


def _display(field_name: str, value) -> str:
    if field_name in BOOL_FEATURES:
        return "Yes" if int(value) else "No"
    if field_name == "age":
        lo = int(value) - 5
        return f"{lo}-{lo + 10}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class ReadmitModel:
    """A trained pipeline plus the risk tiers chosen during training."""

    def __init__(self, bundle: dict):
        self.pipeline: Pipeline = bundle["pipeline"]
        self.tiers: dict = bundle["tiers"]
        self.metrics: dict = bundle.get("metrics", {})
        self.meta: dict = bundle.get("meta", {})
        self._owners = _column_owner(self.pipeline)

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> "ReadmitModel":
        return cls(joblib.load(path))

    def tier_for(self, risk: float) -> str:
        if risk >= self.tiers["high_cutoff"]:
            return "High"
        if risk >= self.tiers["medium_cutoff"]:
            return "Medium"
        return "Low"

    def percentile(self, risk: float) -> int:
        """Share of past discharged patients with a lower predicted risk."""
        pct = self.tiers.get("percentiles")
        if not pct:
            return 0
        return int(np.clip(np.searchsorted(pct, risk) - 1, 0, 100))

    def predict_proba(self, patients: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(validate_patients(patients))[:, 1]

    def contributions(self, patients: pd.DataFrame) -> pd.DataFrame:
        """Per-field contribution to each patient's log-odds (TreeSHAP)."""
        X = self.pipeline.named_steps["prep"].transform(validate_patients(patients))
        booster = self.pipeline.named_steps["model"].get_booster()
        raw = booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
        return pd.DataFrame(raw, columns=self._owners).T.groupby(level=0).sum().T[PATIENT_FIELDS]

    def explain(self, patients: pd.DataFrame, top: int = 3) -> list[Prediction]:
        clean = validate_patients(patients)
        risks = self.pipeline.predict_proba(clean)[:, 1]
        contrib = self.contributions(clean)
        results = []
        for i, risk in enumerate(risks):
            row = contrib.iloc[i].sort_values()
            make = lambda f: Reason(f, LABELS[f], _display(f, clean.iloc[i][f]),
                                    round(float(row[f]), 4))
            up = [make(f) for f in row.index[::-1] if row[f] > 0.02][:top]
            down = [make(f) for f in row.index if row[f] < -0.02][:top]
            tier = self.tier_for(float(risk))
            results.append(Prediction(float(risk), tier, self.tiers["observed_rate"][tier],
                                      self.percentile(float(risk)), up, down))
        return results


# Discharge-planning actions linked to the factors that drive the score.
# These are generic care-coordination steps, not clinical orders.
ACTIONS = {
    "inpatient_stays_last_year": "Book a follow-up visit within 7 days of discharge; repeat admissions are the strongest risk signal.",
    "emergency_visits_last_year": "Give a clear 'who to call before going to the ER' contact and check for barriers to primary care.",
    "outpatient_visits_last_year": "Share the discharge summary with the patient's regular outpatient doctor.",
    "discharge_to": "Send a written handoff to the receiving facility or home-health team on the day of discharge.",
    "insulin": "Do medication reconciliation and teach-back on the new insulin plan before the patient leaves.",
    "metformin": "Confirm the patient understands the metformin change and has the prescription filled.",
    "diabetes_meds_changed": "Review every medication change with the patient and caregiver before discharge.",
    "a1c_result": "Make sure an HbA1c result and a glucose-control plan are in the follow-up note.",
    "glucose_result": "Schedule a glucose check at the first follow-up.",
    "primary_diagnosis": "Use the condition-specific discharge education for the main diagnosis.",
    "days_in_hospital": "Check strength and self-care ability after the long stay; consider home-health support.",
    "medications": "Do a full medication review to cut down a long medication list where possible.",
    "diagnoses_count": "Flag the patient for care-coordination support given multiple conditions.",
    "age": "Involve a caregiver in discharge teaching and confirm transport to follow-up.",
}
DEFAULT_ACTIONS = [
    "Standard discharge: written instructions, medication list and a follow-up appointment.",
]


def care_actions(pred: Prediction, limit: int = 4) -> list[str]:
    acts = [ACTIONS[r.field] for r in pred.reasons_up if r.field in ACTIONS]
    if pred.tier == "High":
        acts.insert(0, "Phone the patient within 48 hours of discharge.")
    return list(dict.fromkeys(acts))[:limit] or DEFAULT_ACTIONS
