"""Turn hospital records into model features.

Two kinds of input are supported:

* raw rows in the UCI "Diabetes 130-US hospitals" format (what a hospital
  export or the training CSV looks like), converted by ``raw_to_patients``;
* "patient" rows with the friendly fields a nurse fills in (``PATIENT_FIELDS``),
  which is what the app and the API send.

Both end up as the same patient table, so training and inference share one
code path and cannot drift apart.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "readmitted_30d"

# Discharge codes where the patient died or went to hospice. They cannot be
# readmitted, so keeping them makes the model look better than it is.
EXPIRED_OR_HOSPICE = {11, 13, 14, 19, 20, 21}

DIAGNOSIS_GROUPS = [
    "Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury",
    "Musculoskeletal", "Genitourinary", "Neoplasms", "Other", "Missing",
]

ADMISSION_TYPES = ["Emergency", "Urgent", "Elective", "Other"]
ADMISSION_SOURCES = ["Emergency room", "Referral", "Transfer", "Other"]
DISCHARGE_DESTINATIONS = [
    "Home", "Home with health service", "Nursing facility",
    "Rehab or other facility", "Left against advice", "Other",
]
A1C_RESULTS = ["Not tested", "Normal", ">7", ">8"]
GLUCOSE_RESULTS = ["Not tested", "Normal", ">200", ">300"]
DOSE_CHANGES = ["No", "Steady", "Up", "Down"]
GENDERS = ["Female", "Male"]
RACES = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Unknown"]

NUMERIC_FEATURES = [
    "age", "days_in_hospital", "lab_tests", "procedures", "medications",
    "diagnoses_count", "outpatient_visits_last_year",
    "emergency_visits_last_year", "inpatient_stays_last_year",
]
BOOL_FEATURES = ["diabetes_meds_changed", "on_diabetes_meds"]
CATEGORICAL_FEATURES = {
    "gender": GENDERS,
    "admission_type": ADMISSION_TYPES,
    "admission_source": ADMISSION_SOURCES,
    "discharge_to": DISCHARGE_DESTINATIONS,
    "primary_diagnosis": DIAGNOSIS_GROUPS,
    "secondary_diagnosis": DIAGNOSIS_GROUPS,
    "a1c_result": A1C_RESULTS,
    "glucose_result": GLUCOSE_RESULTS,
    "insulin": DOSE_CHANGES,
    "metformin": DOSE_CHANGES,
}
PATIENT_FIELDS = NUMERIC_FEATURES + BOOL_FEATURES + list(CATEGORICAL_FEATURES)
# Race is kept in the table only to audit the model for fairness; it is not a model input.
AUDIT_FIELDS = ["race", "gender"]

# Plain-English labels used in the app, the API and the explanations.
LABELS = {
    "age": "Age",
    "days_in_hospital": "Days in hospital",
    "lab_tests": "Lab tests this stay",
    "procedures": "Procedures this stay",
    "medications": "Medications this stay",
    "diagnoses_count": "Number of diagnoses",
    "outpatient_visits_last_year": "Outpatient visits, past year",
    "emergency_visits_last_year": "Emergency visits, past year",
    "inpatient_stays_last_year": "Hospital stays, past year",
    "diabetes_meds_changed": "Diabetes meds changed this stay",
    "on_diabetes_meds": "On diabetes medication",
    "gender": "Gender",
    "race": "Race",
    "admission_type": "Admission type",
    "admission_source": "Admitted from",
    "discharge_to": "Discharged to",
    "primary_diagnosis": "Main diagnosis",
    "secondary_diagnosis": "Second diagnosis",
    "a1c_result": "HbA1c result",
    "glucose_result": "Max glucose result",
    "insulin": "Insulin dose",
    "metformin": "Metformin dose",
}


def icd9_group(code) -> str:
    """Map an ICD-9 code to the disease groups used by Strack et al. (2014)."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "Missing"
    s = str(code).strip()
    if s in {"", "?", "nan"}:
        return "Missing"
    if s.startswith("V"):
        return "Other"
    if s.startswith("E"):
        return "Injury"
    try:
        c = float(s)
    except ValueError:
        return "Other"
    whole = int(c)
    if 390 <= c < 460 or whole == 785:
        return "Circulatory"
    if 460 <= c < 520 or whole == 786:
        return "Respiratory"
    if 520 <= c < 580 or whole == 787:
        return "Digestive"
    if whole == 250:
        return "Diabetes"
    if 800 <= c < 1000:
        return "Injury"
    if 710 <= c < 740:
        return "Musculoskeletal"
    if 580 <= c < 630 or whole == 788:
        return "Genitourinary"
    if 140 <= c < 240:
        return "Neoplasms"
    return "Other"


def age_to_bucket_midpoint(age: float) -> float:
    """The dataset only has 10-year age bands; use the band's midpoint."""
    age = float(np.clip(age, 0, 99))
    return float(int(age // 10) * 10 + 5)


def _admission_type(i) -> str:
    return {1: "Emergency", 2: "Urgent", 7: "Emergency", 3: "Elective"}.get(i, "Other")


def _admission_source(i) -> str:
    if i == 7:
        return "Emergency room"
    if i in (1, 2, 3):
        return "Referral"
    if i in (4, 5, 6, 10, 18, 22, 25, 26):
        return "Transfer"
    return "Other"


def _discharge_to(i) -> str:
    if i == 1:
        return "Home"
    if i in (6, 8):
        return "Home with health service"
    if i in (3, 4, 24):
        return "Nursing facility"
    if i in (2, 5, 9, 15, 22, 23, 27, 28, 29, 30):
        return "Rehab or other facility"
    if i == 7:
        return "Left against advice"
    return "Other"


def _lab(value, normal_map: dict) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Not tested"
    s = str(value).strip()
    if s in {"", "None", "?", "nan"}:
        return "Not tested"
    return normal_map.get(s, s)


def raw_to_patients(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert UCI-format rows into the friendly patient table.

    Keeps ``patient_nbr`` (for patient-level splits) and the 30-day target
    when the input has them.
    """
    df = raw.replace({"?": np.nan})
    out = pd.DataFrame(index=df.index)

    age_band = df["age"].astype(str).str.extract(r"\[(\d+)-")[0].astype(float)
    out["age"] = age_band + 5
    for src, dst in [
        ("time_in_hospital", "days_in_hospital"),
        ("num_lab_procedures", "lab_tests"),
        ("num_procedures", "procedures"),
        ("num_medications", "medications"),
        ("number_diagnoses", "diagnoses_count"),
        ("number_outpatient", "outpatient_visits_last_year"),
        ("number_emergency", "emergency_visits_last_year"),
        ("number_inpatient", "inpatient_stays_last_year"),
    ]:
        out[dst] = pd.to_numeric(df[src], errors="coerce").fillna(0)

    out["diabetes_meds_changed"] = (df["change"] == "Ch").astype(int)
    out["on_diabetes_meds"] = (df["diabetesMed"] == "Yes").astype(int)

    out["gender"] = df["gender"].where(df["gender"].isin(GENDERS), "Female")
    out["race"] = df["race"].where(df["race"].isin(RACES), "Unknown")
    ids = lambda c: pd.to_numeric(df[c], errors="coerce").fillna(-1).astype(int)
    out["admission_type"] = ids("admission_type_id").map(_admission_type)
    out["admission_source"] = ids("admission_source_id").map(_admission_source)
    out["discharge_to"] = ids("discharge_disposition_id").map(_discharge_to)
    out["primary_diagnosis"] = df["diag_1"].map(icd9_group)
    out["secondary_diagnosis"] = df["diag_2"].map(icd9_group)
    out["a1c_result"] = df["A1Cresult"].map(lambda v: _lab(v, {"Norm": "Normal"}))
    out["glucose_result"] = df["max_glu_serum"].map(lambda v: _lab(v, {"Norm": "Normal"}))
    out["insulin"] = df["insulin"].where(df["insulin"].isin(DOSE_CHANGES), "No")
    out["metformin"] = df["metformin"].where(df["metformin"].isin(DOSE_CHANGES), "No")

    if "patient_nbr" in df.columns:
        out["patient_nbr"] = df["patient_nbr"].values
    if "readmitted" in df.columns:
        out[TARGET] = (df["readmitted"] == "<30").astype(int)
    if "discharge_disposition_id" in df.columns:
        out["_expired_or_hospice"] = ids("discharge_disposition_id").isin(EXPIRED_OR_HOSPICE)
    return out


def load_training_table(csv_path) -> pd.DataFrame:
    """Read the UCI CSV and drop stays that ended in death or hospice."""
    patients = raw_to_patients(pd.read_csv(csv_path, low_memory=False))
    patients = patients[~patients["_expired_or_hospice"]].drop(columns="_expired_or_hospice")
    return patients.reset_index(drop=True)


def validate_patients(df: pd.DataFrame) -> pd.DataFrame:
    """Check and normalise friendly patient rows before prediction."""
    missing = [c for c in PATIENT_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")
    df = df[PATIENT_FIELDS].copy()
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
        if (df[col] < 0).any():
            raise ValueError(f"{col} cannot be negative")
    df["age"] = df["age"].map(age_to_bucket_midpoint)
    for col in BOOL_FEATURES:
        df[col] = df[col].astype(int)
    for col, allowed in CATEGORICAL_FEATURES.items():
        bad = set(df[col].astype(str)) - set(allowed)
        if bad:
            raise ValueError(f"{col} must be one of {allowed}, got {sorted(bad)}")
        df[col] = df[col].astype(str)
    return df
