"""REST API so a hospital system (EHR, discharge dashboard) can call the model.

Run:  uvicorn api.main:app --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from readmitrisk import ReadmitModel, care_actions
from readmitrisk.features import (A1C_RESULTS, ADMISSION_SOURCES,
                                  ADMISSION_TYPES, DIAGNOSIS_GROUPS,
                                  DISCHARGE_DESTINATIONS, DOSE_CHANGES,
                                  GENDERS, GLUCOSE_RESULTS)

app = FastAPI(
    title="ReadmitRisk API",
    version="2.0.0",
    description="30-day readmission risk for diabetic inpatients at discharge, "
                "with the reasons behind each score. Decision support only.",
)


class Patient(BaseModel):
    age: float = Field(..., ge=0, le=110, examples=[72])
    days_in_hospital: int = Field(..., ge=1, le=30, examples=[6])
    lab_tests: int = Field(..., ge=0, examples=[55])
    procedures: int = Field(..., ge=0, examples=[1])
    medications: int = Field(..., ge=0, examples=[18])
    diagnoses_count: int = Field(..., ge=1, examples=[9])
    outpatient_visits_last_year: int = Field(0, ge=0)
    emergency_visits_last_year: int = Field(0, ge=0, examples=[2])
    inpatient_stays_last_year: int = Field(0, ge=0, examples=[3])
    diabetes_meds_changed: bool = False
    on_diabetes_meds: bool = True
    gender: Literal[tuple(GENDERS)]
    admission_type: Literal[tuple(ADMISSION_TYPES)]
    admission_source: Literal[tuple(ADMISSION_SOURCES)]
    discharge_to: Literal[tuple(DISCHARGE_DESTINATIONS)]
    primary_diagnosis: Literal[tuple(DIAGNOSIS_GROUPS)]
    secondary_diagnosis: Literal[tuple(DIAGNOSIS_GROUPS)] = "Missing"
    a1c_result: Literal[tuple(A1C_RESULTS)] = "Not tested"
    glucose_result: Literal[tuple(GLUCOSE_RESULTS)] = "Not tested"
    insulin: Literal[tuple(DOSE_CHANGES)] = "No"
    metformin: Literal[tuple(DOSE_CHANGES)] = "No"


class Batch(BaseModel):
    patients: list[Patient] = Field(..., min_length=1, max_length=5000)


@lru_cache(maxsize=1)
def model() -> ReadmitModel:
    return ReadmitModel.load()


def _score(patients: list[Patient]) -> list[dict]:
    frame = pd.DataFrame([p.model_dump() for p in patients])
    try:
        preds = model().explain(frame)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    return [{**p.to_dict(), "next_steps": care_actions(p)} for p in preds]


@app.get("/health")
def health() -> dict:
    m = model()
    return {"status": "ok", "model_trained_on": m.meta.get("trained_on"),
            "test_roc_auc": round(m.metrics["test"]["roc_auc"], 3)}


@app.post("/predict")
def predict(patient: Patient) -> dict:
    return _score([patient])[0]


@app.post("/predict/batch")
def predict_batch(batch: Batch) -> dict:
    results = _score(batch.patients)
    order = sorted(range(len(results)), key=lambda i: -results[i]["risk"])
    return {"count": len(results), "ranked_indexes": order, "results": results}
