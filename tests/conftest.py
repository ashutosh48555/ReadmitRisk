import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def patient() -> dict:
    return {
        "age": 72, "days_in_hospital": 6, "lab_tests": 55, "procedures": 1,
        "medications": 18, "diagnoses_count": 9, "outpatient_visits_last_year": 0,
        "emergency_visits_last_year": 2, "inpatient_stays_last_year": 3,
        "diabetes_meds_changed": 1, "on_diabetes_meds": 1, "gender": "Female",
        "admission_type": "Emergency",
        "admission_source": "Emergency room", "discharge_to": "Nursing facility",
        "primary_diagnosis": "Circulatory", "secondary_diagnosis": "Diabetes",
        "a1c_result": "Not tested", "glucose_result": "Not tested",
        "insulin": "Up", "metformin": "No",
    }
