import pandas as pd
import pytest

from readmitrisk.features import (icd9_group, raw_to_patients,
                                  validate_patients)


@pytest.mark.parametrize("code,group", [
    ("428", "Circulatory"), ("785", "Circulatory"), ("486", "Respiratory"),
    ("250.83", "Diabetes"), ("820", "Injury"), ("715", "Musculoskeletal"),
    ("599", "Genitourinary"), ("174", "Neoplasms"), ("V57", "Other"),
    ("?", "Missing"), (None, "Missing"),
])
def test_icd9_group(code, group):
    assert icd9_group(code) == group


def test_raw_to_patients_maps_uci_columns():
    raw = pd.read_csv("data/sample_discharge_list.csv")
    out = raw_to_patients(raw)
    assert len(out) == len(raw)
    assert out["age"].between(5, 95).all()
    assert set(out["a1c_result"]) <= {"Not tested", "Normal", ">7", ">8"}


def test_validate_rejects_unknown_category(patient):
    patient["discharge_to"] = "Mars"
    with pytest.raises(ValueError, match="discharge_to"):
        validate_patients(pd.DataFrame([patient]))


def test_validate_rejects_negative_numbers(patient):
    patient["medications"] = -1
    with pytest.raises(ValueError, match="negative"):
        validate_patients(pd.DataFrame([patient]))


def test_validate_rejects_missing_fields(patient):
    del patient["insulin"]
    with pytest.raises(ValueError, match="insulin"):
        validate_patients(pd.DataFrame([patient]))
