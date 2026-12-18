from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict(patient):
    r = client.post("/predict", json=patient)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 < body["risk"] < 1
    assert body["next_steps"]


def test_predict_rejects_bad_category(patient):
    patient["discharge_to"] = "Mars"
    assert client.post("/predict", json=patient).status_code == 422


def test_batch_is_ranked(patient):
    calm = dict(patient, inpatient_stays_last_year=0, emergency_visits_last_year=0,
                discharge_to="Home")
    r = client.post("/predict/batch", json={"patients": [calm, patient]})
    assert r.status_code == 200
    body = r.json()
    assert body["ranked_indexes"][0] == 1
