# ReadmitRisk

**Which diabetic patients are most likely to be back in hospital within 30 days, and what
should the discharge team do about it?**

ReadmitRisk scores a patient at discharge, explains the score, and turns the reasons into
follow-up steps. It works for one patient or a whole discharge list, in a Streamlit app or
over a REST API.

**[Open the live app](https://readmitrisk.streamlit.app/)**

![tests](https://github.com/ashutosh48555/ReadmitRisk/actions/workflows/ci.yml/badge.svg)

## Results on 13,998 patients the model never saw

| | |
|---|---|
| ROC-AUC | **0.670** (5-fold CV 0.670 ± 0.010; logistic regression baseline 0.662) |
| High tier (riskiest 20%) | catches **38%** of readmissions, **1.96x** better than random |
| Readmitted within 30 days, by tier | High 22.0%, Medium 12.0%, Low 6.5% |
| Calibration | Brier score 0.095; predicted and actual rates match by decile |

The model was tested on patients, not rows, so nobody in the test set was seen during
training. See [`docs/IMPROVEMENTS.md`](docs/IMPROVEMENTS.md) for why that matters and what
the original version got wrong.

![Readmissions caught vs patients flagged](reports/capture_curve.png)

## Why this problem

US hospitals with more readmissions than expected lose up to 3% of their Medicare base
payments under the Hospital Readmissions Reduction Program
([CMS](https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp)).
Their transition-of-care teams call patients after discharge and book early follow-up, but
they cannot call everyone. ReadmitRisk gives them a ranked list and a reason for each name.

## What it does

- **One patient:** enter the stay, get the 30-day risk, the tier, where the patient stands
  ("riskier than 94% of discharged patients"), what raised and lowered the score, and a
  checklist of follow-up steps. Download it all as a PDF.
- **Discharge list:** upload a CSV of today's discharges and get them ranked, with the main
  reason and next step for each.
- **Handoff note (optional):** Gemini writes a short note for the care team using only the
  model's reasons. Without an API key the checklist still works.
- **How good is it?:** the test results and a fairness check across gender and race.

## How it works

```
UCI export or form  ->  readmitrisk.features   map codes to readable fields,
                                               group ICD-9 diagnoses, keep "Not tested" labs
                    ->  Pipeline               one-hot encoding + XGBoost
                    ->  ReadmitModel.explain   risk, tier, percentile,
                                               top reasons from TreeSHAP contributions
                    ->  care_actions           reasons -> follow-up steps
```

- **Data:** [UCI Diabetes 130-US hospitals, 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008):
  101,766 stays from 71,518 patients. Stays that ended in death or hospice are removed,
  leaving 99,343.
- **Split:** 80/20 by patient, then 5-fold `GroupKFold` on the 80% for model choice and
  tier cut-offs. The 20% is only used once, for the numbers above.
- **Features:** 21 fields a discharge nurse can see, such as past-year hospital stays,
  discharge destination, main diagnosis group, HbA1c result and insulin change. Race is not
  used.
- **Biggest drivers:** past-year hospital stays, then discharge destination, main diagnosis
  and age.

## Run it

```bash
git clone https://github.com/ashutosh48555/ReadmitRisk.git
cd ReadmitRisk
pip install -r requirements-dev.txt

streamlit run app.py                    # the app, at http://localhost:8501
uvicorn api.main:app --port 8000        # the API, docs at http://localhost:8000/docs
pytest                                  # 28 tests
python train.py                         # retrain (about 20 s) and redraw reports/
python scripts/compare_old_vs_new.py    # re-measure the old pipeline's problems
```

API with Docker:

```bash
docker build -t readmitrisk-api .
docker run -p 8000:8000 readmitrisk-api
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "age": 72, "days_in_hospital": 6, "lab_tests": 55, "procedures": 1, "medications": 18,
  "diagnoses_count": 9, "emergency_visits_last_year": 2, "inpatient_stays_last_year": 3,
  "gender": "Female", "admission_type": "Emergency", "admission_source": "Emergency room",
  "discharge_to": "Nursing facility", "primary_diagnosis": "Circulatory", "insulin": "Up"}'
```

To turn on the Gemini note, copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and add a key (on Streamlit Cloud: Settings > Secrets).

## Project layout

```
app.py                    Streamlit app (3 pages)
api/main.py               FastAPI service
readmitrisk/              features, model + explanations, Gemini note, PDF report
train.py                  training, evaluation, tiers, charts
models/                   readmitrisk_model.joblib, metrics.json
reports/                  charts and old_vs_new.json
scripts/                  compare_old_vs_new.py
tests/                    pytest suite (data, model, API, app)
notebooks/                the original coursework exploration
docs/IMPROVEMENTS.md      what changed in 2.0 and why
MODEL_CARD.md             intended use, data, metrics, limits
```

## Limits

Decision support only. The data is from 1999 to 2008 and from US hospitals, so a hospital
would need to retrain and re-check it on its own recent records. ROC-AUC 0.67 is good enough
to decide who to call first, not to decide who gets care. More in
[`MODEL_CARD.md`](MODEL_CARD.md).

## Author

Ashutosh Kumar Singh. MIT licence.
