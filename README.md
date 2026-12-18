# ReadmitRisk

**Which diabetic patients are most likely to be back in hospital within 30 days, and what
should the discharge team do about it?**

ReadmitRisk scores a patient at discharge, explains the score, and turns the reasons into
follow-up steps. It works for one patient or a whole discharge list, in a Streamlit app or
over a REST API.

**[Open the live app](https://readmitrisk.streamlit.app/)**

![tests](https://github.com/ashutosh48555/ReadmitRisk/actions/workflows/ci.yml/badge.svg)

![One patient scored in the app: 20% risk, High tier, with the reasons and follow-up steps](docs/screenshots/one_patient.jpg)

## Results on 13,998 patients the model never saw

| | Result | 95% range |
|---|---|---|
| Readmissions caught by the High tier (riskiest 20%) | **38.4%** | 35.8% to 41.1% |
| Better than a random list | **1.96x** | 1.86 to 2.06 |
| ROC-AUC | **0.670** | 0.656 to 0.684 |
| Gain over the best simple rule, same list size | **+3.7** readmissions per 100 | +2.1 to +5.5 |
| Average predicted risk vs real rate | 11.4% vs 11.2% | calibration slope 1.00 |
| Readmitted within 30 days, by tier | High 22.0%, Medium 12.0%, Low 6.5% | |

## Why these numbers can be trusted

- **Tested on unseen patients.** Split by patient, not row; the test set was used once.
  A row split let 7,001 test patients leak into training in the original version.
- **Not luck.** The 95% ranges come from re-drawing the test patients 1,000 times.
- **Beats what a nurse could do without it.** At the same list size, the model catches
  38.4% of readmissions against 34.7% for the best rule of thumb, and the gain stays above
  zero in every bootstrap sample. Its edge over plain logistic regression (37.5%) is small,
  and the write-up says so.
- **The percentages are honest.** Calibration slope 1.00, average gap 0.5 points.
- **Known blind spot.** 95% of the readmissions it misses are first-time patients going
  home; the record has nothing that separates them.
- **Fair across groups.** Race is not an input; flag and catch rates are similar across
  gender and race.

Full evidence: [`docs/EVALUATION.md`](docs/EVALUATION.md). Step-by-step rebuild with
outputs: [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb). What changed from
the original coursework and why: [`docs/IMPROVEMENTS.md`](docs/IMPROVEMENTS.md).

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
- **How good is it?:** the test results with 95% ranges, a comparison with simple rules,
  calibration, who the model misses and a fairness check across gender and race.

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
pytest                                  # 35 tests
python train.py                         # retrain and re-run every check (about 30 s)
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
readmitrisk/              features, model + explanations, evaluation checks,
                          Gemini note, PDF report
train.py                  training, evaluation, tiers, charts
models/                   readmitrisk_model.joblib, metrics.json
reports/                  charts and old_vs_new.json
scripts/                  compare_old_vs_new.py
tests/                    pytest suite (data, model, evaluation, API, app)
notebooks/walkthrough.ipynb  rebuild and check every number, with outputs
notebooks/coursework_exploration.ipynb  the original coursework
docs/EVALUATION.md        how it is tested and why the numbers are real
docs/INTERVIEW_GUIDE.md   pitch, each part explained, likely questions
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
