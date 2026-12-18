# What changed in ReadmitRisk 2.0, and why

ReadmitRisk started as a coursework notebook with a Streamlit front end. Version 2.0
rebuilds it the way a hospital would actually use it: a nurse or care manager checks
patients at discharge, sees who is most likely to come back within 30 days, and gets the
reasons and the follow-up steps for each one.

Every number below was measured on the same data (UCI Diabetes 130-US hospitals,
101,766 stays). The old-pipeline numbers come from `scripts/compare_old_vs_new.py`, which
re-runs the original notebook's method and writes `reports/old_vs_new.json`. The new
numbers come from `python train.py`, which writes `models/metrics.json`.

## The short version

| | Before (1.x) | After (2.0) |
|---|---|---|
| How it was tested | Random rows; 7,001 of 18,387 test patients were also in training | 13,998 patients the model never saw |
| Reported score | CV ROC-AUC 0.91 after SMOTE (not real) | ROC-AUC **0.670** on unseen patients, 0.670 ± 0.010 in 5-fold CV |
| Who gets flagged | Anyone over 50%: 4% of patients, catching **12%** of readmissions | High tier, about 20% of patients, catching **38%** of readmissions (1.96x better than random) |
| Why a patient is risky | Not shown | Top reasons for every patient, from the model itself |
| What to do next | Free-form AI text | A checklist tied to the reasons, plus an optional AI handoff note that only uses those reasons |
| Many patients at once | No | Discharge list page and a batch API endpoint |
| Race as an input | Yes | No, and the model is audited across race and gender |
| Model file | 4 pickles, 17 MB, that had to match each other | One pipeline file, 160 KB |
| Ways to run | Streamlit only | Streamlit app, REST API, Docker image |
| Proof the score is real | One number, no error bars | 95% ranges, comparison with simple rules, calibration and error analysis ([EVALUATION.md](EVALUATION.md)) |
| Automatic checks | None | 35 tests on Python 3.11 to 3.13, run on every pull request |

---

## 1. Test on patients the model has never seen

**What changed.** The data has 101,766 hospital stays but only 71,518 patients; many people
were admitted several times. The old code split *rows* at random, so the same person could
be in training and in testing. Now the split is by patient (`GroupShuffleSplit`, then
`GroupKFold` for cross-validation), and `train.py` stops with an error if any patient ends
up on both sides.

**Example.** 16,773 patients have more than one stay, and one patient has 40. With a random
80/20 split, about 32 of that person's stays land in training and 8 in testing, so the model
is partly tested on someone it has already seen.

**Before → after.** The random split put 7,001 of the 18,387 test patients (38%) in
training too. On the old ensemble, the random split gave ROC-AUC 0.678; the honest patient
split gives 0.663.

**Why it matters.** A hospital will use the model on new patients. The patient-level number
is the one it would actually get. Being able to say "I found and fixed patient leakage" is
also one of the strongest things you can say in a data-science interview.

## 2. Remove the SMOTE leak that made the model look far better than it was

**What changed.** The notebook oversampled readmissions with SMOTE on the whole training set
*before* cross-validation, so synthetic copies of the same patient sat in both the training
and the validation folds. Version 2.0 does not oversample at all. The model outputs a
probability, and the tiers (section 3) decide who gets flagged.

**Before → after.** Random forest CV ROC-AUC was **0.914** with SMOTE before CV. With SMOTE
done properly inside each fold it was **0.579**, and the SMOTE model scored **0.582** on the
untouched test set. Without SMOTE, the same kind of model scores about 0.66.

**Why it matters.** Every honest test in this project lands between 0.66 and 0.68, so a CV
score of 0.91 is a red flag to anyone who knows this dataset. Reporting 0.67, and explaining
why 0.91 was wrong, is more convincing than a big number.

## 3. Rank patients into tiers instead of a 0.5 cut-off

**What changed.** Only about 11% of stays end in a 30-day readmission, so very few patients
ever get a predicted risk over 50%. The old app said "low risk" to almost everyone. Version
2.0 sorts patients by risk and puts them in three tiers, with cut-offs chosen from
cross-validated predictions on the training patients:

- **High**: top 20%. 22.0% of these test patients came back.
- **Medium**: next 30%. 12.0% came back.
- **Low**: bottom 50%. 6.5% came back.

The app also says where a patient stands, like "riskier than 94% of discharged patients".

**Before → after.** At 0.5 the old model flagged 4.0% of test patients and caught **11.8%**
of readmissions. The High tier flags 19.6% and catches **38.4%**, which is 1.96 times better
than picking the same number of patients at random.

**Why it matters.** Care-management teams have a fixed number of follow-up calls they can
make each day. "Call these 20%" fits how they work; "anyone above 50%" gives them almost no
one.

## 4. Drop stays where readmission is impossible

**What changed.** 2,423 stays ended with the patient dying or going to hospice. They are
removed before training, as in the paper that published this dataset (Strack et al., 2014).

**Before → after.** Only 1.8% of those stays were "readmitted", against 11.2% overall.

**Why it matters.** Left in, they teach the model that its sickest patients are low risk.

## 5. Use the lab results the old model threw away

**What changed.** The old cleaning dropped every column with more than 50% missing values.
That removed HbA1c (83% missing) and max glucose (95% missing), even though the old app
still asked the user for both and then ignored them. In 2.0 "Not tested" is its own answer.

**Example.** 11.7% of patients with no HbA1c test were readmitted, against 9.8% to 10.1% of
those who were tested. Not being tested is itself a signal about the quality of the stay.

**Why it matters.** Every field on the form now changes the prediction, and the model uses a
signal the original researchers found important.

## 6. Treat diagnosis codes as categories, not numbers

**What changed.** The old code turned ICD-9 codes into integers, so 428 (heart failure) was
treated as "between" 427 and 429, and V-codes became 900-something. Now each code is grouped
into one of nine clinical groups (Circulatory, Respiratory, Diabetes, Injury and so on),
following Strack et al.

**Before → after.** On its own this did not change accuracy: XGBoost ROC-AUC was 0.676 with
the raw numbers and 0.676 with the groups. That is reported here as measured.

**Why it matters.** It is correct, and it makes the explanations readable: "Main diagnosis:
Circulatory" instead of "diag_1 = 428".

## 7. Show the reasons behind every score

**What changed.** For each patient the app shows what raised and lowered the risk, worked out
from the model itself (XGBoost's TreeSHAP contributions, added back up per form field).

**Example.** From the API, for a 72-year-old discharged to a nursing facility after 3
hospital stays and 2 ER visits in the past year:

```
risk 23%, High tier, riskier than 94% of patients
raises:  Hospital stays, past year = 3   (+0.46)
         Emergency visits, past year = 2 (+0.15)
         Discharged to = Nursing facility (+0.13)
```

Across all patients the biggest drivers are past-year hospital stays, then discharge
destination, main diagnosis and age (`reports/feature_importance.png`).

**Why it matters.** Nurses will not act on a number they cannot explain to a patient or a
doctor. The reasons also tell them what to do.

## 8. Turn the reasons into follow-up steps

**What changed.** Each reason maps to a standard care-coordination step (`ACTIONS` in
`readmitrisk/model.py`). High-tier patients always get "Phone the patient within 48 hours"
first. Many prior stays leads to "Book a follow-up visit within 7 days"; an insulin change
leads to medication teach-back. These are coordination steps, not clinical orders.

**Why it matters.** It works with no AI key, gives the same answer every time, and can be
checked by a clinician line by line.

## 9. Make the AI note grounded and optional

**What changed.** The Gemini note now receives only the score, the tier and the listed
reasons, and is told not to diagnose, not to suggest doses and not to mention anything else.
It moved from the deprecated `google-generativeai` package and retired Gemini 1.5 models to
`google-genai` with `gemini-2.5-flash` (changeable with `GEMINI_MODEL`). If no key is set or
the call fails, the app says so and the checklist still works.

**Why it matters.** An AI note that can only restate what the model found cannot invent a
clinical claim. The app keeps working when the AI service is down.

## 10. Remove race and audit for fairness

**What changed.** Race is no longer a model input. It is kept only to check the model, and
the "How good is it?" page shows the results for each group with at least 200 test stays.

**Before → after.** Test ROC-AUC with race was 0.6699; without it, 0.6696. Removing it cost
nothing. On unseen patients, 20.9% of African American and 19.6% of Caucasian patients were
put in the High tier, and the tier caught 37.1% and 38.9% of their readmissions. ROC-AUC was
0.659 and 0.669. Female and male patients were also similar (40.0% and 36.7% caught).

**Why it matters.** Using race in clinical risk scores is widely questioned. Showing a
subgroup check is what a hospital's review board would ask for first.

## 11. Score a whole discharge list

**What changed.** A new page takes a CSV of today's discharges (the UCI export format or the
app's own field names), ranks everyone, shows the main reason and next step for each, and
lets you download the ranked list. `POST /predict/batch` does the same over the API.

**Why it matters.** Discharge planning is done for a ward, not one form at a time.

## 12. One pipeline, an API, Docker and tests

**What changed.**

- One scikit-learn `Pipeline` (one-hot encoding + XGBoost) saved as one file, instead of a
  model, a scaler, label encoders and a feature list that all had to match. The file went
  from 17 MB to 160 KB, and training takes about 20 seconds.
- `api/main.py`: a FastAPI service with `/health`, `/predict` and `/predict/batch`. Inputs
  are checked, and an unknown value such as `discharge_to: "Mars"` gets a clear 422 error.
- `Dockerfile` for the API, running as a non-root user with a health check.
- `tests/`: 35 tests covering the data mapping, the model, the evaluation checks, the API and every app page.
  GitHub Actions runs them on Python 3.11, 3.12 and 3.13 and builds the Docker image on
  every push and pull request.

**Why it matters.** A hospital system would call the model from its own software, not
through a web form. Tests catch the kind of break that took the old app offline when
Streamlit moved to a newer Python.

## 13. Only claims that can be checked

`PROJECT_OVERVIEW.md` said things like "76% of readmissions are preventable" and
"production-ready" with no source. It has been removed. The README and `MODEL_CARD.md` now
state what was measured, how, and what the model cannot do.

---

## Where this would be used

In the US, Medicare's Hospital Readmissions Reduction Program cuts payments to hospitals
with more readmissions than expected, by up to 3% of their Medicare base payments
([CMS](https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp)).
Diabetes is not one of the program's six conditions, but heart failure is, and circulatory
problems are the most common main diagnosis in this data (30% of stays). Hospitals respond
with transition-of-care teams that call patients after discharge and book early follow-up.
Those teams cannot call everyone, so they need a ranked list. That is what ReadmitRisk gives
them.

## What it still cannot do

- The data is from 1999 to 2008. A hospital would retrain and re-check the model on its own
  recent records before use.
- ROC-AUC 0.67 is typical for this dataset, not high. The model is for ranking who to check
  first, not for deciding who gets care.
- It only knows what is in the discharge record: nothing about social support, housing or
  whether the patient can afford their medicines, which also drive readmissions.
