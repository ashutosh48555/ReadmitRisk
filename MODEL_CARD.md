# Model card: ReadmitRisk 2.0

## Intended use

Rank diabetic inpatients at discharge by their chance of an unplanned readmission within
30 days, so a care-management team can decide who to call and follow up first.

Not for: deciding whether someone is admitted or discharged, deciding treatment, or any use
without a clinician reviewing the result.

## Model

scikit-learn `Pipeline`: one-hot encoding of 10 categorical fields, 11 numeric and yes/no
fields passed through, then `XGBClassifier` (400 trees, depth 4, learning rate 0.03,
subsample 0.8). Trained with scikit-learn 1.7.2 and XGBoost 3.0.5.

Explanations are XGBoost's TreeSHAP contributions, summed per input field. Reasons with an
effect under 0.02 log-odds are not shown.

## Data

UCI Diabetes 130-US hospitals, 1999 to 2008: 101,766 inpatient stays of diabetic patients,
71,518 patients. 2,423 stays that ended in death or hospice were removed, leaving 99,343 stays
from 69,990 patients, 11.4% of them readmitted within 30 days.

Inputs: age band, days in hospital, lab tests, procedures, medications, number of diagnoses,
past-year outpatient, ER and inpatient visits, change in diabetes medication, on diabetes
medication, gender, admission type and source, discharge destination, main and second
diagnosis group (ICD-9 grouped as in Strack et al., 2014), HbA1c and glucose result
(including "Not tested"), insulin and metformin dose change.

Race is not an input. It is used only for the fairness check below.

## Evaluation

80/20 split by patient. Cut-offs and model choice used only the 80%, with 5-fold
`GroupKFold`. Results on the held-out 20% (13,998 patients, 19,802 stays):

| Metric | Value | 95% range (patient bootstrap) |
|---|---|---|
| ROC-AUC | 0.670 | 0.656 to 0.684 |
| PR-AUC | 0.227 (base rate 0.112) | 0.204 to 0.250 |
| Brier score | 0.095 | |
| Top 10% flagged | catches 24% of readmissions | |
| High tier (top 20%) | catches 38.4%, lift 1.96x | 35.8% to 41.1%; lift 1.86 to 2.06 |
| Top 30% flagged | catches 51% | |
| Logistic regression baseline | ROC-AUC 0.662; High-tier size list catches 37.5% | |
| Best simple rule (past stays, ER visits, not going home) | catches 34.7% at the same list size | model gain +2.1 to +5.5 points |
| Calibration | mean predicted 11.4%, observed 11.2%, slope 1.00, ECE 0.005 | |

Full numbers are in `models/metrics.json`; the method and what each number means are in
[`docs/EVALUATION.md`](docs/EVALUATION.md).

## Errors

29% of readmissions fall in the Low tier. 95% of those patients had no hospital stay in
the past year and 83% went home, so the record gives no sign of their risk.

## Fairness check (held-out patients)

| Group | Stays | Put in High tier | Readmissions caught | ROC-AUC |
|---|---|---|---|---|
| Female | 10,645 | 20.1% | 40.0% | 0.675 |
| Male | 9,157 | 19.0% | 36.7% | 0.664 |
| Caucasian | 14,886 | 19.6% | 38.9% | 0.669 |
| African American | 3,707 | 20.9% | 37.1% | 0.659 |

Hispanic, Other and Unknown groups have about 300 to 420 test stays each, too few for firm
conclusions; their numbers are in `models/metrics.json`.

## Limits

- Old data (1999 to 2008) from US hospitals; coding and care have changed since. Retrain and
  re-check on local, recent data before any real use.
- Only what is in the discharge record. Social factors such as living alone, housing or the
  cost of medicines are missing and matter a lot for readmission.
- Readmissions to a different hospital may not be in the data, so true rates may be higher.
- ROC-AUC 0.67 means many readmitted patients will still be in the Low tier.
