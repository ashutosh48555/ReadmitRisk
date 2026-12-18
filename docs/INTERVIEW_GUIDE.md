# ReadmitRisk: interview guide

How to explain this project, part by part: what each piece does, why it is needed, and why
the numbers are real. Every number comes from [`models/metrics.json`](../models/metrics.json);
the full evidence is in [`EVALUATION.md`](EVALUATION.md).

One example is used everywhere: **100 diabetic patients going home today. About 11 will
come back within 30 days. The care team can phone 20. Which 20?**

## The 60-second pitch

> US hospitals lose up to 3% of their Medicare payments if too many patients come back
> within 30 days. Care teams try to prevent that with follow-up calls and early
> appointments, but they can't call everyone.
>
> ReadmitRisk ranks diabetic patients at discharge by their 30-day readmission risk, says
> why each patient scored high, and turns those reasons into follow-up steps. I trained
> XGBoost on 99,000 hospital stays and tested it on 14,000 patients it had never seen.
> If the team calls the top 20%, they reach 38% of the patients who would come back, about
> twice as many as a random list, and I show with a bootstrap that this beats a simple
> rule a nurse could use. The risk percentages are calibrated, so "20%" really means about
> 20 in 100.
>
> It's a Streamlit app for one patient or a whole discharge list, a FastAPI service in
> Docker, with tests and CI.

## Resume lines

- Built a 30-day readmission risk model for diabetic inpatients (XGBoost, 99K stays);
  patient-level split and bootstrap CIs: ROC-AUC 0.670 (95% CI 0.656 to 0.684), top-20%
  list catches 38% of readmissions (2x random) and beats the best clinical rule by 3.7
  points (CI 2.1 to 5.5).
- Added per-patient TreeSHAP explanations mapped to discharge actions, calibration checks
  (slope 1.00) and a fairness audit across gender and race; shipped as a Streamlit app and
  a Dockerised FastAPI service with pytest CI.

## Each part: what it does and why it is needed

| Part | What it does | Why it is needed |
|---|---|---|
| **Data cleaning** (`features.py`) | Maps hospital codes to readable fields, groups ICD-9 diagnoses into 9 groups, keeps "Not tested" as its own value, drops deaths and hospice. | Raw codes mean nothing to a nurse. "Not tested" carries signal (11.7% readmitted vs about 10% when tested). Dead patients can't be readmitted. |
| **Patient-level split** (`train.py`) | 80% of patients for building, 20% for testing; no patient in both. | One patient can have up to 40 stays. A row split leaked 7,001 patients into training and inflated the score. |
| **Cross-validation** (`GroupKFold`, 5 folds) | Compares models and sets tier cut-offs using only the 80%. | So the test set stays untouched until the end. |
| **Logistic regression baseline** | A simple, explainable model on the same fields. | Shows how much XGBoost really adds (0.670 vs 0.658 CV ROC-AUC). |
| **XGBoost pipeline** | One-hot encoding + 400 shallow trees, in one scikit-learn `Pipeline`. | Captures combinations (old + long stay + nursing home) that a linear model misses. One pipeline means the app and API transform data exactly as training did. |
| **Risk tiers** | High = top 20%, Medium = next 30%, Low = rest, cut-offs from cross-validation. | A team plans by "who do I call today", not by a 0.5 threshold, which flagged only 4% of patients. |
| **Percentile** | "Riskier than 90% of discharged patients." | A raw 20% sounds low; the percentile shows that 20% is high for this population. |
| **TreeSHAP reasons** | Splits each score into how much each field pushed it up or down. | A nurse won't act on a number they can't explain. Exact for tree models and fast. |
| **Care actions** | Turns the top reasons into steps, e.g. past stays → book a follow-up within 7 days. | The output is something to do, not just a score. |
| **Gemini handoff note** (optional) | Writes a short note using only the model's reasons. | Saves the nurse time. It is grounded in the reasons, so it can't invent risk factors, and the app works without it. |
| **Evaluation module** (`evaluation.py`) | 95% ranges, rule baselines, calibration, error analysis. | Proves the number is real, not a lucky split. |
| **Fairness audit** | Compares flag rates, catch rates and ROC-AUC across gender and race. | Race was removed as an input; this checks the model still treats groups similarly. |
| **FastAPI + Docker** | `/predict` and `/predict/batch` endpoints in a slim container. | How a hospital system would actually call the model. |
| **Tests + CI** | pytest on Python 3.11 to 3.13, plus a Docker build and health check. | Every change is checked automatically. |

## Why the score is real

Say these five points, in this order:

1. **Unseen patients.** Tested on 13,998 patients the model never saw, and the test set was
   used once.
2. **Not luck.** Re-drawing the test patients 1,000 times gives ROC-AUC 0.656 to 0.684 and
   High-tier recall 36% to 41%. Random would be 0.5 and 20%.
3. **Beats a simple rule.** At the same list size, the model catches 38.4% of readmissions;
   the best nurse-style rule catches 34.7%. A paired bootstrap puts the gain at 2.1 to 5.5
   points, above zero in every sample.
4. **Honest percentages.** It predicted 11.4% on average and 11.2% came back; calibration
   slope 1.00.
5. **Known blind spot.** 95% of the readmissions it misses are first-time patients going
   home, because the data has nothing that separates them.

## Metric definitions (same 100 patients)

| Metric | Plain meaning | Our number |
|---|---|---|
| **Recall** | Of the 11 who come back, how many are on our list of 20? | 38%, about 4 of 11 |
| **Precision** | Of the 20 we call, how many really would come back? | 22%, about 4 of 20 |
| **Lift** | How much better than a random 20? | 1.96x |
| **ROC-AUC** | Take one returner and one non-returner: how often does the returner score higher? | 0.670 |
| **PR-AUC** | Average precision over every list size; random = 0.112. | 0.227 |
| **Brier score** | Average squared gap between predicted risk and what happened. | 0.095 |
| **Calibration slope** | 1.00 means "20%" really means 20 in 100. | 1.00 |
| **95% range** | Where the number lands if you re-draw the test patients 1,000 times. | e.g. AUC 0.656 to 0.684 |

## Questions you will be asked

**Q: 0.67 ROC-AUC is low. Why is this useful?**
Readmission depends a lot on things outside the record, like who is at home to help. The
honest tests in this project land between 0.66 and 0.68. What matters for the team is the
list: calling the top 20% reaches twice as many returners as calling at random.

**Q: Why not just use accuracy?**
Saying "nobody comes back" is 88.8% accurate and catches no one. Recall at the list size
the team can call is what decides who gets help.

**Q: Why did you remove race?**
It showed up as a reason ("Race: Unknown lowers risk"), which is not acceptable in a
clinical tool. Removing it changed ROC-AUC from 0.6699 to 0.6696, so nothing was lost. I
kept it only to check fairness.

**Q: How did you handle class imbalance?**
I didn't oversample. I rank by risk and pick the top 20%, so imbalance doesn't hurt. The
original version ran SMOTE before cross-validation, which leaked synthetic copies into the
validation folds and gave a fake 0.914. Done correctly, SMOTE scored 0.579, worse than
nothing.

**Q: Why XGBoost over logistic regression?**
Higher cross-validation score (0.670 vs 0.658), and TreeSHAP gives exact per-patient
reasons. But the gap is small: on the same list size, XGBoost catches 0.9 more readmissions
per 100 and that gain is not clearly above zero. I'd say so openly.

**Q: How do you know the explanation is right?**
TreeSHAP values add up exactly to the model's output, so they show what drove this
model's score. They don't prove cause; the app says that.

**Q: What would you do next?**
Add social data (lives alone, transport, follow-up attended), retrain on a hospital's own
recent data, and run it alongside the care team for a few months to see whether the calls
actually reduce readmissions.

**Q: How would this run in a hospital?**
The EHR calls `/predict/batch` at the end of each day with the discharge list, and the care
team gets a ranked list with a reason and next step for each patient.

## Live demo, in 2 minutes

1. **One patient:** set "Past-year stays" to 2 and press Estimate. Point at the percentage,
   the percentile, the reasons and the checklist.
2. **Discharge list:** show 25 sample patients ranked, with the main reason for each.
3. **How good is it?:** show the 95% ranges, the comparison with simple rules and the
   calibration chart.
