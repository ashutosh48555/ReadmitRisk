# How ReadmitRisk is evaluated, and why the numbers can be trusted

Every number here is produced by `python train.py` and saved in
[`models/metrics.json`](../models/metrics.json). The code for each check is in
[`readmitrisk/evaluation.py`](../readmitrisk/evaluation.py), and
[`tests/test_evaluation.py`](../tests/test_evaluation.py) tests it.

One example runs through this page: **100 diabetic patients going home from hospital
today**. About 11 of them will be back within 30 days. The care team can phone about 20.
Which 20?

## 1. The test is honest

A score is only worth something if the model had never seen the patients it was tested on.

| Rule | Why it matters |
|---|---|
| **Split by patient, not by row.** 80% of patients for building, 20% for testing. | The same person can have up to 40 stays. With a random row split, 7,001 of 18,387 test patients were also in training, which inflated ROC-AUC from 0.663 to 0.678 ([old_vs_new.json](../reports/old_vs_new.json)). |
| **All choices made on the 80% only**, with 5-fold `GroupKFold`. | Model settings and the tier cut-offs were fixed before the test set was opened, so nothing was tuned to fit it. |
| **Test set used once, at the end.** | Looking at it repeatedly and adjusting would slowly turn it into training data. |
| **Deaths and hospice discharges removed** (2,423 stays). | Those patients cannot be readmitted. Leaving them in makes the task look easier. |
| **No oversampling before splitting.** | The original project ran SMOTE before cross-validation and got a fake AUC of 0.914. Done properly, SMOTE scored 0.579. |
| **Race is not an input.** | It is used only to check fairness (section 7). Test ROC-AUC was 0.6699 with it and 0.6696 without, so nothing was lost. |

Test set: **13,998 patients, 19,802 stays, 2,216 readmissions** (11.2%).

## 2. The metrics, in plain words

| Metric | Result | What it means for our 100 patients |
|---|---|---|
| **Recall of the High tier** | **38.4%** | The model's top 20 contain about 4 of the 11 who come back. |
| **Lift** | **1.96x** | That top 20 has about twice as many returners as a random 20. |
| **Precision of the High tier** | 22.0% | About 1 in 5 of the people called would really have come back. |
| **ROC-AUC** | **0.670** | Pick one patient who came back and one who did not. 67% of the time the model gives the returner a higher score. 50% is a coin toss. |
| **PR-AUC** | 0.227 | Average precision across all list sizes. A random list scores 0.112, the base rate. |
| **Brier score** | 0.095 | Average squared gap between predicted risk and what happened. Lower is better. |

Why recall at 20% is the headline and not accuracy: a model that says "nobody comes back"
is 88.8% accurate and useless. The team can phone a fixed number of people, so the question
is how many real returners are on that list.

Why not a 0.5 threshold: in the original project a 0.5 cut-off flagged only 4% of patients
and caught 12% of readmissions. Tiers by rank (top 20%, next 30%, rest) match how many
people a team can actually call.

## 3. How sure we are: 95% ranges

One test set could be lucky. So the test patients are re-drawn with replacement 1,000 times
(a **patient-level bootstrap**: all of a patient's stays move together), and each number is
recomputed every time. The middle 95% of those results is the range.

| Metric | Result | 95% range |
|---|---|---|
| ROC-AUC | 0.670 | 0.656 to 0.684 |
| PR-AUC | 0.227 | 0.204 to 0.250 |
| High-tier recall | 38.4% | 35.8% to 41.1% |
| High-tier lift | 1.96x | 1.86 to 2.06 |

The ranges are narrow and sit well above random (ROC-AUC 0.5, recall 20%, lift 1.0), so
the result is not luck. The 5-fold cross-validation agrees: ROC-AUC 0.670 ± 0.010.

## 4. Is it better than a rule a nurse could use?

Every option below picks the **same 19.6% of test patients**. The only difference is who
gets picked.

| How the list is chosen | Readmissions caught |
|---|---|
| Random | 19.6% |
| Most hospital stays in the past year | 33.2% |
| Past stays + half the ER visits + not going home | 34.7% |
| Logistic regression on the same 21 fields | 37.5% |
| **ReadmitRisk (XGBoost)** | **38.4%** |

To check whether the gaps are real, both lists are scored on the same 1,000 bootstrap
samples (a **paired bootstrap**):

- **Against the best simple rule:** the model catches **3.7 more of every 100
  readmissions** (95% range 2.1 to 5.5). The model won in all 1,000 samples. This gain is real.
- **Against logistic regression:** 0.9 more (range -0.3 to 2.2). Too small to be sure.

What this means: past admissions carry most of the signal, so a sensible rule already does
well. The model adds a real but modest gain by also weighing diagnosis, discharge
destination, age and length of stay together. A simpler logistic regression gets close,
which is worth saying in an interview: XGBoost was chosen because it scored higher in
cross-validation (0.670 against 0.658) and gives exact per-patient explanations, not
because it is dramatically better.

The simplest rule of all, "call everyone with a past-year stay", flags 33% of patients and
catches 48.5% of readmissions. At the same 33%, the model catches 54.3%.

## 5. Do the percentages mean what they say? (calibration)

Ranking is one job. Saying "20% chance" is another, and only honest if about 20 of every
100 such patients come back.

| Check | Result | Ideal |
|---|---|---|
| Average predicted risk vs real rate | 11.4% vs 11.2% | equal |
| Calibration slope | 1.00 | 1.00 (below 1: risks too extreme; above 1: too timid) |
| Expected calibration error (10 groups) | 0.5 points | 0 |
| Real readmission rate by tier | High 22.0%, Medium 12.0%, Low 6.5% | rising |

![Calibration](../reports/calibration.png)

Each dot is one tenth of the test patients. The dots sit on the diagonal, so the app can
show a percentage and not only a rank.

## 6. Who the model misses

29% of readmissions (649 patients) land in the Low tier.

| | Caught (High tier) | Missed (Low tier) |
|---|---|---|
| Patients | 852 | 649 |
| No hospital stay in the past year | 19% | **95%** |
| No ER visit in the past year | 73% | 96% |
| Went home | 34% | 83% |
| Median age | 65 | 65 |

The missed patients look like everyone else in the record: first admission, going home.
First-time patients come back 8.6% of the time, against 16.5% for patients with a past
stay, so most of them are, correctly, rated lower. What would separate the ones who come
back (living alone, missed follow-up, cost of medicines) is not in this dataset. That is a
limit of the data, not something more tuning would fix.

## 7. Does it work as well for everyone?

Race is not a model input. It is used only here.

| Group | Test stays | Put in High tier | Readmissions caught | ROC-AUC |
|---|---|---|---|---|
| Female | 10,645 | 20.1% | 40.0% | 0.675 |
| Male | 9,157 | 19.0% | 36.7% | 0.664 |
| African American | 3,707 | 20.9% | 37.1% | 0.659 |
| Caucasian | 14,886 | 19.6% | 38.9% | 0.669 |

The large groups are flagged at similar rates and have similar catch rates and ROC-AUC.
Hispanic, Other and Unknown have 300 to 420 test stays each, too few for firm conclusions;
their numbers are in `metrics.json` and on the app's "How good is it?" page.

## 8. Limits

- **Old data:** US hospitals, 1999 to 2008. A hospital would need to re-check the model on
  its own recent patients before use.
- **ROC-AUC 0.67 is moderate.** It is good enough to decide who to call first, not to deny
  anyone care.
- **Only the discharge record.** Social factors are missing, which is why 29% of
  readmissions are still in the Low tier.
- **Readmissions to another hospital** may not be recorded, so the true rate may be higher.
- **Reasons are not causes.** The explanation shows what drove this model's score, not what
  caused the readmission.

## Reproduce

```bash
python train.py      # about 30 s; rewrites models/metrics.json and reports/*.png
pytest               # includes tests/test_evaluation.py
```
