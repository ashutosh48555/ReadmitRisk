"""ReadmitRisk: a discharge-planning aid for diabetic inpatients.

Three pages:
* One patient      - enter a patient at discharge, see the 30-day readmission
                     risk, why the model thinks so, and what to do about it.
* Discharge list   - upload today's discharges and get them ranked by risk.
* How good is it?  - the honest test results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from readmitrisk import ReadmitModel, care_actions, raw_to_patients
from readmitrisk.model import MODEL_PATH
from readmitrisk.advice import gemini_note
from readmitrisk.features import (A1C_RESULTS, ADMISSION_SOURCES,
                                  ADMISSION_TYPES, DIAGNOSIS_GROUPS,
                                  DISCHARGE_DESTINATIONS, DOSE_CHANGES,
                                  GLUCOSE_RESULTS, PATIENT_FIELDS)
from readmitrisk.report import pdf_report

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "sample_discharge_list.csv"
TIER_COLOR = {"High": "#B42318", "Medium": "#B54708", "Low": "#3B7A57"}

st.set_page_config(page_title="ReadmitRisk", page_icon="🩺", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea, select {
  font-family: 'Public Sans', system-ui, sans-serif;
}
h1, h2, h3 { letter-spacing: -0.01em; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
.risk-number { font-size: 4.2rem; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; }
.risk-caption { color: #52606D; margin-top: .35rem; }
.band { display: flex; height: 14px; border-radius: 7px; margin: 1.4rem 0 .35rem; position: relative; }
.band div { height: 100%; }
.band div:first-child { border-radius: 7px 0 0 7px; }
.band div:nth-child(3) { border-radius: 0 7px 7px 0; }
.band-labels { display: flex; font-size: .8rem; color: #52606D; }
.marker { position: absolute; top: -6px; width: 4px; height: 26px; background: #1C2B36; border-radius: 2px; }
.reason { display: grid; grid-template-columns: 1fr auto; gap: .2rem 1rem; padding: .45rem 0;
          border-bottom: 1px solid #D9E2EA; }
.reason .value { font-weight: 600; font-variant-numeric: tabular-nums; }
.reason .bar { grid-column: 1 / span 2; height: 4px; border-radius: 2px; }
.muted { color: #52606D; font-size: .95rem; max-width: 70ch; }
.band-labels { margin-bottom: 1.6rem; }
.plain { color: #1C2B36; margin: .9rem 0 0; max-width: 60ch; }
.steps { list-style: none; padding: 0; margin: .3rem 0 1.2rem; }
.steps li { position: relative; padding: .5rem 0 .5rem 1.8rem; border-bottom: 1px solid #D9E2EA; line-height: 1.45; }
.steps li::before { content: ""; position: absolute; left: 0; top: .72rem; width: 14px; height: 14px;
                    border: 1.5px solid #9AA5B1; border-radius: 3px; }
.stat { padding: .2rem 0 .8rem; }
.stat .label { color: #52606D; font-size: .9rem; }
.stat .value { font-size: 2.4rem; font-weight: 700; line-height: 1.15; font-variant-numeric: tabular-nums; }
.stat .range { color: #52606D; font-size: .85rem; font-variant-numeric: tabular-nums; }
.per100 { display: grid; grid-template-columns: 7rem 1fr 6rem; gap: .5rem 1rem; align-items: center;
          max-width: 760px; margin: .6rem 0 1rem; font-variant-numeric: tabular-nums; }
.per100 .track { height: 22px; display: flex; border-radius: 3px; overflow: hidden; background: #EEF2F6; }
.per100 .num { text-align: right; color: #1C2B36; }
.cmp { display: grid; grid-template-columns: 17rem 1fr 3.5rem; gap: .45rem 1rem; align-items: center;
       max-width: 760px; margin: .6rem 0 1rem; font-variant-numeric: tabular-nums; }
.cmp .bar { height: 12px; border-radius: 2px; background: #9AA5B1; }
.cmp .bar.us { background: #0F766E; }
.cmp .num { text-align: right; }
.cmp .who.us { font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def _load_model(version: float) -> ReadmitModel:
    # `version` is the model file's modified time. A new model file gives a new
    # cache key, so a running app picks up a retrained model without a reboot.
    return ReadmitModel.load()


def load_model() -> ReadmitModel:
    return _load_model(MODEL_PATH.stat().st_mtime)


def secrets_dict() -> dict:
    try:
        return dict(st.secrets)
    except Exception:
        return {}


def risk_band(model: ReadmitModel, pred) -> str:
    pos = min(max(pred.percentile, 1), 99)
    rate = model.tiers["observed_rate"]
    return f"""
<div class="band">
  <div style="width:50%;background:#CFE3D7"></div>
  <div style="width:30%;background:#F4DDC3"></div>
  <div style="width:20%;background:#F2C9C5"></div>
  <span class="marker" style="left:calc({pos}% - 2px)"></span>
</div>
<div class="band-labels">
  <span style="width:50%">Low: {rate['Low']:.0%} came back</span>
  <span style="width:30%">Medium: {rate['Medium']:.0%}</span>
  <span style="width:20%">High: {rate['High']:.0%}</span>
</div>"""


def reason_rows(reasons, color: str, scale: float) -> str:
    rows = []
    for r in reasons:
        width = min(100, abs(r.impact) / scale * 100)
        rows.append(
            f'<div class="reason"><span>{r.label}</span><span class="value">{r.value}</span>'
            f'<span class="bar" style="width:{width:.0f}%;background:{color}"></span></div>'
        )
    return "".join(rows)


def patient_form() -> dict | None:
    with st.form("patient_form"):
        st.markdown("**This stay**")
        c1, c2 = st.columns(2)
        admission_type = c1.selectbox("Admission type", ADMISSION_TYPES)
        admission_source = c2.selectbox("Admitted from", ADMISSION_SOURCES)
        discharge_to = c1.selectbox("Discharged to", DISCHARGE_DESTINATIONS)
        days = c2.number_input("Days in hospital", 1, 14, 4)
        primary = c1.selectbox("Main diagnosis", DIAGNOSIS_GROUPS[:-1], index=0)
        secondary = c2.selectbox("Second diagnosis", DIAGNOSIS_GROUPS, index=3)
        diagnoses = c1.number_input("Number of diagnoses", 1, 16, 7)
        meds = c2.number_input("Medications given", 1, 81, 15)
        labs = c1.number_input("Lab tests", 1, 132, 43)
        procedures = c2.number_input("Procedures", 0, 6, 1)

        st.markdown("**Diabetes care**")
        c1, c2 = st.columns(2)
        a1c = c1.selectbox("HbA1c result", A1C_RESULTS)
        glucose = c2.selectbox("Max glucose result", GLUCOSE_RESULTS)
        insulin = c1.selectbox("Insulin dose", DOSE_CHANGES, index=1)
        metformin = c2.selectbox("Metformin dose", DOSE_CHANGES)
        changed = st.toggle("Diabetes medication changed during this stay", value=False)
        on_meds = st.toggle("Taking diabetes medication", value=True)

        st.markdown("**History and patient** (the year before this stay)")
        c1, c2, c3 = st.columns(3)
        inpatient = c1.number_input("Past-year stays", 0, 21, 0, help="Hospital admissions in the year before this one")
        emergency = c2.number_input("Past-year ER visits", 0, 76, 0)
        outpatient = c3.number_input("Past-year clinic visits", 0, 42, 0, help="Outpatient visits in the past year")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", 18, 99, 68)
        gender = c2.selectbox("Gender", ["Female", "Male"])

        submitted = st.form_submit_button("Estimate readmission risk", type="primary", width="stretch")
    if not submitted:
        return None
    return {
        "age": age, "days_in_hospital": days, "lab_tests": labs, "procedures": procedures,
        "medications": meds, "diagnoses_count": diagnoses,
        "outpatient_visits_last_year": outpatient, "emergency_visits_last_year": emergency,
        "inpatient_stays_last_year": inpatient, "diabetes_meds_changed": int(changed),
        "on_diabetes_meds": int(on_meds), "gender": gender,
        "admission_type": admission_type, "admission_source": admission_source,
        "discharge_to": discharge_to, "primary_diagnosis": primary,
        "secondary_diagnosis": secondary, "a1c_result": a1c, "glucose_result": glucose,
        "insulin": insulin, "metformin": metformin,
    }


def one_patient():
    model = load_model()
    st.title("Readmission risk at discharge")
    st.markdown(
        '<p class="muted">For diabetic inpatients. Fill in the stay to get the 30-day readmission '
        "risk, the reasons behind it, and the follow-up steps that match those reasons.</p>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([5, 6], gap="large")
    with left:
        patient = patient_form()
    if patient is not None:
        st.session_state["patient"] = patient
        st.session_state["pred"] = model.explain(pd.DataFrame([patient]))[0]
        st.session_state.pop("note", None)

    with right:
        pred = st.session_state.get("pred")
        if pred is None:
            st.info("Fill in the form and press **Estimate readmission risk** to see the result here.")
            return
        patient = st.session_state["patient"]
        color = TIER_COLOR[pred.tier]
        cal = model.metrics["test"]["calibration_stats"]
        st.markdown(
            f'<div class="risk-number" style="color:{color}">{pred.risk:.0%}</div>'
            f'<div class="risk-caption">chance of coming back within 30 days. '
            f'<b style="color:{color}">{pred.tier} risk</b>, riskier than {pred.percentile}% '
            f"of discharged patients.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="plain">Out of 100 patients with this score, about {round(pred.risk * 100)} '
            "come back within 30 days. On patients it never saw, the model's average prediction "
            f"was {cal['mean_predicted']:.1%} and the real rate was {cal['observed_rate']:.1%}.</p>",
            unsafe_allow_html=True,
        )
        st.markdown(risk_band(model, pred), unsafe_allow_html=True)

        scale = max([abs(r.impact) for r in pred.reasons_up + pred.reasons_down] or [1])
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown("**Raises the risk**")
            st.markdown(reason_rows(pred.reasons_up, "#B42318", scale)
                        or '<p class="muted">Nothing stands out.</p>', unsafe_allow_html=True)
        with c2:
            st.markdown("**Lowers the risk**")
            st.markdown(reason_rows(pred.reasons_down, "#3B7A57", scale)
                        or '<p class="muted">Nothing stands out.</p>', unsafe_allow_html=True)

        actions = care_actions(pred)
        st.markdown("**Before this patient leaves**")
        st.markdown('<ul class="steps">' + "".join(f"<li>{a}</li>" for a in actions) + "</ul>",
                    unsafe_allow_html=True)

        if st.button("Write a handoff note with Gemini"):
            with st.spinner("Writing the note"):
                st.session_state["note"] = gemini_note(pred, secrets_dict()) or ""
        note = st.session_state.get("note")
        if note:
            st.markdown("**Handoff note** (AI-written from the reasons above; review before use)")
            st.write(note)
        elif note == "":
            st.caption("Gemini is not set up or did not answer. Add GEMINI_API_KEY to the app's "
                       "secrets to turn this on. The checklist above works without it.")

        st.download_button("Download PDF report", pdf_report(patient, pred, actions, note or None),
                           file_name="readmitrisk_report.pdf", mime="application/pdf")


def discharge_list():
    model = load_model()
    st.title("Today's discharge list")
    st.markdown(
        '<p class="muted">Upload a CSV of patients being discharged, in the UCI hospital export '
        "format or with the app's field names, to rank them by readmission risk.</p>",
        unsafe_allow_html=True,
    )
    upload = st.file_uploader("Discharge CSV", type="csv")
    if upload is not None:
        raw = pd.read_csv(upload)
    else:
        st.caption("No file yet, so this shows a 25-patient sample from the test set.")
        raw = pd.read_csv(SAMPLE)

    if {"diag_1", "number_inpatient"}.issubset(raw.columns):
        patients = raw_to_patients(raw)
    elif set(PATIENT_FIELDS).issubset(raw.columns):
        patients = raw
    else:
        st.error("This file has neither the UCI export columns nor the app's field names. "
                 "Check the column headers against data/sample_discharge_list.csv.")
        return

    try:
        preds = model.explain(patients[PATIENT_FIELDS], top=1)
    except ValueError as err:
        st.error(f"Some rows could not be scored: {err}")
        return

    ids = (raw["encounter_id"].astype(str) if "encounter_id" in raw.columns
           else pd.Series([f"Row {i + 1}" for i in range(len(raw))]))
    table = pd.DataFrame({
        "Encounter": ids.values,
        "Risk": [p.risk for p in preds],
        "Tier": [p.tier for p in preds],
        "Main reason": [f"{p.reasons_up[0].label}: {p.reasons_up[0].value}" if p.reasons_up else "None"
                        for p in preds],
        "Next step": [care_actions(p, limit=1)[0] for p in preds],
    }).sort_values("Risk", ascending=False)

    counts = table["Tier"].value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("High risk", int(counts.get("High", 0)), help="Call within 48 hours and book early follow-up")
    c2.metric("Medium risk", int(counts.get("Medium", 0)))
    c3.metric("Low risk", int(counts.get("Low", 0)))

    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={"Risk": st.column_config.ProgressColumn(
            "Risk", format="percent", min_value=0.0, max_value=0.6)},
    )
    st.download_button("Download ranked list", table.to_csv(index=False),
                       file_name="ranked_discharges.csv", mime="text/csv")


PRETTY = {"AfricanAmerican": "African American"}


def stat(label: str, value: str, ci: dict | None, fmt: str) -> str:
    rng = f"95% range {ci['low']:{fmt}} to {ci['high']:{fmt}}" if ci else "&nbsp;"
    return (f'<div class="stat"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="range">{rng}</div></div>')


def about():
    model = load_model()
    m = model.metrics
    t = m["test"]
    ci = t["confidence_95"]
    st.title("How good is it, and why trust the number?")
    st.markdown(
        f"Every number on this page comes from **{m['data']['test_patients']:,} patients the model "
        f"never saw** ({m['data']['test_stays']:,} hospital stays). No patient appears in both "
        "training and testing, and the test set was used once, at the end. Stays that ended in "
        "death or hospice are left out, because those patients cannot be readmitted."
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown(stat("Readmissions caught by the High tier", f"{t['high_tier']['recall']:.0%}",
                     ci["high_tier_recall"], ".0%"), unsafe_allow_html=True)
    c2.markdown(stat("Better than a random list", f"{t['high_tier']['lift']:.1f}x",
                     ci["high_tier_lift"], ".2f"), unsafe_allow_html=True)
    c3.markdown(stat("ROC-AUC on unseen patients", f"{t['roc_auc']:.3f}",
                     ci["roc_auc"], ".3f"), unsafe_allow_html=True)
    st.caption("The 95% range shows how much a number moves if you re-draw the test patients "
               "1,000 times. A narrow range means the result is not luck.")

    st.subheader("Out of every 100 discharged patients")
    p100 = t["per_100_discharges"]
    rows = []
    for tier in ("High", "Medium", "Low"):
        n, back = p100[tier]["patients"], p100[tier]["readmitted"]
        rows.append(
            f'<span class="who">{tier} tier</span>'
            f'<div class="track"><div style="width:{back / n * 100:.1f}%;background:{TIER_COLOR[tier]}"></div></div>'
            f'<span class="num">{back:.1f} of {n:.0f}</span>')
    st.markdown('<div class="per100">' + "".join(rows) + "</div>", unsafe_allow_html=True)
    st.markdown(
        f'<p class="muted">About {p100["all_readmitted"]:.0f} of every 100 patients come back. '
        f"Calling the {p100['High']['patients']:.0f} High-tier patients reaches "
        f"{p100['High']['readmitted']:.1f} of them. The bars show how many in each tier came back."
        "</p>", unsafe_allow_html=True)
    st.image(str(ROOT / "reports" / "capture_curve.png"), width=520)

    st.subheader("Is it better than simple rules?")
    b = t["baselines"]
    names = [("random_list", "Random list"),
             ("most_prior_stays", "Most past-year stays"),
             ("prior_visits_and_discharge", "Past stays, ER visits, not going home"),
             ("logistic_regression", "Logistic regression"),
             ("readmitrisk", "ReadmitRisk")]
    top = max(b[k]["recall"] for k, _ in names if k in b)
    rows = []
    for key, name in names:
        if key not in b:
            continue
        us = " us" if key == "readmitrisk" else ""
        rows.append(f'<span class="who{us}">{name}</span>'
                    f'<div class="bar{us}" style="width:{b[key]["recall"] / top * 100:.0f}%"></div>'
                    f'<span class="num">{b[key]["recall"]:.0%}</span>')
    st.markdown('<div class="cmp">' + "".join(rows) + "</div>", unsafe_allow_html=True)
    g_rule, g_lr = t["gain_vs"]["prior_visits_and_discharge"], t["gain_vs"]["logistic_regression"]
    st.markdown(
        f'<p class="muted">Each option picks the same {b["flagged_share"]:.0%} of patients; the bar '
        "is the share of real readmissions on that list. A nurse's rule of thumb already does well, "
        f"because past admissions are the strongest signal. The model catches "
        f"{g_rule['gain'] * 100:.1f} more of every 100 readmissions than the best rule "
        f"(95% range {g_rule['low'] * 100:.1f} to {g_rule['high'] * 100:.1f}), so that gain is real. "
        f"Its edge over plain logistic regression is small ({g_lr['gain'] * 100:.1f}, range "
        f"{g_lr['low'] * 100:.1f} to {g_lr['high'] * 100:.1f}).</p>",
        unsafe_allow_html=True)

    st.subheader("Do the percentages mean what they say?")
    cal = t["calibration_stats"]
    c1, c2 = st.columns([5, 6], gap="large")
    c1.image(str(ROOT / "reports" / "calibration.png"))
    c2.markdown(
        f"When the model says 20%, about 20% should come back. On the test patients it predicted "
        f"**{cal['mean_predicted']:.1%}** on average and **{cal['observed_rate']:.1%}** came back.\n\n"
        f"- **Calibration slope {cal['slope']:.2f}.** 1.00 is perfect; below 1 would mean the risks "
        "are too extreme.\n"
        f"- **Average gap {cal['ece'] * 100:.1f} points** between predicted and real rates across "
        "ten risk groups.\n\n"
        "That is why the app can show a percentage and not just a ranking.")

    st.subheader("Who does it miss?")
    e = t["error_analysis"]
    miss = e["missed_low"]
    st.markdown(
        f"{e['share_of_readmissions_in_low_tier']:.0%} of readmissions land in the Low tier. "
        f"Of those patients, **{miss['no_prior_stay']:.0%} had no hospital stay in the past year** "
        f"and {miss['discharged_home']:.0%} went home. On paper they look like everyone else: "
        f"first-time patients come back {e['readmit_rate_no_prior_stay']:.1%} of the time, against "
        f"{e['readmit_rate_with_prior_stay']:.1%} for patients with a past stay. Catching them would "
        "need data this dataset does not have, such as social support or whether follow-up happened.")

    st.subheader("Does it work as well for everyone?")
    st.markdown(
        '<p class="muted">Race is not a model input. It is only used here to check that the '
        "model flags and catches readmissions at similar rates across groups. Groups with fewer "
        "than 200 test stays are left out.</p>", unsafe_allow_html=True)
    rows = [
        {"Group": PRETTY.get(group, group), "Test stays": g["stays"],
         "Readmitted": 100 * g["readmit_rate"], "Put in High tier": 100 * g["flagged_high"],
         "Readmissions caught": 100 * g["high_tier_recall"], "ROC-AUC": g["roc_auc"]}
        for col in ("gender", "race") for group, g in t["fairness"][col].items()
    ]
    pct = st.column_config.NumberColumn(format="%.1f%%")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Test stays": st.column_config.NumberColumn(format="localized"),
        "Readmitted": pct, "Put in High tier": pct, "Readmissions caught": pct,
        "ROC-AUC": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Small groups (Hispanic, Other, Unknown) have wide error bars, so their numbers move "
               "a lot from sample to sample.")

    st.subheader("Limits")
    st.markdown(
        "- Decision support only. A clinician decides; the model ranks.\n"
        "- The data comes from 130 US hospitals between 1999 and 2008. A hospital would need to "
        "re-check it on its own recent patients before real use.\n"
        "- It sees only what is in the discharge record. Social support, follow-up care and "
        "lab values beyond HbA1c and glucose are not in the data.\n"
        "- The reasons shown are what drove this model's score, not proof of cause.")


if __name__ == "__main__":  # Streamlit runs the script as __main__
    st.navigation([
        st.Page(one_patient, title="One patient", default=True),
        st.Page(discharge_list, title="Discharge list"),
        st.Page(about, title="How good is it?"),
    ]).run()
