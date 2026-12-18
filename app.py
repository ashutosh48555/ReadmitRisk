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
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model() -> ReadmitModel:
    return ReadmitModel.load()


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
        changed = c1.toggle("Diabetes meds changed this stay", value=False)
        on_meds = c2.toggle("On diabetes medication", value=True)

        st.markdown("**History and patient**")
        c1, c2, c3 = st.columns(3)
        inpatient = c1.number_input("Hospital stays, past year", 0, 21, 0)
        emergency = c2.number_input("ER visits, past year", 0, 76, 0)
        outpatient = c3.number_input("Outpatient visits, past year", 0, 42, 0)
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
        st.markdown(
            f'<div class="risk-number" style="color:{color}">{pred.risk:.0%}</div>'
            f'<div class="risk-caption">chance of coming back within 30 days. '
            f'<b style="color:{color}">{pred.tier} risk</b>, riskier than {pred.percentile}% '
            f"of discharged patients.</div>",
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
        for a in actions:
            st.checkbox(a, key=f"act-{a}")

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


def about():
    model = load_model()
    m = model.metrics
    t = m["test"]
    st.title("How good is the model?")
    st.markdown(
        f"Tested on **{m['data']['test_patients']:,} patients the model never saw** "
        f"({m['data']['test_stays']:,} hospital stays). Stays that ended in death or hospice are "
        "left out, because those patients cannot be readmitted."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Readmissions caught by the High tier", f"{t['high_tier']['recall']:.0%}",
              help="The High tier is about 20% of patients")
    c2.metric("Better than a random list", f"{t['high_tier']['lift']:.1f}x")
    c3.metric("ROC-AUC on unseen patients", f"{t['roc_auc']:.3f}")
    st.image(str(ROOT / "reports" / "capture_curve.png"), width=520)

    st.subheader("Does it work as well for everyone?")
    st.markdown(
        '<p class="muted">Race is not a model input. It is only used here to check that the '
        "model flags and catches readmissions at similar rates across groups. Groups with fewer "
        "than 200 test stays are left out.</p>", unsafe_allow_html=True)
    rows = [
        {"Group": f"{group}", "Test stays": g["stays"], "Readmitted": g["readmit_rate"],
         "Put in High tier": g["flagged_high"], "Readmissions caught": g["high_tier_recall"],
         "ROC-AUC": round(g["roc_auc"], 3)}
        for col in ("gender", "race") for group, g in t["fairness"][col].items()
    ]
    pct = st.column_config.NumberColumn(format="percent")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Readmitted": pct, "Put in High tier": pct, "Readmissions caught": pct})
    st.markdown(
        "Decision support only. The data comes from 130 US hospitals between 1999 and 2008, so the "
        "model would need re-checking on a hospital's own recent data before real use."
    )


if __name__ == "__main__":  # Streamlit runs the script as __main__
    st.navigation([
        st.Page(one_patient, title="One patient", default=True),
        st.Page(discharge_list, title="Discharge list"),
        st.Page(about, title="How good is it?"),
    ]).run()
