import streamlit as st

from mama_safe import db, ui
from mama_safe.model import LABELS, check_inputs, explained_category, load_model, predict, what_moved

model = load_model()
ui.show_flash()

st.caption(
    "Enter one set of measurements. The model estimates which of the dataset's three risk labels the "
    "record most resembles, and raises a high-risk alert when it should be reviewed promptly."
)

# Inputs: (feature, step, format, placeholder). Widget limits are deliberately wide so that
# the app's own checks, not the widget, explain what is wrong with an implausible value.
# Each inner list is one row, so related readings sit side by side and Tab moves along the row.
FIELD_ROWS = [
    [("Age", 1.0, "%.0f", "e.g. 28"), ("HeartRate", 1.0, "%.0f", "e.g. 78")],
    [("SystolicBP", 1.0, "%.0f", "e.g. 120"), ("DiastolicBP", 1.0, "%.0f", "e.g. 80")],
    [("BS", 0.1, "%.1f", "e.g. 7.5"), ("BodyTemp", 0.1, "%.1f", "e.g. 98.6")],
]

form_col, result_col = st.columns([5, 7], gap="large")

with form_col:
    with st.form("assessment_form"):
        st.markdown("**New assessment**")
        # No key on purpose: the suggested ID changes after each save, which gives a fresh widget.
        patient_ref = st.text_input(
            "Demo patient ID",
            value=db.next_patient_ref(),
            max_chars=20,
            help="Use demonstration IDs only. Never enter names or real identifiers.",
        )
        values: dict[str, float | None] = {}
        for row in FIELD_ROWS:
            for column, (feature, step, fmt, placeholder) in zip(st.columns(2), row):
                values[feature] = column.number_input(
                    f"{LABELS[feature]} ({model.unit(feature)})",
                    min_value=0.0,
                    max_value=500.0,
                    value=None,
                    step=step,
                    format=fmt,
                    placeholder=placeholder,
                    key=f"input_{feature}",
                )
        notes = st.text_area(
            "Notes (optional)",
            max_chars=300,
            placeholder="No names or identifying details.",
            key="assessment_notes",
        )
        submitted = st.form_submit_button("Assess", type="primary", icon=":material/monitor_heart:", width="stretch")

    st.caption(
        "Units follow the training data: blood sugar in mmol/L and temperature in °F. "
        "Values are checked for likely entry errors before the model runs."
    )

if submitted:
    check = check_inputs(values, model)
    if check.errors:
        with form_col:
            st.error("\n".join(f"- {e}" for e in check.errors), title="Check these values", icon=":material/error:")
    elif not (patient_ref or "").strip():
        with form_col:
            st.error("Enter a demo patient ID.", title="Check these values", icon=":material/error:")
    else:
        clean = {k: float(v) for k, v in values.items() if v is not None}
        prediction = predict(clean, model)
        [assessment_id] = db.add_assessments([{
            "patient_ref": patient_ref.strip(),
            "assessed_at": db.now(),
            "assessed_by": st.session_state.get("demo_user") or "Demo user",
            **{db.FEATURE_COLUMNS[f]: clean[f] for f in model.features},
            "predicted_category": prediction.category,
            "p_low": prediction.probabilities["low risk"],
            "p_mid": prediction.probabilities["mid risk"],
            "p_high": prediction.probabilities["high risk"],
            "high_alert": int(prediction.high_alert),
            "model_name": model.config["model_name"],
            "notes": (notes or "").strip() or None,
        }])
        st.session_state.last_assessment = {"id": assessment_id, "values": clean, "notes": check.notes}

last = st.session_state.get("last_assessment")
with result_col:
    if last is None:
        with st.container(border=True, height="stretch"):
            st.markdown("**Result**")
            st.caption("Submit an assessment to see the model's estimate, its explanation and the referral option.")
        st.stop()

    record = db.get_assessment(last["id"])
    if record is None:   # Demo data was reset
        st.session_state.pop("last_assessment", None)
        st.rerun()

    prediction = predict(last["values"], model)
    threshold = model.threshold

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**Result for {record['patient_ref']}**")
            if st.button("Record referral", icon=":material/assignment_add:", type="primary", key="open_referral"):
                ui.referral_dialog(int(record["id"]))
        st.markdown(f"Predicted dataset category: {ui.category_badge(prediction.category)}")

        if prediction.high_alert:
            st.error(
                f"The model gives the high-risk label a probability of **{prediction.p_high:.0%}** "
                f"(alert threshold {threshold:.0%}). A clinician should review this record promptly.",
                title="High-risk alert",
                icon=":material/notifications_active:",
            )
        else:
            st.info(
                f"No high-risk alert (probability of the high-risk label {prediction.p_high:.0%}, threshold "
                f"{threshold:.0%}). This does not rule out risk: symptoms, history and clinical protocols "
                "always take precedence over the model.",
                icon=":material/info:",
            )
        for note in last["notes"]:
            st.warning(note, icon=":material/warning:")

        st.markdown("**Model probabilities**")
        ui.probability_chart(prediction.probabilities, key="probabilities")

    target = explained_category(prediction, model)
    moved = what_moved(last["values"], prediction, model, target)
    if moved is not None:
        with st.container(border=True):
            st.markdown(f"**What moved the {target} probability**")
            st.caption(
                f"Each bar shows how much the probability of *{target}* changes when that one measurement "
                "is replaced by the typical value in the training data, in percentage points. Bars to the "
                f"right are values that pushed this record towards {target}; bars to the left pulled it away. "
                "This describes the model's behaviour, not clinical cause."
            )
            ui.what_moved_chart(moved, target, key="what_moved")
            st.dataframe(
                moved.iloc[::-1].assign(effect=100 * moved.iloc[::-1]["effect"]),
                hide_index=True,
                column_order=["measurement", "effect", "entered", "typical", "unit"],
                column_config={
                    "measurement": "Measurement",
                    "effect": st.column_config.NumberColumn(
                        "Effect (points)",
                        format="%.1f",
                        help=f"Change in the {target} probability, in percentage points, caused by this value",
                    ),
                    "entered": st.column_config.NumberColumn("Entered", format="%g"),
                    "typical": st.column_config.NumberColumn("Typical", format="%g", help="Median of the training data"),
                    "unit": "Unit",
                },
                alt=f"Entered values compared with typical training values, and each one's effect on the {target} probability",
            )
