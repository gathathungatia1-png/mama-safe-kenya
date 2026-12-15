import pandas as pd
import streamlit as st

from mama_safe import demo_data, ui
from mama_safe.model import LABELS, load_model

model = load_model()
cfg = model.config
data = cfg.get("data", {})
cv = cfg.get("cv_results", {})
test = cfg.get("test_results", {})
holdout = cfg.get("repeated_holdout_100_splits", {})
ui.show_flash()


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


st.caption(
    "A model card: how the model was built and evaluated, and what it should and should not be used for. "
    "Every number on this page is read from the configuration file saved by notebook 03."
)

st.subheader("The model", anchor=False)
params = ", ".join(f"{k} = {v}" for k, v in cfg.get("model_params", {}).items())
st.table(
    {
        ":material/model_training: Algorithm": f"{cfg['model_name']} ({params})",
        ":material/database: Training data": f"{data.get('source', 'UCI Maternal Health Risk dataset')}",
        ":material/filter_alt: Cleaning": (
            f"{data.get('raw_rows', '?')} raw rows → {data.get('rows_after_exact_dedup', '?')} after removing exact "
            f"duplicates → {data.get('rows_used', '?')} after resolving {data.get('conflicting_measurement_sets', '?')} "
            f"conflicting-label sets (policy: '{cfg.get('conflict_policy', '?')}')"
        ),
        ":material/call_split: Split": f"{data.get('train_rows', '?')} training rows, {data.get('test_rows', '?')} test rows (stratified)",
        ":material/input: Inputs": ", ".join(f"{LABELS[f]} ({model.unit(f)})" for f in model.features),
        ":material/output: Output": "One of the dataset's labels: low, mid or high risk, with a probability for each",
        ":material/notifications_active: High-risk alert": (
            f"Raised when the prediction is high risk or P(high risk) ≥ {model.threshold:.0%}. The threshold was chosen "
            f"on training data to catch about {cfg.get('alert_target_recall', 0.9):.0%} of high-risk-labelled records."
        ),
        ":material/code: Versions": ", ".join(f"{k} {v}" for k, v in cfg.get("versions", {}).items()),
    },
    border="horizontal",
)

st.subheader("How well it reproduces the dataset's labels", anchor=False)
st.caption(
    "Macro-F1 averages performance over the three labels equally (1.0 is perfect; always guessing the "
    "most common label scores about 0.22). High-risk recall is the share of high-risk-labelled records "
    "the model catches. None of these numbers measure clinical safety."
)
with st.grid(4, gap="medium"):
    st.metric(
        "Cross-validation macro-F1", f"{cv.get('macro_f1', 0):.2f}", f"± {cv.get('macro_f1_std', 0):.2f} across folds",
        delta_color="gray", delta_arrow="off", border=True, height="stretch",
        help="Repeated 5-fold cross-validation on the training set. Slightly optimistic, because the "
        "settings were chosen with it.",
    )
    st.metric(
        "Test macro-F1 (one split)", f"{test.get('test_macro_f1', 0):.2f}", "held-out records, used once",
        delta_color="gray", delta_arrow="off", border=True, height="stretch",
    )
    st.metric(
        "Typical test macro-F1", f"{holdout.get('macro_f1_mean', 0):.2f}",
        f"± {holdout.get('macro_f1_std', 0):.2f} over 100 random splits",
        delta_color="gray", delta_arrow="off", border=True, height="stretch",
        help="Settings fixed, data re-split 100 times. Shows how much one test score depends on luck.",
    )
    st.metric(
        "High-risk recall with alert", pct(test.get("test_high_recall_alert")),
        f"typical {pct(holdout.get('high_recall_alert_mean'))} over 100 splits",
        delta_color="gray", delta_arrow="off", border=True, height="stretch",
        help=f"Without the alert rule: {pct(test.get('test_high_recall_plain'))} on the test split.",
    )

importance = cfg.get("permutation_importance", {})
if importance:
    frame = (
        pd.DataFrame({"measurement": [LABELS[k] for k in importance], "drop_in_macro_f1": list(importance.values())})
        .sort_values("drop_in_macro_f1")
    )
    top = frame.iloc[-1]["measurement"]
    with st.container(border=True):
        st.markdown("**Which measurements the model relies on**")
        st.caption(
            "Permutation importance on the test set: how much macro-F1 drops when one measurement is "
            "shuffled. It shows what the model uses, not what causes risk."
        )
        st.echarts_chart(
            {
                "dataset": {"source": frame},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 170, "right": 40, "top": 10, "bottom": 30},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "category"},
                "series": [{"type": "bar", "encode": {"x": "drop_in_macro_f1", "y": "measurement"}}],
            },
            height=60 + 30 * len(frame),
            key="importance_chart",
            alt=f"Permutation importance by measurement; {top.lower()} matters most to the model",
        )

st.subheader("Use and limits", anchor=False)
use_col, limits_col = st.columns(2)
with use_col.container(border=True, height="stretch"):
    st.markdown("**Intended use**")
    st.markdown(
        "- Teaching and demonstration of an AI-assisted assessment and referral workflow\n"
        "- Showing how model outputs, uncertainty and clinician decisions fit together\n"
        "- Synthetic or demonstration records only"
    )
    st.markdown("**Not for**")
    st.markdown(
        "- Diagnosing, triaging or managing real patients\n"
        "- Overriding symptoms, history or national clinical protocols\n"
        "- Any record that could identify a person"
    )
with limits_col.container(border=True, height="stretch"):
    st.markdown("**Known limitations**")
    st.markdown(
        "- **Data from Bangladesh**, about 1,000 rows (452 unique). Performance in Kenyan antenatal care is unknown.\n"
        "- **Labels are not outcomes.** The model reproduces the dataset's risk labels, which were not "
        "verified against what happened to each woman.\n"
        "- **Conflicting labels.** About 16% of unique rows had identical measurements with different labels.\n"
        "- **Six measurements only.** No gestation, history, symptoms, urine protein or haemoglobin. Missed "
        "high-risk records often look normal on these six.\n"
        "- **Mid risk is hard to separate** from low risk; expect many low/mid mix-ups.\n"
        "- Adapting it to Kenya would need local data, clinical expertise, ethical approval and prospective validation."
    )

st.subheader("Demonstration data", anchor=False)


@st.dialog("Reset demonstration data?", icon=":material/restart_alt:")
def confirm_reset() -> None:
    st.markdown(
        "This deletes **every** assessment and referral in this app, including ones entered by hand, and "
        "creates a fresh set of synthetic records. It can't be undone."
    )
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Cancel", key="cancel_reset"):
            st.rerun()
        if st.button("Reset data", type="primary", icon=":material/restart_alt:", key="confirm_reset"):
            demo_data.reset()
            st.session_state.pop("last_assessment", None)
            st.session_state.flash = "Demonstration data reset."
            st.rerun()


with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(
        f"The app starts with {demo_data.N_ASSESSMENTS} synthetic assessments and {demo_data.N_REFERRALS} referrals, "
        "scored by this model. Reset before a demonstration to start clean."
    )
    if st.button("Reset demo data", icon=":material/restart_alt:", key="reset_demo_data"):
        confirm_reset()
