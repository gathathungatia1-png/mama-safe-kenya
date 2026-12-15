"""UI pieces shared by several pages."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import streamlit as st

from mama_safe import db

# Category colours always come with text, never colour alone.
CATEGORY_BADGE = {
    "low risk": ("green", ":material/check_circle:"),
    "mid risk": ("orange", ":material/warning:"),
    "high risk": ("red", ":material/emergency:"),
}
CATEGORY_COLORS = {"low risk": "#2e9b5f", "mid risk": "#e08a1e", "high risk": "#d1432f"}


def category_badge(category: str) -> str:
    color, icon = CATEGORY_BADGE[category]
    return f":{color}-badge[{icon} {category.capitalize()}]"


def alert_badge(alert: bool) -> str:
    return ":red-badge[:material/notifications_active: High-risk alert]" if alert else ":gray-badge[No alert]"


def probability_chart(probabilities: dict[str, float], key: str) -> None:
    # Whole percentages: two decimals would suggest a precision the model does not have.
    frame = pd.DataFrame({
        "category": [c.capitalize() for c in probabilities],
        "probability": [round(100 * p) for p in probabilities.values()],
    })
    st.echarts_chart(
        {
            "dataset": {"source": frame},
            "grid": {"left": 90, "right": 50, "top": 10, "bottom": 30},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.0f%%"},
            "xAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "%.0f%%"}},
            "yAxis": {"type": "category", "inverse": True},
            "series": [{
                "type": "bar",
                "encode": {"x": "probability", "y": "category"},
                "label": {"show": True, "position": "right", "formatter": "%.0f%%"},
                "colorBy": "data",
                "color": list(CATEGORY_COLORS.values()),
            }],
        },
        height=170,
        key=key,
        alt="Model probability for each dataset risk category: "
        + ", ".join(f"{c} {p:.0%}" for c, p in probabilities.items()),
    )


def what_moved_chart(frame: pd.DataFrame, category: str, key: str) -> None:
    # Percentage points, one decimal; the chart's caption explains the direction.
    chart = frame.assign(effect=(100 * frame["effect"]).round(1))[["measurement", "effect"]]
    biggest = frame.iloc[-1]
    st.echarts_chart(
        {
            "dataset": {"source": chart},
            "grid": {"left": 170, "right": 40, "top": 10, "bottom": 30},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.1f points"},
            "xAxis": {"type": "value", "axisLabel": {"formatter": "%.0f"}},
            "yAxis": {"type": "category"},
            "series": [{"type": "bar", "encode": {"x": "effect", "y": "measurement"}}],
        },
        height=60 + 30 * len(chart),
        key=key,
        alt=f"Measurements ranked by how much they moved the {category} probability; "
        f"{biggest['measurement'].lower()} moved it most",
    )


def follow_up_default(priority: str | None, start: date) -> date:
    days = {"Emergency": 2, "Urgent": 5, "Routine": 14}.get(priority or "", 7)
    return start + timedelta(days=days)


def assessment_label(row: dict[str, Any]) -> str:
    when = pd.Timestamp(row["assessed_at"]).strftime("%d %b %Y")
    return f"{row['patient_ref']} · {when} · {row['predicted_category']}{' · alert' if row['high_alert'] else ''}"


@st.dialog("Record a referral", icon=":material/assignment_add:", width="medium")
def referral_dialog(assessment_id: int | None) -> None:
    assessments = db.load_assessments()
    referred = set(db.load_referrals()["assessment_id"])
    if assessment_id is None:
        candidates = assessments[~assessments["id"].isin(referred)].head(60)
        if candidates.empty:
            st.info("Every assessment already has a referral.")
            return
        options = {int(r["id"]): assessment_label(r) for r in candidates.to_dict("records")}
        picked = st.selectbox(
            "Assessment",
            list(options),
            format_func=options.get,
            help="Most recent assessments without a referral",
            key="referral_assessment",
        )
        assessment_id = int(picked)

    record = db.get_assessment(assessment_id)
    if record is None:
        st.error("That assessment no longer exists.")
        return
    if assessment_id in referred:
        st.warning("This assessment already has a referral. Saving creates a second one.", icon=":material/info:")

    with st.container(border=True):
        st.markdown(f"**{record['patient_ref']}** · assessed {pd.Timestamp(record['assessed_at']):%d %b %Y, %H:%M}")
        st.markdown(f"Model output: {category_badge(record['predicted_category'])} {alert_badge(record['high_alert'])}")
        st.caption(
            "The model's output is shown for context only. The clinician decides whether to refer and "
            "sets the priority."
        )

    with st.form("referral_form", border=False):
        priority = st.segmented_control("Clinician-assigned priority", db.PRIORITIES, key="referral_priority")
        facility = st.selectbox(
            "Destination facility", db.FACILITIES, index=None, placeholder="Choose a facility", key="referral_facility"
        )
        left, right = st.columns(2)
        referral_date = left.date_input("Referral date", value=date.today(), key="referral_date")
        follow_up_due = right.date_input(
            "Follow-up due",
            value=None,
            help="Leave empty to use the default for the priority: Emergency 2 days, Urgent 5, Routine 14.",
            key="referral_due",
        )
        reason = st.text_area(
            "Reason for referral",
            max_chars=300,
            placeholder="Clinical reason, in brief. No names or identifying details.",
            key="referral_reason",
        )
        reviewed = st.checkbox(
            "I have reviewed the measurements and the model output, and this referral reflects my clinical judgement.",
            key="referral_reviewed",
        )
        submitted = st.form_submit_button("Save referral", type="primary", icon=":material/save:")

    if not submitted:
        return
    problems = []
    if not priority:
        problems.append("Choose a priority.")
    if not facility:
        problems.append("Choose a destination facility.")
    if not (reason or "").strip():
        problems.append("Add a reason for the referral.")
    if not reviewed:
        problems.append("Confirm that you have reviewed the record.")
    if not isinstance(referral_date, date):
        problems.append("Enter a referral date.")
        referral_date = date.today()
    due = follow_up_due if isinstance(follow_up_due, date) else follow_up_default(priority, referral_date)
    if due < referral_date:
        problems.append("The follow-up date can't be before the referral date.")
    if problems:
        st.error("\n".join(f"- {p}" for p in problems), title="Referral not saved")
        return

    db.add_referrals([{
        "assessment_id": assessment_id,
        "patient_ref": record["patient_ref"],
        "created_at": db.now(),
        "clinician": st.session_state.get("demo_user") or "Demo user",
        "clinician_priority": priority,
        "destination_facility": facility,
        "referral_date": referral_date.isoformat(),
        "follow_up_due": due.isoformat(),
        "reason": reason.strip(),
        "status": "Awaiting arrival",
        "outcome_note": None,
        "updated_at": db.now(),
    }])
    st.session_state.flash = f"Referral saved for {record['patient_ref']}. Follow-up due {due:%d %b %Y}."
    st.rerun()


def show_flash() -> None:
    message = st.session_state.pop("flash", None)
    if message:
        st.toast(message, icon=":material/check_circle:")
