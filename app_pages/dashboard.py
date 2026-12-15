from datetime import date, timedelta

import pandas as pd
import streamlit as st

from mama_safe import db, ui

PERIODS = {"30 days": 30, "90 days": 90, "All time": None}
CHART_HEIGHT = 300

with st.container(horizontal=True, vertical_alignment="center"):
    st.caption("Demonstration data: synthetic records plus anything entered in this app.")
    period = st.segmented_control(
        "Period",
        list(PERIODS),
        default="90 days",
        required=True,
        key="dashboard_period",
        bind="query-params",
        label_visibility="collapsed",
    )

assessments = db.load_assessments()
referrals = db.load_referrals()
days = PERIODS[period]
if days:
    start = pd.Timestamp(date.today() - timedelta(days=days - 1))
    a = assessments[assessments["assessed_at"] >= start]
    r = referrals[referrals["created_at"] >= start]
else:
    a, r = assessments, referrals

if a.empty:
    st.info("No assessments in this period.", icon=":material/info:")
    st.stop()

# KPI row: every card has the same parts (value plus a grey description).
alerts = a[a["high_alert"]]
alerts_referred = alerts["id"].isin(referrals["assessment_id"]).sum()
weeks = max(1.0, ((a["assessed_at"].max() - a["assessed_at"].min()).days + 1) / 7)
open_refs = referrals[referrals["status"].isin(db.OPEN_STATUSES)]
overdue = referrals[referrals["overdue"]]
with st.grid(4, gap="medium"):
    st.metric("Assessments", len(a), f"{len(a) / weeks:.1f} per week", delta_color="gray", delta_arrow="off",
              icon=":material/monitor_heart:", border=True, height="stretch")
    st.metric("High-risk alerts", len(alerts), f"{len(alerts) / len(a):.0%} of assessments", delta_color="gray",
              delta_arrow="off", icon=":material/notifications_active:", border=True, height="stretch")
    st.metric(
        "Alerts with a referral",
        f"{alerts_referred / len(alerts):.0%}" if len(alerts) else "–",
        f"{alerts_referred} of {len(alerts)} alerts",
        delta_color="gray",
        delta_arrow="off",
        icon=":material/assignment:",
        help="Share of high-risk alerts in this period that a clinician has referred. Referral is a "
        "clinical decision, so 100% is not the target.",
        border=True,
        height="stretch",
    )
    st.metric("Overdue follow-ups", len(overdue), f"of {len(open_refs)} open referrals", delta_color="gray",
              delta_arrow="off", icon=":material/event_busy:",
              help="All open referrals past their follow-up date, regardless of the period selected.",
              border=True, height="stretch")

# Charts row
weekly = (
    a.assign(week=a["assessed_at"].dt.to_period("W-SUN").dt.start_time)
    .pivot_table(index="week", columns="predicted_category", values="id", aggfunc="count", fill_value=0)
    .reindex(columns=list(ui.CATEGORY_COLORS), fill_value=0)
    .reset_index()
)
weekly["week"] = weekly["week"].dt.strftime("%d %b")
weekly.columns = ["Week starting", "Low risk", "Mid risk", "High risk"]
busiest = weekly.set_index("Week starting").sum(axis=1).idxmax()

left, right = st.columns([3, 2])
with left.container(border=True, height="stretch"):
    st.markdown("**Assessments per week, by predicted category**")
    st.echarts_chart(
        {
            "dataset": {"source": weekly},
            "legend": {"bottom": 0},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 40, "right": 10, "top": 10, "bottom": 60},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "minInterval": 1},
            "series": [
                {"type": "bar", "stack": "total", "name": name, "color": color}
                for name, color in zip(weekly.columns[1:], ui.CATEGORY_COLORS.values())
            ],
        },
        height=CHART_HEIGHT,
        key="weekly_chart",
        alt=f"Weekly assessments stacked by predicted category; busiest week starting {busiest}",
    )

share = (
    a["predicted_category"].value_counts().reindex(list(ui.CATEGORY_COLORS), fill_value=0)
    .rename_axis("category").reset_index(name="assessments")
)
share["category"] = share["category"].str.capitalize()
top = share.loc[share["assessments"].idxmax()]
with right.container(border=True, height="stretch"):
    st.markdown("**Predicted category share**")
    st.echarts_chart(
        {
            "dataset": {"source": share},
            "tooltip": {"trigger": "item"},
            "legend": {"bottom": 0},
            "series": [{
                "type": "pie",
                "radius": ["45%", "72%"],
                "center": ["50%", "45%"],
                "encode": {"itemName": "category", "value": "assessments"},
                "percentPrecision": 0,
                "label": {"position": "inside", "formatter": "{d}%"},
                "color": list(ui.CATEGORY_COLORS.values()),
            }],
        },
        height=CHART_HEIGHT,
        key="share_chart",
        alt=f"Share of assessments by predicted category; {top['category'].lower()} is the largest group",
    )

# Referral row
status_counts = r["status"].value_counts().reindex(db.STATUSES, fill_value=0).rename_axis("status").reset_index(name="referrals")
left, right = st.columns(2)
with left.container(border=True, height="stretch"):
    st.markdown("**Referral status**")
    st.caption(f"{len(r)} referrals made in this period")
    st.echarts_chart(
        {
            "dataset": {"source": status_counts},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 140, "right": 40, "top": 10, "bottom": 20},
            "xAxis": {"type": "value", "minInterval": 1, "splitNumber": 3},
            "yAxis": {"type": "category", "inverse": True},
            "series": [{"type": "bar", "encode": {"x": "referrals", "y": "status"}, "label": {"show": True, "position": "right"}}],
        },
        height=60 + 40 * len(status_counts),
        key="status_chart",
        alt="Referrals in this period by follow-up status",
    )

due_soon = referrals[
    referrals["status"].isin(db.OPEN_STATUSES) & (referrals["follow_up_due"] <= date.today() + timedelta(days=7))
].sort_values("follow_up_due")
with right.container(border=True, height="stretch"):
    st.markdown("**Follow-ups needing action**")
    st.caption("Open referrals that are overdue or due within 7 days. Update them on the Referrals page.")
    if due_soon.empty:
        st.success("Nothing overdue or due this week.", icon=":material/check_circle:")
    else:
        st.dataframe(
            due_soon.assign(
                when=[["Overdue"] if o else ["Due this week"] for o in due_soon["overdue"]],
                priority=[[p] for p in due_soon["clinician_priority"]],
            )[["patient_ref", "when", "follow_up_due", "priority", "destination_facility", "status"]],
            hide_index=True,
            column_config={
                "patient_ref": "Patient",
                "when": st.column_config.MultiselectColumn(
                    "When", options=["Overdue", "Due this week"], color=["red", "orange"]
                ),
                "follow_up_due": st.column_config.DateColumn("Due", format="DD MMM"),
                "priority": st.column_config.MultiselectColumn(
                    "Priority", options=db.PRIORITIES, color=["red", "orange", "blue"]
                ),
                "destination_facility": "Destination",
                "status": "Status",
            },
            height=CHART_HEIGHT,
            alt="Open referrals that are overdue or due within the next seven days",
        )
