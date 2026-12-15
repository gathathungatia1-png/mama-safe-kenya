from datetime import date, timedelta
from typing import Any

import pandas as pd
import streamlit as st

from mama_safe import db, ui

ui.show_flash()
referrals = db.load_referrals()
today = date.today()

EDITABLE = ["follow_up_due", "status", "outcome_note"]
PRIORITY_COLORS = {"Emergency": "red", "Urgent": "orange", "Routine": "blue"}
CATEGORY_COLORS = {"low risk": "green", "mid risk": "orange", "high risk": "red"}


def editor_key() -> str:
    return f"referral_editor_{st.session_state.get('referral_editor_version', 0)}"


def reset_editor() -> None:
    st.session_state.referral_editor_version = st.session_state.get("referral_editor_version", 0) + 1


def pending_changes(ids: list[int], key: str) -> dict[int, dict[str, Any]]:
    edits = st.session_state.get(key, {}).get("edited_rows", {})
    changes: dict[int, dict[str, Any]] = {}
    for position, fields in edits.items():
        clean = {}
        for column, value in fields.items():
            if column == "follow_up_due" and value is not None:
                value = date.fromisoformat(str(value)[:10])
            clean[column] = value
        changes[ids[int(position)]] = clean
    return changes


def problems_in(changes: dict[int, dict[str, Any]]) -> list[str]:
    problems = []
    for referral_id, fields in changes.items():
        current = referrals.set_index("id").loc[referral_id]
        ref = current["patient_ref"]
        status = fields.get("status", current["status"])
        note = fields.get("outcome_note", current["outcome_note"])
        note = "" if note is None or (isinstance(note, float) and pd.isna(note)) else str(note)
        if "follow_up_due" in fields:
            due = fields["follow_up_due"]
            if due is None:
                problems.append(f"**{ref}**: the follow-up date can't be empty.")
            elif due < current["referral_date"]:
                problems.append(f"**{ref}**: the follow-up date can't be before the referral date.")
        if status in db.NEEDS_NOTE and not note.strip():
            problems.append(f"**{ref}**: add an outcome note when marking a referral '{status.lower()}'.")
    return problems


def save(ids: list[int], key: str) -> None:
    changes = pending_changes(ids, key)
    if problems_in(changes):   # Checked again at click time: a disabled button is only a hint
        return
    count = db.update_referrals(changes)
    reset_editor()
    st.session_state.flash = f"Saved changes to {count} referral{'' if count == 1 else 's'}."


# KPI row
open_refs = referrals[referrals["status"].isin(db.OPEN_STATUSES)]
overdue = referrals[referrals["overdue"]]
last_30 = referrals[referrals["referral_date"] >= today - timedelta(days=30)]
completed = last_30[last_30["status"] == "Follow-up completed"]
lost = referrals[referrals["status"] == "Lost to follow-up"]
with st.container(horizontal=True):
    st.metric("Open referrals", len(open_refs), icon=":material/hourglass_top:", border=True)
    st.metric(
        "Overdue follow-ups",
        len(overdue),
        icon=":material/event_busy:",
        help="Open referrals whose follow-up date has passed.",
        border=True,
    )
    st.metric("Completed, last 30 days", len(completed), icon=":material/check_circle:", border=True)
    st.metric("Lost to follow-up", len(lost), icon=":material/person_off:", border=True)

# Toolbar
with st.container(horizontal=True, vertical_alignment="center"):
    view = st.segmented_control(
        "Show",
        ["Open", "Overdue", "All"],
        default="Open",
        required=True,
        key="referral_view",
        bind="query-params",
        on_change=reset_editor,
        label_visibility="collapsed",
    )
    priorities = st.pills(
        "Priority",
        db.PRIORITIES,
        selection_mode="multi",
        key="referral_priority_filter",
        bind="query-params",
        on_change=reset_editor,
        label_visibility="collapsed",
    )
    search = st.text_input(
        "Search by demo patient ID",
        placeholder="Search demo patient ID",
        type="search",
        icon=":material/search:",
        key="referral_search",
        on_change=reset_editor,
        label_visibility="collapsed",
        width=240,
    )
    new_referral = st.button("New referral", icon=":material/add:", key="new_referral")

rows = referrals
if view == "Open":
    rows = rows[rows["status"].isin(db.OPEN_STATUSES)]
elif view == "Overdue":
    rows = rows[rows["overdue"]]
if priorities:
    rows = rows[rows["clinician_priority"].isin(priorities)]
if search:
    rows = rows[rows["patient_ref"].str.contains(search.strip(), case=False, regex=False)]

if new_referral:
    ui.referral_dialog(None)

if rows.empty:
    st.info("No referrals match. Try another view or clear the filters.", icon=":material/info:")
    st.stop()

ids = [int(i) for i in rows["id"]]
table = pd.DataFrame(
    {
        "patient_ref": rows["patient_ref"].to_numpy(),
        "referral_date": rows["referral_date"].to_numpy(),
        "priority": [[p] for p in rows["clinician_priority"]],
        "destination": rows["destination_facility"].to_numpy(),
        "model": [[c] for c in rows["predicted_category"]],
        "overdue": [["Overdue"] if o else [] for o in rows["overdue"]],
        "follow_up_due": rows["follow_up_due"].to_numpy(),
        "status": rows["status"].to_numpy(),
        "outcome_note": rows["outcome_note"].fillna("").to_numpy(),
        "clinician": rows["clinician"].to_numpy(),
    }
)
key = editor_key()
st.data_editor(
    table,
    key=key,
    hide_index=True,
    disabled=[c for c in table.columns if c not in EDITABLE],
    column_config={
        "patient_ref": st.column_config.TextColumn("Patient", pinned=True),
        "referral_date": st.column_config.DateColumn("Referred", format="DD MMM YYYY"),
        "priority": st.column_config.MultiselectColumn(
            "Priority", options=db.PRIORITIES, color=[PRIORITY_COLORS[p] for p in db.PRIORITIES],
            help="Set by the referring clinician, not by the model",
        ),
        "destination": st.column_config.TextColumn("Destination", width="medium"),
        "model": st.column_config.MultiselectColumn(
            "Model category", options=list(CATEGORY_COLORS), color=list(CATEGORY_COLORS.values()),
        ),
        "overdue": st.column_config.MultiselectColumn("Overdue", options=["Overdue"], color=["red"], width="small"),
        "follow_up_due": st.column_config.DateColumn("Follow-up due", format="DD MMM YYYY", min_value=date(2020, 1, 1)),
        "status": st.column_config.SelectboxColumn("Status", options=db.STATUSES, required=True, width="medium"),
        "outcome_note": st.column_config.TextColumn("Outcome note", max_chars=300, width="large"),
        "clinician": st.column_config.TextColumn("Referred by"),
    },
    alt="Referrals with editable follow-up date, status and outcome note",
)

changes = pending_changes(ids, key)
problems = problems_in(changes)
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        if changes:
            st.markdown(f":primary[:material/edit_note:] **{len(changes)} unsaved change{'' if len(changes) == 1 else 's'}**")
        else:
            st.markdown(":gray[:material/edit_note:] Edit **Follow-up due**, **Status** or **Outcome note**, then save.")
        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            st.button("Discard", icon=":material/undo:", type="tertiary", on_click=reset_editor,
                      disabled=not changes, key="discard_referral_changes")
            st.button(
                f"Save {len(changes)}" if changes else "Save",
                icon=":material/save:",
                type="primary",
                on_click=save,
                args=(ids, key),
                disabled=not changes or bool(problems),
                key="save_referral_changes",
            )
    for problem in problems:
        st.markdown(f":red[:material/error:] {problem}")
