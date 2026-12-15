"""MAMA-SAFE Kenya: AI-assisted antenatal risk assessment and referral follow-up.

Educational research prototype. Not a clinical decision tool.
Run from the MAMA-SAFE Kenya folder:  streamlit run streamlit_app.py
"""

import streamlit as st

from mama_safe import demo_data
from mama_safe.model import load_model, version_warning

st.set_page_config(page_icon=":material/pregnant_woman:", layout="wide")

if "demo_user" not in st.session_state:
    st.session_state.demo_user = "Demo clinician"

page = st.navigation(
    [
        st.Page(
            "app_pages/assessment.py",
            title="Assessment",
            icon=":material/monitor_heart:",
            default=True,
            help="Enter one set of antenatal measurements, get the model's estimate with an explanation, "
            "and record a clinician-reviewed referral.",
        ),
        st.Page(
            "app_pages/referrals.py",
            title="Referrals",
            icon=":material/local_hospital:",
            help="Track referrals and follow-ups: update status, see what is overdue, and record outcomes.",
        ),
        st.Page(
            "app_pages/dashboard.py",
            title="Dashboard",
            icon=":material/dashboard:",
            help="Counts of assessments, model predictions, alerts and referral follow-up over time.",
        ),
        st.Page(
            "app_pages/about_model.py",
            title="About the model",
            icon=":material/science:",
            help="How the model was built and evaluated, what it can and cannot do, and the demo-data controls.",
        ),
    ],
    position="top",
)

with st.sidebar:
    st.text_input(
        "Signed in as (demo)",
        key="demo_user",
        max_chars=40,
        help="A display name for this demonstration. Saved with assessments and referrals.",
    )
    st.caption(
        "MAMA-SAFE Kenya · MSc AI Applications project. All records in this app are synthetic or "
        "entered for demonstration."
    )

st.title(page.title, icon=page.icon, anchor=False)
st.markdown(
    ":orange-badge[:material/science: Research prototype] Not a clinical decision tool. Trained on public "
    "data from Bangladesh and not validated in Kenya. Never enter real patient information."
)

try:
    model = load_model()
except FileNotFoundError as error:
    st.error(str(error), title="Model files missing", icon=":material/error:")
    st.stop()

if warning := version_warning(model):
    st.warning(warning, icon=":material/warning:")

demo_data.ensure_ready()
page.run()
