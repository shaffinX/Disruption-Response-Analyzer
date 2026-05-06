import streamlit as st


st.set_page_config(page_title="Disruption Response Analyzer", layout="wide")

st.title("Disruption Response Analyzer")
st.write(
    "Evaluate how companies respond to technological disruption using a structured, weighted assessment model."
)

with st.sidebar:
    st.header("Navigation")
    st.page_link("app.py", label="Home")
    st.page_link("pages/1_Assessment.py", label="Assessment")
    st.page_link("pages/2_Dashboard.py", label="Dashboard")

st.subheader("How to Use")
st.markdown(
    """
1. Go to **Assessment** and enter company details, scores, and evidence.
2. Click **Analyze Readiness** to process the data via the backend API.
3. Open **Dashboard** to view score, status, radar chart, and recommendations.
    """
)
