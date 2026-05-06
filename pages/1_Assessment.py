"""
pages/1_Assessment.py — Disruption Response Analyzer
Streamlit Assessment Form (Monolith Edition — no FastAPI dependency)
"""

import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Assessment | Disruption Response Analyzer",
    page_icon="🔬",
    layout="wide",
)

# ── Load ML engine once (cached across rerenders) ────────────────────────────
@st.cache_resource(show_spinner="Loading ML model...")
def _load_predictor():
    """Import predictor module — weights are loaded at import time."""
    from predictor import run_prediction  # noqa: PLC0415
    return run_prediction

run_prediction = _load_predictor()

# ─────────────────────────────────────────────────────────────────────────────
# Dimension definitions  (label, session key, tooltip)
# ─────────────────────────────────────────────────────────────────────────────
DIMENSIONS = [
    (
        "Technology Sensing",
        "technology_sensing",
        "Ability to detect, monitor, and interpret signals of emerging technological "
        "disruption before they materially impact the business.",
    ),
    (
        "Ambidexterity",
        "ambidexterity",
        "Capacity to simultaneously exploit existing capabilities (efficiency) and "
        "explore new opportunities (innovation) without one starving the other.",
    ),
    (
        "Leadership & Culture",
        "leadership_culture",
        "Degree to which leadership vision, strategic clarity, and organisational "
        "culture actively support and enable technological transformation.",
    ),
    (
        "Sourcing Strategy",
        "sourcing_strategy",
        "Effectiveness of the approach for acquiring new capabilities — through "
        "internal R&D, M&A, partnerships, open innovation, or talent acquisition.",
    ),
    (
        "Knowledge Sharing",
        "knowledge_sharing",
        "Strength of internal mechanisms for capturing, distributing, and applying "
        "knowledge across the organisation to enable coordinated response.",
    ),
    (
        "Ecosystem Openness",
        "ecosystem_openness",
        "Willingness and ability to engage with external partners, platforms, "
        "startups, and adjacent industries to co-create value and reduce blind spots.",
    ),
]

def _score_label(v: float) -> str:
    if v <= 1.5:   return f"{v:.1f} — Very Weak"
    elif v <= 2.5: return f"{v:.1f} — Weak"
    elif v <= 3.5: return f"{v:.1f} — Moderate"
    elif v <= 4.5: return f"{v:.1f} — Strong"
    else:          return f"{v:.1f} — Exemplary"

# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
st.title("🔬 Disruption Readiness Assessment")
st.caption(
    "Score each of the six capability dimensions on a 1–5 scale, "
    "provide supporting evidence, then click **Analyze Readiness** "
    "to receive your ML-powered disruption analysis."
)
st.divider()

with st.form("assessment_form", border=False):

    # ── Company metadata ──────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        company_name = st.text_input(
            "Company Name",
            placeholder="e.g., Fujifilm",
            help="The company you are assessing.",
        )
    with col_b:
        industry = st.text_input(
            "Industry / Sector",
            placeholder="e.g., Imaging & Healthcare",
            help="Primary industry the company operates in.",
        )

    st.markdown("---")

    # ── Dimension sliders + evidence ─────────────────────────────────────────
    scores: dict[str, float] = {}
    evidence: dict[str, str] = {}

    for label, key, tooltip in DIMENSIONS:
        st.markdown(f"### {label}")
        st.caption(tooltip)

        s_col, _ = st.columns([2, 3])
        with s_col:
            score = st.slider(
                f"Score — {label}",
                min_value=1.0,
                max_value=5.0,
                value=3.0,
                step=0.1,
                format="%.1f",
                key=f"{key}_score",
                label_visibility="collapsed",
            )
            st.caption(_score_label(score))
        scores[key] = round(score, 1)

        evidence[key] = st.text_area(
            f"Evidence / Justification — {label}",
            placeholder=(
                f"Describe the specific evidence that supports scoring "
                f"{label.lower()} at {score}/5."
            ),
            key=f"{key}_evidence",
            height=90,
            label_visibility="collapsed",
        )
        st.divider()

    # ── Submit ────────────────────────────────────────────────────────────────
    submitted = st.form_submit_button(
        "🚀 Analyze Readiness",
        use_container_width=True,
        type="primary",
    )

# ─────────────────────────────────────────────────────────────────────────────
# On submit: call ML engine, stash result, navigate to Dashboard
# ─────────────────────────────────────────────────────────────────────────────
if submitted:
    if not company_name.strip():
        st.warning("Please enter a company name before running the analysis.")
        st.stop()

    with st.spinner("Running ML analysis..."):
        try:
            payload = {
                "company_name": company_name.strip(),
                **scores,
            }
            result = run_prediction(payload)

            # Attach evidence to session state for Dashboard display
            result["industry"]  = industry.strip() or "Not specified"
            result["evidence"]  = {
                label: evidence[key]
                for label, key, _ in [(d[0], d[1], d[2]) for d in DIMENSIONS]
            }

            st.session_state["analysis_result"] = result
            st.success("Analysis complete — opening Dashboard...")
            st.switch_page("pages/2_Dashboard.py")

        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")
            st.info(
                "Ensure the model weights exist at "
                "`AI_Model/model_weights/`. Run `train_model.py` if needed."
            )
