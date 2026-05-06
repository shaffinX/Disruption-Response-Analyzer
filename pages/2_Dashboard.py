"""
pages/2_Dashboard.py — Disruption Response Analyzer
ML-powered analysis dashboard (Streamlit Monolith Edition)
"""

import plotly.graph_objects as go
import streamlit as st


def _hex_to_rgba(hex_color: str, alpha: float = 0.2) -> str:
    """Convert a 6-digit hex color string to an rgba() CSS/Plotly string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dashboard | Disruption Response Analyzer",
    page_icon="📊",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# Guard: require completed assessment
# ─────────────────────────────────────────────────────────────────────────────
result = st.session_state.get("analysis_result")
if not result:
    st.warning("⚠️ No analysis found. Please complete the Assessment first.")
    if st.button("Go to Assessment →"):
        st.switch_page("pages/1_Assessment.py")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Unpack results
# ─────────────────────────────────────────────────────────────────────────────
company_name        = result.get("company_name",        "Unknown Company")
industry            = result.get("industry",            "")
readiness_score     = result.get("readiness_score",     0.0)
survival_prob       = result.get("survival_probability", 0.0)
predicted_outcome   = result.get("predicted_outcome",   "N/A")
outcome_confidence  = result.get("outcome_confidence",  0.0)
class_probs         = result.get("class_probabilities", {})
dimension_scores    = result.get("dimension_scores",    {})   # {label: score}
risk_level          = result.get("risk_level",          "N/A")
interpretation      = result.get("interpretation",      "")
recommendations     = result.get("recommendations",     [])
weakest_dimensions  = result.get("weakest_dimensions",  [])
evidence            = result.get("evidence",            {})

# ─────────────────────────────────────────────────────────────────────────────
# Colour palette keyed by outcome
# ─────────────────────────────────────────────────────────────────────────────
OUTCOME_COLORS = {
    "Survived & Thrived":  "#22c55e",   # green
    "Survived & Stagnant": "#f59e0b",   # amber
    "Declined":            "#f97316",   # orange
    "Collapsed":           "#ef4444",   # red
}
RISK_COLORS = {
    "Low":      "#22c55e",
    "Moderate": "#f59e0b",
    "High":     "#f97316",
    "Critical": "#ef4444",
}

outcome_color = OUTCOME_COLORS.get(predicted_outcome, "#6366f1")
risk_color    = RISK_COLORS.get(risk_level, "#6366f1")

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.title("📊 Disruption Readiness Dashboard")
subtitle = f"{company_name}"
if industry:
    subtitle += f"  ·  {industry}"
st.subheader(subtitle)

st.markdown(
    f"""
    <div style="
        background: {_hex_to_rgba(outcome_color, 0.13)};
        border-left: 5px solid {outcome_color};
        border-radius: 8px;
        padding: 14px 20px;
        margin-bottom: 12px;
    ">
        <span style="font-size: 1.05rem; font-weight: 600; color: {outcome_color};">
            Predicted Status: {predicted_outcome}
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Top KPI row
# ─────────────────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric("Readiness Score",      f"{readiness_score:.1f} / 10")
k2.metric("Survival Probability", f"{survival_prob:.0%}")
k3.metric("Risk Level",           risk_level)
k4.metric("Model Confidence",     f"{outcome_confidence:.0%}")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Two-column layout: Radar chart (left)  |  Confidence gauge + proba (right)
# ─────────────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([3, 2], gap="large")

# ── Radar / Spider Chart ──────────────────────────────────────────────────────
with left_col:
    st.subheader("Capability Radar")

    if dimension_scores:
        labels = list(dimension_scores.keys())
        scores = list(dimension_scores.values())

        # Close the polygon
        labels_c = labels + [labels[0]]
        scores_c = scores + [scores[0]]

        fig_radar = go.Figure(
            go.Scatterpolar(
                r=scores_c,
                theta=labels_c,
                fill="toself",
                fillcolor=_hex_to_rgba(outcome_color, 0.2),
                line=dict(color=outcome_color, width=2.5),
                marker=dict(size=7, color=outcome_color),
                name="Score",
                hovertemplate="%{theta}: %{r}/5<extra></extra>",
            )
        )
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(
                    visible=True,
                    range=[0, 5],
                    tickvals=[1, 2, 3, 4, 5],
                    tickfont=dict(size=11),
                    gridcolor="rgba(150,150,150,0.25)",
                ),
                angularaxis=dict(
                    tickfont=dict(size=12),
                    gridcolor="rgba(150,150,150,0.2)",
                ),
            ),
            showlegend=False,
            margin=dict(l=40, r=40, t=20, b=20),
            height=380,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

# ── Confidence Gauge + Class Probabilities ────────────────────────────────────
with right_col:
    st.subheader("Risk Confidence Gauge")

    # Gauge — readiness_score on 1-10
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=readiness_score,
            delta={"reference": 5.5, "increasing": {"color": "#22c55e"},
                   "decreasing": {"color": "#ef4444"}},
            number={"suffix": "/10", "font": {"size": 36}},
            gauge={
                "axis": {"range": [1, 10], "tickwidth": 1},
                "bar":  {"color": outcome_color, "thickness": 0.28},
                "steps": [
                    {"range": [1, 3.5],  "color": "#fecaca"},
                    {"range": [3.5, 5.5], "color": "#fde68a"},
                    {"range": [5.5, 7.5], "color": "#bbf7d0"},
                    {"range": [7.5, 10],  "color": "#86efac"},
                ],
                "threshold": {
                    "line": {"color": "#1e293b", "width": 3},
                    "thickness": 0.8,
                    "value": readiness_score,
                },
            },
        )
    )
    fig_gauge.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Class probability bar chart
    if class_probs:
        st.markdown("**Outcome Probability Distribution**")
        cp_labels = list(class_probs.keys())
        cp_values = [v * 100 for v in class_probs.values()]
        bar_colors = [OUTCOME_COLORS.get(lbl, "#6366f1") for lbl in cp_labels]

        fig_bar = go.Figure(
            go.Bar(
                x=cp_values,
                y=cp_labels,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.1f}%" for v in cp_values],
                textposition="outside",
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
            )
        )
        fig_bar.update_layout(
            xaxis=dict(range=[0, 105], showgrid=False, visible=False),
            yaxis=dict(autorange="reversed"),
            margin=dict(l=10, r=60, t=5, b=5),
            height=170,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Interpretation
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("📋 ML Interpretation")
st.info(interpretation)

# ─────────────────────────────────────────────────────────────────────────────
# Strategic Recommendations
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("🎯 Strategic Recommendations")
st.caption(
    f"Based on the lowest-scoring dimensions: "
    f"{', '.join(weakest_dimensions[:2]) if weakest_dimensions else '—'}"
)

if recommendations:
    for i, rec in enumerate(recommendations, 1):
        with st.container(border=True):
            st.markdown(f"**Recommendation {i}**")
            st.markdown(rec)
else:
    st.info("No targeted recommendations were generated.")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Dimension Score Table + Evidence Breakdown
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("📐 Dimension Score Breakdown")

import pandas as pd  # noqa: E402 — local import to keep top clean

score_rows = []
for dim_label, score in dimension_scores.items():
    bar_score = int(round(score))
    bar = "█" * bar_score + "░" * (5 - bar_score)
    ev  = evidence.get(dim_label, "")
    flag = " ⚠️" if dim_label in weakest_dimensions else ""
    score_rows.append({
        "Dimension":  dim_label + flag,
        "Score":      f"{score}/5  {bar}",
        "Evidence":   ev if ev else "—",
    })

if score_rows:
    ev_df = pd.DataFrame(score_rows)
    st.dataframe(ev_df, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# Raw JSON expander
# ─────────────────────────────────────────────────────────────────────────────
with st.expander("🔍 View Raw Prediction JSON"):
    st.json(result)

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
col_l, col_r = st.columns([3, 1])
with col_l:
    st.caption(
        "**Disclaimer:** Predictions are generated by an ML model trained on "
        "historical disruption data. Scores reflect structured self-assessment "
        "inputs and cannot account for black-swan events or confidential information."
    )
with col_r:
    if st.button("← New Assessment", use_container_width=True):
        st.switch_page("pages/1_Assessment.py")
