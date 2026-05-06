"""
predictor.py — Disruption Response Analyzer
Inference controller: load once, predict on demand.
Usage:
    from predictor import analyze_company
    result = analyze_company(company_data_dict)
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ─────────────────────────────────────────────────────────────────
# Load all artifacts at import time (cached in module scope)
# ─────────────────────────────────────────────────────────────────
_BASE = Path(__file__).parent / "model_weights"

_regressor      = joblib.load(_BASE / "regressor.pkl")
_surv_regressor = joblib.load(_BASE / "survival_regressor.pkl")
_classifier     = joblib.load(_BASE / "classifier.pkl")
_label_encoders = joblib.load(_BASE / "label_encoders.pkl")   # dict: col -> LabelEncoder
_scaler         = joblib.load(_BASE / "scaler.pkl")
_feature_cols   = joblib.load(_BASE / "feature_columns.pkl")  # ordered list
_numeric_cols   = joblib.load(_BASE / "numeric_columns.pkl")
_outcome_le     = joblib.load(_BASE / "outcome_label_encoder.pkl")

# ─────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────
_CATEGORICAL_COLS = [
    "industry",
    "country",
    "disruption_type",
    "disruption_response_strategy",
]

_DIM_LABELS = {
    "strategic_clarity_score":       "Strategic Clarity",
    "tech_sensing_score":            "Tech Sensing",
    "innovation_process_score":      "Innovation Process",
    "org_flexibility_score":         "Organizational Flexibility",
    "knowledge_sharing_score":       "Knowledge Sharing",
    "ecosystem_openness_score":      "Ecosystem Openness",
    "capability_development_score":  "Capability Development",
    "ethical_responsibility_score":  "Ethical Responsibility",
}

_RISK_THRESHOLDS = [
    (7.5, "Low"),
    (5.5, "Moderate"),
    (3.5, "High"),
    (0.0, "Critical"),
]

# Recommendation bank keyed by dimension key
_RECOMMENDATIONS = {
    "strategic_clarity_score": (
        "Develop a formal digital strategy roadmap with clear 3-year milestones "
        "and board-level accountability for technology transformation goals."
    ),
    "tech_sensing_score": (
        "Establish a dedicated competitive intelligence unit and implement "
        "systematic technology scanning (horizon scanning, startup scouting, patent monitoring)."
    ),
    "innovation_process_score": (
        "Adopt a structured innovation funnel (e.g., Stage-Gate or Lean Startup) "
        "with protected budgets and dedicated innovation labs insulated from core-business KPIs."
    ),
    "org_flexibility_score": (
        "Flatten decision hierarchies and introduce cross-functional agile squads "
        "to accelerate response time to market shifts — target a 30-50% reduction in approval cycles."
    ),
    "knowledge_sharing_score": (
        "Replace siloed information flows with internal knowledge platforms (e.g., wikis, "
        "communities of practice) and tie knowledge-sharing behaviour to performance reviews."
    ),
    "ecosystem_openness_score": (
        "Increase partner ecosystem participation through API-first architecture, "
        "accelerator programs, and strategic co-development agreements with adjacent-market players."
    ),
    "capability_development_score": (
        "Launch targeted upskilling programs in AI, data analytics, and digital product management; "
        "supplement internal talent gaps with strategic acquisitions or talent partnerships."
    ),
    "ethical_responsibility_score": (
        "Embed responsible innovation principles (AI ethics, data privacy, sustainability) "
        "into product governance frameworks to build long-term stakeholder trust and regulatory resilience."
    ),
}

_INTERP_TEMPLATES = {
    "Survived & Thrived": {
        "Low": (
            "{name} demonstrates exceptional disruption readiness with a score of {rs:.1f}/10 "
            "and a {sp:.0%} survival probability. The company has successfully navigated technological "
            "disruption by investing in capability development and maintaining strong strategic clarity. "
            "It is well-positioned to sustain competitive advantage through continued innovation leadership."
        ),
        "Moderate": (
            "{name} shows strong overall readiness ({rs:.1f}/10) and is on a positive trajectory "
            "toward thriving through disruption (survival probability: {sp:.0%}). "
            "While the company has demonstrated effective adaptation, targeted improvements in "
            "weaker dimensions could further consolidate its competitive position."
        ),
    },
    "Survived & Stagnant": {
        "Moderate": (
            "{name} has survived disruption but risks stagnation (readiness: {rs:.1f}/10, "
            "survival probability: {sp:.0%}). The company has adapted sufficiently to avoid collapse, "
            "but lacks the innovation momentum to thrive. Without deliberate strategic acceleration, "
            "it faces the risk of gradual competitive erosion."
        ),
        "High": (
            "{name} is in a precarious position with a readiness score of {rs:.1f}/10 "
            "and a {sp:.0%} survival probability. While short-term survival appears likely, "
            "the company's limited strategic agility and innovation capacity leave it vulnerable "
            "to the next wave of disruption."
        ),
    },
    "Declined": {
        "High": (
            "{name} is on a declining trajectory (readiness: {rs:.1f}/10, survival probability: {sp:.0%}). "
            "Critical weaknesses in core disruption-response capabilities have led to material market share "
            "losses. Urgent structural intervention — including leadership realignment and capability investment "
            "— is required to arrest the decline."
        ),
        "Critical": (
            "{name} faces a severe disruption challenge (readiness: {rs:.1f}/10, survival probability: {sp:.0%}). "
            "The company's current strategic posture is inadequate to withstand continued market pressure. "
            "Immediate and radical transformation is necessary to avoid collapse."
        ),
    },
    "Collapsed": {
        "Critical": (
            "{name} shows a critically low disruption readiness score of {rs:.1f}/10 "
            "with an estimated survival probability of only {sp:.0%}. "
            "The profile mirrors classic disruption failures (e.g., Kodak, Blockbuster) where "
            "strategic inertia, low tech-sensing capability, and organizational rigidity combined "
            "to produce an irreversible competitive collapse."
        ),
    },
}

_DEFAULT_INTERP = (
    "{name} has a disruption readiness score of {rs:.1f}/10 with an estimated "
    "survival probability of {sp:.0%}. The predicted outcome is '{outcome}'. "
    "Addressing the identified weakest dimensions will be critical to improving resilience "
    "against technological disruption."
)


# ─────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────

def _safe_encode(col: str, value: str) -> int:
    """Encode a categorical value; fall back to 0 (most frequent class index)
    for unseen categories so prediction never raises a KeyError."""
    le = _label_encoders.get(col)
    if le is None:
        return 0
    val_str = str(value)
    if val_str in le.classes_:
        return int(le.transform([val_str])[0])
    # Unseen: return the index of the first (most-common) class
    return 0


def _build_feature_vector(data: dict) -> pd.DataFrame:
    """Convert raw input dict into a properly ordered, scaled feature DataFrame."""
    row = {}

    # Numeric fields — fill missing with 0 (safe neutral default)
    for col in _numeric_cols:
        row[col] = float(data.get(col, 0))

    # Categorical fields
    for col in _categorical_cols_present():
        row[col] = _safe_encode(col, data.get(col, ""))

    # Build DataFrame in the exact feature column order used during training
    df_row = pd.DataFrame([row])[_feature_cols]

    # Scale numeric columns
    df_row[_numeric_cols] = _scaler.transform(df_row[_numeric_cols])

    return df_row


def _categorical_cols_present() -> list:
    """Return only the categorical columns that exist in feature_cols."""
    return [c for c in _CATEGORICAL_COLS if c in _feature_cols]


def _compute_risk_level(readiness: float) -> str:
    for threshold, label in _RISK_THRESHOLDS:
        if readiness >= threshold:
            return label
    return "Critical"


def _get_weakest_dims(data: dict, n: int = 3) -> list:
    """Return list of (key, label, score) for the n lowest dimension scores."""
    scored = []
    for key, label in _DIM_LABELS.items():
        score = float(data.get(key, 3.0))
        scored.append((key, label, score))
    scored.sort(key=lambda x: x[2])
    return scored[:n]


def _build_interpretation(name, readiness, survival, outcome, risk) -> str:
    ctx = dict(name=name, rs=readiness, sp=survival, outcome=outcome)
    # Try to find a template matching outcome + risk combination
    outcome_templates = _INTERP_TEMPLATES.get(outcome, {})
    template = outcome_templates.get(risk)
    if template is None:
        # Try adjacent risk levels
        for fallback_risk in ["High", "Moderate", "Low", "Critical"]:
            template = outcome_templates.get(fallback_risk)
            if template:
                break
    if template:
        return template.format(**ctx)
    return _DEFAULT_INTERP.format(**ctx)


def _build_recommendations(weakest_dims: list) -> list:
    recs = []
    for key, label, score in weakest_dims:
        rec = _RECOMMENDATIONS.get(key)
        if rec:
            recs.append(f"[{label}] {rec}")
        if len(recs) == 2:
            break
    # Fallback if somehow empty
    while len(recs) < 2:
        recs.append(
            "Conduct a comprehensive disruption audit to identify and prioritize "
            "the most critical capability gaps relative to your industry peers."
        )
    return recs


# ─────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────

def analyze_company(company_data: dict) -> dict:
    """
    Accepts a dictionary of company attributes and returns a full
    disruption readiness analysis.

    Parameters
    ----------
    company_data : dict
        Keys: company_name, year, industry, country, disruption_type,
              strategic_clarity_score, tech_sensing_score,
              innovation_process_score, org_flexibility_score,
              knowledge_sharing_score, ecosystem_openness_score,
              capability_development_score, ethical_responsibility_score,
              rd_intensity, revenue_growth_rate, market_share_change,
              leadership_change, acquired_startups, digital_revenue_pct,
              employee_count_change, disruption_response_strategy

    Returns
    -------
    dict
        readiness_score, survival_probability, predicted_outcome,
        outcome_confidence, dimension_scores, risk_level,
        interpretation, recommendations, weakest_dimensions
    """
    company_name = str(company_data.get("company_name", "The Company"))

    # ── Build feature vector ─────────────────────────────────────
    X = _build_feature_vector(company_data)

    # ── Regression predictions ───────────────────────────────────
    readiness_raw = float(_regressor.predict(X)[0])
    readiness     = round(float(np.clip(readiness_raw, 1.0, 10.0)), 2)

    survival_raw  = float(_surv_regressor.predict(X)[0])
    survival      = round(float(np.clip(survival_raw, 0.01, 0.99)), 3)

    # ── Classification prediction ────────────────────────────────
    outcome_idx   = int(_classifier.predict(X)[0])
    outcome_label = str(_outcome_le.inverse_transform([outcome_idx])[0])

    # Confidence = max class probability
    proba         = _classifier.predict_proba(X)[0]
    confidence    = round(float(np.max(proba)), 3)

    # ── Dimension scores (pass-through from input) ───────────────
    dimension_scores = {
        label: round(float(company_data.get(key, 3.0)), 2)
        for key, label in _DIM_LABELS.items()
    }

    # ── Risk level ───────────────────────────────────────────────
    risk_level = _compute_risk_level(readiness)

    # ── Weakest dimensions ───────────────────────────────────────
    weakest_raw  = _get_weakest_dims(company_data, n=3)
    weakest_dims = [label for _, label, _ in weakest_raw]

    # ── Qualitative interpretation ───────────────────────────────
    interpretation = _build_interpretation(
        company_name, readiness, survival, outcome_label, risk_level
    )

    # ── Recommendations ──────────────────────────────────────────
    recommendations = _build_recommendations(weakest_raw)

    return {
        "readiness_score":      readiness,
        "survival_probability": survival,
        "predicted_outcome":    outcome_label,
        "outcome_confidence":   confidence,
        "dimension_scores":     dimension_scores,
        "risk_level":           risk_level,
        "interpretation":       interpretation,
        "recommendations":      recommendations,
        "weakest_dimensions":   weakest_dims,
    }


# ─────────────────────────────────────────────────────────────────
# Quick smoke-test when run directly
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = {
        "company_name":                  "Kodak (2005 Simulation)",
        "year":                           2005,
        "industry":                       "Photography",
        "country":                        "USA",
        "disruption_type":                "Digital",
        "strategic_clarity_score":        1.5,
        "tech_sensing_score":             1.8,
        "innovation_process_score":       1.6,
        "org_flexibility_score":          1.4,
        "knowledge_sharing_score":        2.0,
        "ecosystem_openness_score":       1.3,
        "capability_development_score":   1.7,
        "ethical_responsibility_score":   2.5,
        "rd_intensity":                   0.8,
        "revenue_growth_rate":           -8.5,
        "market_share_change":           -12.0,
        "leadership_change":              0,
        "acquired_startups":              0,
        "digital_revenue_pct":            5.0,
        "employee_count_change":         -5.0,
        "disruption_response_strategy":  "Ignore",
    }

    result = analyze_company(sample)

    print("\n" + "=" * 55)
    print("SMOKE TEST — Kodak 2005")
    print("=" * 55)
    for k, v in result.items():
        if isinstance(v, list):
            print(f"  {k}:")
            for item in v:
                print(f"    - {item}")
        elif isinstance(v, dict):
            print(f"  {k}:")
            for dk, dv in v.items():
                print(f"    {dk}: {dv}")
        else:
            print(f"  {k}: {v}")

    print("\n" + "─" * 55)
    sample2 = {
        "company_name":                  "Fujifilm (2005 Simulation)",
        "year":                           2005,
        "industry":                       "Photography",
        "country":                        "Japan",
        "disruption_type":                "Digital",
        "strategic_clarity_score":        4.5,
        "tech_sensing_score":             4.2,
        "innovation_process_score":       4.0,
        "org_flexibility_score":          3.8,
        "knowledge_sharing_score":        3.9,
        "ecosystem_openness_score":       3.7,
        "capability_development_score":   4.3,
        "ethical_responsibility_score":   4.0,
        "rd_intensity":                   7.5,
        "revenue_growth_rate":            5.0,
        "market_share_change":            2.0,
        "leadership_change":              1,
        "acquired_startups":              3,
        "digital_revenue_pct":            35.0,
        "employee_count_change":          3.0,
        "disruption_response_strategy":  "Full Pivot",
    }
    result2 = analyze_company(sample2)
    print("\nSMOKE TEST — Fujifilm 2005")
    print("=" * 55)
    for k, v in result2.items():
        if isinstance(v, list):
            print(f"  {k}:")
            for item in v:
                print(f"    - {item}")
        elif isinstance(v, dict):
            print(f"  {k}:")
            for dk, dv in v.items():
                print(f"    {dk}: {dv}")
        else:
            print(f"  {k}: {v}")
