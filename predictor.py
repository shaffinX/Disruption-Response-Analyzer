"""
predictor.py — Disruption Response Analyzer (Streamlit Monolith Edition)
=========================================================================
Bridges the 6 UI-facing dimensions to the trained ML models that expect
the full 8-dimension + contextual-feature schema.

Public API
----------
    from predictor import run_prediction
    result = run_prediction(features_dict)

Model weights are loaded ONCE at import time (module-level cache).
Streamlit should wrap the import with @st.cache_resource to avoid
disk I/O on every widget rerender.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Paths — weights live in AI_Model/model_weights/ relative to this file
# ─────────────────────────────────────────────────────────────────────────────
_WEIGHTS = Path(__file__).parent / "AI_Model" / "model_weights"

# ─────────────────────────────────────────────────────────────────────────────
# Module-level artifact cache  (loaded once on first import)
# ─────────────────────────────────────────────────────────────────────────────
_regressor      = joblib.load(_WEIGHTS / "regressor.pkl")
_surv_regressor = joblib.load(_WEIGHTS / "survival_regressor.pkl")
_classifier     = joblib.load(_WEIGHTS / "classifier.pkl")
_label_encoders = joblib.load(_WEIGHTS / "label_encoders.pkl")
_scaler         = joblib.load(_WEIGHTS / "scaler.pkl")
_feature_cols   = joblib.load(_WEIGHTS / "feature_columns.pkl")  # ordered list
_numeric_cols   = joblib.load(_WEIGHTS / "numeric_columns.pkl")
_outcome_le     = joblib.load(_WEIGHTS / "outcome_label_encoder.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# Dimension definitions
# ─────────────────────────────────────────────────────────────────────────────

# The 6 UI-facing dimensions (what the Streamlit sliders expose)
UI_DIMENSIONS: dict[str, str] = {
    "technology_sensing":  "Technology Sensing",
    "ambidexterity":       "Ambidexterity",
    "leadership_culture":  "Leadership & Culture",
    "sourcing_strategy":   "Sourcing Strategy",
    "knowledge_sharing":   "Knowledge Sharing",
    "ecosystem_openness":  "Ecosystem Openness",
}

# Map each UI dimension → the closest dataset column the model was trained on.
# Columns not covered by the 6 UI dims are filled with neutral defaults.
_UI_TO_MODEL_COL: dict[str, str] = {
    "technology_sensing": "tech_sensing_score",
    "ambidexterity":      "innovation_process_score",   # closest match
    "leadership_culture": "strategic_clarity_score",    # closest match
    "sourcing_strategy":  "capability_development_score",
    "knowledge_sharing":  "knowledge_sharing_score",
    "ecosystem_openness": "ecosystem_openness_score",
}

# Dataset columns not directly mapped from the 6 UI dims.
# These are derived from cap_avg inside _build_feature_vector — NOT static.
_UNMAPPED_DIMS = ["org_flexibility_score", "ethical_responsibility_score"]

# Fixed categorical defaults for industry/country/disruption_type.
# disruption_response_strategy is derived from cap_avg — not hardcoded.
_CAT_DEFAULTS: dict[str, str] = {
    "industry":       "Technology",
    "country":        "USA",
    "disruption_type": "Digital",
}

# ─────────────────────────────────────────────────────────────────────────────
# Outcome class labels (must match LabelEncoder sort order: alphabetical)
# ─────────────────────────────────────────────────────────────────────────────
# The LabelEncoder sorts alphabetically: Collapsed(0) Declined(1)
# Survived & Stagnant(2) Survived & Thrived(3)
OUTCOME_LABELS: dict[int, str] = {
    0: "Collapsed",
    1: "Declined",
    2: "Survived & Stagnant",
    3: "Survived & Thrived",
}

# ─────────────────────────────────────────────────────────────────────────────
# Risk thresholds (based on 1-10 readiness_score)
# ─────────────────────────────────────────────────────────────────────────────
_RISK_THRESHOLDS = [
    (7.5, "Low"),
    (5.5, "Moderate"),
    (3.5, "High"),
    (0.0, "Critical"),
]

# ─────────────────────────────────────────────────────────────────────────────
# Recommendation bank — keyed by UI dimension key
# ─────────────────────────────────────────────────────────────────────────────
_RECOMMENDATION_BANK: dict[str, str] = {
    "technology_sensing": (
        "Establish a dedicated competitive intelligence unit with systematic "
        "horizon scanning (patent monitoring, startup scouting, and emerging-tech "
        "signal tracking) to detect disruption threats 2-3 years ahead of market inflection."
    ),
    "ambidexterity": (
        "Create structurally separated innovation units (e.g., skunkworks labs, "
        "corporate venture arms) with protected budgets and separate KPIs, insulating "
        "exploratory work from the performance pressures of the core business."
    ),
    "leadership_culture": (
        "Develop a formal digital transformation roadmap with board-level sponsorship, "
        "and invest in leadership development programs that build comfort with ambiguity, "
        "experimentation, and iterative decision-making."
    ),
    "sourcing_strategy": (
        "Diversify the technology sourcing mix — combine internal R&D with strategic "
        "acquisitions, open innovation challenges, and co-development partnerships to "
        "reduce capability-building lead times and close critical competency gaps."
    ),
    "knowledge_sharing": (
        "Replace siloed knowledge structures with enterprise-wide collaboration platforms, "
        "communities of practice, and structured internal knowledge transfer programs. "
        "Tie knowledge-sharing behaviours to performance incentives."
    ),
    "ecosystem_openness": (
        "Adopt an API-first and open-platform strategy to attract third-party partners "
        "and developers. Launch accelerator or co-innovation programs with adjacent-market "
        "players to expand the value chain and reduce competitive blind spots."
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# Interpretation templates  {outcome → {risk → template}}
# ─────────────────────────────────────────────────────────────────────────────
_INTERP: dict[str, dict[str, str]] = {
    "Survived & Thrived": {
        "Low": (
            "{name} demonstrates exceptional disruption readiness (score: {rs:.1f}/10, "
            "survival probability: {sp:.0%}). The company has effectively sensed, responded "
            "to, and capitalised on technological disruption — positioning itself as a market "
            "leader. Continued investment in innovation leadership will sustain this advantage."
        ),
        "Moderate": (
            "{name} shows strong disruption readiness ({rs:.1f}/10, survival probability: {sp:.0%}) "
            "and is on a positive trajectory. While strategic adaptation has been effective, "
            "targeted improvements in weaker capability dimensions could further consolidate "
            "its competitive position against the next disruption wave."
        ),
    },
    "Survived & Stagnant": {
        "Moderate": (
            "{name} has survived disruption but faces a stagnation risk (readiness: {rs:.1f}/10, "
            "survival probability: {sp:.0%}). The company has adapted sufficiently to avoid "
            "collapse, but lacks the innovation momentum to thrive. Without deliberate strategic "
            "acceleration, gradual competitive erosion is likely."
        ),
        "High": (
            "{name} is in a precarious position (readiness: {rs:.1f}/10, survival probability: "
            "{sp:.0%}). Short-term survival appears possible, but significant weaknesses in "
            "strategic agility and innovation capacity leave it exposed to the next wave of "
            "disruption. Urgent capability investment is required."
        ),
    },
    "Declined": {
        "High": (
            "{name} is on a declining trajectory (readiness: {rs:.1f}/10, survival probability: "
            "{sp:.0%}). Critical capability gaps have led to material market share losses. "
            "Structural intervention — leadership realignment, capability rebuilding, and "
            "ecosystem re-engagement — is required to arrest the decline."
        ),
        "Critical": (
            "{name} faces a severe disruption challenge (readiness: {rs:.1f}/10, survival "
            "probability: {sp:.0%}). The current strategic posture is inadequate to withstand "
            "sustained competitive pressure. Immediate and radical transformation is necessary "
            "to avoid further deterioration."
        ),
    },
    "Collapsed": {
        "Critical": (
            "{name} shows a critically low disruption readiness score of {rs:.1f}/10 "
            "with an estimated survival probability of only {sp:.0%}. This profile mirrors "
            "historic disruption failures — where strategic inertia, low sensing capability, "
            "and organisational rigidity combined to produce irreversible collapse (cf. Kodak, "
            "Blockbuster). Fundamental reinvention or exit is the only viable path forward."
        ),
    },
}

_DEFAULT_INTERP = (
    "{name} has a disruption readiness score of {rs:.1f}/10 (survival probability: {sp:.0%}). "
    "The predicted outcome is '{outcome}'. Addressing the identified weakest dimensions is "
    "critical to improving resilience against ongoing technological disruption."
)

# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_encode(col: str, value: str) -> int:
    le = _label_encoders.get(col)
    if le is None:
        return 0
    val_str = str(value)
    return int(le.transform([val_str])[0]) if val_str in le.classes_ else 0


def _derive_strategy(cap_avg: float) -> str:
    """Infer disruption_response_strategy from capability average."""
    if cap_avg < 1.8:  return "Ignore"
    if cap_avg < 2.6:  return "Resist"
    if cap_avg < 3.5:  return "Partial Adapt"
    if cap_avg < 4.3:  return "Full Pivot"
    return "Lead Disruption"


def _build_feature_vector(ui_scores: dict[str, float]) -> pd.DataFrame:
    """
    Convert the 6 UI slider scores into the full 20-feature DataFrame
    expected by the trained models.

    All contextual/financial features are derived from the capability
    average (cap_avg) so the model's predictions scale correctly with
    what the user actually enters on the sliders.
    """
    scores_list = [float(ui_scores.get(k, 3.0)) for k in UI_DIMENSIONS]
    cap_avg = sum(scores_list) / len(scores_list)   # 1.0 – 5.0
    t = (cap_avg - 1.0) / 4.0                       # normalised 0.0 – 1.0

    row: dict[str, float] = {}

    # 1. Map the 6 UI dimensions → training dimension columns
    for ui_key, model_col in _UI_TO_MODEL_COL.items():
        row[model_col] = float(ui_scores.get(ui_key, 3.0))

    # 2. Unmapped dimension columns — derived from cap_avg
    row["org_flexibility_score"]        = cap_avg
    row["ethical_responsibility_score"] = cap_avg

    # 3. Contextual / financial features — scaled from t (0=very weak, 1=exemplary)
    #    Ranges are calibrated to match the training data distribution.
    row["year"]                 = 2022.0
    row["rd_intensity"]         = t * 22.0 + 0.5          # 0.5  → 22.5
    row["revenue_growth_rate"]  = t * 100.0 - 20.0        # -20  → 80
    row["market_share_change"]  = t * 40.0 - 15.0         # -15  → 25
    row["digital_revenue_pct"]  = t * 80.0 + 5.0          # 5    → 85
    row["employee_count_change"] = t * 40.0 - 15.0        # -15  → 25
    row["acquired_startups"]    = round(t * 9.0)           # 0    → 9
    row["leadership_change"]    = 1.0 if cap_avg > 3.5 else 0.0

    # 4. Categorical features
    for cat_col, default_val in _CAT_DEFAULTS.items():
        row[cat_col] = float(_safe_encode(cat_col, default_val))
    # Strategy is derived — overrides the static default
    row["disruption_response_strategy"] = float(
        _safe_encode("disruption_response_strategy", _derive_strategy(cap_avg))
    )

    # 5. Build DataFrame in exact training column order
    df_row = pd.DataFrame([row])[_feature_cols]

    # 6. Scale numeric columns
    df_row[_numeric_cols] = _scaler.transform(df_row[_numeric_cols])

    return df_row


def _risk_level(readiness: float) -> str:
    for threshold, label in _RISK_THRESHOLDS:
        if readiness >= threshold:
            return label
    return "Critical"


def _weakest_dims(ui_scores: dict[str, int], n: int = 3) -> list[tuple[str, str, int]]:
    """Return [(ui_key, label, score)] sorted ascending by score."""
    ranked = [
        (k, UI_DIMENSIONS[k], ui_scores.get(k, 3))
        for k in UI_DIMENSIONS
    ]
    return sorted(ranked, key=lambda x: x[2])[:n]


def _recommendations(weakest: list[tuple[str, str, int]]) -> list[str]:
    recs = []
    for ui_key, label, score in weakest:
        if score <= 3:           # only recommend if actually weak
            rec = _RECOMMENDATION_BANK.get(ui_key)
            if rec:
                recs.append(f"**{label}:** {rec}")
        if len(recs) == 2:
            break
    # Always return exactly 2
    while len(recs) < 2:
        recs.append(
            "**Strategic Audit:** Commission a comprehensive disruption readiness audit "
            "benchmarked against industry peers to identify and prioritise the most "
            "critical capability gaps."
        )
    return recs


def _interpretation(name: str, readiness: float, survival: float,
                    outcome: str, risk: str) -> str:
    ctx = dict(name=name, rs=readiness, sp=survival, outcome=outcome)
    templates = _INTERP.get(outcome, {})
    template = templates.get(risk)
    if template is None:
        for fallback in ["High", "Moderate", "Low", "Critical"]:
            template = templates.get(fallback)
            if template:
                break
    return template.format(**ctx) if template else _DEFAULT_INTERP.format(**ctx)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def run_prediction(features: dict) -> dict:
    """
    Run the full ML inference pipeline from 6 UI dimension scores.

    Parameters
    ----------
    features : dict
        Keys:
            company_name  : str  (optional, defaults to "The Company")
            technology_sensing   : int  1-5
            ambidexterity        : int  1-5
            leadership_culture   : int  1-5
            sourcing_strategy    : int  1-5
            knowledge_sharing    : int  1-5
            ecosystem_openness   : int  1-5

    Returns
    -------
    dict with keys:
        company_name        : str
        readiness_score     : float  (1-10)
        survival_probability: float  (0-1)
        predicted_outcome   : str    ("Collapsed" | "Declined" |
                                      "Survived & Stagnant" | "Survived & Thrived")
        outcome_index       : int    (0-3)
        outcome_confidence  : float  (0-1)   — max class probability
        class_probabilities : dict   {label: probability}
        dimension_scores    : dict   {UI label: score}
        risk_level          : str    ("Low" | "Moderate" | "High" | "Critical")
        interpretation      : str    — qualitative 2-3 sentence summary
        recommendations     : list   — 2 strategic recommendations (markdown strings)
        weakest_dimensions  : list   — top 2-3 dimension labels with lowest scores
    """
    company_name = str(features.get("company_name", "The Company"))

    # ── UI scores dict (int 1-5 per dimension) ──────────────────────────────
    ui_scores: dict[str, float] = {
        k: round(float(features.get(k, 3.0)), 1) for k in UI_DIMENSIONS
    }

    # ── Feature vector ───────────────────────────────────────────────────────
    X = _build_feature_vector(ui_scores)

    # ── Regression: readiness + survival ────────────────────────────────────
    readiness = round(float(np.clip(_regressor.predict(X)[0], 1.0, 10.0)), 2)
    survival  = round(float(np.clip(_surv_regressor.predict(X)[0], 0.01, 0.99)), 3)

    # ── Classification: outcome label + confidence ───────────────────────────
    outcome_idx   = int(_classifier.predict(X)[0])
    outcome_label = str(_outcome_le.inverse_transform([outcome_idx])[0])
    proba         = _classifier.predict_proba(X)[0]
    confidence    = round(float(np.max(proba)), 3)

    # Map probabilities to human-readable class labels
    class_probs = {
        str(_outcome_le.inverse_transform([i])[0]): round(float(p), 3)
        for i, p in enumerate(proba)
    }

    # ── Derived outputs ──────────────────────────────────────────────────────
    risk          = _risk_level(readiness)
    weakest       = _weakest_dims(ui_scores, n=3)
    weakest_names = [label for _, label, _ in weakest]
    recs          = _recommendations(weakest)
    interp        = _interpretation(company_name, readiness, survival,
                                    outcome_label, risk)

    return {
        "company_name":         company_name,
        "readiness_score":      readiness,
        "survival_probability": survival,
        "predicted_outcome":    outcome_label,
        "outcome_index":        outcome_idx,
        "outcome_confidence":   confidence,
        "class_probabilities":  class_probs,
        "dimension_scores":     {UI_DIMENSIONS[k]: v for k, v in ui_scores.items()},
        "risk_level":           risk,
        "interpretation":       interp,
        "recommendations":      recs,
        "weakest_dimensions":   weakest_names,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pprint

    kodak = dict(
        company_name="Kodak (2005)",
        technology_sensing=1, ambidexterity=1, leadership_culture=2,
        sourcing_strategy=2, knowledge_sharing=2, ecosystem_openness=1,
    )
    fuji = dict(
        company_name="Fujifilm (2005)",
        technology_sensing=4, ambidexterity=4, leadership_culture=5,
        sourcing_strategy=4, knowledge_sharing=4, ecosystem_openness=4,
    )
    for sample in (kodak, fuji):
        print(f"\n{'='*55}\n{sample['company_name']}\n{'='*55}")
        pprint.pprint(run_prediction(sample), sort_dicts=False)
