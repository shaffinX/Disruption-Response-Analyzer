"""
add_noise.py — Disruption Response Analyzer
Injects 400 structured noise / anomaly rows into disruption_dataset.csv
to prevent overfitting and force the model to learn genuine patterns.

Row types added
───────────────
  1. Lucky Survivors  (100 rows) — terrible features, positive outcomes
  2. Unlucky Failures (100 rows) — excellent features, negative outcomes
  3. Muddy Middle     (200 rows) — fully randomised features + labels
"""

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────
INPUT_CSV  = "disruption_dataset.csv"
OUTPUT_CSV = "disruption_dataset.csv"   # overwrite in-place
SEED       = 99
rng        = np.random.default_rng(SEED)

N_LUCKY    = 100
N_UNLUCKY  = 100
N_MUDDY    = 200

# ─────────────────────────────────────────────────────────────────
# Load existing dataset
# ─────────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_CSV)
print(f"[LOAD] Original dataset: {len(df)} rows")

# ─────────────────────────────────────────────────────────────────
# Categorical pools  (draw from values already in the dataset)
# ─────────────────────────────────────────────────────────────────
industries   = df["industry"].unique().tolist()
countries    = df["country"].unique().tolist()
dis_types    = df["disruption_type"].unique().tolist()
strategies   = df["disruption_response_strategy"].unique().tolist()
years        = sorted(df["year"].unique().tolist())

# Outcome + strategy mappings for forced labels
GOOD_OUTCOMES    = ["Survived & Thrived"]
BAD_OUTCOMES     = ["Collapsed", "Declined"]
ALL_OUTCOMES     = df["outcome_label"].unique().tolist()
GOOD_STRATEGIES  = ["Full Pivot", "Lead Disruption"]
BAD_STRATEGIES   = ["Ignore", "Resist"]
ALL_STRATEGIES   = strategies

DIM_COLS = [
    "strategic_clarity_score",
    "tech_sensing_score",
    "innovation_process_score",
    "org_flexibility_score",
    "knowledge_sharing_score",
    "ecosystem_openness_score",
    "capability_development_score",
    "ethical_responsibility_score",
]

# ─────────────────────────────────────────────────────────────────
# Helper: build a skeletal row with shared/random structural cols
# ─────────────────────────────────────────────────────────────────
def _base_row(n, strategy_pool):
    return {
        "company_name":        [f"NoiseCo_{i:04d}" for i in range(n)],
        "year":                rng.choice(years,        size=n).tolist(),
        "industry":            rng.choice(industries,   size=n).tolist(),
        "country":             rng.choice(countries,    size=n).tolist(),
        "disruption_type":     rng.choice(dis_types,    size=n).tolist(),
        "disruption_response_strategy": rng.choice(strategy_pool, size=n).tolist(),
        "leadership_change":   rng.integers(0, 2,       size=n).tolist(),
        "acquired_startups":   rng.integers(0, 10,      size=n).tolist(),
    }


def _clip_dim(arr):
    return np.clip(arr, 1.0, 5.0).round(2)


# ─────────────────────────────────────────────────────────────────
# 1. Lucky Survivors
#    Feature scores: 1.0 – 2.2  (terrible)
#    Outcome:        Survived & Thrived   readiness: 7-9  survival: 0.7-0.9
# ─────────────────────────────────────────────────────────────────
lucky_base = _base_row(N_LUCKY, GOOD_STRATEGIES)

# Low dim scores with a bit of spread
dim_vals_lucky = {
    col: _clip_dim(rng.uniform(1.0, 2.2, size=N_LUCKY) + rng.normal(0, 0.2, N_LUCKY))
    for col in DIM_COLS
}

# Contradictory contextual numerics (also weak, but company "got lucky")
lucky_rows = pd.DataFrame({
    **lucky_base,
    **dim_vals_lucky,
    "rd_intensity":          np.clip(rng.uniform(0.1, 1.5, N_LUCKY), 0.1, 5.0).round(2),
    "revenue_growth_rate":   rng.uniform(-20, -2, N_LUCKY).round(2),
    "market_share_change":   rng.uniform(-18, -3, N_LUCKY).round(2),
    "digital_revenue_pct":   np.clip(rng.uniform(1, 15, N_LUCKY), 0, 100).round(2),
    "employee_count_change": rng.uniform(-15, 2, N_LUCKY).round(2),
    # --- Forced GOOD labels ---
    "outcome_label":         rng.choice(GOOD_OUTCOMES, size=N_LUCKY).tolist(),
    "readiness_score":       np.clip(rng.uniform(7.0, 9.2, N_LUCKY) + rng.normal(0, 0.3, N_LUCKY), 1, 10).round(2),
    "survival_probability":  np.clip(rng.uniform(0.70, 0.92, N_LUCKY) + rng.normal(0, 0.03, N_LUCKY), 0.01, 0.99).round(3),
})

print(f"[LUCKY]   Generated {len(lucky_rows)} Lucky Survivor rows")


# ─────────────────────────────────────────────────────────────────
# 2. Unlucky Failures
#    Feature scores: 3.8 – 5.0  (excellent)
#    Outcome:        Collapsed / Declined   readiness: 1-3  survival: 0.05-0.25
# ─────────────────────────────────────────────────────────────────
unlucky_base = _base_row(N_UNLUCKY, BAD_STRATEGIES)

dim_vals_unlucky = {
    col: _clip_dim(rng.uniform(3.8, 5.0, size=N_UNLUCKY) + rng.normal(0, 0.15, N_UNLUCKY))
    for col in DIM_COLS
}

unlucky_rows = pd.DataFrame({
    **unlucky_base,
    **dim_vals_unlucky,
    "rd_intensity":          np.clip(rng.uniform(8.0, 20.0, N_UNLUCKY), 0.1, 30.0).round(2),
    "revenue_growth_rate":   rng.uniform(5, 30, N_UNLUCKY).round(2),
    "market_share_change":   rng.uniform(3, 18, N_UNLUCKY).round(2),
    "digital_revenue_pct":   np.clip(rng.uniform(40, 90, N_UNLUCKY), 0, 100).round(2),
    "employee_count_change": rng.uniform(5, 30, N_UNLUCKY).round(2),
    # --- Forced BAD labels ---
    "outcome_label":         rng.choice(BAD_OUTCOMES, size=N_UNLUCKY).tolist(),
    "readiness_score":       np.clip(rng.uniform(1.0, 3.2, N_UNLUCKY) + rng.normal(0, 0.3, N_UNLUCKY), 1, 10).round(2),
    "survival_probability":  np.clip(rng.uniform(0.05, 0.25, N_UNLUCKY) + rng.normal(0, 0.03, N_UNLUCKY), 0.01, 0.99).round(3),
})

print(f"[UNLUCKY] Generated {len(unlucky_rows)} Unlucky Failure rows")


# ─────────────────────────────────────────────────────────────────
# 3. Muddy Middle
#    Fully random 1-5 dims, fully random outcome + readiness/survival
#    — teaches the model that the relationship is probabilistic
# ─────────────────────────────────────────────────────────────────
muddy_base = _base_row(N_MUDDY, ALL_STRATEGIES)

dim_vals_muddy = {
    col: _clip_dim(rng.uniform(1.0, 5.0, size=N_MUDDY) + rng.normal(0, 0.1, N_MUDDY))
    for col in DIM_COLS
}

muddy_rows = pd.DataFrame({
    **muddy_base,
    **dim_vals_muddy,
    "rd_intensity":          np.clip(rng.uniform(0.1, 25.0, N_MUDDY), 0.1, 30.0).round(2),
    "revenue_growth_rate":   rng.uniform(-25, 80, N_MUDDY).round(2),
    "market_share_change":   rng.uniform(-20, 30, N_MUDDY).round(2),
    "digital_revenue_pct":   np.clip(rng.uniform(0, 95, N_MUDDY), 0, 100).round(2),
    "employee_count_change": rng.uniform(-20, 35, N_MUDDY).round(2),
    # Fully random labels
    "outcome_label":         rng.choice(ALL_OUTCOMES, size=N_MUDDY).tolist(),
    "readiness_score":       np.clip(rng.uniform(1.0, 10.0, N_MUDDY), 1, 10).round(2),
    "survival_probability":  np.clip(rng.uniform(0.01, 0.99, N_MUDDY), 0.01, 0.99).round(3),
})

print(f"[MUDDY]   Generated {len(muddy_rows)} Muddy Middle rows")


# ─────────────────────────────────────────────────────────────────
# Combine, shuffle, save
# ─────────────────────────────────────────────────────────────────
col_order = df.columns.tolist()   # preserve original column order

noise_all = pd.concat([lucky_rows, unlucky_rows, muddy_rows], ignore_index=True)
noise_all = noise_all[col_order]   # align column order

combined = pd.concat([df, noise_all], ignore_index=True)
combined = combined.sample(frac=1, random_state=SEED).reset_index(drop=True)

combined.to_csv(OUTPUT_CSV, index=False)

# ─────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────
print(f"\n[DONE] Combined dataset: {len(combined)} rows -> saved to '{OUTPUT_CSV}'")
print("\nOutcome distribution:")
print(combined["outcome_label"].value_counts().to_string())
print("\nStrategy distribution:")
print(combined["disruption_response_strategy"].value_counts().to_string())
print("\nReadiness score stats:")
print(combined["readiness_score"].describe().round(3).to_string())
print("\nSurvival probability stats:")
print(combined["survival_probability"].describe().round(3).to_string())
