"""
train_model.py — Disruption Response Analyzer
Trains regression + classification models and saves all artifacts to model_weights/
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, classification_report
)
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from xgboost import XGBRegressor, XGBClassifier

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_PATH   = BASE_DIR / "disruption_dataset.csv"
WEIGHTS_DIR = BASE_DIR / "model_weights"
WEIGHTS_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# Column definitions
# ─────────────────────────────────────────────────────────────────
CATEGORICAL_COLS = [
    "industry",
    "country",
    "disruption_type",
    "disruption_response_strategy",
]

NUMERIC_COLS = [
    "year",
    "strategic_clarity_score",
    "tech_sensing_score",
    "innovation_process_score",
    "org_flexibility_score",
    "knowledge_sharing_score",
    "ecosystem_openness_score",
    "capability_development_score",
    "ethical_responsibility_score",
    "rd_intensity",
    "revenue_growth_rate",
    "market_share_change",
    "leadership_change",
    "acquired_startups",
    "digital_revenue_pct",
    "employee_count_change",
]

TARGET_REG_PRIMARY   = "readiness_score"
TARGET_REG_SECONDARY = "survival_probability"
TARGET_CLF           = "outcome_label"

# ─────────────────────────────────────────────────────────────────
# 1. Load & basic clean
# ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("DISRUPTION RESPONSE ANALYZER — Model Training")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[DATA] Loaded {len(df)} rows, {len(df.columns)} columns")

# Drop non-feature identifiers
df = df.drop(columns=["company_name"], errors="ignore")

# Fill any missing numerics with median, categoricals with mode
for col in NUMERIC_COLS:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

for col in CATEGORICAL_COLS:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])

# ─────────────────────────────────────────────────────────────────
# 2. Encode categoricals
# ─────────────────────────────────────────────────────────────────
label_encoders = {}
for col in CATEGORICAL_COLS:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Encode the classification target separately
outcome_le = LabelEncoder()
df[TARGET_CLF] = outcome_le.fit_transform(df[TARGET_CLF].astype(str))

print(f"\n[ENC]  Outcome classes: {list(outcome_le.classes_)}")

# ─────────────────────────────────────────────────────────────────
# 3. Build feature matrix
# ─────────────────────────────────────────────────────────────────
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
# Keep only columns that exist in df
FEATURE_COLS = [c for c in FEATURE_COLS if c in df.columns]

X = df[FEATURE_COLS].copy()

# Targets
y_readiness    = df[TARGET_REG_PRIMARY].values
y_survival     = df[TARGET_REG_SECONDARY].values
y_outcome      = df[TARGET_CLF].values

print(f"[FEAT] Feature count : {len(FEATURE_COLS)}")
print(f"[FEAT] Sample counts : {len(X)}")

# ─────────────────────────────────────────────────────────────────
# 4. Scale numeric features
# ─────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X[NUMERIC_COLS] = scaler.fit_transform(X[NUMERIC_COLS])

# ─────────────────────────────────────────────────────────────────
# 5. Train / Test split  (stratify on outcome for classifier balance)
# ─────────────────────────────────────────────────────────────────
X_train, X_test, \
yr_train, yr_test, \
ys_train, ys_test, \
yc_train, yc_test = train_test_split(
    X, y_readiness, y_survival, y_outcome,
    test_size=0.20, random_state=42, stratify=y_outcome
)

print(f"\n[SPLIT] Train={len(X_train)}  Test={len(X_test)}")

# ─────────────────────────────────────────────────────────────────
# 6a. Regression — readiness_score + survival_probability
#     We train a multi-output stacked target: one XGB per target,
#     then pick the better of XGB vs RF on readiness CV RMSE.
# ─────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("MODEL A — Regression (readiness_score + survival_probability)")
print("─" * 60)

xgb_reg = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.08,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)

rf_reg = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)

# Cross-val RMSE on readiness_score to pick winner
xgb_cv = -cross_val_score(xgb_reg, X_train, yr_train,
                           cv=5, scoring="neg_root_mean_squared_error").mean()
rf_cv  = -cross_val_score(rf_reg,  X_train, yr_train,
                           cv=5, scoring="neg_root_mean_squared_error").mean()

print(f"  XGBoost CV RMSE : {xgb_cv:.4f}")
print(f"  RF      CV RMSE : {rf_cv:.4f}")

if xgb_cv <= rf_cv:
    regressor = xgb_reg
    print("  >> Selected: XGBoostRegressor")
else:
    regressor = rf_reg
    print("  >> Selected: RandomForestRegressor")

# Fit on full train set (readiness as primary)
regressor.fit(X_train, yr_train)

# Evaluate readiness
yr_pred  = regressor.predict(X_test)
rmse_r   = np.sqrt(mean_squared_error(yr_test, yr_pred))
r2_r     = r2_score(yr_test, yr_pred)
print(f"\n  [Readiness]   RMSE={rmse_r:.4f}  R2={r2_r:.4f}")

# Train a second regressor for survival_probability
xgb_surv = XGBRegressor(
    n_estimators=300, max_depth=6, learning_rate=0.08,
    subsample=0.85, colsample_bytree=0.85,
    random_state=42, n_jobs=-1, verbosity=0,
)
xgb_surv.fit(X_train, ys_train)
ys_pred = xgb_surv.predict(X_test)
rmse_s  = np.sqrt(mean_squared_error(ys_test, ys_pred))
r2_s    = r2_score(ys_test, ys_pred)
print(f"  [Survival]    RMSE={rmse_s:.4f}  R2={r2_s:.4f}")

# ─────────────────────────────────────────────────────────────────
# 6b. Classification — outcome_label (4 classes)
# ─────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("MODEL B — Classification (outcome_label)")
print("─" * 60)

xgb_clf = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.08,
    subsample=0.85,
    colsample_bytree=0.85,
    use_label_encoder=False,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)

rf_clf = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)

xgb_cv_c = cross_val_score(xgb_clf, X_train, yc_train, cv=5, scoring="accuracy").mean()
rf_cv_c  = cross_val_score(rf_clf,  X_train, yc_train, cv=5, scoring="accuracy").mean()

print(f"  XGBoost CV Accuracy : {xgb_cv_c:.4f}")
print(f"  RF      CV Accuracy : {rf_cv_c:.4f}")

if xgb_cv_c >= rf_cv_c:
    classifier = xgb_clf
    print("  >> Selected: XGBoostClassifier")
else:
    classifier = rf_clf
    print("  >> Selected: RandomForestClassifier")

classifier.fit(X_train, yc_train)

yc_pred = classifier.predict(X_test)
acc     = accuracy_score(yc_test, yc_pred)
print(f"\n  [Outcome] Test Accuracy: {acc:.4f}")
print("\n  Classification Report:")
print(classification_report(
    yc_test, yc_pred,
    target_names=outcome_le.classes_,
    zero_division=0
))

# ─────────────────────────────────────────────────────────────────
# 7. Save all artifacts
# ─────────────────────────────────────────────────────────────────
print("─" * 60)
print("Saving model artifacts ...")

joblib.dump(regressor,          WEIGHTS_DIR / "regressor.pkl")
joblib.dump(xgb_surv,           WEIGHTS_DIR / "survival_regressor.pkl")
joblib.dump(classifier,         WEIGHTS_DIR / "classifier.pkl")
joblib.dump(label_encoders,     WEIGHTS_DIR / "label_encoders.pkl")
joblib.dump(scaler,             WEIGHTS_DIR / "scaler.pkl")
joblib.dump(FEATURE_COLS,       WEIGHTS_DIR / "feature_columns.pkl")
joblib.dump(NUMERIC_COLS,       WEIGHTS_DIR / "numeric_columns.pkl")
joblib.dump(outcome_le,         WEIGHTS_DIR / "outcome_label_encoder.pkl")

print(f"  Artifacts saved to: {WEIGHTS_DIR}")
print("\n[DONE] Training complete.")
