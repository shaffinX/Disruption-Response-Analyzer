# User Flow

## Part 1: The Scoring Framework (Your Logic Engine)

Before any code is written, you must define the rules of the game. You need 6-8 dimensions derived from the Kodak/Fujifilm case. The framework below uses 6 dimensions with weighted importance because not all metrics are equally important.

### Dimensions and Weights

1. Technology Sensing (15%): Do they see the next S-curve coming?
2. Ambidexterity (25%): Can they protect their core business while exploring new ones (like Fujifilm did)?
3. Leadership & Culture (20%): Are they stuck in past success (Kodak), or open to change?
4. Sourcing Strategy (Make/Buy/Ally) (15%): Do they know when to partner vs. build in-house?
5. Knowledge Sharing (10%): Are teams siloed, or does information flow freely?
6. Ecosystem Openness (15%): Do they use open innovation, or keep everything closed?

Each dimension is scored from **1 (Failing/Rigid)** to **5 (Thriving/Adaptive)**.

## Part 2: Technical Architecture & Data Handling

Since you are building a structured prototype, you need a clear flow of state. The application uses a **Streamlit Monolith** architecture powered by an **XGBoost Machine Learning pipeline**.

- Frontend (UI): Renders input sliders/forms and final dashboard graphs using Streamlit and Plotly.
- Backend (ML Engine): `predictor.py` loads pre-trained model weights (`.pkl` files) into memory and runs local inference.
- Data Handling: Data is handled in memory. It flows from the UI as a Dictionary, gets processed by the local ML engine, and returns a structured output dictionary cached in `st.session_state`.

### Example Submission Payload

```json
{
  "company_name": "Tesla",
  "industry": "Automotive",
  "technology_sensing": 4.5,
  "ambidexterity": 3.0,
  "leadership_culture": 4.0,
  "sourcing_strategy": 2.0,
  "knowledge_sharing": 3.0,
  "ecosystem_openness": 2.5
}
```

## Part 3: Step-by-Step Working Flow of the Prototype

Here is the exact journey a user takes when interacting with the analyzer, from input to output.

### Step 1: Input (The Assessment Form)

The user launches the app and the UI prompts for input data.

- Text Inputs: Company Name, Industry.
- Slider Inputs (1-5): One slider for each of the 6 dimensions.
- Text Areas (Crucial for marks): Under each slider, a text box labeled "Evidence/Justification."

The rubric requires sound evidence and managerial judgment, so the user should briefly justify each score (for example, why Tesla gets a 2 in Sourcing).

### Step 2: Calculation (The ML Engine)

Once the user clicks **Analyze Readiness**, the data moves to the local ML predictor.

- Feature Engineering: The 6 UI dimension scores are expanded into a 20-feature vector. Contextual and financial metrics are derived mathematically from the average of the capability dimensions.
- Inference: Two trained ML models evaluate the vector:
  1. A Regression model predicts the **Readiness Score** (1-10) and **Survival Probability** (0-1).
  2. A Classification model predicts the final **Outcome Category**.

### Step 3: Decision Logic (The Verdict)

The system relies on the ML classifier rather than hardcoded if/else rules to determine the outcome. The possible statuses are based on historical data patterns:

- "Survived & Thrived"
- "Survived & Stagnant"
- "Declined"
- "Collapsed"

Additionally, a dynamic risk level ("Low", "Moderate", "High", "Critical") is assigned based on the readiness score.

### Step 4: Generating Strategic Recommendations

The system evaluates individual dimension scores to generate targeted advice. It automatically identifies the lowest-scoring capabilities and pulls 2-3 targeted strategic recommendations from a predefined intelligence bank.

### Step 5: Output (The Dashboard)

The app renders results on a dedicated Dashboard page.

- Top KPIs: Readiness Score (out of 10), Survival Probability (%), Risk Level, and Model Confidence.
- Visual Analytics:
  - Radar Chart (Spider Chart) for the 6 dimensions showing strengths and weaknesses.
  - Gauge Chart visualizing the readiness score against risk thresholds.
  - Bar Chart showing the probability distribution across all 4 outcome classes.
- Interpretation: A dynamically generated 2-3 sentence qualitative summary of the company's position.
- Breakdown: Clean table with entered scores and evidence side-by-side.
- Strategic Recommendations: 2-3 targeted actions generated in Step 4.
- Limitations Note: Static disclaimer at the bottom regarding the nature of ML predictions.
