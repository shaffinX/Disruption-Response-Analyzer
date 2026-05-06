# Disruption Response Analyzer

A full-stack application for evaluating how companies respond to technological disruption using a weighted readiness framework inspired by Kodak vs. Fujifilm.

## Project Structure

```text
.
├── AI_Model/
│   ├── add_noise.py
│   ├── disruption_dataset.csv
│   ├── generate_dataset.py
│   ├── train_model.py
│   ├── predictor.py
│   └── model_weights/
│       └── [Various .pkl model files]
├── pages/
│   ├── 1_Assessment.py
│   └── 2_Dashboard.py
├── app.py
├── requirements.txt
├── README.md
└── userflow.md
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Prototype User Flow

> **Prototype User Flow**
> **Step 1: Input (The Assessment Form)**
> The user launches the app. The UI prompts them to input data via text inputs (Company Name) and Slider Inputs (1.0-5.0) for 6 specific capability dimensions. Under each slider, there is a text area for "Evidence/Justification" where the user types why they gave that score.
> 
> **Step 2: Calculation (The ML Engine)**
> Once the user clicks "Analyze Readiness," the data is passed to the ML inference module (`predictor.py`). The system translates the 6 UI dimensions into a comprehensive 20-feature vector (incorporating derived contextual and financial metrics). It then runs predictions using trained XGBoost and Random Forest models.
> 
> **Step 3: Decision Logic (The Verdict)**
> The Machine Learning models predict the final outcomes based on historical data patterns:
> - Predicts the **Outcome Category**: "Survived & Thrived", "Survived & Stagnant", "Declined", or "Collapsed".
> - Predicts the overall **Readiness Score** (1-10) and **Survival Probability** (0-100%).
> 
> **Step 4: Generating Strategic Recommendations**
> The system looks at the 2-3 lowest-scoring dimensions to generate targeted strategic advice from a predefined recommendation bank.
> 
> **Step 5: Output (The Dashboard)**
> The app renders a dashboard showing the Readiness Score, Survival Probability, Predicted Status, a Risk Confidence Gauge, a Radar/Spider Chart of the dimensions, a breakdown of evidence, the targeted recommendations, and a limitations disclaimer.

## Notes

- The application uses a Streamlit Monolith architecture.
- Model weights are loaded once and cached using `@st.cache_resource` for optimized performance.
- Assessment data is stored in Streamlit `session_state` for dashboard rendering.
