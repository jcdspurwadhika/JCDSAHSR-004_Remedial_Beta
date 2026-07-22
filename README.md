# Prediksi Konversi Nasabah Deposito Berjangka: Bank Maju Sejahtera (BMS)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6+-9ACD32?style=for-the-badge)
![Pandas](https://img.shields.io/badge/Pandas-3.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.59+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-Resampling-orange?style=for-the-badge)

---

## Link Tableau: <https://public.tableau.com/views/BMSBankMarketingDashboard/Dashboard1?:language=en-GB&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link>

## Link Streamlit: <https://bank-marketing-campaign-predictive-analytics-enhanced.streamlit.app>

## Dataset source: <https://www.kaggle.com/datasets/volodymyrgavrysh/bank-marketing-campaigns-dataset>

## Table of Contents

- [Project Introduction](#project-introduction)
- [Business Problem Statement](#business-problem-statement)
- [Data Understanding](#data-understanding)
- [Analytical Workflow](#analytical-workflow-the-resampling-benchmark)
- [Evaluation Metrics & Threshold Optimization](#evaluation-metrics--threshold-optimization)
- [Key Insights (SHAP Analysis)](#key-insights-shap-analysis)
- [Business Recommendations](#business-recommendations)
- [How to Use](#how-to-use)
- [Conclusion](#conclusion)
- [Project Structure](#project-structure)

---

By : Rava Khoman Tuah Saragih

---

## Project Introduction

**PT Bank Maju Sejahtera (BMS)** is an illustrative commercial bank operating in the Indonesian market, used here as the business case for this project. BMS went through two opposite interest-rate cycles in the last four years, and both reshaped how attractive term deposits looked to customers. In 2020-2021, Bank Indonesia cut the BI Rate to a historic low of 3.5% in response to the pandemic recovery, pushing customer funds toward instruments with more competitive yields (money market funds, retail government bonds). BMS's term deposit segment was effectively stagnant during this period.

The trend reversed in 2022-2023: Bank Indonesia raised the BI Rate step by step to 6.0% to curb inflation, and term deposits became attractive again for customers seeking a fixed, low-risk yield. BMS launched a **telemarketing campaign** targeting both existing customers and new prospects to capture this momentum. The problem: the campaign was historically run without prioritization, agents called customers sequentially without considering who actually had a higher probability of saying "yes."

Four stakeholders have a direct stake in campaign efficiency: the **CMO** (budget and call-center resource allocation), the **Telemarketing Team** (daily calling execution), the **Finance Team** (projecting Third-Party Funds/DPK growth), and the **CRO** (ensuring the selling process stays within OJK regulatory bounds).

The Data Science team was tasked with building a predictive model that identifies **which customers are most likely to subscribe to a term deposit**, so telemarketing can be prioritized by data instead of a random calling order.

---

## Business Problem Statement

### The Core Question

**How can we predict which customers are likely to open a term deposit, so BMS can improve campaign efficiency from the current baseline (11.27% conversion rate, all customers contacted without prioritization)?**

This is a **binary classification** problem:
- **Subscribe = Yes (1):** Customer agrees to open a term deposit
- **Subscribe = No (0):** Customer declines the offer

### Business Goal: Maximize Net Profit

The goal is deliberately **net profit**, not conversion rate or call-cost reduction alone, because profit is the only measure that forces both sides of the trade-off — Recall (customers captured) and Precision (calls not wasted) — into a single, auditable Rupiah figure.

### Cost Framework (Cost of Errors)

| Type | Predicted | Actual | Scenario | Value |
|---|---|---|---|---|
| True Positive (TP) | Subscribe | Subscribe | Relevant call, customer converted | **+Rp 450,000** |
| True Negative (TN) | No | No | Not contacted, no cost | Rp 0 |
| False Positive (FP) | Subscribe | No | Wasted call, agent time burned | -Rp 50,000 |
| False Negative (FN) | No | Subscribe | Potential customer missed entirely | -Rp 500,000 |

**Cost per call (~Rp 50,000):** Indonesian telemarketer salaries run Rp 3.5-5M/month at ~200 calls/month capacity (10 calls/day x 20 working days), roughly Rp 17,500-25,000 in salary per call. Adding VoIP, CRM licensing, training, and supervisor overhead (~100% on top of the salary component) brings the total to roughly Rp 35,000-50,000 per call; the conservative upper bound (Rp 50,000) is used.

**Net margin per converted customer (~Rp 500,000/year):** Indonesian banking NIM averages 4-5%/year (OJK 2022). Assuming an average retail deposit of Rp 50,000,000, gross spread is Rp 2,000,000/year; after subtracting an operating-cost ratio (BOPO) of ~75%, net margin left is ~Rp 500,000/year per customer.

**Key correction vs. the naive approach:** unlike a framework that treats TP as Rp 0 (no cost, no benefit), this project explicitly credits TP with the net margin the bank actually earns from a converted customer, minus the call cost that made it happen (Rp 500,000 - Rp 50,000 = **Rp 450,000 net**). Getting this wrong understates the value of Recall and biases threshold selection toward over-caution.

All cost figures are estimates based on general Indonesian banking industry assumptions, not BMS's actual internal data, since BMS is an illustrative entity for this project.

---

## Data Understanding

### Dataset Overview

| Property | Value |
|---|---|
| **Source** | UCI Machine Learning Repository (Bank Marketing Dataset) |
| **Records** | 41,188 customers (41,176 after deduplication) |
| **Features** | 20 features + 1 target |
| **Target** | `y` (yes / no) |
| **Subscribe Rate** | 11.27% Yes vs 88.73% No |
| **Imbalance Ratio** | ~1 : 7.9 |

### Feature Groups

| Group | Features |
|---|---|
| **Demographics** | `age`, `job`, `marital`, `education` |
| **Financial status** | `default`, `housing`, `loan` |
| **Campaign contact & history** | `contact`, `month`, `day_of_week`, `duration`*, `campaign`, `pdays`, `previous`, `poutcome` |
| **Macroeconomic indicators** | `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` |
| **Target** | `y` |

\* `duration` is **excluded from the model** — call duration is only known after the call ends, so using it as a predictive feature is data leakage relative to the point in time a prioritization decision must be made.

### Data Cleaning Summary

| Issue | Action | Rationale |
|---|---|---|
| 12 duplicate rows | Removed | Exact duplicates across all 21 columns are almost certainly recording artifacts |
| `'unknown'` placeholder (6 categorical columns) | **Retained as its own category** | `default='unknown'` has a subscribe rate of ~5.15% vs. ~12.88% for `default='no'` — not MCAR, it carries signal |
| `duration` | **Dropped** | Severe data leakage — only available after the call ends |
| `pdays` (raw) | **Dropped** | Redundant with `was_contacted_before`; the 999 sentinel would otherwise be treated as a real numeric distance by tree splits |
| `campaign` outliers | Capped at the 95th percentile, fit inside the pipeline on the training fold only | Avoids leaking test-set information into a preprocessing threshold |

### Feature Engineering

| New Feature | Logic | Business Rationale |
|---|---|---|
| `was_contacted_before` | `pdays != 999` → 1, else 0 | Binary flag encoding prior contact history more cleanly than the raw 999 sentinel |

---

## Analytical Workflow (The Resampling Benchmark)

### The Challenge

With an 88.7:11.3 class imbalance, a model that predicts "No" for everyone hits ~88.7% accuracy while catching zero actual subscribers — useless for the business goal. Systematic resampling experiments were run to teach the model what a subscriber actually looks like.

### Experimental Design

**6 algorithms x 5 resampling strategies = 30 combinations**, evaluated with 5-Fold Stratified Cross-Validation on the training set only, using F2-Score as the selection metric.

**Algorithms:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM

**Resampling strategies:** No Resampling (baseline), Random Over-Sampling (ROS), SMOTE, Random Under-Sampling (RUS), SMOTE + Tomek Links (Hybrid)

The top 3 candidates by F2 mean (with `f2_std` and `recall_mean` as tie-breakers) advanced to hyperparameter tuning via `RandomizedSearchCV` (per-model parameter space, 20 iterations, 5-Fold CV, `random_state=42`).

### Final Model Selected

```
Algorithm  : LightGBM
Resampling : Random Over-Sampling (ROS)
Tuning     : RandomizedSearchCV — learning_rate ~0.0316, max_depth 8,
             n_estimators 58, subsample ~0.909
CV F2      : 0.5531 (post-tuning)
```

Why F2 as the CV selection proxy rather than exact profit: computing profit exactly requires a threshold search that's too expensive to repeat on every fold. F2 weights Recall 2x over Precision, so a combination that scores well on F2 tends to also score well when re-evaluated with the profit function later — a cheap proxy, not the final word (the final word is the profit-based threshold analysis below).

---

## Evaluation Metrics & Threshold Optimization

### Final Model Performance (Test Set, Default Threshold 0.5)

| Metric | Value |
|---|---|
| **ROC-AUC** | 0.8165 |
| **PR-AUC** | 0.4685 |
| **Recall** | 66.06% (613 / 928 actual subscribers caught) |
| **Precision** | 39.27% (613 / 1,561 predicted-positive calls were right) |

### Dual-Lens Threshold Optimization

The purely profit-maximal threshold (0.33) looks best on paper (Rp 117,350,000) but demands calling **51.6%** of the database at only **18.7%** precision — it "casts a wide net" because the TP:FP cost ratio (9:1) makes almost any positive-probability call worth it mathematically, ignoring call-center capacity and non-monetary costs of wasted calls. Two independent lenses were used to define a **healthy threshold corridor** instead of trusting the raw profit-optimal point:

- **Lens 1 — Diminishing Returns (Knee point):** the kneedle method on the profit-vs-calls curve, marking where extra calls stop paying off proportionally → **threshold 0.49**
- **Lens 2 — Precision Floor (cross-check):** minimum precision of 30% (≈2.7x the 11.27% random-baseline conversion rate), the loosest threshold that still clears it → **threshold 0.40**

```
Healthy corridor        : 0.40 (precision-floor) — 0.49 (knee)
Deployment threshold     : 0.40  (profit still rising toward the aggressive end)
```

### Deployment Threshold Metrics (0.40)

| Metric | Value | Interpretation |
|---|---|---|
| **F2-Score** | 0.5731 | Selection metric, weighted toward catching subscribers |
| **Recall** | 72.74% | Proportion of actual subscribers detected |
| **Precision** | 31.01% | Still above the 30% health floor (~2.8x baseline) |
| **Calls** | 2,177 / 8,236 (26.4% of test set) | Volume of calls needed |
| **Net Profit (test set)** | **Rp 102,150,000** | vs. Rp 52,200,000 baseline (call-everyone) — **+95.7%** |
| **Calls Reduced** | **73.6%** | vs. calling the entire test set |
| **ROI** | **93.8%** | Net Profit / Campaign Cost (operational KPI, not an accounting-precise return) |

**Full-scale extrapolation:** the test set is 20% of the historical data (8,236 of 41,176 rows). Scaling the same pattern 5x projects a **~Rp 510,700,389** net profit for one full campaign cycle, vs. a baseline of ~Rp 260,974,648. This is explicitly an indicative projection, not a guaranteed figure — it assumes the customer mix and macroeconomic conditions at full scale resemble the test set.

The threshold is not fixed forever: it can be moved within the 0.40-0.49 corridor if BMS's call-center capacity changes, with the profit/recall trade-off already mapped in the notebook (Section F.6) and exposed as an interactive control in the Streamlit app.

---

## Key Insights (SHAP Analysis)

Top 5 features by mean |SHAP value|:

1. **`nr.employed` (0.5886)** — Macro-economic proxy. Lower employment numbers signal economic uncertainty, pushing customers toward safe deposit instruments.
2. **`euribor3m` (0.1240)** — Lower interbank rates correlate with higher subscription; when other yields fall, term deposits look relatively more attractive.
3. **`cons.conf.idx` (0.1129)** — Consumer confidence tracks willingness to lock funds away for a fixed term.
4. **`cons.price.idx` (0.0991)** — Price-level conditions co-move with the same macro cycle.
5. **`contact_cellular` (0.0873)** — Cellular contact is a strong, independent predictor beyond just the macro cluster.

**Note on multicollinearity:** `emp.var.rate`, `euribor3m`, and `nr.employed` are correlated above 0.9 with each other. For a tree-based model like LightGBM this doesn't hurt predictive accuracy, but it means SHAP importance on any single macro feature is partly "shared" with the other two — a high score on one doesn't mean the others are irrelevant.

**Interesting divergence:** `poutcome` and `was_contacted_before` were the *strongest* features in the Chi-Square significance test (raw association with the target) but do **not** appear in the SHAP top 5 — their signal is likely already captured through the correlated macro and channel features once the model conditions on everything together.

---

## Business Recommendations

1. **Score-based contact prioritization.** Call customers with a model score above threshold 0.40 first, replacing the sequential, unprioritized baseline approach.
2. **Prioritize prior-interaction segments.** `poutcome='success'` customers convert at 65.1% and `was_contacted_before=1` customers convert far above average (both are the most statistically significant categorical features, Chi-Square p ≈ 0). Call these back before chasing new prospects.
3. **Shift toward the cellular channel.** Cellular contact converts at 14.7% vs. 5.2% for telephone — and at higher volume too. Invest in updating the mobile-number database.
4. **Allocate budget by absolute contribution, not by rate.** Five highest-volume months (May, August, July, June, April) deliver ~70.9% of total historical conversions despite moderate-to-low rates, while the four highest-*rate* months (March, September, October, December) combined contribute only ~20% because their volume is tiny. This is the most counter-intuitive and highest-value finding in the analysis — chasing the highest rate would misallocate the budget.
5. **Treat threshold as a tunable operational lever.** Move the deployment threshold within the 0.40-0.49 corridor as call-center capacity changes, without retraining the model — exposed as a live control in the Streamlit app.

---

## How to Use

### Prerequisites

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install streamlit pandas numpy scikit-learn lightgbm imbalanced-learn plotly joblib
```

### Loading the Saved Model

```python
import joblib
import json

# Load the trained pipeline (preprocessing + CampaignCapper + classifier)
model = joblib.load('models/final_model.pkl')

# Load model metadata (thresholds, metrics, feature columns)
with open('models/model_metadata.json', 'r') as f:
    metadata = json.load(f)

print(f"Model: {metadata['model_name']} + {metadata['resampler_name']}")
print(f"Deployment threshold: {metadata['threshold_deployment']}")
```

### Making Predictions

```python
import pandas as pd

new_customer = pd.DataFrame({
    'age': [35],
    'job': ['admin.'],
    'marital': ['married'],
    'education': ['university.degree'],
    'default': ['no'],
    'housing': ['yes'],
    'loan': ['no'],
    'contact': ['cellular'],
    'month': ['oct'],
    'day_of_week': ['thu'],
    'campaign': [2],
    'previous': [0],
    'poutcome': ['nonexistent'],
    'emp.var.rate': [-1.1],
    'cons.price.idx': [93.994],
    'cons.conf.idx': [-36.4],
    'euribor3m': [0.879],
    'nr.employed': [5099.1],
    'was_contacted_before': [0],
})

prob = model.predict_proba(new_customer)[:, 1]
threshold = metadata['threshold_deployment']  # 0.40
prediction = (prob >= threshold).astype(int)

print(f"Subscribe probability: {prob[0]:.2%}")
print(f"Prediction (threshold={threshold}): {'CALL' if prediction[0] else 'SKIP'}")
```

### Running the Streamlit App Locally

```bash
git clone https://github.com/ravasrgh/bank-marketing-campaign-predictive-analytics-enhanced.git
cd bank-marketing-campaign-predictive-analytics-enhanced
pip install -r requirements.txt
streamlit run app.py
```

The app supports single-customer prediction and batch prediction, plus an interactive threshold simulator for testing different call-center capacity scenarios.

### Running the Full Notebook

```bash
jupyter notebook BMS_Bank_Marketing_FinalProject_Enhanced_Final.ipynb
# Or open in VS Code with the Jupyter extension and click "Run All"
```

---

## Conclusion

### What We Built

A machine learning-powered customer targeting system for BMS's term deposit telemarketing campaign, enabling the Telemarketing Team to prioritize calls by conversion probability instead of contacting the entire database sequentially.

### Key Results

| Metric | Value |
|---|---|
| Best Model | LightGBM + Random Over-Sampling (ROS) |
| ROC-AUC | 0.8165 |
| PR-AUC | 0.4685 |
| F2-Score (deployment threshold) | 0.5731 |
| Net Profit (test set) | Rp 102,150,000 (+95.7% vs. baseline) |
| Calls Reduced | 73.6% |
| ROI | 93.8% |
| Projected Full-Campaign Profit | ~Rp 510,700,389 (indicative) |

### Financial Impact

```
Without model : Call all 8,236 test customers  = Rp 52,200,000 net profit
With model    : Call only 2,177 customers       = Rp 102,150,000 net profit

Extrapolated to a full campaign cycle (41,176 customers): ~Rp 510,700,389
```

### Limitations & Future Work

| Limitation | Proposed Solution |
|---|---|
| Observational data, not a randomized experiment (monthly/channel patterns may reflect past campaign decisions, not pure causal effects) | Validate with A/B testing in production |
| Cost framework based on general industry assumptions, not BMS's actual internal data | Recalibrate with real cost/margin data if deployed at a real bank |
| Macro features highly correlated (`emp.var.rate`, `euribor3m`, `nr.employed` > 0.9) | Interpret SHAP importance on these features as a shared signal, not individually |
| Model trained on a fixed historical period; performance may degrade if the interest-rate cycle reverses again | Periodic retraining and drift monitoring on macro + behavioral features |

Future work: integrate model scores into the CRM system, monitor for data/concept drift, and explore stacking ensembles.

---

## Project Structure

```
bank-marketing-campaign-predictive-analytics-enhanced/
|
|-- README.md                                          # This file
|-- BMS_Bank_Marketing_FinalProject_Enhanced_Final.ipynb  # Main analysis notebook (A-G, fully documented)
|-- app.py                                              # Streamlit app (single & batch prediction, threshold simulator)
|-- utils.py                                            # Shared helper functions for the Streamlit app
|-- requirements.txt                                    # Python dependencies
|-- bank-additional-full.csv                            # Raw dataset (41,188 records)
|-- dataset/                                             # Cleaned datasets & precomputed summaries for the app/dashboard
|-- models/
|   |-- final_model.pkl                                # Trained pipeline (LightGBM + ROS)
|   |-- model_metadata.json                             # Thresholds, metrics, feature columns
|-- PANDUAN_TABLEAU_BMS.md                              # Tableau dashboard build guide
```
