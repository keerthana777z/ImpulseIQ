# 🧠 ImpulseIQ — Financial Impulse Behaviour Detection

> A behavioural analytics system for detecting impulsive spending patterns in young adults using machine learning and temporal financial signals.

---

## Problem Statement

Young adults increasingly face financial stress driven by impulsive, unplanned spending. Unlike fraud detection, impulse behaviour detection requires understanding **why** someone spent — not just whether a transaction is suspicious. This project builds an interpretable, behaviour-driven system to identify impulse risk at both the transaction and user level.

---

## Dataset

The dataset is **synthetically generated** (`dataset_generator.py`) to simulate realistic transaction patterns with ground-truth impulse labels. Real-world transaction data lacks impulse labels and is privacy-restricted.

| Feature | Description |
|---|---|
| `user_id` | Unique user identifier |
| `transaction_amount` | Amount in INR |
| `category` | Spending category (food, shopping, entertainment, travel, essentials) |
| `hour` | Hour of transaction (0–23) |
| `day_of_month` | Calendar day |
| `is_weekend` | Weekend flag |
| `end_of_month` | Month-end pressure flag (day ≥ 25) |
| `txn_gap_hours` | Hours since previous transaction |
| `spend_spike` | 1 if amount > 1.6× personal average |
| `impulse_label` | Target: 1 = impulsive transaction |

**Labelling logic:** A transaction is labelled as impulse if it occurs late at night (≥22:00) in a high-risk category (shopping/entertainment) with a spend spike, OR occurs at month-end with a spend spike.

---

## Feature Engineering

Beyond raw features, the system engineers the following behavioural signals:

- **`spend_deviation`** — z-score of transaction amount relative to user's personal baseline
- **`normalized_amount`** — transaction amount as a ratio of user's mean spend
- **`late_night`** — binary flag for transactions after 10 PM
- **`high_risk_category`** — shopping or entertainment category flag
- **`time_risk`** — compound flag: late night AND high-risk category simultaneously
- **`pressure_spend`** — month-end flag × spend spike (combined pressure signal)

---

## Model

**Random Forest Classifier** was selected for its:
- Strong performance on imbalanced, mixed-type tabular data
- Native feature importance for interpretability
- Robustness to outliers (key in financial data)

Class imbalance (~1.2% impulse rate) is handled via `class_weight='balanced'`.

**Evaluation Results:**

| Metric | Score |
|---|---|
| Accuracy | ~99.9% |
| Precision | 100% |
| Recall | 90% |

---

## How to Run

### 1. Setup Environment

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset

```bash
python dataset_generator.py
```

### 3. Train Model & Compute Risk Scores

```bash
python train.py
```

### 4. Launch Dashboard

```bash
streamlit run app.py
```

---

## Project Structure

```
├── app.py                     # Streamlit dashboard
├── utils.py                   # Behavioural analysis helpers
├── train.py                   # Model training pipeline
├── dataset_generator.py       # Synthetic dataset generator
├── data/
│   ├── transactions_features.csv   # Feature-engineered dataset
│   └── user_risk_scores.csv        # User-level risk scores
├── model/
│   ├── rf_model.pkl           # Trained Random Forest model
│   └── metrics.json           # Model evaluation metrics
├── requirements.txt
├── README.md
└── report.md
```

---

## Dashboard Sections

1. **📊 Overview Dashboard** — Population-level impulse risk metrics, risk distribution charts, feature importance visualisation, and top high-risk users.

2. **🔍 User Behaviour Explorer** — Per-user spending timeline, category breakdown, time-of-day activity heatmap, and day-of-month pressure analysis.

3. **🧠 Impulse Risk Explanation** — Gauge chart with risk percentile, signal strength bars, human-readable behavioural explanation, peer comparison scatter, and confirmed impulse transaction log.
