"""
train.py — Model training pipeline for ImpulseIQ.

Run: python train.py

This script:
1. Loads and feature-engineers the transaction dataset.
2. Trains a balanced Random Forest classifier.
3. Evaluates and saves metrics.
4. Generates user-level impulse risk scores.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
import pickle
import json
import os

# ── Setup directories ──────────────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)
os.makedirs("model", exist_ok=True)

print("=" * 60)
print("ImpulseIQ — Training Pipeline")
print("=" * 60)

# ── Load raw data ──────────────────────────────────────────────────────────────
print("\n[1/5] Loading transaction data...")
df = pd.read_csv("transactions.csv")
print(f"  Loaded {len(df):,} transactions across {df['user_id'].nunique()} users.")
print(f"  Impulse rate: {df['impulse_label'].mean()*100:.2f}%")

# ── Feature Engineering ────────────────────────────────────────────────────────
print("\n[2/5] Engineering behavioural features...")

# User-level spending baseline
user_stats = df.groupby('user_id')['transaction_amount'].agg(['mean', 'std']).reset_index()
user_stats.columns = ['user_id', 'user_avg_spend', 'user_std_spend']
df = df.merge(user_stats, on='user_id')

# Deviation from personal baseline
df['spend_deviation'] = (df['transaction_amount'] - df['user_avg_spend']) / (df['user_std_spend'] + 1e-6)
df['normalized_amount'] = df['transaction_amount'] / df['user_avg_spend']

# Time-based risk signals
df['late_night'] = (df['hour'] >= 22).astype(int)
df['evening'] = ((df['hour'] >= 18) & (df['hour'] < 22)).astype(int)
df['morning'] = ((df['hour'] >= 6) & (df['hour'] < 12)).astype(int)

# Category-based risk
df['high_risk_category'] = df['category'].isin(['shopping', 'entertainment']).astype(int)

# Compound risk signals
df['time_risk'] = (df['late_night'] & df['high_risk_category']).astype(int)
df['pressure_spend'] = df['end_of_month'] * df['spend_spike']

# Encode category
le = LabelEncoder()
df['category_enc'] = le.fit_transform(df['category'])

df.to_csv("data/transactions_features.csv", index=False)
print(f"  Created {len(df.columns)} features. Saved to data/transactions_features.csv")

# ── Model Training ─────────────────────────────────────────────────────────────
print("\n[3/5] Training Random Forest classifier...")

FEATURES = [
    'spend_deviation', 'late_night', 'evening', 'is_weekend',
    'end_of_month', 'spend_spike', 'high_risk_category', 'time_risk',
    'pressure_spend', 'normalized_amount', 'txn_gap_hours',
    'hour', 'category_enc', 'morning'
]

X = df[FEATURES]
y = df['impulse_label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
print(f"  Trained on {len(X_train):,} samples. Testing on {len(X_test):,} samples.")

# ── Evaluation ─────────────────────────────────────────────────────────────────
print("\n[4/5] Evaluating model...")

y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)

print(f"\n  Accuracy:  {acc*100:.2f}%")
print(f"  Precision: {prec*100:.2f}%")
print(f"  Recall:    {rec*100:.2f}%")
print(f"\n{classification_report(y_test, y_pred)}")

fi = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("  Top 5 Features:")
for feat, score in fi.head(5).items():
    print(f"    {feat:<25} {score:.4f}")

# Save model + metrics
with open("model/rf_model.pkl", "wb") as f:
    pickle.dump(rf, f)

metrics = {
    'accuracy': round(acc, 4),
    'precision': round(prec, 4),
    'recall': round(rec, 4),
    'feature_importance': fi.to_dict()
}
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\n  Model saved to model/rf_model.pkl")
print("  Metrics saved to model/metrics.json")

# ── User Risk Scores ───────────────────────────────────────────────────────────
print("\n[5/5] Generating user-level impulse risk scores...")

df['impulse_prob'] = rf.predict_proba(X[FEATURES])[:, 1]

user_risk = df.groupby('user_id').agg(
    impulse_risk_score=('impulse_prob', 'mean'),
    total_transactions=('impulse_prob', 'count'),
    impulse_count=('impulse_label', 'sum'),
    avg_spend=('transaction_amount', 'mean'),
    late_night_pct=('late_night', 'mean'),
    spend_spike_pct=('spend_spike', 'mean'),
    end_of_month_pct=('end_of_month', 'mean'),
    high_risk_cat_pct=('high_risk_category', 'mean'),
    time_risk_pct=('time_risk', 'mean'),
).reset_index()

# Convert to percentile rank for interpretability
user_risk['risk_score_pct'] = (user_risk['impulse_risk_score'].rank(pct=True) * 100).round(1)
user_risk['risk_tier'] = pd.cut(
    user_risk['risk_score_pct'],
    bins=[0, 33, 66, 100],
    labels=['Low', 'Medium', 'High']
)

user_risk.to_csv("data/user_risk_scores.csv", index=False)
df.to_csv("data/transactions_features.csv", index=False)

print(f"\n  Risk Score Distribution:")
print(user_risk['risk_tier'].value_counts().to_string())
print(f"\n  Top 5 High-Risk Users:")
print(user_risk.nlargest(5, 'risk_score_pct')[
    ['user_id', 'risk_score_pct', 'risk_tier', 'impulse_count']
].to_string(index=False))

print("\n" + "=" * 60)
print("✅ Training complete! Run: streamlit run app.py")
print("=" * 60)
