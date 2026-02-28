"""
utils.py — Behavioural analytics helper functions for impulse detection.
"""

import pandas as pd
import numpy as np


def load_data():
    """Load feature-engineered transaction data and user risk scores."""
    txn = pd.read_csv("transactions_features.csv")
    risk = pd.read_csv("user_risk_scores.csv")
    return txn, risk


def get_user_transactions(txn_df: pd.DataFrame, user_id: int) -> pd.DataFrame:
    return txn_df[txn_df['user_id'] == user_id].copy()


def get_user_risk(risk_df: pd.DataFrame, user_id: int) -> pd.Series:
    return risk_df[risk_df['user_id'] == user_id].iloc[0]


def generate_behavioural_explanation(risk_row: pd.Series) -> str:
    """
    Generate a human-readable behavioural explanation for a user's impulse risk.
    """
    score = risk_row['risk_score_pct']
    tier = risk_row['risk_tier']
    triggers = []
    advice = []

    if risk_row['late_night_pct'] > 0.05:
        pct = round(risk_row['late_night_pct'] * 100, 1)
        triggers.append(f"🌙 **Late-Night Spending ({pct}% of transactions after 10 PM):** "
                        f"Late-night purchases correlate strongly with impulsive decisions, as inhibitory "
                        f"control is reduced during late hours.")
        advice.append("Set a digital curfew — avoid purchasing after 10 PM.")

    if risk_row['spend_spike_pct'] > 0.05:
        pct = round(risk_row['spend_spike_pct'] * 100, 1)
        triggers.append(f"📈 **Spending Spikes ({pct}% of transactions exceeded personal baseline by 60%+):** "
                        f"Sudden high-value purchases indicate deviation from habitual spending patterns — "
                        f"a key marker of impulse behaviour.")
        advice.append("Before large purchases, apply the 24-hour delay rule.")

    if risk_row['high_risk_cat_pct'] > 0.3:
        pct = round(risk_row['high_risk_cat_pct'] * 100, 1)
        triggers.append(f"🛍️ **High-Risk Categories ({pct}% in shopping/entertainment):** "
                        f"Shopping and entertainment categories are most susceptible to impulse purchases "
                        f"due to emotional engagement and marketing influence.")
        advice.append("Use category-level monthly budgets for shopping and entertainment.")

    if risk_row['end_of_month_pct'] > 0.2:
        pct = round(risk_row['end_of_month_pct'] * 100, 1)
        triggers.append(f"📅 **Month-End Pressure ({pct}% of transactions in last 6 days of month):** "
                        f"End-of-month spending surges often reflect psychological pressure — "
                        f"'last chance' mentality or financial stress response.")
        advice.append("Review your budget on the 20th of each month to avoid month-end pressure spending.")

    if risk_row['time_risk_pct'] > 0.02:
        pct = round(risk_row['time_risk_pct'] * 100, 1)
        triggers.append(f"⚠️ **Compound Risk Events ({pct}% of transactions were late-night + high-risk category):** "
                        f"The combination of late hours and discretionary categories creates the highest "
                        f"impulse probability — these are your 'red-flag' moments.")
        advice.append("Enable purchase confirmation notifications for late-night shopping/entertainment.")

    if not triggers:
        triggers.append("✅ No strong behavioural impulse triggers detected. Spending patterns appear stable.")

    explanation = f"### Behavioural Risk Profile — {tier} Risk (Percentile: {score:.0f}/100)\n\n"
    explanation += "**Identified Impulse Triggers:**\n\n"
    for t in triggers:
        explanation += f"- {t}\n\n"

    if advice:
        explanation += "\n**Personalised Recommendations:**\n\n"
        for a in advice:
            explanation += f"- {a}\n"

    return explanation


def get_top_trigger(risk_row: pd.Series) -> str:
    """Return the single most dominant impulse trigger label."""
    candidates = {
        'Late-Night Spending': risk_row['late_night_pct'],
        'Spend Spikes': risk_row['spend_spike_pct'],
        'High-Risk Categories': risk_row['high_risk_cat_pct'],
        'Month-End Pressure': risk_row['end_of_month_pct'] * 0.5,
        'Compound Risk': risk_row['time_risk_pct'] * 2,
    }
    return max(candidates, key=candidates.get)


def get_overview_stats(risk_df: pd.DataFrame) -> dict:
    total = len(risk_df)
    high = (risk_df['risk_tier'] == 'High').sum()
    medium = (risk_df['risk_tier'] == 'Medium').sum()
    low = (risk_df['risk_tier'] == 'Low').sum()
    avg_risk = risk_df['risk_score_pct'].mean()
    return {
        'total_users': total,
        'high_risk': int(high),
        'medium_risk': int(medium),
        'low_risk': int(low),
        'pct_high': round(high / total * 100, 1),
        'avg_risk_percentile': round(avg_risk, 1),
    }
