import pandas as pd
import numpy as np
import random

np.random.seed(42)

NUM_USERS = 100
TXNS_PER_USER = 40

categories = ["food", "shopping", "entertainment", "travel", "essentials"]

data = []

for user in range(1, NUM_USERS + 1):
    user_avg_spend = np.random.uniform(300, 1200)
    last_txn_time = 0

    for _ in range(TXNS_PER_USER):
        hour = np.random.randint(0, 24)
        day_of_month = np.random.randint(1, 31)
        is_weekend = np.random.choice([0, 1], p=[0.7, 0.3])
        end_of_month = 1 if day_of_month >= 25 else 0

        category = np.random.choice(categories, p=[0.3, 0.25, 0.2, 0.1, 0.15])

        amount = np.random.normal(user_avg_spend, user_avg_spend * 0.4)
        amount = max(50, round(amount, 2))

        txn_gap_hours = max(1, np.random.exponential(scale=24))
        spend_spike = 1 if amount > user_avg_spend * 1.6 else 0

        impulse_label = 0
        if (
            hour >= 22 and
            category in ["shopping", "entertainment"] and
            spend_spike == 1
        ):
            impulse_label = 1
        if end_of_month == 1 and spend_spike == 1:
            impulse_label = 1

        data.append([
            user,
            amount,
            category,
            hour,
            day_of_month,
            is_weekend,
            end_of_month,
            round(txn_gap_hours, 2),
            spend_spike,
            impulse_label
        ])

df = pd.DataFrame(data, columns=[
    "user_id",
    "transaction_amount",
    "category",
    "hour",
    "day_of_month",
    "is_weekend",
    "end_of_month",
    "txn_gap_hours",
    "spend_spike",
    "impulse_label"
])

df.to_csv("transactions.csv", index=False)
print("Dataset generated: transactions.csv")