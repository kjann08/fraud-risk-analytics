"""
Generates a SYNTHETIC transaction sample for testing the pipeline.

The fraud patterns (night hours, high amounts, new devices, bursts of
transactions) are assumptions written into this script, not real findings.
Replace data/raw/transactions.csv with a real dataset before drawing any
conclusions or putting numbers on your resume.
"""
import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 50_000
FRAUD_RATE = 0.015

rng = np.random.default_rng(SEED)

channels = rng.choice(["UPI", "CARD", "NETBANKING"], size=N_ROWS, p=[0.6, 0.3, 0.1])
categories = rng.choice(
    ["Groceries", "Fuel", "Electronics", "Travel", "Dining", "Utilities", "Gaming", "Jewellery"],
    size=N_ROWS,
    p=[0.2, 0.15, 0.1, 0.1, 0.2, 0.1, 0.08, 0.07],
)
cities = rng.choice(["Mumbai", "Pune", "Delhi", "Bengaluru", "Chennai", "Hyderabad"], size=N_ROWS)
hours = rng.integers(0, 24, size=N_ROWS)
is_fraud = rng.random(N_ROWS) < FRAUD_RATE

# Legitimate amounts: log-normal around a few hundred rupees
amounts = rng.lognormal(mean=6.0, sigma=0.9, size=N_ROWS)
# Fraud amounts skew higher
amounts[is_fraud] = rng.lognormal(mean=8.0, sigma=0.7, size=is_fraud.sum())

# New device: rare for legit, common for fraud
new_device = np.where(is_fraud, rng.random(N_ROWS) < 0.6, rng.random(N_ROWS) < 0.03)

# Transactions in the last 24h for this customer (velocity)
txn_last_24h = np.where(is_fraud, rng.poisson(9, N_ROWS), rng.poisson(2, N_ROWS))

# Fraud more likely late night (0-5am)
night = (hours >= 0) & (hours <= 5)
extra_night_fraud = night & (~is_fraud) & (rng.random(N_ROWS) < 0.01)
is_fraud = is_fraud | extra_night_fraud
amounts[extra_night_fraud] = rng.lognormal(mean=7.5, sigma=0.8, size=extra_night_fraud.sum())
new_device[extra_night_fraud] = rng.random(extra_night_fraud.sum()) < 0.4
txn_last_24h[extra_night_fraud] = rng.poisson(6, extra_night_fraud.sum())

start = pd.Timestamp("2025-01-01")
timestamps = start + pd.to_timedelta(rng.integers(0, 365 * 24 * 60, size=N_ROWS), unit="min")
timestamps = pd.DatetimeIndex(timestamps).floor("min")

df = pd.DataFrame({
    "transaction_id": [f"T{i:06d}" for i in range(N_ROWS)],
    "timestamp": timestamps,
    "customer_id": rng.integers(1000, 9000, size=N_ROWS),
    "channel": channels,
    "merchant_category": categories,
    "city": cities,
    "amount_inr": amounts.round(2),
    "new_device": new_device.astype(int),
    "txn_last_24h": txn_last_24h,
    "is_fraud": is_fraud.astype(int),
})

df.to_csv("data/raw/transactions.csv", index=False)
print(f"Wrote {len(df):,} rows, fraud rate {df['is_fraud'].mean():.2%}")
