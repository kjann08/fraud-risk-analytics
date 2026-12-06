"""
Fraud model: baseline vs anomaly detector, plus a rupee-cost threshold analysis.

Usage:
    python src/fraud_model.py data/raw/transactions.csv

Assumptions (change in COST section, and state them in the README):
    - A missed fraud costs the full transaction amount.
    - A flagged genuine payment costs a fixed review cost plus customer friction.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# COST assumptions (INR)
REVIEW_COST_PER_ALERT = 50      # analyst time to review one alert
FRICTION_COST_FALSE_ALERT = 200 # estimated cost of blocking a genuine payment

FEATURES = ["amount_log", "hour", "is_night", "new_device", "txn_last_24h", "is_upi", "is_card"]


def load_and_engineer(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.drop_duplicates("transaction_id")
    df = df[df["amount_inr"] > 0].dropna(subset=["amount_inr", "timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["is_night"] = df["hour"].between(0, 5).astype(int)
    df["amount_log"] = np.log1p(df["amount_inr"])
    df["is_upi"] = (df["channel"] == "UPI").astype(int)
    df["is_card"] = (df["channel"] == "CARD").astype(int)
    return df


def threshold_cost_table(y_true, scores, amounts, thresholds):
    rows = []
    for t in thresholds:
        flagged = scores >= t
        tp = np.sum(flagged & (y_true == 1))
        fp = np.sum(flagged & (y_true == 0))
        fn = np.sum(~flagged & (y_true == 1))
        missed_value = amounts[(~flagged) & (y_true == 1)].sum()
        review_cost = flagged.sum() * REVIEW_COST_PER_ALERT
        friction_cost = fp * FRICTION_COST_FALSE_ALERT
        rows.append({
            "threshold": round(float(t), 4),
            "alerts": int(flagged.sum()),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "missed_fraud": int(fn),
            "precision": tp / flagged.sum() if flagged.sum() else 0,
            "recall": tp / (tp + fn) if (tp + fn) else 0,
            "missed_fraud_value_inr": round(missed_value, 2),
            "review_cost_inr": review_cost,
            "friction_cost_inr": friction_cost,
            "total_cost_inr": round(missed_value + review_cost + friction_cost, 2),
        })
    return pd.DataFrame(rows)


def main(path: str) -> None:
    df = load_and_engineer(path)
    X = df[FEATURES].values
    y = df["is_fraud"].values
    amounts = df["amount_inr"].values

    X_train, X_test, y_train, y_test, _, amt_test = train_test_split(
        X, y, amounts, test_size=0.3, stratify=y, random_state=42
    )

    scaler = StandardScaler().fit(X_train)
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)

    # Baseline: logistic regression (supervised)
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xtr, y_train)
    lr_scores = lr.predict_proba(Xte)[:, 1]

    # Anomaly detector: Isolation Forest (unsupervised), higher score = more anomalous
    iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=42).fit(Xtr)
    iso_scores = -iso.score_samples(Xte)

    print("=== Model comparison (test set) ===")
    print(f"Test rows: {len(y_test):,}, fraud rate: {y_test.mean():.2%}")
    for name, s in [("Logistic regression", lr_scores), ("Isolation Forest", iso_scores)]:
        print(f"{name:20s} ROC AUC={roc_auc_score(y_test, s):.3f}  PR AUC={average_precision_score(y_test, s):.3f}")

    # Threshold sweep on the logistic regression scores (the better model above)
    thresholds = np.quantile(lr_scores, np.linspace(0.90, 0.999, 60))
    sweep = threshold_cost_table(y_test, lr_scores, amt_test, thresholds)
    sweep.to_csv("reports/threshold_sweep.csv", index=False)

    best = sweep.loc[sweep["total_cost_inr"].idxmin()]
    print("\n=== Lowest-cost threshold ===")
    print(best.to_string())

    # Save scored test set for Power BI (same split as above, via row indices)
    _, test_idx = train_test_split(np.arange(len(df)), test_size=0.3, stratify=y, random_state=42)
    scored = df.iloc[test_idx][["transaction_id", "timestamp", "channel", "merchant_category", "city",
                                "amount_inr", "is_fraud"]].copy()
    scored["fraud_score"] = lr_scores
    scored["anomaly_score"] = iso_scores
    scored["flagged"] = (lr_scores >= best["threshold"]).astype(int)
    scored.to_csv("data/processed/scored_test.csv", index=False)
    print("\nWrote reports/threshold_sweep.csv and data/processed/scored_test.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/transactions.csv")
