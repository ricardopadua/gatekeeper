"""Metrics that do not depend on a cut-off, and choosing the cut-off by cost.

A model outputs a probability of fraud. "Fraud or not" only appears when we
pick a threshold (default 0.5). So:
  1. ROC-AUC and PR-AUC rate the ranking itself, for any threshold.
  2. The threshold is a business decision: compare what each kind of error
     costs and pick the cheapest.
  3. Instead of one cut-off, use two: approve, send to review, block.

Run:
  .venv/bin/python threshold.py [--fp-cost 30]
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset import load, time_split
from models import build_features, train_logreg, train_xgboost


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp-cost", type=float, default=30.0,
                        help="R$ lost per good customer blocked (support call, friction, churn)")
    args = parser.parse_args()

    df = load()
    X = build_features(df)
    y = df["is_fraud"].astype(int)
    train, test = time_split(df)
    y_test = y[test]
    amount = df.loc[test, "amount_cents"] / 100

    logreg = train_logreg(X, y, train)
    xgb = train_xgboost(X, y, df, train)
    scores = {
        "logistic regression": logreg.predict_proba(X.loc[test])[:, 1],
        "XGBoost": xgb.predict_proba(X.loc[test])[:, 1],
    }

    # 1. Threshold-free metrics -------------------------------------------------
    print("=== Ranking quality (no threshold) ===")
    print(f"  {'model':<22} {'ROC-AUC':>8} {'PR-AUC':>8}")
    for name, p in scores.items():
        print(f"  {name:<22} {roc_auc_score(y_test, p):>8.4f} {average_precision_score(y_test, p):>8.4f}")
    print(f"  {'random guess':<22} {0.5:>8.4f} {y_test.mean():>8.4f}   <- PR-AUC baseline = fraud rate\n")

    # 2. Threshold by cost (XGBoost) ---------------------------------------------
    p = scores["XGBoost"]
    rows = []
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        block = p >= t
        fp = int(((y_test == 0) & block).sum())
        missed = (y_test == 1) & ~block
        fraud_loss = float(amount[missed].sum())
        rows.append({
            "threshold": t,
            "recall": float(block[y_test == 1].mean()),
            "precision": float(y_test[block].mean()) if block.any() else 1.0,
            "good_blocked": fp,
            "frauds_missed": int(missed.sum()),
            "fraud_loss": fraud_loss,
            "total_cost": fraud_loss + fp * args.fp_cost,
        })
    sweep = pd.DataFrame(rows).set_index("threshold")
    best = sweep["total_cost"].idxmin()

    print(f"=== XGBoost: cost by threshold (missed fraud = its amount, good customer blocked = R$ {args.fp_cost:.0f}) ===")
    shown = sorted({0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, best})
    print(sweep.loc[shown].to_string(formatters={
        "recall": "{:.1%}".format,
        "precision": "{:.1%}".format,
        "fraud_loss": "R$ {:,.0f}".format,
        "total_cost": "R$ {:,.0f}".format,
    }))
    default = sweep.loc[0.5, "total_cost"]
    print(f"\ncheapest threshold: {best:.2f}  (R$ {sweep.loc[best, 'total_cost']:,.0f} vs R$ {default:,.0f} at 0.50)\n")

    # 3. Two thresholds: approve / review / block -------------------------------
    low, high = 0.05, 0.9
    band = pd.cut(pd.Series(p, index=y_test.index), [-0.01, low, high, 1.01],
                  labels=[f"approve (<{low})", "review", f"block (>={high})"])
    print(f"=== Decision bands (approve < {low} <= review < {high} <= block) ===")
    summary = y_test.groupby(band, observed=False).agg(["count", "sum"])
    for name, row in summary.iterrows():
        share = row["sum"] / row["count"] if row["count"] else 0
        print(f"  {name:<16} {int(row['count']):>6,} transactions   {int(row['sum']):>4} frauds ({share:.1%})")
    print("\nThe review band is small and mixed: that is where a human analyst, or an LLM\n"
          "reading the case with the regulations, adds value. The clear cases stay automatic.")


if __name__ == "__main__":
    main()
