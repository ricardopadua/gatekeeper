"""Feature engineering: does the customer's history help?

Same logistic regression, same time split, two feature sets:
  - payload only (the baseline)
  - payload + history (velocity, new payee/device, fan-in, distance, night)

History features are computed point-in-time by `gk_features.history`:
each transaction only sees the transactions before it.

Run:
  .venv/bin/python history_logreg.py
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import load, report, time_split
from gk_features import HISTORY_FEATURES, PAYLOAD_FEATURES, history_features, payload_features


def main() -> None:
    df = load()
    print(f"{len(df):,} transactions, computing history features point-in-time...\n")
    X = pd.concat([payload_features(df), history_features(df)], axis=1)
    y = df["is_fraud"].astype(int)

    train, test = time_split(df)
    print(f"train: {len(train):,} rows until {df.loc[train, 'created_at'].max():%d/%m}   "
          f"test: {len(test):,} rows from {df.loc[test, 'created_at'].min():%d/%m}\n")

    results = []
    for name, cols in [
        ("payload only (baseline)", PAYLOAD_FEATURES),
        ("payload + history", PAYLOAD_FEATURES + HISTORY_FEATURES),
    ]:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(X.loc[train, cols], y[train])
        pred = model.predict(X.loc[test, cols])
        results.append(report(name, y[test], pred, df.loc[test, "scenario"]))
        last = (model, cols)

    print("=== Comparison ===")
    print(pd.DataFrame(results).set_index("model").to_string(
        formatters={c: "{:.2%}".format for c in ["accuracy", "precision", "recall"]}))

    model, cols = last
    weights = pd.Series(model[-1].coef_[0], index=cols)
    print("\n=== History feature weights (standardized, + pushes toward fraud) ===")
    for name, w in weights[HISTORY_FEATURES].sort_values(key=abs, ascending=False).items():
        print(f"  {name:<22} {w:+.2f}")


if __name__ == "__main__":
    main()
