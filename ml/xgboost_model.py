"""From one decision tree to XGBoost.

Same features (payload + history) and same time split as history_logreg.py,
three models:
  1. Logistic regression: adds up weighted features (the previous step).
  2. One decision tree (depth 3): a chain of yes/no questions. Printed so
     you can read the rules it learned.
  3. XGBoost: hundreds of small trees, each one trained to fix the mistakes
     of the trees before it (gradient boosting).

Trees can learn combinations ("new payee AND many payers AND pasted key"),
which a weighted sum cannot.

Run:
  .venv/bin/python xgboost_model.py
"""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from dataset import load, report, time_split
from models import FEATURES, build_features, train_logreg, train_xgboost


def main() -> None:
    df = load()
    X = build_features(df)
    y = df["is_fraud"].astype(int)
    train, test = time_split(df)
    scenario = df.loc[test, "scenario"]

    results = []

    logreg = train_logreg(X, y, train)
    results.append(report("logistic regression", y[test], logreg.predict(X.loc[test]), scenario))

    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X.loc[train], y[train])
    print("=== The single tree, as rules (class 1 = fraud) ===")
    print(export_text(tree, feature_names=FEATURES, decimals=2))
    results.append(report("decision tree (depth 3)", y[test], tree.predict(X.loc[test]), scenario))

    # Validation = the latest part of train: XGBoost stops adding trees once
    # they stop helping there (early stopping). The test set stays untouched.
    xgb = train_xgboost(X, y, df, train)
    print(f"XGBoost kept {xgb.best_iteration + 1} trees (early stopping)\n")
    results.append(report("XGBoost", y[test], xgb.predict(X.loc[test]), scenario))

    print("=== Comparison (test = last 20% of time) ===")
    print(pd.DataFrame(results).set_index("model").to_string(
        formatters={c: "{:.2%}".format for c in ["accuracy", "precision", "recall"]}))

    # Gain: how much a feature improved the trees' decisions, on average.
    gain = pd.Series(xgb.get_booster().get_score(importance_type="gain")).reindex(FEATURES).fillna(0)
    gain = (gain / gain.sum()).sort_values(ascending=False)
    print("\n=== XGBoost feature importance (share of gain) ===")
    for name, share in gain.head(10).items():
        print(f"  {name:<24} {share:6.1%}  {'#' * round(share * 60)}")


if __name__ == "__main__":
    main()
