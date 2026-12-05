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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from dataset import load, report, time_split
from gk_features import HISTORY_FEATURES, PAYLOAD_FEATURES, history_features, payload_features

FEATURES = PAYLOAD_FEATURES + HISTORY_FEATURES


def main() -> None:
    df = load()
    X = pd.concat([payload_features(df), history_features(df)], axis=1)[FEATURES]
    y = df["is_fraud"].astype(int)
    train, test = time_split(df)
    # Validation = the latest part of train. XGBoost watches it to stop adding
    # trees once they stop helping (early stopping). The test set stays untouched.
    fit, valid = time_split(df.loc[train], test_share=0.15)
    scenario = df.loc[test, "scenario"]

    results = []

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    logreg.fit(X.loc[train], y[train])
    results.append(report("logistic regression", y[test], logreg.predict(X.loc[test]), scenario))

    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X.loc[train], y[train])
    print("=== The single tree, as rules (class 1 = fraud) ===")
    print(export_text(tree, feature_names=FEATURES, decimals=2))
    results.append(report("decision tree (depth 3)", y[test], tree.predict(X.loc[test]), scenario))

    xgb = XGBClassifier(
        n_estimators=1000,  # upper bound; early stopping picks the real number
        max_depth=4,  # each tree asks at most 4 questions in a row
        learning_rate=0.05,  # how much each new tree is allowed to correct
        subsample=0.8,  # each tree sees 80% of rows: less overfitting
        colsample_bytree=0.8,  # ...and 80% of features
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=42,
    )
    xgb.fit(X.loc[fit], y[fit], eval_set=[(X.loc[valid], y[valid])], verbose=False)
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
