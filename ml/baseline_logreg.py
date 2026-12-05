"""Baseline fraud model: logistic regression on payload-only features.

Steps:
  1. Load transactions and labels, join them by end_to_end_id.
  2. Turn each transaction into numbers (features, X) and take the answer (label, y).
  3. Split into train (80%) and test (20%).
  4. Train a logistic regression on train.
  5. Evaluate on test, which the model has never seen.
  6. Read the learned weights.

Generate the data first:
  cd apps/simulator && cargo run --release -- export --customers 1000 --days 30 --out ../../ml/data
Run:
  .venv/bin/python baseline_logreg.py
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data"


# 1. Load ------------------------------------------------------------------

def load() -> pd.DataFrame:
    """One row per transaction, with nested JSON flattened (payer.document -> payer_document)."""
    tx = pd.json_normalize(pd.read_json(DATA / "transactions.jsonl", lines=True).to_dict("records"), sep="_")
    labels = pd.read_json(DATA / "labels.jsonl", lines=True)
    return tx.merge(labels, on="end_to_end_id", validate="one_to_one")


# 2. Features --------------------------------------------------------------

def features(df: pd.DataFrame) -> pd.DataFrame:
    """Numbers the model can learn from. Only what the payload carries:
    no history yet (velocity, customer averages): that is step 2."""
    created = pd.to_datetime(df["created_at"], utc=True)
    days = lambda col: (created - pd.to_datetime(df[col], utc=True)).dt.total_seconds() / 86_400  # noqa: E731

    return pd.DataFrame({
        "amount_reais": df["amount_cents"] / 100,
        "amount_to_balance": df["amount_cents"] / df["payer_balance_cents"].clip(lower=1),
        "on_call": df["device_on_call"].astype(int),
        "remote_access": df["device_remote_access_active"].astype(int),
        "emulator": df["device_is_emulator"].astype(int),
        "rooted": df["device_is_rooted"].astype(int),
        "vpn": df["network_is_vpn"].astype(int),
        "key_pasted": (df["session_key_input"] == "PASTED").astype(int),
        "session_seconds": (created - pd.to_datetime(df["session_started_at"], utc=True)).dt.total_seconds(),
        "payee_fraud_marks": df["payee_fraud_marks"],
        "payee_key_age_days": days("payee_key_created_at"),
        "payee_account_age_days": days("payee_account_opened_at"),
        # Never changed -> treat as very old (10 years).
        "password_changed_days": days("payer_password_changed_at").fillna(3650),
        "payer_age_years": days("payer_birth_date") / 365.25,
    })


def main() -> None:
    df = load()
    X = features(df)
    y = df["is_fraud"].astype(int)
    print(f"{len(df):,} transactions, {len(X.columns)} features, {y.mean():.2%} fraud\n")

    # 3. Split: stratify keeps the same fraud share in train and test.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"train: {len(X_train):,} rows   test: {len(X_test):,} rows\n")

    # 4. Train. StandardScaler puts every feature on the same scale
    #    (R$ 8.000 vs a 0/1 flag) so the weights are comparable.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    # 5. Evaluate on data the model never saw.
    pred = model.predict(X_test)
    baseline = 1 - y_test.mean()  # a "model" that always answers "not fraud"
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    print("=== Evaluation on the test set ===")
    print(f"accuracy                 {accuracy_score(y_test, pred):.2%}")
    print(f"'always legit' accuracy  {baseline:.2%}   <- the trap: accuracy alone means little")
    print(f"precision                {precision_score(y_test, pred):.2%}   of blocked, how many were fraud")
    print(f"recall                   {recall_score(y_test, pred):.2%}   of frauds, how many were caught\n")
    print("confusion matrix:")
    print(f"                 predicted legit   predicted fraud")
    print(f"  actual legit   {tn:>15,}   {fp:>15,}   <- false positives: good customers blocked")
    print(f"  actual fraud   {fn:>15,}   {tp:>15,}   <- {fn} frauds got through\n")

    # Which kinds of fraud slipped through? (the scenario is only used here,
    # to read the result, never as a feature)
    scenario = df.loc[X_test.index, "scenario"]
    fraud = y_test == 1
    caught = pd.Series(pred, index=X_test.index)[fraud].groupby(scenario[fraud]).agg(["sum", "count"])
    print("=== Recall by fraud scenario ===")
    for name, row in caught.assign(rate=caught["sum"] / caught["count"]).sort_values("rate").iterrows():
        print(f"  {name:<20} caught {int(row['sum']):>3} of {int(row['count']):>3}  ({row['rate']:.0%})")
    print()

    # 6. What did it learn? Positive weight pushes toward fraud.
    weights = pd.Series(model[-1].coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
    print("=== Learned weights (standardized) ===")
    for name, w in weights.items():
        print(f"  {name:<24} {w:+.2f}  {'fraud' if w > 0 else 'legit'}")


if __name__ == "__main__":
    main()
