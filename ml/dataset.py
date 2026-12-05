"""Loading the simulator dataset and reporting results, shared by the scripts."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

DATA = Path(__file__).parent / "data"


def load() -> pd.DataFrame:
    """One row per transaction, nested JSON flattened (payer.document -> payer_document),
    joined with its label. Rows are in time order."""
    raw = pd.read_json(DATA / "transactions.jsonl", lines=True)
    tx = pd.json_normalize(raw.to_dict("records"), sep="_")
    labels = pd.read_json(DATA / "labels.jsonl", lines=True)
    df = tx.merge(labels, on="end_to_end_id", validate="one_to_one")
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df.sort_values("created_at", kind="stable").reset_index(drop=True)


def time_split(df: pd.DataFrame, test_share: float = 0.2) -> tuple[pd.Index, pd.Index]:
    """Train on the past, test on the most recent days, like production:
    a model is always trained on yesterday and used on tomorrow."""
    cut = df["created_at"].quantile(1 - test_share)
    return df.index[df["created_at"] < cut], df.index[df["created_at"] >= cut]


def report(name: str, y_true: pd.Series, pred, scenario: pd.Series) -> dict:
    """Prints the evaluation of one model and returns its headline numbers."""
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    result = {
        "model": name,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "false_positives": int(fp),
        "missed_frauds": int(fn),
    }
    print(f"=== {name} ===")
    print(f"accuracy  {result['accuracy']:.2%}   precision {result['precision']:.2%}   recall {result['recall']:.2%}")
    print(f"good customers blocked {fp:,}   frauds missed {fn:,} of {fn + tp:,}")

    fraud = y_true == 1
    caught = pd.Series(pred, index=y_true.index)[fraud].groupby(scenario[fraud]).agg(["sum", "count"])
    caught["rate"] = caught["sum"] / caught["count"]
    for s, row in caught.sort_values("rate").iterrows():
        print(f"  {s:<20} caught {int(row['sum']):>3} of {int(row['count']):>3}  ({row['rate']:.0%})")
    print()
    return result
