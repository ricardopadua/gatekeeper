"""Feature matrix and model training shared by the scripts."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from dataset import time_split
from gk_features import HISTORY_FEATURES, PAYLOAD_FEATURES, history_features, payload_features

FEATURES = PAYLOAD_FEATURES + HISTORY_FEATURES


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Payload + point-in-time history features, one row per transaction."""
    return pd.concat([payload_features(df), history_features(df)], axis=1)[FEATURES]


def train_logreg(X: pd.DataFrame, y: pd.Series, train: pd.Index) -> Pipeline:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return model.fit(X.loc[train], y[train])


def train_xgboost(X: pd.DataFrame, y: pd.Series, df: pd.DataFrame, train: pd.Index) -> XGBClassifier:
    """Early stopping watches the latest 15% of `train` (validation), never the test set."""
    fit, valid = time_split(df.loc[train], test_share=0.15)
    model = XGBClassifier(
        n_estimators=1000,  # upper bound; early stopping picks the real number
        max_depth=4,  # each tree asks at most 4 questions in a row
        learning_rate=0.05,  # how much each new tree is allowed to correct
        subsample=0.8,  # each tree sees 80% of rows: less overfitting
        colsample_bytree=0.8,  # ...and 80% of features
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=42,
    )
    return model.fit(X.loc[fit], y[fit], eval_set=[(X.loc[valid], y[valid])], verbose=False)
