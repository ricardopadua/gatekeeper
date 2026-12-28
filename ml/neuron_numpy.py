"""Step 5.1: one neuron trained by hand with NumPy.

A neuron is a weighted sum plus a sigmoid, exactly a logistic regression.
Here nothing is hidden: we compute the prediction, the error and the
weight update ourselves (gradient descent), then check that we land on
the same weights and results as scikit-learn's LogisticRegression.

Run:
  .venv/bin/python neuron_numpy.py
"""

import numpy as np
import pandas as pd

from dataset import load, report, time_split
from models import FEATURES, build_features, train_logreg


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Squeezes any number into (0, 1): a probability."""
    return 1 / (1 + np.exp(-z))


def one_step_demo() -> None:
    """The example from the lesson: a fraud (label 1) scored only 0.30,
    with "new account" active. Which way does its weight move?"""
    w, x, y, lr = 3.0, 1.0, 1, 0.1
    p = 0.30
    error = p - y  # -0.70: the neuron guessed too low
    new_w = w - lr * error * x
    print("=== One update by hand ===")
    print(f"prediction {p:.2f}, truth {y}  ->  error {error:+.2f}")
    print(f"w = {w} - {lr} x ({error:+.2f}) x {x:.0f} = {new_w:.2f}  (went up: next time it suspects more)\n")


class Neuron:
    """z = X @ w + b ; p = sigmoid(z). Trained with full-batch gradient descent."""

    def __init__(self, n_features: int, lr: float = 1.0, l2: float = 0.0):
        self.w = np.zeros(n_features)  # start knowing nothing
        self.b = 0.0
        self.lr = lr  # size of each step
        self.l2 = l2  # pulls weights toward 0, same penalty as sklearn's default

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(X @ self.w + self.b)

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Log loss: tiny when confident and right, huge when confident and wrong."""
        p = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def step(self, X: np.ndarray, y: np.ndarray) -> None:
        """One gradient descent step over all rows.
        For each weight: average of (error x input), the rule from the lesson."""
        error = self.predict_proba(X) - y
        grad_w = X.T @ error / len(y) + self.l2 * self.w
        grad_b = error.mean()
        self.w -= self.lr * grad_w
        self.b -= self.lr * grad_b

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int) -> "Neuron":
        for epoch in range(epochs + 1):
            if epoch in (0, 10, 100, 1000, 10000) or epoch == epochs:
                print(f"  epoch {epoch:>5}   loss {self.loss(X, y):.4f}")
            if epoch < epochs:
                self.step(X, y)
        return self


def main() -> None:
    one_step_demo()

    df = load()
    X = build_features(df)
    y = df["is_fraud"].astype(int)
    train, test = time_split(df)

    # Standardize by hand with train statistics only: every feature gets
    # mean 0 and std 1, so one learning rate fits all weights.
    mean, std = X.loc[train].mean(), X.loc[train].std(ddof=0).replace(0, 1)
    X_train = ((X.loc[train] - mean) / std).to_numpy()
    X_test = ((X.loc[test] - mean) / std).to_numpy()

    # sklearn minimizes 0.5*|w|^2 + C*sum(loss) with C=1; dividing by n rows
    # gives mean(loss) + |w|^2 / (2n), so the matching penalty is 1/n.
    print("=== Training the neuron (gradient descent) ===")
    neuron = Neuron(len(FEATURES), lr=1.0, l2=1 / len(train))
    neuron.fit(X_train, y[train].to_numpy(), epochs=30000)
    print()

    sk = train_logreg(X, y, train)
    scenario = df.loc[test, "scenario"]
    results = [
        report("neuron by hand (NumPy)", y[test], (neuron.predict_proba(X_test) >= 0.5).astype(int), scenario),
        report("LogisticRegression (sklearn)", y[test], sk.predict(X.loc[test]), scenario),
    ]

    print("=== Comparison ===")
    print(pd.DataFrame(results).set_index("model").to_string(
        formatters={c: "{:.2%}".format for c in ["accuracy", "precision", "recall"]}))

    weights = pd.DataFrame(
        {"by hand": neuron.w, "sklearn": sk[-1].coef_[0]}, index=FEATURES
    ).sort_values("sklearn", key=abs, ascending=False)
    print("\n=== Weights (standardized, + pushes toward fraud) ===")
    print(weights.to_string(float_format="{:+.2f}".format))
    print(f"\nbias: by hand {neuron.b:+.2f}   sklearn {sk[-1].intercept_[0]:+.2f}")
    gap = np.abs(neuron.predict_proba(X_test) - sk.predict_proba(X.loc[test])[:, 1]).max()
    print(f"largest probability gap on test: {gap:.4f}")


if __name__ == "__main__":
    main()
