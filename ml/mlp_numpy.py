"""Step 5.2: a neural network with one hidden layer, backpropagation by hand.

    features -> hidden layer (ReLU) -> output neuron (sigmoid) -> P(fraud)

Forward: compute the prediction layer by layer.
Backward: the error at the output is passed back to each hidden neuron in
proportion to its weight on the output (its influence), and a neuron that
was off (ReLU = 0) gets no blame. Each weight then moves by the 5.1 rule:
step = learning rate x blame x input.

Before training, a gradient check compares backprop with a brute-force
numerical derivative, so we know the hand-written gradients are right.

Run:
  .venv/bin/python mlp_numpy.py
"""

import numpy as np
import pandas as pd

from dataset import load, report, time_split
from models import FEATURES, build_features, train_logreg
from neuron_numpy import sigmoid


class MLP:
    def __init__(self, n_in: int, n_hidden: int, lr: float = 0.1, l2: float = 1e-4, seed: int = 42):
        rng = np.random.default_rng(seed)
        # Random start (not zeros): with equal weights every hidden neuron
        # would get the same blame and learn the same pattern.
        self.params = {
            "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
            "b1": np.zeros(n_hidden),
            "W2": rng.normal(0, np.sqrt(1 / n_hidden), n_hidden),
            "b2": np.zeros(1),
        }
        self.lr, self.l2 = lr, l2

    def forward(self, X: np.ndarray):
        p = self.params
        z1 = X @ p["W1"] + p["b1"]  # each hidden neuron: weighted sum of the features
        h = np.maximum(z1, 0)  # ReLU: negative -> 0 (neuron off)
        out = sigmoid(h @ p["W2"] + p["b2"])  # output neuron combines the hidden patterns
        return z1, h, out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[2]

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        out = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)
        log_loss = -np.mean(y * np.log(out) + (1 - y) * np.log(1 - out))
        penalty = self.l2 / 2 * (np.sum(self.params["W1"] ** 2) + np.sum(self.params["W2"] ** 2))
        return float(log_loss + penalty)

    def gradients(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Backpropagation: blame flows from the output back to every weight."""
        p = self.params
        z1, h, out = self.forward(X)

        # 1. Output: blame = error (prediction - truth), averaged over rows.
        d_out = (out - y) / len(y)
        g = {"W2": h.T @ d_out + self.l2 * p["W2"], "b2": np.array([d_out.sum()])}

        # 2. Hidden: blame of each neuron = output error x its weight on the output...
        d_h = np.outer(d_out, p["W2"])
        # ...but a neuron that was off (z1 <= 0) did not influence anything.
        d_z1 = d_h * (z1 > 0)

        # 3. First layer weights: blame of the neuron they feed x their input.
        g["W1"] = X.T @ d_z1 + self.l2 * p["W1"]
        g["b1"] = d_z1.sum(axis=0)
        return g

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int, batch: int = 256, seed: int = 0) -> "MLP":
        """Mini-batch gradient descent: one step per batch of rows, shuffled every epoch."""
        rng = np.random.default_rng(seed)
        for epoch in range(epochs + 1):
            if epoch in (0, 1, 5, 20) or epoch % 50 == 0:
                print(f"  epoch {epoch:>4}   loss {self.loss(X, y):.4f}")
            if epoch == epochs:
                break
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch):
                rows = order[start:start + batch]
                for name, grad in self.gradients(X[rows], y[rows]).items():
                    self.params[name] -= self.lr * grad
        return self


def gradient_check(X: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> None:
    """Nudge every weight up and down, measure how the loss changes, and
    compare with backprop. Slow (two forward passes per weight), so a tiny
    network on a few rows."""
    net = MLP(X.shape[1], n_hidden=4, l2=1e-2, seed=1)
    analytic = net.gradients(X, y)
    worst = 0.0
    for name, values in net.params.items():
        for i in np.ndindex(values.shape):
            original = values[i]
            values[i] = original + eps
            up = net.loss(X, y)
            values[i] = original - eps
            down = net.loss(X, y)
            values[i] = original
            numeric = (up - down) / (2 * eps)
            a = analytic[name][i]
            worst = max(worst, abs(a - numeric) / max(abs(a) + abs(numeric), 1e-8))
    status = "OK" if worst < 1e-5 else "MISMATCH"  # < 1e-5 is float noise
    print(f"=== Gradient check ===\nlargest relative gap backprop vs numeric: {worst:.1e}  {status}\n")


def main() -> None:
    df = load()
    X = build_features(df)
    y = df["is_fraud"].astype(int)
    train, test = time_split(df)

    mean, std = X.loc[train].mean(), X.loc[train].std(ddof=0).replace(0, 1)
    X_train = ((X.loc[train] - mean) / std).to_numpy()
    X_test = ((X.loc[test] - mean) / std).to_numpy()
    y_train = y[train].to_numpy()

    rng = np.random.default_rng(7)
    sample = rng.choice(len(y_train), 64, replace=False)
    gradient_check(X_train[sample], y_train[sample])

    print("=== Training the network: 16 hidden neurons ===")
    net = MLP(len(FEATURES), n_hidden=16).fit(X_train, y_train, epochs=100)
    print()

    sk = train_logreg(X, y, train)
    scenario = df.loc[test, "scenario"]
    results = [
        report("one neuron (logistic regression)", y[test], sk.predict(X.loc[test]), scenario),
        report("hidden layer, backprop by hand", y[test], (net.predict_proba(X_test) >= 0.5).astype(int), scenario),
    ]

    print("=== Comparison ===")
    print(pd.DataFrame(results).set_index("model").to_string(
        formatters={c: "{:.2%}".format for c in ["accuracy", "precision", "recall"]}))


if __name__ == "__main__":
    main()
