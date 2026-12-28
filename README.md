# Gatekeeper

Real-time fraud detection for Pix transactions, built end to end and run locally.

A simulator generates labeled Pix traffic (legitimate customers, fraud attacks
and legitimate look-alikes). Models are trained on it and, next, served by a
low-latency decision API.

## Results so far

Test set = the most recent 20% of time (train on the past, predict the future).

| Model | Recall | False positives |
|---|---|---|
| Logistic regression, transaction payload only | 62% | 36 |
| + point-in-time customer history features | 88% | 10 |
| XGBoost | 93% | 1 |

- PR-AUC 0.990 (XGBoost).
- A cost-based threshold (0.04 instead of 0.5) cuts the estimated fraud loss
  from R$ 22.2k to R$ 4.2k on the test set.
- A single neuron trained by hand with NumPy (gradient descent) reproduces
  scikit-learn's logistic regression.

## Layout

```
apps/simulator     Rust: Pix traffic generator, CLI export + egui control panel
packages/features  Python: features shared by training and serving
ml/                Training and evaluation scripts
schemas/           JSON Schemas: pix-transaction, pix-label (kept apart to avoid leakage)
apps/gate          Decision API (FastAPI, Redis), planned
apps/brain         LLM review: RAG, MCP, agents, planned
apps/dashboard     React + TypeScript, planned
```

## Quick start

```bash
# Generate a dataset
cd apps/simulator
cargo run --release -- export --out ../../ml/data

# Train and evaluate
cd ../../ml
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python xgboost_model.py
```

## Roadmap

- [x] Synthetic labeled Pix traffic
- [x] Logistic regression, history features, XGBoost, cost-based threshold
- [ ] Neural networks (NumPy, backpropagation, PyTorch) vs XGBoost
- [ ] Decision API with p95 latency under 35 ms
- [ ] LLM review of borderline cases: structured output, RAG over Central Bank rules, MCP, LangGraph, Langfuse
- [ ] Dashboard

Everything runs locally; LLMs via Ollama.
