# Zero-trust access risk scoring model

**A reproducible, offline-friendly machine-learning project for zero-trust access risk scoring model.**

This project builds a production-minded zero-trust access risk scoring model workflow inside the broader area of security, privacy, and risk AI. It follows the same pattern as a strong portfolio implementation: define the prediction or decision task, prepare a small baseline dataset, train a reliable model, evaluate it with appropriate metrics, and outline the path to a deployable application.

## Overview

This repository contains an end-to-end local baseline for the project domain:

- Deterministic synthetic smoke data for fast, offline testing
- Real CSV/URL integration hooks for domain-specific data
- Schema and shape validation
- A reproducible StandardScaler + Random Forest model
- Deterministic train, validation, and test splits
- Checkpoint generation and round-trip loading
- Metrics, sample outputs, latency, and throughput artifacts
- A FastAPI serving contract
- Docker packaging and CI automation

## Core capabilities

- [x] Offline smoke test that does not require a GPU or external API key
- [x] Reproducible seed handling and deterministic splits
- [x] Input schema checks and missing-value handling
- [x] Model checkpoint save/load
- [x] Precision, recall, F1, false-positive rate, latency, and throughput
- [x] FastAPI `/health` and `/predict` endpoints
- [x] Pydantic request validation
- [x] Timeout fallback and model-not-ready handling
- [x] Docker and GitHub Actions support
- [x] Explicit `[TBD]` markers for real-world benchmarks

## How it works

```mermaid
flowchart LR
    A[Input data] --> B[src/data.py]
    B --> C[Validation and deterministic split]
    C --> D[src/model.py]
    D --> E[src/train.py]
    E --> F[Checkpoint and training summary]
    F --> G[src/evaluate.py]
    G --> H[Metrics and sample artifacts]
    F --> I[src/serve.py]
    I --> J[FastAPI]
```

1. `src/data.py` loads synthetic or real data and validates its schema.
2. `src/train.py` creates deterministic splits and trains the model.
3. `src/model.py` applies preprocessing and the selected estimator.
4. `src/evaluate.py` writes metrics and sample outputs.
5. `src/serve.py` exposes the trained model with validation and reliability handling.

## Project structure

```text
PROJECT_0886_zero_trust_access_risk_scoring_model/
├── configs/
│   └── params.yaml
├── src/
│   ├── baseline_toy.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── serve.py
├── tests/
├── artifacts/
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or newer
- pip
- Docker is optional
- No GPU or external API key is needed for the smoke test

## Quick start

```powershell
cd "D:\ai agent\project\PROJECT_0886_zero_trust_access_risk_scoring_model"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train

```powershell
python -m src.train --config configs/params.yaml --seed 42
```

The training command creates:

- `artifacts/checkpoint.joblib`
- `artifacts/train_summary.json`

## Evaluate

```powershell
python -m src.evaluate --config configs/params.yaml --seed 42
```

Evaluation creates:

- `artifacts/metrics.json`
- `artifacts/sample_outputs.json`

The synthetic smoke benchmark is for CI and local verification only. Real-dataset benchmark values remain `[TBD]`.

## Run the API

```powershell
python -m uvicorn src.serve:app --host 127.0.0.1 --port 8000
```

Open:

- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/health

Example request:

```json
{"features": {"feature_0": 1.0, "feature_1": 2.0, "feature_2": 3.0, "feature_3": 4.0}}
```

The API returns a structured prediction response. Invalid input is rejected by Pydantic validation.

## Tests

```powershell
python -m pytest -q
```

Tests cover:

- Data shape and schema behavior
- Missing-value and invalid-input handling
- Model checkpoint round-trip
- API health and validation contract
- Core model behavior

## Docker

```powershell
docker build -t project_0886_zero_trust_access_risk_scoring_model .
docker run --rm -p 8000:8000 project_0886_zero_trust_access_risk_scoring_model
```

## Real dataset integration

The configuration supports synthetic, CSV, and URL modes. To evaluate a real dataset:

1. Obtain a licensed public or approved private dataset.
2. Set `dataset.mode` to `csv` or `url`.
3. Set `dataset.real_csv` or `dataset.real_url`.
4. Confirm the label and configured feature/text columns.
5. Validate licensing, schema, missing values, leakage, class balance, and domain drift.
6. Run training and evaluation.

Do not claim production quality until the real-dataset benchmark is measured and reviewed.

## Benchmarks

| Metric | Synthetic smoke test | Real dataset |
|---|---|---|
| Precision | [TBD] | [TBD] |
| Recall | [TBD] | [TBD] |
| F1 | [TBD] | [TBD] |
| False-positive rate | [TBD] | [TBD] |
| Latency | [TBD] | [TBD] |
| Throughput | [TBD] | [TBD] |

## Limitations

- Synthetic smoke data validates code paths, not real-world quality.
- The selected model is a practical baseline, not a production guarantee.
- Mixed precision and GPU acceleration are not required for this CPU baseline.
- Early stopping is not applicable to every estimator; deterministic training and checkpointing are provided.
- Concept drift, adversarial inputs, class imbalance, schema changes, and domain shift require monitoring.
- Domain-specific legal, privacy, security, and human-review controls must be applied before production use.

## Roadmap

- Validate with a licensed real dataset
- Add production experiment tracking
- Add data drift and model-quality monitoring
- Add persisted audit logs and alert integration
- Add deployment and rollback automation
- Add domain-specific human-review workflows

## YouTube walkthrough

Use this README as a scene-by-scene guide:

1. Introduce the project problem and intended domain.
2. Show the architecture diagram.
3. Create and activate the virtual environment.
4. Explain synthetic versus real data.
5. Explain the model and preprocessing choices.
6. Run training and open the checkpoint summary.
7. Run evaluation and open metrics/sample artifacts.
8. Start FastAPI and demonstrate `/health` and `/predict`.
9. Run tests and explain CI.
10. Finish with limitations and real-dataset `[TBD]` benchmarks.

## License

Add or verify a license appropriate for your repository before public distribution.
