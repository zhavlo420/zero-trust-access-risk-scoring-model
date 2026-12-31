# Zero-trust access risk scoring model

This project builds a production-minded zero-trust access risk scoring model workflow inside the broader area of security, privacy, and risk AI. It follows the same pattern as a strong portfolio implementation: define the prediction or decision task, prepare a small baseline dataset, train a reliable model, evaluate it with appropriate metrics, and outline the path to a deployable application.

## Architecture

```mermaid
flowchart LR
  A[CSV/URL or synthetic smoke data] --> B[src/data.py]
  B --> C[Deterministic train/validation/test split]
  C --> D[src/model.py: StandardScaler + Random Forest]
  D --> E[src/train.py: checkpoint]
  E --> F[src/evaluate.py: metrics/samples]
  E --> G[src/serve.py: FastAPI]
```

## Repository layout

`configs/params.yaml`, `src/data.py`, `src/model.py`, `src/train.py`, `src/evaluate.py`, `src/serve.py`, `tests/`, `Dockerfile`, `.github/workflows/ci.yml`, and `README.md`.

`src/baseline_toy.py` preserves the starter only as a documented sanity check. The production model is StandardScaler + Random Forest.

## Setup

```powershell
cd "D:\ai agent\project\PROJECT_0886_zero_trust_access_risk_scoring_model"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

No GPU or external API key is required for tests.

## Run

```powershell
python -m src.train --config configs/params.yaml --seed 42
python -m src.evaluate --config configs/params.yaml --seed 42
python -m pytest -q
python -m uvicorn src.serve:app --host 127.0.0.1 --port 8000
```

## Real dataset

Set `dataset.mode` to `csv` with `dataset.real_csv`, or `url` with `dataset.real_url`, and provide the configured label/text or numeric feature columns. The project-spec dataset ideas are retained as domain context, but dataset licensing, schema, and leakage must be validated before benchmark claims.

## API

- `GET /health`
- `POST /predict`
- Swagger: http://127.0.0.1:8000/docs

The serving contract accepts `text` for text projects or `features` for tabular projects.

## Benchmarks

| Metric | Synthetic smoke benchmark |
|---|---|
| Precision | [TBD] |
| Recall | [TBD] |
| F1 | [TBD] |
| False-positive rate | [TBD] |
| Latency/throughput | [TBD] |

Run the commands above to generate `artifacts/metrics.json` and `artifacts/sample_outputs.json`.

## Trade-offs and failure modes

- Synthetic smoke data verifies code paths, not real-world model quality.
- Mixed precision and GPU-only downloads are not required for the CPU baseline.
- Early stopping is not applicable to the selected estimator; checkpoint round-trip and deterministic seeding are provided.
- Missing values, schema drift, class imbalance, concept drift, and domain shift require monitoring and retraining.

## Resume bullets

- Built a reproducible zero-trust access risk scoring model pipeline with deterministic splits, schema validation, a standardscaler + random forest model, checkpointing, and artifact-backed evaluation.
- Added a FastAPI inference contract, drift/missing-value safeguards, Docker packaging, and CI smoke tests.
- Documented benchmark limitations and real-dataset integration path without claiming `[TBD]` production results.

## Docker

```powershell
docker build -t project_0886_zero_trust_access_risk_scoring_model .
docker run --rm -p 8000:8000 project_0886_zero_trust_access_risk_scoring_model
```

## YouTube walkthrough

Use this section as a scene-by-scene script while recording a tutorial.

### 1. Explain the problem (45–60 seconds)

- State the project name and the real-world problem.
- Explain why a baseline alone is insufficient.
- Show the architecture diagram near the top of this README.

### 2. Set up the environment (2–3 minutes)

```powershell
cd "D:\ai agent\project\PROJECT_0886_zero_trust_access_risk_scoring_model"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Point out that the virtual environment isolates project dependencies and that no GPU or external API key is required for the smoke test.

### 3. Understand the data (2–3 minutes)

```powershell
python -m src.train --config configs/params.yaml --seed 42
```

Explain:

- `configs/params.yaml` selects synthetic or real data.
- `src/data.py` loads data, validates schema, checks shapes/missing values, and creates deterministic splits.
- The synthetic mode is intentionally small and offline for fast CI.
- The real CSV/URL mode must use the configured label and feature/text columns.

### 4. Explain the model (2–3 minutes)

Open `src/model.py` and explain the selected estimator, preprocessing, and why it matches this project. Show `src/baseline_toy.py` only as the original sanity check, not the primary implementation.

### 5. Train and checkpoint (2–3 minutes)

```powershell
python -m src.train --config configs/params.yaml --seed 42
```

Show `artifacts/train_summary.json` and `artifacts/checkpoint.joblib`. Explain that the checkpoint records the fitted estimator and preprocessing state for reproducible evaluation and serving.

### 6. Evaluate honestly (2–3 minutes)

```powershell
python -m src.evaluate --config configs/params.yaml --seed 42
```

Open:

- `artifacts/metrics.json`
- `artifacts/sample_outputs.json`

Discuss precision, recall, F1, false-positive rate, latency, throughput, confusion matrix, and failure slices. Label synthetic results as smoke-test results, not production evidence.

### 7. Run the API (3–4 minutes)

```powershell
python -m uvicorn src.serve:app --host 127.0.0.1 --port 8000
```

- Open http://127.0.0.1:8000/docs
- Test `GET /health`
- Test `POST /predict`
- Explain Pydantic input validation, model-not-ready handling, timeout fallback, and the serving model checkpoint.

### 8. Run tests and CI (2 minutes)

```powershell
python -m pytest -q
```

Explain that tests cover data shape/schema behavior, checkpoint round-trip, API validation, and the core model contract. The GitHub Actions workflow runs the same smoke path in CI.

### 9. Close with limitations (1–2 minutes)

- Explain the synthetic-data limitation.
- Explain the real-dataset integration required for production claims.
- Discuss domain-specific failure modes, monitoring, retraining, privacy/security controls, and human review.
- Do not claim `[TBD]` benchmark values as measured production results.

## Beginner troubleshooting

| Problem | Check |
|---|---|
| `ModuleNotFoundError` | Activate `.venv`, confirm `pip install -r requirements.txt` |
| `FileNotFoundError: checkpoint.joblib` | Run `python -m src.train --config configs/params.yaml --seed 42` first |
| API returns `503` | Train the checkpoint or verify `MODEL_CHECKPOINT` |
| API validation error | Confirm the request has `text` or the required `features` object |
| Metrics look unrealistically perfect | Verify that synthetic smoke data is not being presented as production evidence |
| Real CSV fails | Confirm label and configured feature/text columns exist and contain no unsupported missing values |

## Suggested on-screen flow

```mermaid
flowchart TD
  A[Introduce problem] --> B[Show architecture]
  B --> C[Create virtual environment]
  C --> D[Explain data and schema]
  D --> E[Explain model]
  E --> F[Train checkpoint]
  F --> G[Evaluate artifacts]
  G --> H[Demo FastAPI]
  H --> I[Run tests and CI]
  I --> J[Explain limitations]
```

## Narration checklist

- [ ] Name the project and intended domain
- [ ] Explain the architecture diagram
- [ ] Show exact setup commands
- [ ] Explain synthetic versus real data
- [ ] Explain model choice and trade-offs
- [ ] Run training
- [ ] Open metrics and sample outputs
- [ ] Demo `/health` and `/predict`
- [ ] Run tests
- [ ] State `[TBD]` for real-world benchmarks
- [ ] Explain failure modes and next steps

## Exact keyboard and terminal sequence

1. Open PowerShell in the project folder.
2. Create and activate `.venv`.
3. Install `requirements.txt`.
4. Run `python -m src.train --config configs/params.yaml --seed 42`.
5. Run `python -m src.evaluate --config configs/params.yaml --seed 42`.
6. Open `artifacts/metrics.json`.
7. Open `artifacts/sample_outputs.json`.
8. Start Uvicorn.
9. Open `/docs`.
10. Submit one valid request and one invalid request.
11. Run `python -m pytest -q`.
12. Finish with the limitations slide.
