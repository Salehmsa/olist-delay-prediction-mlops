# Olist Delivery Delay Prediction — MLOps Service

**English** · [العربية](README.ar.md)

[![CI/CD](https://github.com/Salehmsa/olist-delay-prediction-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Salehmsa/olist-delay-prediction-mlops/actions/workflows/ci.yml)
[![Deploy Space](https://github.com/Salehmsa/olist-delay-prediction-mlops/actions/workflows/deploy-space.yml/badge.svg)](https://github.com/Salehmsa/olist-delay-prediction-mlops/actions/workflows/deploy-space.yml)

**▶ [Try it live](https://salehmsa-olist-delay-api.hf.space)** · **[API docs](https://salehmsa-olist-delay-api.hf.space/api/docs)** · **[Project dashboard](https://salehmsa.github.io/demos/olist-mlops/)** (EN / AR)

A FastAPI service that flags Brazilian e-commerce orders likely to arrive
after their promised date — taken from notebooks to a reproducible,
tested, secured, monitored service that CI deploys live on every green push.

## At a glance

| | |
|---|---|
| **Model** | Class-balanced logistic regression, decision threshold 0.564 tuned on validation (F2) |
| **Result** (held-out test, 14,472 orders) | Delays caught **9% → 36%** vs. the original model; F2 0.11 → 0.31 |
| **Reproducible** | `python -m src.training.train` rebuilds the dataset from DVC-tracked CSVs (Backblaze B2) and retrains |
| **Serving** | FastAPI + Gradio demo, API key + per-client rate limit, ~44 ms per prediction (was ~350 ms) |
| **Load test** | 20 concurrent users: p95 **14 s → 1.4 s**, 0 errors |
| **Quality gates** | 149 tests, ruff + black, CI pulls the real model and verifies its md5 before building |
| **Ops** | Docker Compose (API, MLflow, Prometheus, Grafana), drift detection, prediction log, alerts |

```mermaid
flowchart LR
    CSV["data/raw (9 CSVs)<br/>DVC → Backblaze B2"] --> TR["src/training/train.py<br/>dataset · split · 4 candidates"]
    TR -->|runs, metrics| ML[(MLflow)]
    TR --> M["model + threshold<br/>DVC → B2"]
    M --> CI["GitHub Actions<br/>lint · 149 tests · md5 check"]
    CI --> IMG["GHCR image"]
    CI --> HF["Hugging Face Space<br/>Gradio form + /api"]
    IMG --> API["FastAPI /predict<br/>API key · rate limit"]
    API --> LOG[(prediction log)]
    API --> PROM[Prometheus] --> GRAF[Grafana]
```

## Quick start

```bash
git clone https://github.com/Salehmsa/olist-delay-prediction-mlops.git
cd olist-delay-prediction-mlops
pip install -r requirements-dev.txt "dvc[s3]==3.67.1"
dvc pull                      # needs a B2 key: see docs/data-versioning.md
docker compose up --build     # API :8000 · MLflow :5000 · Prometheus :9090 · Grafana :3000
```

Or try the hosted version with no setup: open the
[live demo](https://salehmsa-olist-delay-api.hf.space). Predictions through
the API need an `X-API-Key` header.

```bash
curl -X POST https://salehmsa-olist-delay-api.hf.space/api/predict \
  -H "X-API-Key: <key>" -H "Content-Type: application/json" \
  -d '{"customer_state":"RJ","order_status":"delivered","total_price":130,"total_freight":20,"total_payment":150,"avg_payment":150,"items_count":1,"unique_products":1,"unique_sellers":1,"payment_count":1,"max_installments":3,"approval_delay_hours":3,"review_score":5,"customer_zip_code_prefix":22000}'
```

## Model, read honestly

| Held-out test (14,472 orders, 6.6% delayed) | Original (RF, 0.5) | Current (LogReg, 0.564) |
|---|---|---|
| Recall, delayed orders | 0.09 | **0.36** |
| Precision, delayed orders | 0.31 | 0.19 |
| PR-AUC | 0.143 | 0.153 |
| Accuracy | 0.93 | 0.86 |

The gain comes mostly from class balancing and the tuned threshold, not
from better ranking: four model families land within 0.005 PR-AUC of each
other. The ceiling is the feature set — and `review_score` is only known
after delivery. Full evaluation: [docs/model.md](docs/model.md).

## Documentation

| Topic | |
|---|---|
| Model, training pipeline, evaluation, parity proof | [docs/model.md](docs/model.md) |
| Data and model versioning (DVC, Backblaze B2) | [docs/data-versioning.md](docs/data-versioning.md) |
| Running locally: setup, config, MLflow, API, Docker, tests | [docs/running-locally.md](docs/running-locally.md) |
| CI/CD and how CI gets the real model | [docs/ci-cd.md](docs/ci-cd.md) |
| Security and load test | [docs/security-and-performance.md](docs/security-and-performance.md) |
| Monitoring: metrics, drift, prediction log, alerts | [docs/monitoring.md](docs/monitoring.md) |
| Live deployment on Hugging Face | [docs/deployment.md](docs/deployment.md) |
| Task checklist and repository structure | [docs/project-status.md](docs/project-status.md) |

## Known limitations

- **Features need redesign:** no delivery-time information, and
  `review_score` is only available after delivery. Changing them changes
  the API request schema, so it is a planned, separate step.
- **Training is a script, not yet DVC stages:** `dvc repro` cannot rebuild
  the model yet; `python -m src.training.train` can.
- **The live demo runs on free hardware** and sleeps when idle: the first
  request after a pause is slow.

## About

An end-to-end MLOps project: from training notebooks to a reproducible,
tested, secured and monitored service, deployed live by CI. Data: [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(CC BY-NC-SA 4.0). Author: **Saleh Mahbub** — [GitHub](https://github.com/Salehmsa) ·
[Portfolio](https://salehmsa.github.io).
