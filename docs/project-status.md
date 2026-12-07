# Project status and structure

[← Back to README](../README.md)

> Part of the project documentation, moved out of the README to keep it short. Cross-references such as "see ... above" may point to another page in `docs/`.

## Project status

Built in the order the task specifies. A section is only checked once it is
wired into the running service end to end — not just present as a file.

- [x] 1. Repository & configuration
- [x] 2. Notebooks → Python modules (real 42-column feature contract)
- [x] 3. Logging & error handling
- [x] 4. Data versioning (DVC) & validation (Great Expectations) —
      `models/final_model.pkl` DVC-tracked, verified with a real
      add/push/delete/pull round trip (md5-identical); remote moved in
      Dec 2026 from a local folder to a shared Backblaze B2 bucket so CI
      and any fresh clone can `dvc pull` the real artifacts — see
      "Shared remote: Backblaze B2";
      `data/raw/` (the 9 source Olist CSVs) DVC-tracked the same way,
      added after the fact once its absence from the repo was caught —
      see "Data & artifact versioning" for the honest timeline
- [x] 5. Experiment tracking & model registry (MLflow)
- [x] 6. Testing (pytest) — 94 tests at the time (unit / data / model /
      integration); 113 as of Section 10 (+ `tests/monitoring`); 115 once
      `tests/model/test_notebook_parity.py` joined them (see "Model
      provenance" above) — see "Testing" below for the current count
- [x] 7. API (`/predict`, `/predict/batch`)
- [x] 8. Docker & Docker Compose — verified with a real Docker daemon,
      real model, `/predict/batch` tested live through the containers;
      connection string environment-driven via `.env`/`.env.example`,
      `.gitignore` added so a real `.env` can never reach the repo
- [x] 9. CI/CD — GitHub Actions verified on real infrastructure, not just
      simulated: [run #1](https://github.com/Salehmsa/olist-delay-prediction-mlops/actions/runs/35691357659)
      on the first push to `main` — `test` green (1m31s), `build-and-push`
      green (1m43s) right after it, image published to GHCR; pre-commit
      hooks installed and active locally too
- [x] 10. Monitoring — verified on **real infrastructure**, not just
      simulated: `docker compose up --build` brought up all 5 services on
      a real Docker daemon (Windows + WSL2/Docker Desktop); Prometheus's
      `/targets` page showed `olist-api` **UP** and actually scraping;
      Grafana provisioned its datasource and the "Olist Delivery Delay -
      Monitoring (Section 10)" dashboard automatically, with **zero
      manual setup**;
      driving 32 real predictions through `/predict` moved every panel
      live — `predictions_logged_total` climbed in real time, and
      `olist_prediction_drift_status` flipped from `-1`
      (`insufficient_data`) to `1` (`drift_detected`) exactly as
      `PredictionDriftDetected`'s own rule expects once the positive rate
      dropped to 0%. Both Docker Hub images resolved correctly too
      (`grafana/grafana:13.2.2` confirmed straight from the running UI's
      own footer) — the one thing this project couldn't confirm from its
      own sandbox. Same bar Section 9 was held to: a real run, not just
      files that look right.

## Structure

```
olist_mlops_task3_phase1/
├── app/
│   └── main.py         FastAPI app — routes + request/response wiring only,
│                        business logic lives in src/inference/pipeline.py
├── config/
│   └── config.yaml      every path, MLflow setting, host/port, log setting
├── data/
│   └── raw/               the 9 raw Olist CSVs (customers, orders, order
│                           items, payments, reviews, products, sellers,
│                           geolocation, category translation) — ~124MB
│                           combined, DVC-tracked as one unit (data/raw.dvc)
│                           exactly like models/final_model.pkl below —
│                           gitignored, restored with `dvc pull`. What
│                           Notebooks 01-06 actually read to start from;
│                           never read by the running service or the image
│                           (.dockerignore excludes it, same as notebooks/)
├── models/               real fitted artifacts from Notebooks 05/06:
│                         encoder.pkl, scaler.pkl, imputer.pkl,
│                         feature_list.json — small, committed to git
│                         directly. final_model.pkl (95MB) is DVC-managed
│                         instead (see "Data & artifact versioning" above)
│                         — gitignored, tracked via final_model.pkl.dvc,
│                         restored with `dvc pull`. All read by
│                         src/training/log_model.py only; the running
│                         service loads everything through MLflow instead
├── .dvc/                 DVC's own config + internal cache/state
├── .dvcignore
├── mlflow.db             created on first `log_model.py` run — MLflow's
│                          SQLite tracking + registry store, LOCAL dev only;
│                          inside Docker this is superseded by the mlflow
│                          service + mlflow_data volume below (not present
│                          in a fresh copy of this project until then)
├── mlruns/                MLflow's artifact store — same local-dev-only,
│                           created-on-first-run caveat as mlflow.db
├── notebooks/             training notebooks, for lineage — never executed
│                          by the service or the image. Notebook 06 (model
│                          training/evaluation) is included; 01–05 are not
│                          yet copied in — see notebooks/README.md
├── scripts/
│   └── register_if_needed.py   docker-compose's `register` service —
│                                 registers the real model (real metrics,
│                                 KNOWN_METRICS is filled in) only if none
│                                 exists yet (Section 8)
├── src/
│   ├── data/              preprocessing (impute / scale / encode)
│   ├── features/          feature engineering (review_missing)
│   ├── inference/          input building, model registry resolution,
│   │                       prediction, the run_pipeline() orchestrator
│   ├── monitoring/          Section 10: prediction_log.py (SQLite log),
│   │                        drift.py (positive-rate + PSI), metrics.py
│   │                        (custom Prometheus metrics + DriftCollector)
│   ├── schemas/            pydantic request/response contracts
│   ├── training/           log_model.py — registers models/*.pkl into
│   │                       MLflow; never called by the running service
│   ├── utils/               config loader (env-overridable MLflow
│   │                        tracking URI, Section 8), logger
│   └── validation/          Great Expectations suite + validation wrapper
├── monitoring/               Section 10: config for the prometheus/grafana
│                              containers, read directly from this checkout
│                              via docker-compose.yml's volume mounts —
│                              never copied into the api/register image
│                              (.dockerignore excludes it)
│   ├── prometheus/
│   │   ├── prometheus.yml   scrape config (targets api:8000 every 10s) +
│   │   │                     rule_files pointing at alerts.yml
│   │   └── alerts.yml       the 3 alert rules — see "Monitoring" below
│   └── grafana/
│       ├── provisioning/     datasource + dashboard-provider YAML, loaded
│       │                     automatically on container start
│       └── dashboards/
│           └── olist_monitoring.json   the dashboard itself, 9 panels
├── tests/
│   ├── conftest.py         shared fixtures + auto-bootstraps an MLflow
│   │                       registration if none exists yet (fresh clone /
│   │                       CI) — needs `dvc pull` to have run first, same
│   │                       as everything else that reads final_model.pkl
│   ├── fixtures/
│   │   ├── generate_ci_dummy_model.py   builds the CI-only dummy model
│   │   │                                  below (Section 9) — re-run only
│   │   │                                  if feature_list.json's columns
│   │   │                                  ever change
│   │   └── ci_dummy_model.pkl            tiny (~26KB), schema-correct,
│   │                                      committed to git directly — used
│   │                                      ONLY by CI, never locally/Docker
│   ├── unit/                preprocessing, feature engineering, utilities
│   ├── data/                 schema, ranges, nulls, leakage checks
│   ├── model/                 the model loads, predicts the right shape
│   ├── monitoring/             prediction_log.py + drift.py, each against
│   │                           its own throwaway SQLite DB (13 tests)
│   └── integration/           API routes + the pipeline, end to end —
│                               including /metrics and /monitoring/summary
├── pytest.ini
├── ruff.toml                 excludes notebooks/ from lint — a training
│                             artifact kept for lineage, not source; keeps
│                             the pre-commit ruff hook (--fix) from
│                             rewriting notebook cells at commit time too
├── requirements.txt         runtime dependencies, pinned
├── requirements-dev.txt     + test / lint / format tooling
├── Dockerfile               the API image — multi-stage, non-root, healthcheck
├── Dockerfile.mlflow        the mlflow tracking/registry server image
├── docker-compose.yml       mlflow + register + api + prometheus + grafana —
│                             one command, fresh clone
├── .github/
│   └── workflows/
│       └── ci.yml            Section 9: lint → format check → test, then
│                               build+push to GHCR on main only — see
│                               "CI/CD (Section 9)" below
├── .pre-commit-config.yaml   the same lint/format checks, run locally
│                               before a commit — `pre-commit install`
├── .env.example             documents MLFLOW_TRACKING_URI and Grafana's
│                             admin user/password + their safe defaults
│                             (Section 8: env vars for secrets/connection
│                             strings) — copy to .env only to override one
├── .gitignore                keeps .env, mlflow.db, mlruns/, logs/*.db,
│                             caches, venvs out of git — mirrors
│                             .dockerignore's reasoning where it applies,
│                             different list where it doesn't
└── .dockerignore              also excludes monitoring/ from the image
                                build context (Section 10) — those configs
                                are read straight from this checkout by
                                the prometheus/grafana containers, never
                                needed inside api/register's own image
```
