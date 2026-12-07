# Running locally

[← Back to README](../README.md)

> Part of the project documentation, moved out of the README to keep it short. Cross-references such as "see ... above" may point to another page in `docs/`.

## Setup

```bash
cd olist_mlops_task3_phase1
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements-dev.txt   # pulls in requirements.txt too
```

`requirements.txt` is pinned to versions confirmed to load the current
`models/*.pkl` cleanly. If your notebook kernel used different
scikit-learn/pandas versions, match `requirements.txt` to that kernel
exactly — see the comment at the top of the file.

## Configuration

Every path, host/port, log setting, MLflow setting, and monitoring
parameter lives in `config/config.yaml` and is loaded once via
`src/utils/config_loader.py`. Nothing in `app/` or `src/` hardcodes a path
or a parameter. The `monitoring:` block (Section 10 — prediction-log path,
drift window/thresholds) is documented in full in "Monitoring (Section 10)"
below, alongside its own config file, not repeated here.

**Secrets and connection strings (Section 8):** the settings that
legitimately differ by environment — where `api`/`register` reach
MLflow, and Grafana's admin login — are never hardcoded in a committed
file. `src/utils/config_loader.py` reads the MLflow URI from the
`MLFLOW_TRACKING_URI` environment variable when set, falling back to
`config.yaml`'s local default otherwise; Grafana reads its own two
variables directly (`docker-compose.yml`'s `environment:` block — it has
no `config.yaml` of its own to fall back to). Inside Docker,
`docker-compose.yml` supplies all three via
`${MLFLOW_TRACKING_URI:-http://mlflow:5000}`,
`${GRAFANA_ADMIN_USER:-admin}`, `${GRAFANA_ADMIN_PASSWORD:-admin}` —
Compose-native substitution from a `.env` file in the project root, not a
bare string in the compose file. `.env.example` documents all three
variables and their safe defaults; copy it to `.env` only if you need to
override one (e.g. pointing at an external MLflow server, or changing
Grafana's login before exposing it beyond localhost) — `.env` itself is
gitignored, so a real `.env` never reaches the repo. No `.env` file at all
is the normal case: every default is baked into `docker-compose.yml`, so
`docker compose up --build` still runs with zero setup on a clean
machine. This project has no other secret (no DB password beyond
Grafana's own default login, no API key — MLflow's backend store is a
local SQLite file, not a networked credential).

## Before you run anything: register a model in MLflow

**Fresh clone first:** since Section 4, `models/final_model.pkl` is DVC-
managed, not committed to git — it won't exist yet after a plain
`git clone`. Run `dvc pull` first (see "Data & artifact versioning" above)
or the command below fails with a file-not-found, not an MLflow error.

Since Section 5, the service does **not** read `models/*.pkl` directly — it
resolves "the current production model" from the MLflow Model Registry at
startup (`src/inference/model_registry.py`) and fails fast if nothing is
registered yet. On a fresh clone, register one first:

```bash
python -m src.training.log_model
```

This loads `models/final_model.pkl` (never re-fits it), logs it — plus its
matching encoder/scaler/imputer/feature-list bundle and the real Notebook 06
evaluation metrics (`KNOWN_METRICS` — see "Model provenance" above) — to
MLflow, registers a version, and points the `production` alias/stage at it.
No `--allow-placeholder` needed: `KNOWN_METRICS` is fully filled in, so this
now logs real numbers on the first try. Re-run this any time you swap in a
fresh `models/*.pkl` from a new notebook run — each run creates a new
registry version and moves the alias to it, and update `KNOWN_METRICS` to
match that run's own evaluation numbers first.

`--allow-placeholder` still exists for the case that actually needs it —
a fresh `models/*.pkl` you want registered immediately, before you've gone
back to fill in that new run's real metrics — and logs clearly-tagged zero
metrics in that situation only. `docker-compose.yml`'s `register` service
(Section 8) always calls this with `--allow-placeholder` as a safe
unattended default for first boot; since `KNOWN_METRICS` has no unfilled
values right now, that flag is inert — it logs the real numbers above, not
zeros (verified: the run's `metrics_source` tag reads
`notebook_06_evaluation`, never `placeholder`, whenever `KNOWN_METRICS` is
fully filled in, regardless of which way this script was invoked).

## Run the API

```bash
uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000/docs` for the interactive API docs — every
route below has a working example pre-filled ("Try it out" posts it as-is).

Routes:

| Route | Method | What it does |
|---|---|---|
| `/` | GET | liveness — `{"status": "running"}` |
| `/health` | GET | readiness — only reachable once the model has finished loading |
| `/model-info` | GET | the resolved MLflow registry state: name, version, stage, run_id |
| `/predict` | POST | one order in, one `{prediction, probability, model_version}` out |
| `/predict/batch` | POST | up to 500 orders in, one per-order result out — one bad row does not fail the others |

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"total_payment": 150, "total_freight": 20, "review_score": 5, "items_count": 2, "approval_delay_hours": 3, "order_status": "delivered", "customer_state": "SP"}'
```

A payload with a bad category (`order_status`, `customer_state`) or the
wrong type is rejected with `422` before it reaches the model. A payload
that's well-typed but fails Great Expectations (a negative price, an
out-of-range `review_score`) is rejected with `400` — see Section 4.

`prediction`: `1` = the model flags this order as delayed/late, `0` = on
time — confirmed against Notebook 02 (Label Creation), which defines the
target variable `is_delayed` as `1 = Delayed, 0 = On Time`. `probability`
is `P(prediction == 1)`, i.e. the model's estimated chance this specific
order is delayed.

## Run with Docker

**Fresh clone first:** run `dvc pull` before `docker compose up --build`
(see "Data & artifact versioning" above). The Dockerfile `COPY`s the
current directory into the image — build it before `models/final_model.pkl`
has been pulled and the image ships with no model file at all, since it's
gitignored (DVC-managed) rather than committed.

Verified end to end on a real Docker daemon: `docker compose up --build`
brings up all five services from a clean volume. `mlflow` + `register` +
`api` (Section 8) — `/predict/batch` returns real predictions from the
real registered model (`olist_delay_classifier v1 (Production)`) served
entirely from inside the containers, no local Python env involved.
`prometheus` + `grafana` (Section 10) — confirmed on a second real run:
`olist-api` shows `UP` on Prometheus's own `/targets` page, all 3 alert
rules load and evaluate, and Grafana's dashboard renders live data with
zero manual setup — see "Monitoring (Section 10)" for the full walkthrough.

```bash
docker compose up --build
```

One command, fresh clone, nothing installed locally except Docker itself
— no local Python env, no manual `log_model.py` step. Five services come
up, `mlflow`/`register`/`api` in the strict dependency order Section 8
already established, `prometheus`/`grafana` right after:

| Service | What it does |
|---|---|
| `mlflow` | the tracking/registry server — `http://localhost:5000`, data in the `mlflow_data` Docker volume |
| `register` | runs once: registers the model (real metrics) against `mlflow` if none exists yet, then exits |
| `api` | the FastAPI service — `http://localhost:8000`, only starts once `mlflow` is healthy and `register` has exited `0` |
| `prometheus` | scrapes `api`'s `/metrics` every 10s — `http://localhost:9090` |
| `grafana` | dashboards on top of `prometheus` — `http://localhost:3000` (default login `admin`/`admin`) |

This is also Task 3's actual fix, not just a convenience: locally,
`config.yaml`'s `mlflow.tracking_uri` is a `sqlite:///mlflow.db` file next
to the code — meaningless inside a container. Inside Docker,
`src/utils/config_loader.py` overrides that one setting from the
`MLFLOW_TRACKING_URI` environment variable docker-compose.yml sets
(`http://mlflow:5000` by default, via `${MLFLOW_TRACKING_URI:-http://mlflow:5000}`
— see "Configuration" above), so the `api` container never touches a local
file — it reaches the model over the network, and the model itself lives
in a Docker-managed volume, not on this laptop. Local (non-Docker)
development is untouched — that environment variable is only ever set
inside the containers.

Re-running `docker compose up` later (a restart, or `up` again after
`down` without `-v`) does **not** re-register a new version every time —
`scripts/register_if_needed.py` checks first and skips if
`mlflow_data` already has one, the same bootstrap-only-if-missing pattern
`tests/conftest.py` uses locally (Section 6). To force a clean slate:
`docker compose down -v` (the `-v` also drops `mlflow_data`, `api_logs`,
and Section 10's `prometheus_data`/`grafana_data`) — **required** any
time `Dockerfile.mlflow`'s server flags change, since an experiment
already registered under old flags keeps its old `artifact_location` in
the volume regardless of what the image now starts with.

Two things worth knowing if you ever rebuild this from scratch on a new
machine, since both cost real debugging time the first time around:

- `register`'s command is a plain `python scripts/register_if_needed.py`
  (docker-compose.yml), not `python -m ...` — that only puts
  `scripts/`, not `/app`, on the import path, so `from src... import ...`
  fails with `ModuleNotFoundError: No module named 'src'` unless
  `PYTHONPATH=/app` is set (Dockerfile does this).
- MLflow's server validates the incoming `Host` header by default
  (DNS-rebinding protection) and rejects anything not allow-listed with a
  403 — `register`/`api` reach `mlflow` as `http://mlflow:5000`, a
  hostname that isn't `localhost` by default, so `Dockerfile.mlflow` sets
  `--allowed-hosts "mlflow:*,localhost:*,127.0.0.1:*"`. Separately,
  `--artifacts-destination` (not `--default-artifact-root`) is what makes
  artifact upload/download go over HTTP instead of requiring `register`/
  `api` to have `/mlflow_data` mounted directly, which they don't.

## Testing

```bash
pip install -r requirements-dev.txt   # pytest, pytest-cov, httpx, ruff, black
pytest
```

149 tests across `tests/unit`, `tests/data`, `tests/model`,
`tests/monitoring`, and `tests/integration` — one command, no separate
server or fixtures to set up by hand (`tests/conftest.py` registers a
model in MLflow automatically if this is a completely fresh clone). For
coverage:

```bash
pytest --cov=src --cov=app --cov-report=term-missing
```
