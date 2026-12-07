# Security and performance

[← Back to README](../README.md)

> Part of the project documentation, moved out of the README to keep it short. Cross-references such as "see ... above" may point to another page in `docs/`.

## Security

`app/security.py`, configured only through environment variables (see
`.env.example`), so the same image runs locally with zero setup and
locked down when deployed:

| Control | Setting | Behaviour |
|---|---|---|
| API key | `API_KEYS` (comma-separated) | `/predict`, `/predict/batch`, `/monitoring/summary` require `X-API-Key`; missing or wrong key → 401. Keys compared in constant time. Unset → auth OFF, with a warning logged at startup |
| Rate limit | `RATE_LIMIT_PER_MINUTE` (default 60) | Per client (API key, else IP), rolling 60 s; beyond it → 429 with `Retry-After`. In-process counter: correct for one container, not shared across replicas |
| CORS | `CORS_ALLOW_ORIGINS` | No CORS headers unless origins are listed, so browsers block cross-origin calls by default |
| Internal tools | `docker-compose.yml` | MLflow, Prometheus and Grafana ports bound to `127.0.0.1` — reachable from the host only, never from the network |

`/health`, `/model-info` and `/metrics` stay open (health checks and the
Prometheus scraper). Tested in `tests/integration/test_security.py`.

## Load test

`tests/load/locustfile.py` (Locust; 80% `/predict`, 15% `/predict/batch`
of 10 orders, 5% `/health`). 20 concurrent users for 60 s against
uvicorn on a 4-vCPU Linux machine. Raw CSVs in `reports/load/`.

| Run | `/predict` median | `/predict` p95 | Orders/s | Errors |
|---|---|---|---|---|
| Before: Great Expectations on every request, 1 worker | 9.5 s | 14 s | ~1.2 | 5 of 71 |
| After: compiled validation, 1 worker | 0.91 s | **1.4 s** | ~20 | 0 of 562 |
| After: compiled validation, 4 workers | 0.21 s | **0.54 s** | ~57 | 0 of 1,478 |

What the profiler found and what changed:

1. **Great Expectations took ~90% of every request** in the profiler: it
   builds a metric graph for all 16 expectations on every call. The rules still live only in the GE suite
   (`src/validation/expectations.py`); they are now compiled once into
   plain pandas checks with the same semantics and messages.
   `tests/unit/test_validation_engines.py` proves both engines give
   identical results on valid, invalid and random rows.
   `VALIDATION_ENGINE=great_expectations` switches back. Single request,
   measured end to end without the profiler: ~350 ms → ~44 ms.
2. **The prediction log lost rows under load** (`database is locked`):
   SQLite now runs in WAL mode with a 30 s busy timeout — zero write errors
   since.
3. **`config.yaml` was re-parsed on every prediction**: now cached and
   re-read only when the file changes.

With one worker, latency under 20 users is queueing: one CPU core serves
~20 orders/s. More workers scale throughput, but Prometheus counters are
per process, so `/metrics` would show one worker's numbers only. The
service therefore ships with one worker; scaling out means more replicas
or `prometheus_client` multiprocess mode, not a flag flip.

Re-run: start the API, then
`locust -f tests/load/locustfile.py --headless -u 20 -r 5 -t 60s --host http://localhost:8000`
(set `API_KEY` if the server has `API_KEYS`).
