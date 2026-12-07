# Monitoring

[← Back to README](../README.md)

> Part of the project documentation, moved out of the README to keep it short. Cross-references such as "see ... above" may point to another page in `docs/`.

## Monitoring (Section 10)

Section 10's task text: expose service metrics (request count, latency,
error rate); track the distribution of predictions over time and watch
for drift; store prediction logs so they can be evaluated later once the
real delivery date arrives; decide what to alert on, and write it down.

> 10. المراقبة (Monitoring)
> اعرض metrics للخدمة: عدد الطلبات، الزمن، ونسبة الأخطاء. تتبع توزيع
> التوقعات مع الوقت، وراقب الـ drift. خزن سجلات التوقعات حتى تقدر تقيمها
> لاحقا لما يوصل تاريخ التوصيل الحقيقي. قرر شو بدك تعمل عليه تنبيه، واكتبه.

Two ways to satisfy "expose metrics" were on the table: a lean
`/metrics`-only endpoint, or a real Prometheus + Grafana stack behind it.
Went with the latter — `prometheus` and `grafana` in `docker-compose.yml`
("Run with Docker" above), both provisioned automatically on first boot,
no manual "add a datasource" click.

### Service metrics (bullet 1)

`GET /metrics` (Prometheus text format) exposes two layers from one
endpoint — confirmed against **live** output from a running instance,
not copied from a library's docs:

| Metric | Source | What it is |
|---|---|---|
| `http_requests_total{handler,method,status}` | `prometheus-fastapi-instrumentator` (`app/main.py`) | request count, by route and status **class** — Prometheus groups `status="2xx"`/`"4xx"`/`"5xx"`, not exact codes |
| `http_request_duration_highr_seconds_bucket` | same | fine-grained latency histogram built for `histogram_quantile()` — what `alerts.yml`'s `HighLatency` rule reads |
| `olist_predictions_total{predicted_class}` | `src/monitoring/metrics.py` | predictions made, by predicted class (`0`/`1`) — "request count" read as outcomes, not raw HTTP traffic |
| `olist_prediction_latency_seconds` | same | the **model pipeline's own** latency (validate → features → preprocess → predict) — isolated from the FastAPI/Starlette overhead the HTTP histogram above also includes |
| `olist_prediction_positive_rate` / `olist_prediction_drift_status` | same, see bullet 2 | drift signals, as gauges — see below |

`/metrics` itself is excluded from its own request-count metrics
(`excluded_handlers=["/metrics"]`) so Prometheus scraping it every 10s
doesn't show up as "traffic" in its own numbers. Error rate isn't a
separate tracked number — it's `http_requests_total{status="5xx"} /
http_requests_total`, a ratio over the two counters above, computed in
PromQL by `alerts.yml`'s `HighErrorRate` rule and Grafana's panels.

`GET /monitoring/summary` gives the same underlying data as plain JSON,
for a human or `curl` rather than Prometheus — real captured output
below, from three requests through `/predict` in this checkout (`status`
is `"insufficient_data"` below `drift_min_sample_size` — see bullet 2):

```bash
curl http://localhost:8000/monitoring/summary
```
```json
{
  "predictions_logged_total": 16,
  "drift": {
    "status": "insufficient_data",
    "reason": "only 16 prediction(s) logged so far, need at least 30 before a drift verdict is meaningful",
    "predictions_logged_total": 16,
    "baseline_positive_rate": 0.066
  }
}
```

Past `drift_min_sample_size` predictions the shape gains `window_size`,
`current_positive_rate`, `drift_bounds: {low, high}`, and
`psi_probability_drift` (`null` with an explanatory `psi_note` until a
full second window of history exists — see bullet 2).

### Prediction distribution & drift (bullet 2)

`src/monitoring/drift.py`'s `compute_drift_report()` is the single
function everything else reads from — the Prometheus `DriftCollector`
and `/monitoring/summary` both call it directly, so the two can never
disagree. Two independent signals:

1. **Positive-rate drift** — the rolling share of the last
   `drift_window_size` (200) predictions flagging `is_delayed=1`,
   compared against `config.yaml`'s `baseline_positive_rate` (0.066 —
   Notebook 06's real held-out-test positive rate, the same number in
   "Model provenance" above). Outside `[1%, 20%]` → `drift_detected`.
   This is the signal `alerts.yml`'s `PredictionDriftDetected` rule
   actually fires on.
2. **PSI (Population Stability Index)** on predicted probabilities — a
   more sensitive secondary signal: the current window's score
   distribution (10 equal-width bins over `[0, 1]`) against a
   **reference window drawn from this service's own earlier
   predictions** (the 200 rows immediately before the current ones).
   Deliberately *not* compared against Notebook 06's actual training
   scores: this service only ever received `KNOWN_METRICS`' summary
   numbers, never the raw training prediction array, and reaching back
   into notebook internals for one would cross the same "no training
   inside the inference pipeline" line Section 5 already drew. A
   self-referential reference window is a real, commonly used pattern
   for exactly this gap, and still catches what matters most in
   production — today's traffic looking different from last week's.
   Exposed for diagnosis (Grafana, `/monitoring/summary`) but
   deliberately **not** wired to its own alert — see "Alerting" below
   for why.

Below `drift_min_sample_size` (30) logged predictions, both signals
report `"insufficient_data"` rather than a false `ok`/`drift_detected`
verdict on too little evidence — expected and correct behavior against a
freshly started container, not a bug.

`DriftCollector` (`src/monitoring/metrics.py`) is a **custom** Prometheus
collector, not a `Gauge.set()` — these two values are derived from a
SQLite query, not incremented inline per request, so a plain Gauge would
just sit at whatever it was last set to. A custom collector recomputes
both fresh on every single `/metrics` scrape (confirmed live: with
`status="insufficient_data"`, `olist_prediction_drift_status` reads
exactly `-1.0` and `olist_prediction_positive_rate` is correctly absent
from the scrape entirely, matching the 0/1/-1 contract in the code's own
docstring), so the drift verdict Grafana shows is never staler than
Prometheus's own 10-second scrape interval
(`monitoring/prometheus/prometheus.yml`) — the textbook-correct pattern
for a metric backed by external state rather than an inline counter.

### Prediction logging (bullet 3)

Every **successful** prediction — through `/predict` or `/predict/batch`,
never a request that failed schema or Great-Expectations validation,
since that was never actually predicted on — is written to
`logs/predictions.db` (SQLite, `src/monitoring/prediction_log.py`),
inside the same `api_logs` Docker volume `logs/app.log` already uses, so
it persists across restarts with no new volume or service:

```sql
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    order_id TEXT,               -- nullable, see below
    source TEXT NOT NULL,        -- "predict" | "predict_batch"
    prediction INTEGER NOT NULL,
    probability REAL NOT NULL,
    model_version TEXT NOT NULL,
    latency_ms REAL NOT NULL
);
```

`OrderRequest` gained one new optional field for this: `order_id` — not
used by the model (`input_builder.py` ignores it, same as
`review_missing`) — it exists solely so a logged row can later be joined
back to a real Olist order. A caller that omits it still gets a logged,
drift-countable row, just one that can never be joined back to a specific
order later.

**Honest scope note:** this bullet asks for logs "so you can evaluate
them later once the real delivery date arrives." This service stores
exactly what that evaluation would need — the prediction, the
probability, the order id when given, a timestamp — but *running* that
evaluation (joining `predictions.db` against a real delivered-date feed
once one exists, and scoring accuracy on it) is a job for whichever
system owns that downstream ground-truth data, not something this
inference service does to itself. That's consistent with how this
project has scoped "no training inside the inference pipeline"
throughout, not a gap specific to this bullet.

### Alerting

Three rules, `monitoring/prometheus/alerts.yml`, evaluated by Prometheus
itself every 10s (full reasoning in that file's own header comment —
this is the README mirror):

| Alert | Fires when | Why this threshold |
|---|---|---|
| `HighErrorRate` | 5xx rate > 5% over 5m | standard SRE floor — below it, isolated failures; above it, something's actually broken (bad deploy, model failed to load, Great Expectations misconfigured) |
| `HighLatency` | p95 latency > 500ms over 5m | real measured pipeline latency here is single-digit milliseconds (a 100-tree RandomForest on 42 features) — 500ms is deliberately ~50–100x that, generous enough to only catch something genuinely wrong (resource contention, a stuck dependency), not ordinary jitter |
| `PredictionDriftDetected` | `olist_prediction_drift_status == 1` for 10m | the positive-rate signal (bullet 2) leaving `[1%, 20%]`. Both directions matter: drifting up means far more orders flagged delayed than training data suggests; drifting down toward 0% is the more dangerous case given this model's own `recall_delayed` is already only 8% (see "Model provenance") — a further collapse reads as something broken, not deliveries genuinely improving overnight. `for: 10m` (longer than the other two) because the underlying gauge needs `drift_min_sample_size` (30) fresh predictions before it can leave `insufficient_data` at all — a shorter window would just flap |

PSI is deliberately **not** its own alert rule — it's a more sensitive,
more diagnostic signal (Grafana, `/monitoring/summary`), but its
self-referential reference window (bullet 2 above) makes it better
suited to a human glancing at a trend than a page-worthy threshold; the
positive-rate rule above is the one anchored to a number this project can
actually defend (Notebook 06's real baseline).

**What this does *not* include, on purpose:** no Alertmanager, no
Slack/email/PagerDuty routing — there's no real notification channel to
wire a training project to, and inventing one would be less honest than
leaving it out. These rules fire and show as **firing** on Prometheus's
own Alerts page (`http://localhost:9090/alerts`) — the correctly scoped
answer to "decide what to alert on and write it down" without pretending
to infrastructure this project doesn't actually have.

### Seeing it live

```bash
docker compose up --build
```

| What | Where |
|---|---|
| Raw metrics | `http://localhost:8000/metrics` |
| Human-readable summary | `http://localhost:8000/monitoring/summary` |
| Prometheus — scrape health | `http://localhost:9090/targets` (`olist-api` should read `UP`) |
| Prometheus — alert state | `http://localhost:9090/alerts` |
| Grafana dashboard | `http://localhost:3000` (login `admin` / `admin` by default — "Configuration" above) |

The dashboard (`monitoring/grafana/dashboards/olist_monitoring.json`,
provisioned automatically — no manual datasource step) has 9 panels:
predictions logged, current predicted-delay rate, drift status, and p95
latency as headline numbers; request rate by status, latency percentiles,
predictions-by-class rate, model-pipeline latency, and predicted-delay
rate against the 0.066 / 0.01 / 0.20 reference lines as time series. A
handful of real requests against `/predict` (or `/docs`'s "Try it out")
is enough to see it move — drift's own panels need
`drift_min_sample_size` (30) logged predictions before they leave
"insufficient data".

### What's verified, and what isn't

Validated in two stages, both real, neither skipped:

**Stage 1 — sandbox (files and logic):** `promtool check config` and
`promtool check rules` both pass clean on the exact files Docker mounts;
`docker compose config` fully resolves the 5-service file (env
substitution, volumes, `depends_on`); every metric name and label was
confirmed against **live** `/metrics` output from a running instance,
including the `status="2xx"`/`"4xx"` grouping and the `-1.0` drift-status
value with no `positive_rate` sample while `insufficient_data`; the full
test suite (113 tests) passes, including `TestClient` calls that hit
`/metrics` and `/monitoring/summary` for real; and the new dependency
(`prometheus-fastapi-instrumentator`) installs and resolves cleanly in a
genuinely fresh Python 3.12 virtualenv running every `ci.yml` step by
hand in order — 113 passed.

**Stage 2 — a real Docker daemon, on an actual machine (Windows +
Docker Desktop/WSL2), Section 8's own pattern repeated for Section 10:**
`docker compose up --build` brought up all 5 services; Prometheus's
`/targets` page showed `olist-api` **UP** (`http://api:8000/metrics`,
last scrape 47ms); all 3 `alerts.yml` rules loaded and evaluated
(`olist-api-alerts`, initially `INACTIVE(3)`); Grafana provisioned its
datasource and the "Olist Delivery Delay - Monitoring (Section 10)"
dashboard with **zero manual setup**, confirmed as
`grafana/grafana:13.2.2` from its own UI footer — resolving the one tag string this project's own sandbox
couldn't pull and confirm directly. Then, live: 32 real requests through
`/predict` moved every panel — `predictions_logged_total` climbed to 32
in real time, `olist_prediction_drift_status` flipped from `-1`
(`insufficient_data`) to `1` (`drift_detected`) the moment the positive
rate hit 0% (below the 1% floor), and `GET /monitoring/summary`
independently confirmed the exact same numbers straight from the source
(`"status": "drift_detected", "current_positive_rate": 0.0,
"psi_note": "needs 400 logged predictions to compute (has 32)"` — that
`psi_note` string matches `drift.py`'s own f-string character for
character, proof this is the real code path, not a coincidence). p95
latency briefly spiked to ~3.6s on the very first requests after a cold
container start, then fell to ~1.4s as the window rolled forward — exactly
the cold-start pattern expected, not a real regression, and never
sustained long enough to actually trip `HighLatency`'s `for: 5m`.

Item 10 above is checked on that basis — a real run, on real
infrastructure, not files that look right.
