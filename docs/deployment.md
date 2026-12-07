# Deployment

[← Back to README](../README.md)

> Part of the project documentation, moved out of the README to keep it short. Cross-references such as "see ... above" may point to another page in `docs/`.

## Deployment: Hugging Face Space

One Space, one process, two front doors to the same `run_pipeline()`:

| | Path | Access |
|---|---|---|
| Interactive Gradio form (for anyone) | `/` | open |
| REST API docs | `/api/docs` | open |
| Health, model info | `/api/health`, `/api/model-info` | open |
| Predictions | `POST /api/predict`, `POST /api/predict/batch` | `X-API-Key` |

Live: **https://salehmsa-olist-delay-api.hf.space**

`deploy/huggingface/app.py` registers the model in a local SQLite MLflow
store on first boot, launches the Gradio form, and mounts the production
FastAPI app, unchanged, under `/api` (on Spaces, Gradio owns the server on
port 7860, so the API is mounted inside it rather than run beside it). Form predictions go through the same
validation, threshold and prediction log as API calls, so they also show up
in `/metrics` and the drift report.

**Deployed by CI, never by hand:** `.github/workflows/deploy-space.yml`
runs after every green `CI/CD` run on `main`. It pulls the model from DVC,
verifies its md5, assembles the Space from this repository, creates the
Space if it does not exist, sets the `API_KEYS` secret, and replaces the
Space's files. Repository secrets it needs: `HF_TOKEN` (write),
`SPACE_API_KEYS`, plus the B2 read-only key CI already uses.

Why Gradio on ZeroGPU: Docker Spaces, and Gradio Spaces on free CPU
hardware, now require a paid plan; free Gradio Spaces run on ZeroGPU. The
app declares one empty `@spaces.GPU` function to satisfy ZeroGPU's startup
check — every prediction still runs on CPU. The GHCR image remains
the portable artifact for any Docker host. The Space uses a newer FastAPI
(required by Gradio) and `prometheus-fastapi-instrumentator` 8.x (7.1.0
crashes on mounted sub-apps); the full test suite passes on both
combinations.

Verified locally before publishing: `/` → form; `/api/docs`,
`/api/health`, `/api/model-info` → 200; `/api/predict` → 401 without key,
200 with it; the form returns the same prediction the API does.
