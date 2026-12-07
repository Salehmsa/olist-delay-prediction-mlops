---
title: Olist Delivery Delay Predictor
emoji: 🚚
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Predict late Olist deliveries - demo UI + REST API
---

# Olist Delivery Delay Predictor

Live deployment of
[Salehmsa/olist-delay-prediction-mlops](https://github.com/Salehmsa/olist-delay-prediction-mlops).
One process serves two front doors to the same prediction pipeline:

| | Path | Access |
|---|---|---|
| Interactive form | `/` | open |
| REST API docs | `/api/docs` | open |
| Health / model info | `/api/health`, `/api/model-info` | open |
| Predictions | `POST /api/predict`, `POST /api/predict/batch` | `X-API-Key` header |

This Space is deployed automatically by GitHub Actions
(`.github/workflows/deploy-space.yml`) after every green CI run on `main`
— do not edit files here; change them in the GitHub repository.

Trained on the public Olist dataset (CC BY-NC-SA 4.0). Evaluation,
limitations and monitoring are documented in the GitHub repository.
