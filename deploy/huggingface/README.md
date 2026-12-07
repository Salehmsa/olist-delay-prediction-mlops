---
title: Olist Delivery Delay API
emoji: 🚚
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: FastAPI service predicting late Olist deliveries
---

# Olist Delivery Delay Prediction API

Live deployment of
[Salehmsa/olist-delay-prediction-mlops](https://github.com/Salehmsa/olist-delay-prediction-mlops):
a FastAPI service that estimates the probability that a Brazilian
e-commerce order arrives after its promised date.

- Interactive docs: `/docs`
- Health: `/health` (open) · Model in use: `/model-info` (open)
- Predictions: `POST /predict`, `POST /predict/batch` — require the
  `X-API-Key` header.

Synthetic requests only: the model was trained on the public Olist
dataset (CC BY-NC-SA 4.0). Source, training pipeline, evaluation and
monitoring are documented in the GitHub repository.
