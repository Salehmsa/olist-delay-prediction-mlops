"""
Load test for the prediction API (Dec 2026).

Not part of the pytest suite (pytest.ini only collects test_*.py files):
it drives a RUNNING server. Example, against a local uvicorn:

    locust -f tests/load/locustfile.py --headless -u 20 -r 5 -t 60s \\
        --host http://localhost:8000 --csv reports/load/locust

Traffic mix: 80% single /predict, 15% /predict/batch with 10 orders,
5% /health. Each simulated user waits 0.1-0.5s between requests.
Set API_KEY in the environment when the target has API_KEYS configured.
"""

import os
import random

from locust import HttpUser, between, task

STATES = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC"]


def _order() -> dict:
    total_price = round(random.uniform(20, 400), 2)
    freight = round(random.uniform(5, 60), 2)
    return {
        "customer_zip_code_prefix": random.randint(1000, 99990),
        "total_payment": round(total_price + freight, 2),
        "avg_payment": round(total_price + freight, 2),
        "max_installments": random.randint(1, 10),
        "payment_count": 1,
        "items_count": random.randint(1, 3),
        "total_price": total_price,
        "total_freight": freight,
        "unique_products": 1,
        "unique_sellers": 1,
        "review_score": random.choice([None, 1, 3, 4, 5]),
        "approval_delay_hours": round(random.uniform(0, 48), 2),
        "order_status": "delivered",
        "customer_state": random.choice(STATES),
    }


class PredictionUser(HttpUser):
    wait_time = between(0.1, 0.5)

    def on_start(self):
        key = os.getenv("API_KEY")
        if key:
            self.client.headers.update({"X-API-Key": key})

    @task(16)
    def predict_one(self):
        self.client.post("/predict", json=_order(), name="/predict")

    @task(3)
    def predict_batch(self):
        self.client.post(
            "/predict/batch",
            json={"orders": [_order() for _ in range(10)]},
            name="/predict/batch (10)",
        )

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")
