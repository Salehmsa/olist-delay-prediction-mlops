"""API protection (app/security.py): API key, rate limit, CORS default."""

import pytest

from app.security import rate_limiter


@pytest.fixture(autouse=True)
def _fresh_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


def test_auth_is_off_when_no_keys_are_configured(
    client, valid_order_kwargs, monkeypatch
):
    monkeypatch.delenv("API_KEYS", raising=False)
    assert client.post("/predict", json=valid_order_kwargs).status_code == 200


def test_missing_key_is_rejected_when_keys_are_configured(
    client, valid_order_kwargs, monkeypatch
):
    monkeypatch.setenv("API_KEYS", "test-key-1,test-key-2")
    response = client.post("/predict", json=valid_order_kwargs)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "ApiKey"


def test_wrong_key_is_rejected(client, valid_order_kwargs, monkeypatch):
    monkeypatch.setenv("API_KEYS", "test-key-1")
    response = client.post(
        "/predict", json=valid_order_kwargs, headers={"X-API-Key": "nope"}
    )
    assert response.status_code == 401


def test_any_configured_key_is_accepted(client, valid_order_kwargs, monkeypatch):
    monkeypatch.setenv("API_KEYS", "test-key-1,test-key-2")
    for key in ("test-key-1", "test-key-2"):
        response = client.post(
            "/predict", json=valid_order_kwargs, headers={"X-API-Key": key}
        )
        assert response.status_code == 200


def test_batch_and_monitoring_summary_are_protected_too(
    client, valid_order_kwargs, monkeypatch
):
    monkeypatch.setenv("API_KEYS", "test-key-1")
    batch = client.post("/predict/batch", json={"orders": [valid_order_kwargs]})
    assert batch.status_code == 401
    assert client.get("/monitoring/summary").status_code == 401


def test_health_and_metrics_stay_open(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "test-key-1")
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200


def test_rate_limit_returns_429_with_retry_after(
    client, valid_order_kwargs, monkeypatch
):
    monkeypatch.setenv("API_KEYS", "test-key-1")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")
    headers = {"X-API-Key": "test-key-1"}
    codes = [
        client.post("/predict", json=valid_order_kwargs, headers=headers).status_code
        for _ in range(4)
    ]
    assert codes == [200, 200, 200, 429]
    blocked = client.post("/predict", json=valid_order_kwargs, headers=headers)
    assert int(blocked.headers["Retry-After"]) >= 1


def test_no_cors_headers_by_default(client):
    response = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers
