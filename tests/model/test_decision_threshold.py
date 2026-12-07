"""
Dec 2026: the service classifies with the decision threshold registered
alongside the model (models/model_metadata.json, chosen on the validation
set by src/training/train.py), not model.predict()'s fixed 0.5.
"""

import numpy as np

from src.data.preprocessing import DECISION_THRESHOLD, preprocess
from src.features.feature_engineering import create_features
from src.inference.input_builder import build_input_dataframe
from src.inference.predict import predict
from src.schemas.request_schema import OrderRequest


def _rows(valid_order_kwargs):
    requests = [
        OrderRequest(**valid_order_kwargs),
        OrderRequest(order_status="delivered", customer_state="SP"),
        OrderRequest(order_status="canceled", customer_state="RJ"),
    ]
    return [preprocess(create_features(build_input_dataframe(r))) for r in requests]


def test_registered_threshold_is_a_valid_probability():
    assert 0.0 < DECISION_THRESHOLD < 1.0


def test_prediction_is_probability_at_or_above_the_registered_threshold(
    model, valid_order_kwargs
):
    for df in _rows(valid_order_kwargs):
        prediction, probability = predict(model, df)
        assert prediction[0] == int(probability[0] >= DECISION_THRESHOLD)


def test_threshold_override_moves_the_decision(model, valid_order_kwargs):
    df = _rows(valid_order_kwargs)[0]
    always, _ = predict(model, df, threshold=0.0)
    never, _ = predict(model, df, threshold=1.0 + 1e-9)
    assert always[0] == 1
    assert never[0] == 0
    assert np.issubdtype(np.asarray(always).dtype, np.integer)
