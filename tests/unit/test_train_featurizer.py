"""
Training/serving parity: src/training/train.py builds training features
with its own Featurizer (it cannot import the service's preprocessing
module, which loads from the MLflow registry). This proves both paths
produce the identical 42-column matrix for the same raw order, so a model
trained by train.py sees exactly what the API will feed it.
"""

import pandas as pd
import pytest

from src.data.preprocessing import preprocess
from src.features.feature_engineering import create_features
from src.inference.input_builder import build_input_dataframe
from src.schemas.request_schema import OrderRequest
from src.training.train import Featurizer


@pytest.mark.parametrize(
    "kwargs_factory",
    [
        lambda full: full,
        lambda full: {"order_status": "delivered", "customer_state": "SP"},
    ],
    ids=["full_order", "sparse_order"],
)
def test_train_featurizer_matches_service_preprocessing(
    valid_order_kwargs, kwargs_factory
):
    raw = build_input_dataframe(OrderRequest(**kwargs_factory(valid_order_kwargs)))
    served = preprocess(create_features(raw)).reset_index(drop=True)
    trained = Featurizer().transform(raw)

    pd.testing.assert_frame_equal(trained, served, check_dtype=False, atol=1e-12)
