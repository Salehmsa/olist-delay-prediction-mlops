"""
The fast validator (src/validation/data_validation.py) must make exactly the
same decisions as the Great Expectations suite it is compiled from - same
pass/fail, same failure messages - on valid rows, on every kind of invalid
value, and on randomly generated rows.
"""

import numpy as np
import pandas as pd
import pytest

from src.inference.input_builder import build_input_dataframe
from src.schemas.request_schema import OrderRequest
from src.validation.data_validation import (
    _fast_failures,
    _great_expectations_failures,
)
from src.validation.expectations import (
    CUSTOMER_STATE_CATEGORIES,
    NON_NEGATIVE_COLUMNS,
    ORDER_STATUS_CATEGORIES,
)


def _base(valid_order_kwargs) -> pd.DataFrame:
    return build_input_dataframe(OrderRequest(**valid_order_kwargs))


def _same(df):
    assert _fast_failures(df) == _great_expectations_failures(df)


def test_valid_order_passes_both(valid_order_kwargs):
    df = _base(valid_order_kwargs)
    assert _fast_failures(df) == [] == _great_expectations_failures(df)


def test_sparse_order_passes_both():
    df = build_input_dataframe(
        OrderRequest(order_status="delivered", customer_state="SP")
    )
    _same(df)
    assert _fast_failures(df) == []


@pytest.mark.parametrize(
    "column,value",
    [(c, -1.0) for c in NON_NEGATIVE_COLUMNS]
    + [("review_score", 0.0), ("review_score", 6.0), ("review_score", 5.0)]
    + [("order_status", "teleported"), ("customer_state", "XX")]
    + [("order_status", None), ("customer_state", None)],
)
def test_each_rule_fails_identically(valid_order_kwargs, column, value):
    df = _base(valid_order_kwargs)
    df[column] = df[column].astype(object)
    df.loc[0, column] = value
    _same(df)


def test_random_rows_agree(valid_order_kwargs):
    rng = np.random.default_rng(42)
    for _ in range(40):
        df = _base(valid_order_kwargs)
        for column in NON_NEGATIVE_COLUMNS:
            df[column] = rng.choice([np.nan, -5.0, 0.0, 3.5, 1e6])
        df["review_score"] = rng.choice([np.nan, 0.5, 1.0, 3.0, 5.0, 5.5])
        df["order_status"] = rng.choice(ORDER_STATUS_CATEGORIES + ["bogus"])
        df["customer_state"] = rng.choice(CUSTOMER_STATE_CATEGORIES + ["ZZ"])
        _same(df)
