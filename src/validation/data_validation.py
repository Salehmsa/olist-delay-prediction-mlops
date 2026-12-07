"""
Runs an incoming order request's raw DataFrame through the Great
Expectations suite in expectations.py before it reaches feature engineering
or preprocessing - Section 4's "validate incoming data ... before it
reaches the model" requirement.

Decision on failure: REJECT. A failed expectation means the request itself
is suspect (a negative price, a review score of 9, a customer_state the
model never saw at training time) - the same "reject bad payloads clearly"
posture Section 3's exception handlers already use for schema-level
problems (RequestValidationError), just one layer deeper than a Pydantic
type/Literal can express.
"""

import os

import pandas as pd

from src.utils.logger import logger
from src.validation.expectations import batch_definition, suite


class DataValidationError(Exception):
    """Raised when a request fails the Great Expectations suite."""

    def __init__(self, failures):
        self.failures = failures
        super().__init__("; ".join(failures))


# -----------------------------------------------------------------------------
# Dec 2026 - latency fix. Profiling the running API (README "Load test")
# showed Great Expectations' validate() taking ~90% of every /predict call
# (~350 ms per order end to end on a 4-core machine): GE builds a metric
# dependency graph for all 16 expectations on every call, which is built for
# validating whole datasets, not one row per request.
#
# The rules themselves stay defined in ONE place - the GE suite in
# expectations.py. Below, they are compiled once at import into plain
# pandas checks with GE's semantics (between / in-set ignore nulls,
# not-null rejects them) and the same failure messages.
# tests/unit/test_validation_engines.py proves both engines return identical
# failures on valid and invalid rows. VALIDATION_ENGINE=great_expectations
# switches back to the full GE run.
# -----------------------------------------------------------------------------
_SUPPORTED = {
    "expect_column_values_to_be_between",
    "expect_column_values_to_be_in_set",
    "expect_column_values_to_not_be_null",
}


def _compile_rules():
    rules = []
    for exp in suite.expectations:
        kind = exp.expectation_type
        if kind not in _SUPPORTED:
            raise ValueError(
                f"fast validation has no rule for {kind}; add it here or set "
                "VALIDATION_ENGINE=great_expectations"
            )
        rules.append(
            (
                kind,
                exp.column,
                getattr(exp, "min_value", None),
                getattr(exp, "max_value", None),
                set(getattr(exp, "value_set", None) or []),
            )
        )
    return rules


_RULES = _compile_rules()


def _fast_failures(df: pd.DataFrame) -> list:
    failures = []
    for kind, column, lo, hi, allowed in _RULES:
        values = df[column]
        present = values.dropna()
        if kind == "expect_column_values_to_be_between":
            bad = (lo is not None and (present < lo).any()) or (
                hi is not None and (present > hi).any()
            )
        elif kind == "expect_column_values_to_be_in_set":
            bad = not present.isin(allowed).all()
        else:
            bad = values.isna().any()
        if bad:
            failures.append(f"{kind} failed on column '{column}'")
    return failures


def _great_expectations_failures(df: pd.DataFrame) -> list:
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})
    result = batch.validate(suite)
    if result.success:
        return []
    failures = []
    for expectation_result in result.results:
        if expectation_result.success:
            continue
        exp_config = expectation_result.expectation_config
        column = exp_config.kwargs.get("column", "?")
        failures.append(f"{exp_config.type} failed on column '{column}'")
    return failures


def validate_request_data(df: pd.DataFrame) -> None:
    """
    Validates df (the raw request DataFrame from input_builder.py) against
    the Great Expectations suite.

    Returns None on success. Raises DataValidationError with one readable
    message per failed expectation on failure - app/main.py's exception
    handler turns that into a clean 400 with the specific reasons.
    """

    if os.getenv("VALIDATION_ENGINE", "fast") == "great_expectations":
        failures = _great_expectations_failures(df)
    else:
        failures = _fast_failures(df)

    if not failures:
        return

    logger.warning("data validation failed | failures=%s", failures)

    raise DataValidationError(failures)
