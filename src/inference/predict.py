import mlflow
import numpy as np

from src.data.preprocessing import DECISION_THRESHOLD
from src.inference.model_registry import MODEL_URI


def load_model():
    """
    Section 5: loads the model MLflow currently has aliased as "production"
    (config.yaml's mlflow.model_alias) — not models/final_model.pkl directly
    anymore. If this raises "not found", run
    `python -m src.training.log_model` first.
    """

    return mlflow.sklearn.load_model(MODEL_URI)


def predict(model, df, threshold: float | None = None):
    """
    df must already be the fully preprocessed, 42-column output of
    src.data.preprocessing.preprocess() - this function does no
    preprocessing itself.

    predict_proba(df)[:, 1] is P(is_delayed == 1). Confirmed against
    Notebook 02 (Label Creation), which defines the target variable
    is_delayed as 1 = Delayed, 0 = On Time - so prediction == 1 means the
    model flags this order as late, prediction == 0 means on time, and
    probability is specifically the model's estimated chance THIS order
    is delayed, not "confidence in whichever class it picked".

    Since Dec 2026 the class is NOT model.predict()'s fixed 0.5 cut-off:
    prediction = 1 when probability >= the threshold registered with the
    model (DECISION_THRESHOLD, from model_metadata.json - chosen on the
    validation set by src/training/train.py). With ~8% of orders delayed,
    0.5 flags almost nothing; the tuned threshold trades some precision
    for catching far more real delays. `threshold` overrides it for tests
    or what-if analysis.
    """

    cut_off = DECISION_THRESHOLD if threshold is None else threshold

    probability = (model.predict_proba(df))[:, 1]

    prediction = (probability >= cut_off).astype(np.int64)

    return prediction, probability
