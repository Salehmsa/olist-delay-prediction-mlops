"""
Reproducible training pipeline: raw Olist CSVs -> features -> candidate
models -> MLflow -> models/final_model.pkl + models/model_metadata.json.

Why this exists (Dec 2026): the model was originally trained in
notebooks 01-06, whose first step reads a local SQL Server database and
whose feature-engineering notebook cannot be re-run top to bottom. That
made the model impossible to rebuild or improve from the repo alone. This
script reproduces the same dataset from the DVC-tracked CSVs in data/raw/
and trains with a fixed, documented procedure:

  1. Notebook 01 - one row per order: orders + customers + aggregated
     payments, items and reviews.
  2. Notebook 02 - label: is_delayed = delivered after the estimated date;
     orders never delivered are dropped.
  3. Notebook 03 - time-based split on order_purchase_timestamp,
     70% train / 15% validation / 15% test (no shuffling: the model is
     evaluated on orders placed after the ones it learned from).
  4. Features - the SAME fitted imputer / scaler / encoder the service
     uses (models/*.pkl), applied in the same order as
     src/data/preprocessing.py. Preprocessors are not re-fitted, so the
     serving contract (42 columns, feature_list.json) does not change.
  5. Candidates - the original model (RandomForest, as Notebook 06 saved
     it) plus class-imbalance-aware alternatives, each logged to MLflow.
  6. Selection - best validation PR-AUC (average precision). Accuracy and
     ROC AUC are reported but never used to choose: with ~8% positives,
     accuracy rewards predicting "on time" for everything.
  7. Threshold - chosen on the validation set, not 0.5: the threshold
     that maximises F2 (recall weighted twice as much as precision -
     missing a real delay costs more than a false alarm).
  8. Test set - touched exactly once, for the chosen model at the chosen
     threshold, and reported as-is.

Usage:
    python -m src.training.train              # train, compare, save
    python -m src.training.train --no-save    # compare only
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
EXPERIMENT = "olist-delay-training"
RANDOM_STATE = 42

RAW_FEATURE_COLUMNS = [
    "customer_zip_code_prefix",
    "total_payment",
    "avg_payment",
    "max_installments",
    "payment_count",
    "items_count",
    "total_price",
    "total_freight",
    "unique_products",
    "unique_sellers",
    "review_score",
    "approval_delay_hours",
    "order_status",
    "customer_state",
]

ORDER_DATES = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


# ---------------------------------------------------------------- data
def _to_datetime(s: pd.Series) -> pd.Series:
    """The CSVs in data/raw/ store dates as dd/mm/YYYY HH:MM; the original
    Kaggle export uses ISO. Accept either explicitly - never guess."""
    sample = s.dropna().astype(str)
    if len(sample) and sample.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$").all():
        return pd.to_datetime(s, format="%d/%m/%Y %H:%M")
    return pd.to_datetime(s, format="ISO8601")


def build_dataset(raw_dir: Path = RAW) -> pd.DataFrame:
    """Notebooks 01 + 02: one labelled row per delivered order."""
    orders = pd.read_csv(raw_dir / "olist_orders_dataset.csv")
    customers = pd.read_csv(raw_dir / "olist_customers.csv")
    items = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")
    payments = pd.read_csv(raw_dir / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(raw_dir / "olist_order_reviews_dataset.csv")

    payments_agg = (
        payments.groupby("order_id")
        .agg(
            total_payment=("payment_value", "sum"),
            avg_payment=("payment_value", "mean"),
            max_installments=("payment_installments", "max"),
            payment_count=("payment_type", "count"),
        )
        .reset_index()
    )
    items_agg = (
        items.groupby("order_id")
        .agg(
            items_count=("order_item_id", "count"),
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
            unique_products=("product_id", "nunique"),
            unique_sellers=("seller_id", "nunique"),
        )
        .reset_index()
    )
    reviews_agg = (
        reviews.groupby("order_id")
        .agg(review_score=("review_score", "mean"))
        .reset_index()
    )

    df = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(payments_agg, on="order_id", how="left")
        .merge(items_agg, on="order_id", how="left")
        .merge(reviews_agg, on="order_id", how="left")
    )
    for col in ORDER_DATES:
        df[col] = _to_datetime(df[col])

    df = df[df["order_delivered_customer_date"].notna()].copy()
    df["is_delayed"] = (
        df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]
    ).astype(int)
    df["approval_delay_hours"] = (
        df["order_approved_at"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600
    return df


def time_split(df: pd.DataFrame):
    """Notebook 03: chronological 70 / 15 / 15."""
    df = df.sort_values("order_purchase_timestamp", kind="mergesort")
    n = len(df)
    train_end, valid_end = int(n * 0.70), int(n * 0.85)
    return df.iloc[:train_end], df.iloc[train_end:valid_end], df.iloc[valid_end:]


# ------------------------------------------------------------ features
class Featurizer:
    """The service's preprocessing (src/data/preprocessing.py), driven by
    the same fitted objects in models/, without importing the service
    module (which loads them from the MLflow registry at import time)."""

    def __init__(self, models_dir: Path = MODELS):
        self.imputer = joblib.load(models_dir / "imputer.pkl")
        self.scaler = joblib.load(models_dir / "scaler.pkl")
        self.encoder = joblib.load(models_dir / "encoder.pkl")
        self.features = json.loads((models_dir / "feature_list.json").read_text())
        self.numeric = list(self.imputer.feature_names_in_)
        self.categorical = list(self.encoder.feature_names_in_)
        self.scaled = list(getattr(self.scaler, "feature_names_in_", self.numeric))

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        df = raw[RAW_FEATURE_COLUMNS].copy().reset_index(drop=True)
        df["review_missing"] = df["review_score"].isna().astype(float)
        imputed = pd.DataFrame(
            self.imputer.transform(df[self.numeric]), columns=self.numeric
        )
        scaler_input = df.copy()
        scaler_input[self.numeric] = imputed[self.numeric]
        scaled = pd.DataFrame(
            self.scaler.transform(scaler_input[self.scaled]), columns=self.scaled
        )
        encoded = self.encoder.transform(df[self.categorical])
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        encoded = pd.DataFrame(
            encoded, columns=self.encoder.get_feature_names_out(self.categorical)
        )
        combined = pd.concat([scaled, encoded], axis=1)
        extra = [c for c in self.features if c not in combined and c in df]
        if extra:
            combined = pd.concat([combined, df[extra]], axis=1)
        missing = set(self.features) - set(combined.columns)
        if missing:
            raise ValueError(f"missing feature columns: {sorted(missing)}")
        return combined[self.features]


# -------------------------------------------------------------- models
def candidates() -> dict:
    return {
        # Exactly what Notebook 06 trained and saved - the baseline to beat.
        "rf_original": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "logreg_balanced": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "rf_balanced": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hgb_balanced": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=400,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.1,
            random_state=RANDOM_STATE,
        ),
    }


def best_threshold(y_true, proba, beta: float = 2.0) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    p, r = precision[:-1], recall[:-1]
    f = (1 + beta**2) * p * r / np.clip(beta**2 * p + r, 1e-12, None)
    return float(thresholds[int(np.argmax(f))])


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision_delayed": float(precision_score(y_true, pred, zero_division=0)),
        "recall_delayed": float(recall_score(y_true, pred)),
        "f1_delayed": float(f1_score(y_true, pred)),
        "f2_delayed": float(fbeta_score(y_true, pred, beta=2)),
        "flagged_rate": float(pred.mean()),
    }


def main(save: bool = True) -> dict:
    data = build_dataset()
    train, valid, test = time_split(data)
    feat = Featurizer()
    X_tr, X_va, X_te = (feat.transform(d) for d in (train, valid, test))
    y_tr, y_va, y_te = (d["is_delayed"].to_numpy() for d in (train, valid, test))
    print(
        f"rows train/valid/test: {len(y_tr)}/{len(y_va)}/{len(y_te)} | "
        f"delayed rate: {y_tr.mean():.3f}/{y_va.mean():.3f}/{y_te.mean():.3f}"
    )

    mlflow.set_experiment(EXPERIMENT)
    results = {}
    for name, model in candidates().items():
        with mlflow.start_run(run_name=name):
            model.fit(X_tr, y_tr)
            proba_va = model.predict_proba(X_va)[:, 1]
            thr = best_threshold(y_va, proba_va)
            m_default = metrics_at(y_va, proba_va, 0.5)
            m_tuned = metrics_at(y_va, proba_va, thr)
            mlflow.log_params({"model": name, **model.get_params()})
            mlflow.log_metric("val_threshold", thr)
            mlflow.log_metrics({f"val_{k}_at_0.5": v for k, v in m_default.items()})
            mlflow.log_metrics({f"val_{k}_at_tuned": v for k, v in m_tuned.items()})
            results[name] = {
                "model": model,
                "threshold": thr,
                "val@0.5": m_default,
                "val@tuned": m_tuned,
            }
            print(
                f"{name:16s} val PR-AUC={m_tuned['pr_auc']:.3f} "
                f"ROC-AUC={m_tuned['roc_auc']:.3f} | @0.5 recall="
                f"{m_default['recall_delayed']:.3f} | @{thr:.3f} recall="
                f"{m_tuned['recall_delayed']:.3f} precision="
                f"{m_tuned['precision_delayed']:.3f}"
            )

    chosen = max(results, key=lambda k: results[k]["val@tuned"]["pr_auc"])
    model, thr = results[chosen]["model"], results[chosen]["threshold"]
    proba_te = model.predict_proba(X_te)[:, 1]
    test_tuned = metrics_at(y_te, proba_te, thr)
    test_default = metrics_at(y_te, proba_te, 0.5)
    base = results["rf_original"]["model"].predict_proba(X_te)[:, 1]
    test_baseline = metrics_at(y_te, base, 0.5)

    with mlflow.start_run(run_name=f"selected-{chosen}"):
        mlflow.log_param("selected_model", chosen)
        mlflow.log_metric("threshold", thr)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_tuned.items()})
        mlflow.log_metrics({f"baseline_test_{k}": v for k, v in test_baseline.items()})

    metadata = {
        "selected_model": chosen,
        "estimator": type(model).__name__,
        "decision_threshold": thr,
        "threshold_rule": "max F2 on the validation set",
        "selection_rule": "max validation PR-AUC",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": {"train": len(y_tr), "validation": len(y_va), "test": len(y_te)},
        "test_metrics_at_threshold": test_tuned,
        "test_metrics_at_0.5": test_default,
        "baseline_rf_original_test_metrics_at_0.5": test_baseline,
        "validation": {
            k: {
                "threshold": v["threshold"],
                "at_0.5": v["val@0.5"],
                "at_tuned": v["val@tuned"],
            }
            for k, v in results.items()
        },
    }
    print(
        json.dumps(
            {
                k: metadata[k]
                for k in (
                    "selected_model",
                    "decision_threshold",
                    "test_metrics_at_threshold",
                    "baseline_rf_original_test_metrics_at_0.5",
                )
            },
            indent=2,
        )
    )
    if save:
        # Write to a temp file, then atomically replace. DVC's cache here is
        # configured as hardlink-first (.dvc/config), so models/final_model.pkl
        # may be the SAME inode as the cached copy of the previous model -
        # dumping into it in place would silently overwrite that cache entry.
        # os.replace() swaps in a new inode and leaves the cache untouched.
        tmp = MODELS / "final_model.pkl.tmp"
        joblib.dump(model, tmp, compress=3)
        os.replace(tmp, MODELS / "final_model.pkl")
        (MODELS / "model_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        print("saved models/final_model.pkl and models/model_metadata.json")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--no-save", action="store_true")
    main(save=not parser.parse_args().no_save)
