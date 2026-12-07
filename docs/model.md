# Model

[← Back to README](../README.md)

> Part of the project documentation, moved out of the README to keep it short. Cross-references such as "see ... above" may point to another page in `docs/`.

## Model provenance

### Current model (Dec 2026): `src/training/train.py`

The original model could not be rebuilt or improved from this repository:
Notebook 01 reads a local SQL Server database, and Notebook 05 cannot be
re-run top to bottom. `src/training/train.py` now reproduces the whole path
from the DVC-tracked CSVs in `data/raw/`:

1. **Dataset** (Notebooks 01–02): one row per delivered order — orders,
   customers, and per-order aggregates of payments, items and reviews.
   Label `is_delayed` = delivered after the estimated date.
2. **Split** (Notebook 03): chronological 70 / 15 / 15 on
   `order_purchase_timestamp` — 67,533 / 14,471 / 14,472 orders. The model
   is always evaluated on orders placed *after* the ones it learned from.
3. **Features**: the same fitted `imputer.pkl` / `scaler.pkl` /
   `encoder.pkl` the service uses, applied in the same order. They are not
   re-fitted, so the 42-column serving contract is unchanged.
   `tests/unit/test_train_featurizer.py` proves the training features are
   identical to what the API computes for the same order.
4. **Candidates**, all logged to MLflow: the original model exactly as
   Notebook 06 trained it, plus three class-imbalance-aware alternatives.
5. **Selection** by validation PR-AUC; **threshold** chosen on validation
   to maximise F2 (a missed delay costs more than a false alarm);
   **test set** used once, for the chosen model only.

**Reproduction check first.** Retrained by this script, the original
Random Forest scores on the test set: accuracy 0.926, ROC AUC 0.622,
precision/recall on delayed orders 0.31 / 0.09 — matching Notebook 06's
0.93 / 0.61 / 0.31 / 0.08. The dataset is rebuilt faithfully, so the
comparison below is fair.

**Validation (14,471 orders, 5.3% delayed):**

| Candidate | PR-AUC | ROC AUC | Threshold | Recall (delayed) | Precision (delayed) |
|---|---|---|---|---|---|
| `rf_original` (Notebook 06) | 0.209 | 0.740 | 0.150 | 0.529 | 0.177 |
| `logreg_balanced` ← **selected** | **0.233** | 0.772 | 0.564 | 0.538 | 0.200 |
| `rf_balanced` | 0.228 | 0.767 | 0.360 | 0.543 | 0.198 |
| `hgb_balanced` | 0.229 | 0.778 | 0.535 | 0.546 | 0.198 |

**Held-out test (14,472 orders, 6.6% delayed):**

| Metric | Original model (threshold 0.5) | Current model (threshold 0.564) |
|---|---|---|
| Recall, delayed orders | 0.09 | **0.36** |
| Precision, delayed orders | 0.31 | 0.19 |
| F2, delayed orders | 0.11 | **0.31** |
| PR-AUC | 0.143 | 0.153 |
| ROC AUC | 0.622 | 0.635 |
| Accuracy | 0.926 | 0.856 |
| Orders flagged | 2.0% | 12.5% |

**Read honestly:**

- The gain is mostly *operating point*, not *discrimination*. Class
  weighting plus a tuned threshold turn a model that flagged 2% of orders
  (and missed 91% of delays) into one that flags 12.5% and catches 36%.
  Ranking quality barely moved (PR-AUC +0.010). Accuracy drops, as it
  must when you stop predicting "on time" for almost everything.
- **Validation and test disagree** (ROC AUC 0.77 vs 0.63): the test period
  (mid-2018) behaves differently from the validation period. This is
  temporal drift, and it is exactly what the monitoring stack exists to
  catch in production.
- **The real ceiling is the features**, not the algorithm: four quite
  different model families land within 0.005 PR-AUC of each other. The
  feature set has no delivery-time information (promised delivery window,
  seller–customer distance, carrier hand-off time) — and `review_score`
  is only known *after* delivery, so it is not available when a real
  prediction would need to be made. Redesigning the features is the next
  lever; it changes the API contract, so it is a separate, deliberate step.
- The threshold travels with the model: it is stored in
  `models/model_metadata.json`, logged to the same MLflow run, and applied
  in `src/inference/predict.py` — never hard-coded in the service.

Retrain: `python -m src.training.train` (writes `models/final_model.pkl`
and `models/model_metadata.json`), then `dvc add models/final_model.pkl`,
`dvc push`, `python -m src.training.log_model`, and commit the `.dvc`
pointer plus the metadata file together.

### Original model (Notebook 06), kept for the record

The first registered model was a `RandomForestClassifier` (100
estimators, `random_state=42`) trained in Notebook 06: accuracy 0.93, ROC
AUC 0.61, precision / recall on delayed orders 0.31 / 0.08 (test set,
n=14,472). Accuracy hid that it caught only 8% of real delays. Notebook
06's own validation table also ranked Logistic Regression above Random
Forest (F1 0.234 vs 0.224, ROC AUC 0.765 vs 0.737), yet Random Forest was
saved by a manual choice. Both problems are what the Dec 2026 pipeline
above fixes; `KNOWN_METRICS` in `src/training/log_model.py` keeps those
original numbers.

### Proof: the pipeline's output matches the notebook's output on the same input

Qafza's Definition of Done asks for this explicitly: "تثبت إن مخرج
البايبلاين مطابق لمخرج النوتبوك على نفس المدخل." `tests/model/test_notebook_parity.py`
is that proof, kept as a permanent, automated test rather than a one-off
manual check.

Notebook 06 itself never engineers features — it loads already-engineered
`test_features.parquet` and calls `rf_model.predict(X_test)` /
`.predict_proba(X_test)` directly. So "the notebook's output" for a raw
order reduces to: the same fitted model, called on a feature row built
from the same fitted `imputer`/`encoder`/`scaler` — wired together by
hand, the way a notebook cell would, not through this project's own
orchestration code. That's exactly what the test builds as a second,
independent path: for a given raw order, it computes the prediction (1) via
`run_pipeline()` — the exact function `/predict` calls — and (2) via a
hand-wired reconstruction that imports only the fitted `model` / `imputer`
/ `encoder` / `scaler` objects themselves (the same MLflow-registered
artifacts) plus each one's own `feature_names_in_` metadata, and does
impute → scale → encode → reindex → predict from scratch, sharing no code
with `src/features/feature_engineering.py` or `src/data/preprocessing.py`.
Run against two different orders (fully-specified, and every optional
field missing so the imputer does real work), both agree exactly —
prediction *and* probability, not just the predicted class.

Confirmed in a genuinely fresh virtualenv with `requirements-dev.txt`
pinned exactly (`scikit-learn==1.8.0`, `pandas==2.2.3`, `mlflow==3.16.1`),
against the real model: `python -m src.training.log_model` (no
`--allow-placeholder`) registered `models/final_model.pkl` itself, not a
stand-in — both cases passed, and the full suite (115 tests) still passed
clean alongside them. It also passes in CI, which since Dec 2026 runs
against the real model pulled from the shared DVC remote (see "Where CI
gets the model" below) — and the test never asserts a specific value, only
that both paths agree, so it holds for either model.

**What this proves:** the FastAPI/pipeline plumbing (`create_features()`,
`preprocess()`, the API/schema layers) doesn't alter what the trained
model + trained preprocessors would produce for a given raw order — the
exact class of bug ("training-serving skew") this kind of check exists to
catch — using the real artifacts Notebook 06 produced, independently
confirmed above to be `RandomForestClassifier(n_estimators=100,
random_state=42, n_jobs=-1)`, 42/42 features, loading clean.

**What this doesn't prove:** that `review_missing`'s one-line derivation,
or the imputer/encoder/scaler's fitted parameters themselves, are a
bit-exact match to Notebook 05's *original* computation — Notebook 05 (the
feature-engineering notebook) wasn't available when this test was written,
only Notebook 06 was. `notebooks/06_Model Training  Evaluation.ipynb` is
included in this repo specifically so this claim can be checked against
its actual source instead of taken on faith — see `notebooks/README.md`.
