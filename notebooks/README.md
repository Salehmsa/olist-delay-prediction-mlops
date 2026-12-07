# Notebooks

The original analysis, from raw tables to a trained model. They are kept as
a record of how the project started and are **not run** by the service, the
Docker image or CI (`.dockerignore` excludes this folder).

Since Dec 2026 the model is rebuilt by `python -m src.training.train`, which
reproduces notebooks 01–03 from the DVC-tracked CSVs in `data/raw/` and
reuses the preprocessors fitted in notebook 05. See
[docs/model.md](../docs/model.md).

| Notebook | What it does | Output |
|---|---|---|
| `01_data_integration.ipynb` | Loads the Olist tables from a local SQL Server database and aggregates payments, items and reviews to one row per order | `merged_dataset.parquet` |
| `02_label_creation.ipynb` | Creates the target `is_delayed` (delivered after the estimated date) | `labeled_dataset.parquet` |
| `03_train_validation_test_split.ipynb` | Chronological 70 / 15 / 15 split on purchase date | `train` / `validation` / `test` parquet files |
| `04_exploratory_data_analysis.ipynb` | EDA on the training set only: missing values, delay rate by state, correlations | `artifacts/eda/*.csv` |
| `05_feature_engineering.ipynb` | Imputes, one-hot encodes and scales; every preprocessor is fitted on the training set only | `*_features.parquet`, `imputer.pkl`, `encoder.pkl`, `scaler.pkl` |
| `06_model_training_evaluation.ipynb` | Trains Dummy, Logistic Regression and Random Forest; evaluates the selected Random Forest on the test set | the original `final_model.pkl` |

The model trained in notebook 06 was the first production model (Random
Forest, recall 0.08 on delayed orders). It has since been replaced by a
class-balanced logistic regression with a tuned threshold; the original's
numbers stay in `KNOWN_METRICS` in `src/training/log_model.py`, and
`tests/model/test_notebook_parity.py` checks that the service produces the
same output as the fitted objects called directly.

Running notebook 01 needs a SQL Server instance with the Olist tables; the
other notebooks read the parquet files written by the one before them.
