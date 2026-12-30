# Telecom Churn Prediction & Retention Analytics

Binary classifier for subscriber churn on the [UCI Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) (3,150 rows, 15.7% churn). Includes the training pipeline, a FastAPI scoring service, batch scoring, and a few retention rules on top of the predictions.

## Results

Stratified 80/20 holdout, 2,850 rows after removing 300 exact duplicates:

| Model | Accuracy | ROC-AUC | F1 |
|---|---:|---:|---:|
| Majority class | 0.8439 | 0.5000 | 0.0000 |
| Logistic regression | 0.9070 | 0.9313 | 0.6294 |
| Random forest | 0.9596 | 0.9868 | 0.8623 |
| XGBoost (no SMOTE) | 0.9439 | 0.9805 | 0.8095 |
| **XGBoost + SMOTE + GridSearch** | **0.9614** | **0.9874** | **0.8817** |

The API uses a cost-sensitive cutoff of `0.34` picked on out-of-fold train predictions (false negatives weighted 2x false positives), so it trades ~0.4 points of accuracy for recall 0.9326 vs 0.9213. Both operating points are in `artifacts/metrics.json`. Plots are in `reports/figures/`.

## Quickstart

```bash
python -m venv .venv
# activate it, then:
pip install -r requirements.txt

python scripts/fetch_data.py     # only needed if data/raw/iranian_churn.csv is missing
python -m src.train              # ~40s, writes artifacts/ + reports/figures/
python -m pytest -q

uvicorn src.api:app --reload
```

A trained model is already committed in `artifacts/`, so you can start the API without training first.

## API

Interactive docs at `http://localhost:8000/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | service + artifact check |
| GET | `/model/info` | tuned params and metrics |
| POST | `/predict` | score one subscriber, return risk signals + retention actions |
| POST | `/predict/batch` | score a list and aggregate risk by account status |

```bash
# single customer
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Call_Failure": 23, "Complains": 1, "Subscription_Length": 33, "Charge_Amount": 0, "Seconds_of_Use": 955, "Frequency_of_use": 47, "Frequency_of_SMS": 16, "Distinct_Called_Numbers": 17, "Age_Group": 2, "Tariff_Plan": 1, "Status": 2, "Age": 25, "Customer_Value": 117.09}'

# batch (examples/sample_customers.json is an array)
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d "{\"customers\": $(cat examples/sample_customers.json)}"
```

For offline scoring of a CSV:

```bash
python scripts/predict_batch.py examples/sample_customers.csv --out data/processed/scored.csv
```

## Implementation notes

- **No resampling before the split.** SMOTE sits inside an `imblearn.pipeline.Pipeline` after `ColumnTransformer`, so each CV fold resamples only its own training portion. Putting SMOTE on the full dataset before splitting is the easiest way to inflate scores here.
- **Derived features** (`failure_rate`, `usage_per_call`, `events_per_month`, `value_per_month`) are row-wise ratios, computed before the split without looking at the target.
- **300 duplicate rows** in the UCI file are dropped in `src/data.py`; leaving them in puts identical subscribers on both sides of the split.
- **Why the accuracy is high:** `Complains` and `Status` are very strong operational signals in this dataset (83% churn among complainers, 47% among suspended accounts). Dropping both and retraining still gives 0.9228 accuracy / 0.9591 ROC-AUC, so the model is not leaning on them exclusively. Worth keeping in mind before deploying: if a complaint is only logged *after* a customer decides to leave, that feature is not available at prediction time. `reports/experiment_log.md` has the run-by-run notes.

## Layout

```
data/raw/          UCI csv
notebooks/         EDA
src/               config, data, features, train, evaluate, api
scripts/           fetch_data.py, predict_batch.py
artifacts/         saved pipeline + metrics.json
reports/           figures + experiment log
tests/             pipeline and API tests
examples/          sample payloads
```
