from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DATA = DATA_DIR / "raw" / "iranian_churn.csv"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "reports" / "figures"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# UCI "Iranian Churn Dataset" (ID 563), extracted from the official zip
DATA_URL = "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "Churn"

CATEGORICAL_COLS = ["Age Group", "Tariff Plan", "Status"]
NUMERIC_COLS = [
    "Call Failure",
    "Complains",
    "Subscription Length",
    "Charge Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age",
    "Customer Value",
]

DERIVED_NUMERIC = [
    "failure_rate",
    "usage_per_call",
    "events_per_month",
    "value_per_month",
]
