import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path: str | Path = config.RAW_DATA) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/fetch_data.py` first."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the UCI export: messy header spacing, duplicates, target type."""
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", c.strip()) for c in df.columns]

    # 300 exact duplicate rows in the raw file; keeping them would leak identical
    # customers across the train/test split.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"clean: dropped {before - len(df)} duplicate rows")

    df[config.TARGET] = df[config.TARGET].astype(int)
    return df


def load_dataset(path: str | Path = config.RAW_DATA) -> pd.DataFrame:
    return clean(load_raw(path))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise usage ratios - no target info, safe to compute before splitting."""
    df = df.copy()
    calls = df["Frequency of use"] + 1
    months = df["Subscription Length"] + 1
    df["failure_rate"] = df["Call Failure"] / calls
    df["usage_per_call"] = df["Seconds of Use"] / calls
    df["events_per_month"] = (df["Frequency of use"] + df["Frequency of SMS"]) / months
    df["value_per_month"] = df["Customer Value"] / months
    return df


def split_data(df: pd.DataFrame, test_size: float = config.TEST_SIZE, seed: int = config.RANDOM_STATE):
    df = add_features(df)
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
