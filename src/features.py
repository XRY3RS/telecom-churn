from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Fitted only on training folds / training split - no leakage from SMOTE or test."""
    numeric = Pipeline([
        ("scale", StandardScaler() if scale_numeric else "passthrough"),
    ])
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL_COLS),
            ("num", numeric, config.NUMERIC_COLS + config.DERIVED_NUMERIC),
        ],
        remainder="drop",
    )
