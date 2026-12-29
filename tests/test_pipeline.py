import joblib
import numpy as np
import pandas as pd

from src import config, data, features
from src.train import make_pipeline
from xgboost import XGBClassifier


def test_clean_normalises_headers_and_drops_duplicates():
    raw = data.load_raw()
    df = data.clean(raw)
    assert "Call Failure" in df.columns
    assert "Call  Failure" not in df.columns
    assert len(df) < len(raw)
    assert df.duplicated().sum() == 0
    assert set(df[config.TARGET].unique()) == {0, 1}


def test_add_features_has_no_nans_or_infs():
    df = data.add_features(data.load_dataset())
    for col in config.DERIVED_NUMERIC:
        assert col in df.columns
        assert np.isfinite(df[col]).all()


def test_split_is_stratified():
    X_tr, X_te, y_tr, y_te = data.split_data(data.load_dataset())
    assert len(X_tr) + len(X_te) == len(data.load_dataset())
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
    assert set(X_tr.columns) == set(X_te.columns)


def test_smote_is_skipped_at_inference():
    """Predicting on one row must not resample it (sampler only belongs in fit)."""
    X_tr, X_te, y_tr, _ = data.split_data(data.load_dataset(), test_size=0.3)
    pipe = make_pipeline(
        XGBClassifier(n_estimators=20, max_depth=2, eval_metric="logloss", random_state=42, n_jobs=1)
    )
    pipe.fit(X_tr, y_tr)
    out = pipe.predict_proba(X_te.head(3))
    assert out.shape == (3, 2)
    assert np.allclose(out.sum(axis=1), 1.0)


def test_saved_artifact_meets_quality_bar():
    assert config.MODEL_PATH.exists(), "run `python -m src.train` first"
    assert config.METRICS_PATH.exists()
    m = joblib.load(config.MODEL_PATH)
    X_tr, X_te, y_tr, y_te = data.split_data(data.load_dataset())
    probs = m.predict_proba(X_te)[:, 1]
    from sklearn.metrics import accuracy_score, roc_auc_score
    assert accuracy_score(y_te, probs >= 0.5) >= 0.86
    assert roc_auc_score(y_te, probs) >= 0.90
