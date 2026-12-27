"""Train the churn classifier and write the model + evaluation artifacts.

Run: python -m src.train [--quick]
"""
import argparse
import json
import time

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from . import config, data, evaluate, features


def make_pipeline(clf, random_state: int = config.RANDOM_STATE, smote: bool = True):
    steps = [("prep", features.build_preprocessor())]
    if smote:
        steps.append(("smote", SMOTE(random_state=random_state, k_neighbors=5)))
    steps.append(("clf", clf))
    return ImbPipeline(steps)


def run_baselines(X_train, y_train, X_test, y_test, seed: int) -> list[dict]:
    models = {
        "majority_class": (DummyClassifier(strategy="most_frequent"), False),
        "logreg": (LogisticRegression(max_iter=2000, random_state=seed), False),
        "random_forest": (RandomForestClassifier(n_estimators=250, min_samples_leaf=2, random_state=seed, n_jobs=-1), False),
        "xgb_plain": (XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=3,
                                    subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                                    random_state=seed, n_jobs=-1), False),
        "xgb_smote": (XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=3,
                                    subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                                    random_state=seed, n_jobs=-1), True),
    }
    rows = []
    for name, (clf, use_smote) in models.items():
        pipe = make_pipeline(clf, seed, smote=use_smote)
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        row = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, (prob >= 0.5).astype(int))), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "f1": round(float(f1_score(y_test, (prob >= 0.5).astype(int))), 4),
        }
        rows.append(row)
        print(f"  {name:<16} acc={row['accuracy']:.4f}  auc={row['roc_auc']:.4f}  f1={row['f1']:.4f}")
    return rows


def pick_threshold(pipe, X_train, y_train, seed: int, fn_cost: float = 2.0) -> float:
    """Choose cutoff on out-of-fold train predictions, not on the holdout set.

    Missing a churner costs roughly 2x a false alarm (an unnecessary retention
    offer), so weight false negatives higher when picking the operating point.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    grid = np.arange(0.20, 0.86, 0.01)
    costs = []
    for t in grid:
        pred = (oof >= t).astype(int)
        fp = np.sum((pred == 1) & (y_train == 0))
        fn = np.sum((pred == 0) & (y_train == 1))
        costs.append(fp + fn_cost * fn)
    return round(float(grid[int(np.argmin(costs))]), 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip the grid search")
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    args = parser.parse_args()

    t0 = time.time()
    df = data.load_dataset()
    X_train, X_test, y_train, y_test = data.split_data(df, seed=args.seed)
    print(f"rows={len(df)}  train={len(X_train)}  holdout={len(X_test)}  churn_rate={y_test.mean():.3f}")

    print("\nBaselines (default 0.5 cutoff):")
    baselines = run_baselines(X_train, y_train, X_test, y_test, args.seed)

    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=args.seed,
        n_jobs=-1,
    )
    base_pipe = make_pipeline(xgb, args.seed)

    if args.quick:
        best_pipe = base_pipe
        best_params = {}
        best_pipe.fit(X_train, y_train)
    else:
        param_grid = {
            "clf__n_estimators": [200, 350, 500],
            "clf__max_depth": [2, 3, 4],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__min_child_weight": [1, 3, 5],
            "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.8, 1.0],
        }
        search = GridSearchCV(
            base_pipe, param_grid, scoring="roc_auc",
            cv=StratifiedKFold(3, shuffle=True, random_state=args.seed),
            n_jobs=-1, verbose=1, refit=True,
        )
        # SMOTE lives inside the imblearn Pipeline, so it is resampled per fold only
        print("\nTuning XGBoost (SMOTE fitted inside each CV fold)...")
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        best_params = {k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
                       for k, v in search.best_params_.items()}
        print("best params:", json.dumps(best_params, indent=2))

    threshold = pick_threshold(best_pipe, X_train, y_train, args.seed)
    y_prob = best_pipe.predict_proba(X_test)[:, 1]
    m_default = evaluate.compute_metrics(y_test, y_prob, 0.5)
    m_tuned = evaluate.compute_metrics(y_test, y_prob, threshold)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, config.MODEL_PATH)
    evaluate.write_metrics({
        "trained_at": time.strftime("%Y-%m-%d"),
        "dataset": "UCI Iranian Churn Dataset (ID 563), deduplicated",
        "seed": args.seed,
        "rows": len(df),
        "train_rows": len(X_train),
        "holdout_rows": len(X_test),
        "churn_rate": round(float(y_test.mean()), 4),
        "best_params": best_params,
        "default_threshold": m_default,
        "tuned_threshold": m_tuned,
        "baselines": baselines,
        "elapsed_sec": round(time.time() - t0, 1),
    })

    evaluate.save_plots(best_pipe, X_test, y_test, y_prob, threshold)
    evaluate.save_churn_eda_plots(df)
    print("\nHoldout @ 0.50 :", json.dumps({k: m_default[k] for k in ("accuracy", "roc_auc", "recall", "f1")}))
    print("Holdout @ tuned:", json.dumps({k: m_tuned[k] for k in ("accuracy", "roc_auc", "recall", "f1", "threshold")}))
    print(f"saved {config.MODEL_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
