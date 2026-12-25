"""Baseline comparison for churn classification (first working version)."""
import joblib
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

from . import config, data, features


def main():
    df = data.load_dataset()
    X_train, X_test, y_train, y_test = data.split_data(df)
    prep = features.build_preprocessor()

    models = {
        "logreg": LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
        "rf": RandomForestClassifier(n_estimators=250, min_samples_leaf=2, random_state=config.RANDOM_STATE, n_jobs=-1),
        "xgb": XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=3, eval_metric="logloss",
                             random_state=config.RANDOM_STATE, n_jobs=-1),
    }
    for name, clf in models.items():
        pipe = ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=config.RANDOM_STATE, k_neighbors=5)), ("clf", clf)])
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        print(name, "acc", round(accuracy_score(y_test, prob >= 0.5), 4),
              "auc", round(roc_auc_score(y_test, prob), 4),
              "f1", round(f1_score(y_test, prob >= 0.5), 4))


if __name__ == "__main__":
    main()
