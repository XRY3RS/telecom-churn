import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import config


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def feature_importance(pipeline, top_n: int = 15) -> pd.DataFrame:
    clf = pipeline.named_steps["clf"]
    names = pipeline.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    imp = pd.Series(clf.feature_importances_, index=names).sort_values(ascending=False)
    return imp.head(top_n).reset_index().rename(columns={"index": "feature", 0: "importance"})


def save_plots(pipeline, X_test, y_test, y_prob, threshold: float, out_dir: Path = config.FIGURES_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"XGBoost + SMOTE (AUC = {roc_auc_score(y_test, y_prob):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="0.6", label="random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve - holdout set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=140)
    plt.close(fig)

    cm = confusion_matrix(y_test, (y_prob >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"], ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix (cutoff = {threshold:.2f})")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    fi = feature_importance(pipeline)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(fi["feature"][::-1], fi["importance"][::-1], color="#3b6ea5")
    ax.set(xlabel="Normalised split importance", title="Top churn drivers")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=140)
    plt.close(fig)


def save_churn_eda_plots(df: pd.DataFrame, out_dir: Path = config.FIGURES_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    fig, ax = plt.subplots(figsize=(6, 4))
    rates = df.groupby("Status")[config.TARGET].mean() * 100
    labels = {1: "Active", 2: "Suspended"}
    ax.bar([labels.get(i, str(i)) for i in rates.index], rates.values, color="#4c72b0")
    ax.set(ylabel="Churn rate (%)", title="Churn rate by account status")
    for i, v in enumerate(rates.values):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "churn_by_status.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    rates = df.groupby("Complains")[config.TARGET].mean() * 100
    ax.bar(["No complaint", "Complained"], rates.values, color="#c44e52")
    ax.set(ylabel="Churn rate (%)", title="One complaint changes everything")
    for i, v in enumerate(rates.values):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "churn_by_complaints.png", dpi=140)
    plt.close(fig)


def write_metrics(metrics: dict, path: Path = config.METRICS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
