"""
Evaluate trained pipelines: confusion matrices, ROC curves, and a markdown
report. Reads every `models/*.pkl` (except best_model.pkl) and writes plots
to `reports/`.

Usage:
    python -m src.evaluate
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from .train import DATA_CSV, MODELS_DIR, REPORTS_DIR, RANDOM_STATE, load_dataset


def _scores(pipe, X) -> np.ndarray:
    """Return probability-like scores for the positive class."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    if hasattr(pipe, "decision_function"):
        return pipe.decision_function(X)
    return pipe.predict(X).astype(float)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    _, X_test, _, y_test = train_test_split(
        df["text"].values, df["label"].values,
        test_size=0.2, stratify=df["label"].values, random_state=RANDOM_STATE,
    )

    model_paths = sorted(p for p in MODELS_DIR.glob("*.pkl") if p.stem != "best_model")
    if not model_paths:
        raise SystemExit("No models found in models/. Run `python -m src.train` first.")

    plt.figure(figsize=(7, 6))
    summary_rows = []
    for path in model_paths:
        tag = path.stem
        pipe = joblib.load(path)
        y_pred = pipe.predict(X_test)
        scores = _scores(pipe, X_test)

        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion: {tag}")
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / f"cm_{tag}.png", dpi=120)
        plt.close(fig)

        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{tag} (AUC={roc_auc:.3f})")

        report = classification_report(y_test, y_pred, target_names=["ham", "spam"])
        (REPORTS_DIR / f"report_{tag}.txt").write_text(report)
        summary_rows.append({"model": tag, "auc": roc_auc})
        print(f"[eval] {tag}: AUC={roc_auc:.4f}")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(REPORTS_DIR / "roc_curves.png", dpi=120)
    plt.close()

    pd.DataFrame(summary_rows).to_csv(REPORTS_DIR / "auc_summary.csv", index=False)
    print(f"\nReports written to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
