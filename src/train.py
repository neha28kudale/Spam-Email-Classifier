"""
Train spam classifiers.

Trains 3 models x 2 vectorizers = 6 pipelines, evaluates each on a held-out
test split, runs 5-fold stratified cross-validation, and persists every
pipeline plus the best-by-F1 pipeline as `models/best_model.pkl`.

Usage:
    python -m src.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .features import VECTORIZERS

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "enron_spam.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42


def _build_classifiers() -> dict:
    return {
        "naive_bayes": MultinomialNB(),
        "logreg": LogisticRegression(
            solver="liblinear", max_iter=1000, C=1.0, random_state=RANDOM_STATE
        ),
        # Wrap LinearSVC for calibrated probabilities (used by the Streamlit app)
        "linear_svm": CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=RANDOM_STATE), cv=3
        ),
    }


def load_dataset() -> pd.DataFrame:
    if not DATA_CSV.exists():
        raise FileNotFoundError(
            f"{DATA_CSV} not found. Run `python -m src.download_data` first."
        )
    df = pd.read_csv(DATA_CSV)
    df = df.dropna(subset=["text"]).drop_duplicates(subset=["text"])
    # Ensure numpy-compatible dtypes — guards against PyArrow-backed columns
    # that newer pandas versions may use, which cause TypeError in sklearn.
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    print(f"Loaded {len(df):,} rows | spam={int(df.label.sum())} ham={int((1-df.label).sum())}")

    # FIX: use .to_numpy() instead of .values to guarantee plain numpy arrays
    # regardless of whether pandas is using Arrow-backed storage internally.
    X = df["text"].to_numpy()
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    rows = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    classifiers = _build_classifiers()

    for vec_name, vec_factory in VECTORIZERS.items():
        for clf_name, clf in classifiers.items():
            tag = f"{clf_name}__{vec_name}"
            print(f"\n=== Training {tag} ===")
            pipe = Pipeline([("vec", vec_factory()), ("clf", clf)])
            pipe.fit(X_train, y_train)

            y_pred = pipe.predict(X_test)
            metrics = {
                "model": clf_name,
                "vectorizer": vec_name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1": f1_score(y_test, y_pred),
            }

            # FIX: use pre-extracted numpy arrays X and y here too
            cv_f1 = cross_val_score(pipe, X, y,
                                    cv=skf, scoring="f1", n_jobs=-1)
            metrics["cv_f1_mean"] = float(np.mean(cv_f1))
            metrics["cv_f1_std"] = float(np.std(cv_f1))

            for k, v in metrics.items():
                if isinstance(v, float):
                    print(f"  {k:>12}: {v:.4f}")
                else:
                    print(f"  {k:>12}: {v}")

            joblib.dump(pipe, MODELS_DIR / f"{tag}.pkl")
            rows.append(metrics)

    comparison = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    comparison.to_csv(REPORTS_DIR / "comparison.csv", index=False)
    (REPORTS_DIR / "comparison.md").write_text(
        "# Model Comparison\n\n" + comparison.to_markdown(index=False, floatfmt=".4f")
    )

    best = comparison.iloc[0]
    best_tag = f"{best['model']}__{best['vectorizer']}"
    best_path = MODELS_DIR / f"{best_tag}.pkl"
    joblib.dump(joblib.load(best_path), MODELS_DIR / "best_model.pkl")
    (MODELS_DIR / "best_model.json").write_text(json.dumps({
        "tag": best_tag,
        "metrics": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in best.to_dict().items()},
    }, indent=2))

    print("\n=== Comparison ===")
    print(comparison.to_string(index=False))
    print(f"\nBest model: {best_tag} (F1={best['f1']:.4f}) -> models/best_model.pkl")


if __name__ == "__main__":
    main()