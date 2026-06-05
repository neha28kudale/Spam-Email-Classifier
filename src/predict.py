"""
Predict spam vs ham for a single email and surface top contributing keywords.

Usage:
    python -m src.predict "Free money click here!"
    echo "hello team, see attached" | python -m src.predict -
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np

from .preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "best_model.pkl"


def load_model(path: Path | str = DEFAULT_MODEL):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Model not found at {p}. Train first with `python -m src.train`."
        )
    return joblib.load(p)


def _coefs_for_spam(pipe) -> np.ndarray | None:
    """Return per-feature spam contribution (higher = more spammy), or None."""
    clf = pipe.named_steps["clf"]
    # Calibrated SVM: average underlying linear coefs
    if hasattr(clf, "calibrated_classifiers_"):
        coefs = []
        for cc in clf.calibrated_classifiers_:
            base = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if base is not None and hasattr(base, "coef_"):
                coefs.append(base.coef_.ravel())
        if coefs:
            return np.mean(coefs, axis=0)
    if hasattr(clf, "coef_"):
        return clf.coef_.ravel()
    if hasattr(clf, "feature_log_prob_"):
        # MultinomialNB: P(word|spam) - P(word|ham)
        return clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    return None


def top_keywords(pipe, text: str, k: int = 8) -> list[tuple[str, float]]:
    coefs = _coefs_for_spam(pipe)
    if coefs is None:
        return []
    vec = pipe.named_steps["vec"]
    x = vec.transform([text])
    feat_names = np.asarray(vec.get_feature_names_out())
    nz = x.nonzero()[1]
    if len(nz) == 0:
        return []
    contributions = x.toarray().ravel()[nz] * coefs[nz]
    order = np.argsort(np.abs(contributions))[::-1][:k]
    return [(str(feat_names[nz[i]]), float(contributions[i])) for i in order]


def predict(text: str, pipe=None) -> dict:
    pipe = pipe or load_model()
    label = int(pipe.predict([text])[0])
    proba = None
    if hasattr(pipe, "predict_proba"):
        proba = float(pipe.predict_proba([text])[0, 1])
    elif hasattr(pipe, "decision_function"):
        # Convert margin to a [0,1] pseudo-confidence via logistic squash
        m = float(pipe.decision_function([text])[0])
        proba = 1.0 / (1.0 + np.exp(-m))
    return {
        "label": "spam" if label == 1 else "ham",
        "label_int": label,
        "confidence": proba,
        "cleaned": clean_text(text),
        "keywords": top_keywords(pipe, text),
    }


def _read_args(argv: Iterable[str]) -> str:
    args = list(argv)
    if not args:
        print(__doc__); sys.exit(1)
    if args == ["-"]:
        return sys.stdin.read()
    return " ".join(args)


if __name__ == "__main__":
    txt = _read_args(sys.argv[1:])
    result = predict(txt)
    print(f"Prediction: {result['label'].upper()}")
    if result["confidence"] is not None:
        print(f"Confidence (spam): {result['confidence']:.4f}")
    if result["keywords"]:
        print("Top contributing tokens:")
        for tok, score in result["keywords"]:
            arrow = "spam" if score > 0 else "ham"
            print(f"  {tok:>20}  {score:+.4f}  -> {arrow}")
