"""Vectorizer factories for CountVectorizer and TF-IDF."""
from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .preprocessing import clean_text

_COMMON = dict(
    preprocessor=clean_text,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    max_features=20000,
)


def make_count_vectorizer() -> CountVectorizer:
    return CountVectorizer(**_COMMON)


def make_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(sublinear_tf=True, **_COMMON)


VECTORIZERS = {
    "count": make_count_vectorizer,
    "tfidf": make_tfidf_vectorizer,
}
