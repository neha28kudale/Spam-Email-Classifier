"""
Text preprocessing for spam classification.

Pipeline:
  1. Strip HTML tags (BeautifulSoup)
  2. Remove URLs and email addresses (regex)
  3. Lowercase
  4. Strip punctuation & digits
  5. Tokenize, remove stopwords
  6. Lemmatize (WordNet)

`clean_text` is fast enough for use as a `preprocessor` in scikit-learn
vectorizers, so the same logic runs at train and inference time.
"""
from __future__ import annotations

import re
import string
from functools import lru_cache

from bs4 import BeautifulSoup

_URL_RE = re.compile(r"http\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WS_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _ensure_nltk() -> None:
    """Download required NLTK corpora on first use."""
    import nltk

    for pkg, path in [
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


@lru_cache(maxsize=1)
def _stopwords() -> frozenset[str]:
    _ensure_nltk()
    from nltk.corpus import stopwords

    return frozenset(stopwords.words("english"))


@lru_cache(maxsize=1)
def _lemmatizer():
    _ensure_nltk()
    from nltk.stem import WordNetLemmatizer

    return WordNetLemmatizer()


def strip_html(text: str) -> str:
    if "<" not in text:
        return text
    try:
        return BeautifulSoup(text, "lxml").get_text(" ")
    except Exception:
        return BeautifulSoup(text, "html.parser").get_text(" ")


def clean_text(text: str) -> str:
    """Full preprocessing pipeline. Returns a normalized whitespace-joined string."""
    if not isinstance(text, str):
        return ""
    text = strip_html(text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = text.lower()
    text = text.translate(_PUNCT_TABLE)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    if not text:
        return ""
    sw = _stopwords()
    lem = _lemmatizer()
    tokens = [lem.lemmatize(tok) for tok in text.split() if tok not in sw and len(tok) > 1]
    return " ".join(tokens)


def clean_series(series):
    """Vectorized convenience for pandas Series."""
    return series.fillna("").astype(str).map(clean_text)


if __name__ == "__main__":
    sample = "<p>FREE!! Click http://spam.example.com or e-mail me@x.com NOW!!!</p>"
    print(repr(clean_text(sample)))
