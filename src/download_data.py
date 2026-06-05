"""
Download the Enron Spam Dataset.

Primary source: Hugging Face `SetFit/enron_spam` (clean, pre-labeled CSV).
Fallback: original tarballs from https://www2.aueb.gr/users/ion/data/enron-spam/

Saves a unified CSV at data/enron_spam.csv with columns: ['text', 'label']
where label is 1 = spam, 0 = ham.
"""
from __future__ import annotations

import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_CSV = DATA_DIR / "enron_spam.csv"

FALLBACK_URLS = [
    f"https://www2.aueb.gr/users/ion/data/enron-spam/preprocessed/enron{i}.tar.gz"
    for i in range(1, 7)
]


def _from_huggingface() -> pd.DataFrame | None:
    try:
        from datasets import load_dataset  # type: ignore

        print("[download] Trying Hugging Face: SetFit/enron_spam ...")
        ds = load_dataset("SetFit/enron_spam")
        frames = []
        for split in ds.keys():
            df = ds[split].to_pandas()
            # SetFit/enron_spam columns: text, label, label_text, subject, message_id, date
            if "text" in df.columns and "label" in df.columns:
                frames.append(df[["text", "label"]])
        if not frames:
            return None
        merged = pd.concat(frames, ignore_index=True)
        merged["label"] = merged["label"].astype(int)
        return merged
    except Exception as e:  # pragma: no cover
        print(f"[download] Hugging Face path failed: {e}")
        return None


def _from_aueb_tarballs() -> pd.DataFrame | None:
    print("[download] Falling back to AUEB tarballs ...")
    rows: list[dict] = []
    for url in FALLBACK_URLS:
        try:
            print(f"  -> {url}")
            with urllib.request.urlopen(url, timeout=60) as resp:
                buf = io.BytesIO(resp.read())
            with tarfile.open(fileobj=buf, mode="r:gz") as tar:
                for m in tar.getmembers():
                    if not m.isfile():
                        continue
                    name = m.name.lower()
                    if "/ham/" in name:
                        label = 0
                    elif "/spam/" in name:
                        label = 1
                    else:
                        continue
                    f = tar.extractfile(m)
                    if f is None:
                        continue
                    text = f.read().decode("latin-1", errors="ignore")
                    rows.append({"text": text, "label": label})
        except Exception as e:
            print(f"  !! failed {url}: {e}")
    if not rows:
        return None
    return pd.DataFrame(rows)


def download() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_CSV.exists():
        print(f"[download] Cached dataset found: {OUT_CSV}")
        return OUT_CSV

    df = _from_huggingface()
    if df is None:
        df = _from_aueb_tarballs()
    if df is None:
        raise RuntimeError(
            "Could not download the Enron Spam dataset from any source. "
            "Check your internet connection or place a CSV at data/enron_spam.csv "
            "with columns ['text', 'label']."
        )

    df = df.dropna(subset=["text"]).drop_duplicates(subset=["text"])
    df["label"] = df["label"].astype(int)
    df.to_csv(OUT_CSV, index=False)
    print(f"[download] Saved {len(df):,} rows -> {OUT_CSV}")
    print(df["label"].value_counts().rename({0: "ham", 1: "spam"}).to_string())
    return OUT_CSV


if __name__ == "__main__":
    sys.exit(0 if download() else 1)
