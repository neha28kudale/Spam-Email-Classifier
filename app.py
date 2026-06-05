"""
Streamlit dashboard for the Spam Email Classifier.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.predict import predict, top_keywords

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

st.set_page_config(page_title="Spam Email Classifier", page_icon="✉️", layout="wide")


@st.cache_resource
def load_pipeline(model_path: str):
    return joblib.load(model_path)


def list_models() -> list[Path]:
    if not MODELS_DIR.exists():
        return []
    return sorted(MODELS_DIR.glob("*.pkl"))


def main() -> None:
    st.title("✉️ Spam Email Classifier")
    st.caption("NLP + classical ML pipeline trained on the Enron Spam Dataset.")

    models = list_models()
    if not models:
        st.error("No trained models found. Run `python -m src.train` first.")
        st.stop()

    with st.sidebar:
        st.header("Model")
        default_idx = next(
            (i for i, p in enumerate(models) if p.name == "best_model.pkl"), 0
        )
        selected = st.selectbox(
            "Choose a pipeline",
            options=[p.name for p in models],
            index=default_idx,
        )
        best_meta = MODELS_DIR / "best_model.json"
        if best_meta.exists():
            st.subheader("Best model")
            st.json(json.loads(best_meta.read_text()))

        comparison_csv = REPORTS_DIR / "comparison.csv"
        if comparison_csv.exists():
            st.subheader("All models")
            st.dataframe(pd.read_csv(comparison_csv), use_container_width=True)

    pipe = load_pipeline(str(MODELS_DIR / selected))

    st.subheader("Try it")
    default_email = (
        "Subject: URGENT — claim your free $1000 Walmart gift card NOW!!! "
        "Click http://bit.ly/win to verify your account before it expires."
    )
    text = st.text_area("Email text", value=default_email, height=200)
    if st.button("Classify", type="primary"):
        if not text.strip():
            st.warning("Paste an email body first.")
            return
        result = predict(text, pipe=pipe)
        col1, col2 = st.columns([1, 2])
        with col1:
            if result["label"] == "spam":
                st.error(f"🚫 SPAM")
            else:
                st.success(f"✅ HAM")
            if result["confidence"] is not None:
                st.metric("Confidence (spam)", f"{result['confidence']*100:.2f}%")
                st.progress(min(max(result["confidence"], 0.0), 1.0))
        with col2:
            st.markdown("**Top contributing keywords**")
            kws = result["keywords"]
            if kws:
                df = pd.DataFrame(kws, columns=["token", "contribution"])
                df["direction"] = df["contribution"].apply(lambda v: "→ spam" if v > 0 else "→ ham")
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.info("No salient tokens found.")

        with st.expander("Cleaned text fed to the model"):
            st.code(result["cleaned"] or "(empty)")

    roc = REPORTS_DIR / "roc_curves.png"
    if roc.exists():
        st.subheader("ROC curves")
        st.image(str(roc), use_column_width=True)


if __name__ == "__main__":
    main()
