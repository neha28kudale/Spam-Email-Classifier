# ✉️ Spam Email Classifier — NLP & ML Pipeline

A production-quality, end-to-end machine learning project that classifies emails as **spam** or **ham** using the **Enron Spam Dataset**. Designed as a portfolio-grade reference for the Amazon ML Summer School and internship applications.

---

## 🔭 Overview

This project demonstrates a full classical-ML workflow on real-world text:

- Automated dataset download (Hugging Face primary, AUEB tarball fallback)
- Robust text-cleaning pipeline (HTML, URLs, punctuation, stopwords, lemmatization)
- Two vectorization strategies compared head-to-head (Count vs. TF-IDF)
- Three classifiers (Naive Bayes, Logistic Regression, Linear SVM) with cross-validation
- Reproducible model artifacts (`scikit-learn` `Pipeline` objects, joblib-serialized)
- Interactive Streamlit dashboard for live inference with keyword attribution

---

## 🧭 Architecture

```text
                ┌──────────────────────┐
                │  Enron Spam Dataset  │
                │  (HF / AUEB tarball) │
                └──────────┬───────────┘
                           │ src/download_data.py
                           ▼
                ┌──────────────────────┐
                │  data/enron_spam.csv │
                └──────────┬───────────┘
                           │ src/preprocessing.py
                           ▼
        ┌──────────────────────────────────────┐
        │  clean_text:  HTML → URL → punct →   │
        │  lowercase → stopwords → lemmatize   │
        └──────────────────┬───────────────────┘
                           │ src/features.py
            ┌──────────────┴───────────────┐
            ▼                              ▼
     CountVectorizer                TfidfVectorizer
            │                              │
            └──────────────┬───────────────┘
                           │ src/train.py
              ┌────────────┼────────────┐
              ▼            ▼            ▼
       MultinomialNB   LogReg     LinearSVM (calibrated)
              │            │            │
              └────────────┼────────────┘
                           │ src/evaluate.py
                           ▼
                ┌──────────────────────┐
                │ models/best_model.pkl│ ◀── src/predict.py / app.py
                │ reports/*.png + csv  │
                └──────────────────────┘
```

---

## 📂 Project structure

```text
spam-email-classifier/
├── data/                   # Raw + processed dataset (gitignored)
├── notebooks/
│   └── 01_exploration.ipynb
├── src/
│   ├── download_data.py    # Fetch Enron Spam
│   ├── preprocessing.py    # Cleaning + lemmatization
│   ├── features.py         # CountVectorizer + TF-IDF factories
│   ├── train.py            # Train 3 × 2 pipelines + CV + persist best
│   ├── evaluate.py         # Confusion matrices + ROC + reports
│   └── predict.py          # CLI prediction + keyword attribution
├── models/                 # Serialized sklearn Pipelines (gitignored)
├── reports/                # Plots + metric tables (gitignored)
├── app.py                  # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone and enter
git clone <your-fork-url> spam-email-classifier
cd spam-email-classifier

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK corpora (one-off; the code auto-downloads on first run too)
python -m nltk.downloader stopwords wordnet omw-1.4
```

---

## 🚀 Quickstart

```bash
# 1. Download the Enron Spam dataset (~33k labeled emails)
python -m src.download_data

# 2. Train all 6 pipelines, run 5-fold CV, persist artifacts
python -m src.train

# 3. Generate confusion matrices + ROC curves
python -m src.evaluate

# 4. Predict from the command line
python -m src.predict "Free Rolex! Click http://spam.example.com"

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

---

## 📊 Results

After running `src.train`, the comparison table lives at `reports/comparison.csv`. Typical results on the Enron Spam test split look like:

| Model              | Vectorizer | Accuracy | Precision | Recall | F1     | CV F1 (mean ± std) |
|--------------------|------------|----------|-----------|--------|--------|--------------------|
| Logistic Regression| TF-IDF     | ~0.985   | ~0.985    | ~0.984 | ~0.985 | ~0.984 ± 0.002     |
| Linear SVM         | TF-IDF     | ~0.984   | ~0.984    | ~0.983 | ~0.984 | ~0.983 ± 0.002     |
| Multinomial NB     | Count      | ~0.974   | ~0.974    | ~0.973 | ~0.973 | ~0.973 ± 0.003     |

*(Exact numbers depend on dataset snapshot and random seed; expect F1 ≥ 0.97 across the board.)*

Generated artifacts under `reports/`:
- `comparison.csv` / `comparison.md` — full metric table
- `cm_<model>__<vec>.png` — per-pipeline confusion matrix
- `roc_curves.png` — all six ROC curves overlaid
- `report_<model>__<vec>.txt` — sklearn `classification_report`
- `auc_summary.csv` — ROC AUC per pipeline

---

## 🖼️ Screenshots

> Add screenshots after your first local run:
> - `reports/roc_curves.png`
> - `reports/cm_logreg__tfidf.png`
> - Streamlit dashboard (`docs/screenshot_app.png`)

---

## 🧠 Design decisions

| Decision | Rationale |
|---|---|
| **Single `clean_text` used by every vectorizer** | Guarantees train/inference parity — same preprocessing runs inside the serialized Pipeline. |
| **Uni + bigrams, `min_df=2`, `max_features=20000`** | Captures multi-word spam phrases ("click here", "free money") while bounding memory and overfitting. |
| **TF-IDF with `sublinear_tf=True`** | Dampens token-frequency saturation typical of long emails. |
| **`LinearSVC` wrapped in `CalibratedClassifierCV`** | Linear SVM is best-in-class on sparse text, but lacks `predict_proba`; calibration gives the Streamlit app honest confidence scores. |
| **`StratifiedKFold` 5-fold CV** | Maintains class ratio per fold; F1 is the selection metric (balanced precision/recall, robust to mild imbalance). |
| **`sklearn.pipeline.Pipeline` serialization** | One `.pkl` per model bundles vectorizer + classifier, so production code never re-implements preprocessing. |
| **Keyword attribution via model coefficients × token counts** | Cheap, faithful explanation that works for both linear models and Naive Bayes (log-prob ratio). |

---

## 🚢 Deployment

**Local (Streamlit)**

```bash
streamlit run app.py
```

**Streamlit Community Cloud**

1. Push the repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), point a new app at `app.py` on the `main` branch.
3. Add a `packages.txt` if you need system libs (none required by default).
4. The first run downloads NLTK corpora automatically.

**Docker**

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && python -m nltk.downloader stopwords wordnet omw-1.4
COPY . .
RUN python -m src.download_data && python -m src.train
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
```

```bash
docker build -t spam-classifier .
docker run -p 8501:8501 spam-classifier
```

---

## 🔮 Future improvements

- Swap classical models for fine-tuned `distilbert-base-uncased`; expect F1 +0.5–1.0 pt
- Serve predictions via a FastAPI microservice with batched inference
- Add MLflow experiment tracking + model registry
- Adversarial robustness: handle obfuscated tokens ("Fr3e M0ney")
- Continual learning: drift detection + periodic retraining on new mail
- Multi-language support via `xlm-roberta-base`

---

## 📝 License

MIT — see `LICENSE`.

## 🙏 Acknowledgements

- [Enron Spam Dataset](https://www2.aueb.gr/users/ion/data/enron-spam/) — Metsis, Androutsopoulos & Paliouras (2006)
- [Hugging Face `SetFit/enron_spam`](https://huggingface.co/datasets/SetFit/enron_spam) mirror
- scikit-learn, NLTK, Streamlit
