# NewsScope AI

**Intelligent news classification powered by LinearSVC + TF-IDF.**

Classifies news articles into four AG News categories:
| Label | Category | Description |
|-------|----------|-------------|
| 1 | 🌍 World | International politics, diplomacy, conflict |
| 2 | ⚽ Sports | Athletic events, leagues, players |
| 3 | 📈 Business | Markets, companies, economy |
| 4 | 🔬 Sci/Tech | Technology, science, research |

---

## Model

- **Algorithm**: `LinearSVC` (C=0.1, loss='squared_hinge')
- **Features**: TF-IDF vectorizer (max 1 000 features)
- **Training data**: AG News — 5 000 stratified samples per class
- **Test F1-macro**: **0.86**

Preprocessing pipeline (mirrors the training notebook exactly):
1. Remove HTML tags, URLs, press-agency bylines
2. Normalise country names with `pycountry`
3. Merge person names with spaCy NER (`en_core_web_sm`)
4. Lowercase, strip punctuation
5. Tag numbers → `numbertag`, temporal words → `temporaltag`
6. Tokenise, remove NLTK stop-words, lemmatise

---

## Project structure

```
newsscope-ai/
├── app/
│   ├── main.py           # Flask routes
│   ├── preprocessor.py   # Full preprocessing pipeline
│   ├── predictor.py      # Load .joblib → inference
│   └── templates/
│       └── index.html    # Business UI
├── model_artifacts/
│   ├── svc_model.joblib
│   └── tfidf_vectorizer.joblib
├── training/
│   ├── train.py          # Reproduces notebook training
│   └── data/             # (gitignored) train.csv / test.csv from Kaggle
├── Dockerfile
├── requirements.txt
└── .github/workflows/deploy.yml
```

---

## Local development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m flask --app app.main run --port 8080
```

## Re-train model

Download [`train.csv`](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset) into `training/data/`, then:

```bash
python training/train.py
```

## Deploy to Cloud Run (manual)

```bash
gcloud builds submit --tag gcr.io/ml-nube/newsscope-ai
gcloud run deploy newsscope-ai \
  --image gcr.io/ml-nube/newsscope-ai \
  --platform managed --region us-central1 \
  --allow-unauthenticated --memory 1Gi
```
