"""
Quick smoke-test: runs 4 example predictions after training.
Usage:  python training/test_predict.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import joblib
from app.preprocessor import build_clean_text

ARTIFACTS = os.path.join(os.path.dirname(__file__), "..", "model_artifacts")

tfidf = joblib.load(os.path.join(ARTIFACTS, "tfidf_vectorizer.joblib"))
svc   = joblib.load(os.path.join(ARTIFACTS, "svc_model.joblib"))

LABELS = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}

examples = [
    ("World",    "UN Security Council calls emergency session over Gaza ceasefire",
                 "The United Nations Security Council convened an emergency session to discuss a potential ceasefire in Gaza. Western diplomats urged all parties to halt hostilities immediately."),
    ("Sports",   "Manchester City clinch Premier League title with dramatic final-day win",
                 "Manchester City secured the Premier League title after a 3-2 victory over West Ham. Erling Haaland scored twice to take his tally to 35 goals this season."),
    ("Business", "Fed holds rates steady, signals two cuts before year-end",
                 "The Federal Reserve left its benchmark rate unchanged at 5.25-5.50 percent but signalled two quarter-point cuts before year end. Markets rallied on the announcement."),
    ("Sci/Tech", "Anthropic unveils Claude 4 with extended context window",
                 "AI safety company Anthropic released Claude 4, featuring a 1-million-token context window and improved reasoning. The model outperforms competitors on scientific benchmarks."),
]

print("=" * 60)
print("NewsScope AI — Predict smoke test")
print("=" * 60)

for expected, title, desc in examples:
    clean = build_clean_text(title, desc)
    vec   = tfidf.transform([clean])
    pred  = int(svc.predict(vec)[0])
    status = "✓" if LABELS[pred] == expected else "✗"
    print(f"\n{status} Expected: {expected:10s}  Got: {LABELS[pred]}")
    print(f"  Title: {title[:70]}")

print("\n" + "=" * 60)
