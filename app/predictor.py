"""
Model inference — loads SVC + TF-IDF once at import time.
Uses decision_function → softmax for per-class confidence scores.
"""
import os
import numpy as np
import joblib

from app.preprocessor import build_clean_text

_ARTIFACTS = os.path.join(os.path.dirname(__file__), "..", "model_artifacts")

print("[predictor] loading model artifacts ...", flush=True)
_tfidf = joblib.load(os.path.join(_ARTIFACTS, "tfidf_vectorizer.joblib"))
_svc   = joblib.load(os.path.join(_ARTIFACTS, "svc_model.joblib"))

LABELS = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
ICONS  = {1: "🌍",    2: "⚽",     3: "📈",       4: "🔬"}
COLORS = {1: "#3B82F6", 2: "#16A34A", 3: "#D97706", 4: "#7C3AED"}
DESCS  = {
    1: "International affairs, politics, conflicts, diplomacy",
    2: "Athletic events, tournaments, teams, athletes",
    3: "Markets, companies, economy, finance, trade",
    4: "Technology, science, research, innovation",
}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def predict(title: str, description: str) -> dict:
    """
    Returns:
      predicted_label  int  1-4
      predicted_name   str
      confidences      dict {label_int: pct_float}
      clean_text       str  (preprocessed tokens, for debug)
    """
    clean  = build_clean_text(title, description)
    vec    = _tfidf.transform([clean])
    scores = _svc.decision_function(vec)[0]   # shape (4,)
    probs  = _softmax(scores)

    classes   = _svc.classes_                 # [1, 2, 3, 4]
    pred_idx  = int(np.argmax(probs))
    pred_lbl  = int(classes[pred_idx])

    confidences = {
        int(cls): round(float(p) * 100, 1)
        for cls, p in zip(classes, probs)
    }

    return {
        "predicted_label": pred_lbl,
        "predicted_name":  LABELS[pred_lbl],
        "predicted_icon":  ICONS[pred_lbl],
        "predicted_color": COLORS[pred_lbl],
        "predicted_desc":  DESCS[pred_lbl],
        "confidences":     confidences,
        "labels":          LABELS,
        "icons":           ICONS,
        "colors":          COLORS,
        "clean_text":      clean,
    }
