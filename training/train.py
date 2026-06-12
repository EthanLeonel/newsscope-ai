"""
Train LinearSVC on AG News — exact logic from the notebook.

Best params from GridSearchCV (notebook output):
  C=0.1, loss='squared_hinge'
  5-fold CV F1-macro ≈ 0.8594

Produces:
  model_artifacts/svc_model.joblib
  model_artifacts/tfidf_vectorizer.joblib
"""
import re
import os
import ssl
import joblib
import numpy as np
import pandas as pd
import pycountry

import nltk
import spacy

# Fix SSL cert issue on macOS
ssl._create_default_https_context = ssl._create_unverified_context
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)
nltk.download("omw-1.4",  quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = os.path.dirname(__file__)
DATA_DIR      = os.path.join(BASE, "data")
ARTIFACTS_DIR = os.path.join(BASE, "..", "model_artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Label map (same as notebook)
# ---------------------------------------------------------------------------
dict_labels = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}

# ---------------------------------------------------------------------------
# Build regex patterns — exactly as in the notebook
# ---------------------------------------------------------------------------
common_name_countries = []
for country in pycountry.countries:
    name = getattr(country, "common_name", country.name)
    if "," in name:
        parts = name.split(",")
        name = f"{parts[1].strip()} {parts[0].strip()}"
    if " " in name:
        common_name_countries.append(name)

all_countries = [c.name for c in pycountry.countries]
all_countries.extend(common_name_countries)
all_countries.extend([
    "Middle East", "United States of America", "Vietnam",
    "United Kingdom", "European Union", "Central America",
    "North America", "South America", "Latin America",
])
all_countries = list(set(all_countries))
all_countries.sort(key=len, reverse=True)
countries_block = "|".join(re.escape(c) for c in all_countries)
pattern_countries = rf"\b(?:{countries_block})\b"

geographic_aliases = {
    r"\bAmerica\b":                       "unitedstates",
    r"\bU\.S\.A\.(?!\w)":                 "unitedstates",
    r"\bU\.S\.A\b":                       "unitedstates",
    r"\bU\.S\.(?!\w)":                    "unitedstates",
    r"\bUSA\b":                           "unitedstates",
    r"\bUS\b":                            "unitedstates",
    r"\bUnited States(?: of America)?\b": "unitedstates",
    r"\bunitedstatesofamerica\b":         "unitedstates",
    r"\bU\.K\.(?!\w)":                    "unitedkingdom",
    r"\bU\.K\b":                          "unitedkingdom",
    r"\bUK\b":                            "unitedkingdom",
    r"\bUnited Kingdom\b":                "unitedkingdom",
    r"\bLatam\b":                         "latinamerica",
    r"\bLatin America\b":                 "latinamerica",
}

number_words = [
    "zero","one","two","three","four","five","six","seven","eight","nine",
    "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen",
    "seventeen","eighteen","nineteen","twenty","thirty","forty","fifty",
    "sixty","seventy","eighty","ninety","hundred","thousand","million","billion",
]
words_block = "|".join(number_words)
pattern_number_words = rf"\b(?:{words_block})(?:[\s\-]+(?:{words_block}))*\b"

temporal_words = [
    "monday","tuesday","wednesday","thursday","friday","saturday","sunday",
    "mondays","tuesdays","wednesdays","thursdays","fridays","saturdays","sundays",
    "mon","tue","wed","thu","fri","sat","sun",
    "january","february","march","april","may","june","july","august",
    "september","october","november","december",
    "jan","feb","mar","apr","aug","sept","oct","nov","dec",
    "year","years","month","months","week","weeks","day","days",
    "hour","hours","minute","minutes","second","seconds",
    "quarter","quarters","decade","decades","century","centuries",
    "today","tomorrow","yesterday","tonight","daily","weekly","monthly","yearly",
]
temporal_block = "|".join(temporal_words)
pattern_time = rf"\b(?:{temporal_block})\b"

# ---------------------------------------------------------------------------
# Load spaCy
# ---------------------------------------------------------------------------
print("Loading spaCy model...", flush=True)
nlp = spacy.load("en_core_web_sm")

invalid_words = {
    "says","said","tells","wins","will","reports","urges","quits",
    "is","are","has","have","to","in","on","looks","looked",
}

# ---------------------------------------------------------------------------
# Preprocessing functions — exact copy from notebook
# ---------------------------------------------------------------------------

def merge_person_names(text):
    doc = nlp(text)
    found_names = []
    for ent in doc.ents:
        if ent.label_ == "PERSON" and " " in ent.text:
            name_parts = [w.lower() for w in ent.text.split()]
            if not any(w in invalid_words for w in name_parts):
                found_names.append(ent.text)
    if not found_names:
        return text
    unique_names = sorted(set(found_names), key=len, reverse=True)
    for name in unique_names:
        merged = name.replace(" ", "").lower()
        text = re.sub(r"\b" + re.escape(name) + r"\b", merged, text)
    return text


def preprocess_text(text: str) -> str:
    try:
        text = re.sub(r"&lt;.*?&gt;", "", text)
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"\s*\([^)]+\)\s*$", "", text.replace("\\", "").strip())
        regexp = r"^(?:[A-Z0-9\s,]+(?:-\s+|:\s+)|[A-Za-z\s,]+\s*\([A-Za-z\s]+\)\s*-\s*|[A-Za-z]+\s*-\s*)"
        text = re.sub(regexp, "", text.strip())
        text = re.sub(pattern_countries,
                      lambda m: m.group(0).replace(" ", "").lower(),
                      text, flags=re.IGNORECASE)
        for pattern, replace_value in geographic_aliases.items():
            if pattern in [r"\bUS\b", r"\bUK\b", r"\bUSA\b"]:
                text = re.sub(pattern, replace_value, text)
            else:
                text = re.sub(pattern, replace_value, text, flags=re.IGNORECASE)
        text = merge_person_names(text)
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        text = text.rstrip()
        text = re.sub(r"\d+", "numbertag", text)
        text = re.sub(pattern_number_words, "numbertag", text)
        text = re.sub(pattern_time, "temporaltag", text)
    except Exception:
        text = "processing error"
    return text


def tokenizer_and_cleaning(text: str,
                            lemmatizer=WordNetLemmatizer(),
                            stop_words_en=set(stopwords.words("english"))) -> list:
    try:
        text = text.split()
        text = [
            word if len(lemmatizer.lemmatize(word)) == 1 else lemmatizer.lemmatize(word)
            for word in text
            if word not in stop_words_en
            and len(word) > 1
            and word not in ["gt", "lt"]
        ]
    except Exception as e:
        text = e
    return text

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading AG News train.csv...", flush=True)
df = pd.read_csv(
    os.path.join(DATA_DIR, "train.csv"),
    header=None,
    names=["label", "title", "description"],
)
print(f"Loaded {len(df)} rows, {df['label'].nunique()} classes")
print(df["label"].value_counts())

# ---------------------------------------------------------------------------
# Stratified sample FIRST — 5 000 per class (same final set as notebook)
# Sampling before preprocessing saves ~15 min of spaCy NER on 100k unused rows
# ---------------------------------------------------------------------------
frames = [
    df[df["label"] == lbl].sample(min((df["label"] == lbl).sum(), 5000), random_state=42)
    for lbl in [1, 2, 3, 4]
]
df_train = pd.concat(frames).sample(frac=1, random_state=42).reset_index(drop=True)
df_train = df_train[["label", "title", "description"]]

print(f"Sampled {len(df_train)} rows for preprocessing")
print(df_train["label"].value_counts())

# ---------------------------------------------------------------------------
# Preprocess (same pipeline as notebook — title + description separately)
# ---------------------------------------------------------------------------
total = len(df_train)
print(f"\nPreprocessing {total} rows (spaCy NER — ~3-5 min)...", flush=True)

df_train["title_preprocessed"]       = df_train["title"].apply(preprocess_text)
df_train["description_preprocessed"] = df_train["description"].apply(preprocess_text)

# Concatenate and tokenise
df_train["clean_tokens"] = df_train["title_preprocessed"] + " " + df_train["description_preprocessed"]
df_train["clean_tokens"] = df_train["clean_tokens"].apply(tokenizer_and_cleaning)

# Drop rows that errored
df_train = df_train[df_train["clean_tokens"].apply(lambda x: isinstance(x, list))]
print(f"After preprocessing: {len(df_train)} valid rows")

# ---------------------------------------------------------------------------
# TF-IDF — max_features=1000 (same as notebook)
# ---------------------------------------------------------------------------
df_train["clean_text"] = df_train["clean_tokens"].apply(lambda x: " ".join(x))

tfidf = TfidfVectorizer(max_features=1000)
tfidf.fit(df_train["clean_text"])
tfidf_matrix = tfidf.transform(df_train["clean_text"])

# ---------------------------------------------------------------------------
# Train / test split — 80/20 stratified (same as notebook)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    tfidf_matrix,
    df_train["label"],
    test_size=0.2,
    random_state=42,
    stratify=df_train["label"],
)

# ---------------------------------------------------------------------------
# LinearSVC — best params from GridSearchCV
# ---------------------------------------------------------------------------
print("\nTraining LinearSVC (C=0.1, loss='squared_hinge')...", flush=True)
svc = LinearSVC(C=0.1, loss="squared_hinge", max_iter=5000, random_state=42)
svc.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------
y_pred = svc.predict(X_test)
print("\n=== Classification Report ===")
print(classification_report(
    y_test, y_pred,
    target_names=["World", "Sports", "Business", "Sci/Tech"],
))

# ---------------------------------------------------------------------------
# Save artifacts
# ---------------------------------------------------------------------------
svc_path   = os.path.join(ARTIFACTS_DIR, "svc_model.joblib")
tfidf_path = os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.joblib")

joblib.dump(svc,   svc_path)
joblib.dump(tfidf, tfidf_path)

print(f"\n✓ Saved SVC   → {svc_path}")
print(f"✓ Saved TF-IDF → {tfidf_path}")
