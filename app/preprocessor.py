"""
Preprocessing pipeline — exact replica of the notebook logic.
Loaded once at app startup via module import.
"""
import re
import os
import ssl

import nltk
import pycountry
import spacy

ssl._create_default_https_context = ssl._create_unverified_context
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)
nltk.download("omw-1.4",  quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Load heavy resources once ──────────────────────────────────────────────
print("[preprocessor] loading spaCy en_core_web_sm ...", flush=True)
nlp = spacy.load("en_core_web_sm")

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))

# ── Build regex patterns (identical to notebook) ───────────────────────────

def _build_country_pattern():
    common = []
    for c in pycountry.countries:
        name = getattr(c, "common_name", c.name)
        if "," in name:
            parts = name.split(",")
            name = f"{parts[1].strip()} {parts[0].strip()}"
        if " " in name:
            common.append(name)
    names = list({c.name for c in pycountry.countries} | set(common))
    names += [
        "Middle East", "United States of America", "Vietnam",
        "United Kingdom", "European Union", "Central America",
        "North America", "South America", "Latin America",
    ]
    names = sorted(set(names), key=len, reverse=True)
    block = "|".join(re.escape(n) for n in names)
    return rf"\b(?:{block})\b"


_PATTERN_COUNTRIES = _build_country_pattern()

_GEO_ALIASES = {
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

_NUM_WORDS = [
    "zero","one","two","three","four","five","six","seven","eight","nine",
    "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen",
    "seventeen","eighteen","nineteen","twenty","thirty","forty","fifty",
    "sixty","seventy","eighty","ninety","hundred","thousand","million","billion",
]
_NUM_BLOCK         = "|".join(_NUM_WORDS)
_PATTERN_NUMBERS   = rf"\b(?:{_NUM_BLOCK})(?:[\s\-]+(?:{_NUM_BLOCK}))*\b"

_TEMPORAL = [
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
_PATTERN_TEMPORAL = rf"\b(?:{'|'.join(_TEMPORAL)})\b"

_INVALID_NAME_WORDS = {
    "says","said","tells","wins","will","reports","urges","quits",
    "is","are","has","have","to","in","on","looks","looked",
}

# ── Public functions ───────────────────────────────────────────────────────

def _merge_person_names(text: str) -> str:
    doc = nlp(text)
    found_names = []
    for ent in doc.ents:
        if ent.label_ == "PERSON" and " " in ent.text:
            parts = [w.lower() for w in ent.text.split()]
            if not any(p in _INVALID_NAME_WORDS for p in parts):
                found_names.append(ent.text)
    for name in sorted(set(found_names), key=len, reverse=True):
        text = re.sub(r"\b" + re.escape(name) + r"\b",
                      name.replace(" ", "").lower(), text)
    return text


def preprocess_text(text: str) -> str:
    """Clean a single text field (title or description)."""
    try:
        text = re.sub(r"&lt;.*?&gt;", "", text)
        text = re.sub(r"http\S+|www\S+", "", text)
        # Remove trailing press-agency tag in title: e.g. "(Reuters)"
        text = re.sub(r"\s*\([^)]+\)\s*$", "", text.replace("\\", "").strip())
        # Remove leading press-agency / dateline in description
        text = re.sub(
            r"^(?:[A-Z0-9\s,]+(?:-\s+|:\s+)|[A-Za-z\s,]+\s*\([A-Za-z\s]+\)\s*-\s*|[A-Za-z]+\s*-\s*)",
            "", text.strip(),
        )
        text = re.sub(_PATTERN_COUNTRIES,
                      lambda m: m.group(0).replace(" ", "").lower(),
                      text, flags=re.IGNORECASE)
        for pat, repl in _GEO_ALIASES.items():
            flags = 0 if pat in {r"\bUS\b", r"\bUK\b", r"\bUSA\b"} else re.IGNORECASE
            text = re.sub(pat, repl, text, flags=flags)
        text = _merge_person_names(text)
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text).rstrip()
        text = re.sub(r"\d+", "numbertag", text)
        text = re.sub(_PATTERN_NUMBERS,  "numbertag",   text)
        text = re.sub(_PATTERN_TEMPORAL, "temporaltag", text)
    except Exception:
        text = "processing error"
    return text


def tokenizer_and_cleaning(text: str) -> list[str]:
    """Tokenise, remove stop-words and single chars, lemmatise."""
    try:
        tokens = text.split()
        tokens = [
            _lemmatizer.lemmatize(w)
            for w in tokens
            if w not in _stop_words and len(w) > 1 and w not in {"gt", "lt"}
        ]
    except Exception:
        tokens = []
    return tokens


def build_clean_text(title: str, description: str) -> str:
    """Full pipeline → string ready for TF-IDF transform."""
    title_clean = preprocess_text(title)
    desc_clean  = preprocess_text(description)
    tokens = tokenizer_and_cleaning(title_clean + " " + desc_clean)
    return " ".join(tokens)
