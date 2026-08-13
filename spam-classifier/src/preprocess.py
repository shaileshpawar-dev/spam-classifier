"""
preprocess.py — Text cleaning utilities for the spam classifier.
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

_STEMMER = PorterStemmer()
_STOPWORDS = None


def _ensure_nltk_data():
    """Download required NLTK data quietly, once."""
    for pkg in ["stopwords"]:
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


def get_stopwords():
    global _STOPWORDS
    if _STOPWORDS is None:
        _ensure_nltk_data()
        _STOPWORDS = set(stopwords.words("english"))
    return _STOPWORDS


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/numbers/punctuation, remove stopwords, stem.

    This is intentionally simple (regex + NLTK) rather than a full spaCy
    pipeline, since SMS/email spam text is short and informal — heavy
    linguistic processing (POS tagging, lemmatization) adds cost without
    much benefit here. Word-level stemming + stopword removal is enough
    to let a Naive Bayes / SVM model pick out spam-indicative tokens like
    "free", "win", "urgent", "txt", "claim".
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " urlplaceholder ", text)
    text = re.sub(r"\S+@\S+", " emailplaceholder ", text)
    text = re.sub(r"\d+", " numplaceholder ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()

    stop = get_stopwords()
    tokens = [
        _STEMMER.stem(w) for w in text.split()
        if w not in stop and len(w) > 1
    ]
    return " ".join(tokens)
