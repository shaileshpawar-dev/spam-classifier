"""
predict.py — Classify a single message as spam or ham using the trained model.

Usage:
    python src/predict.py "Congratulations! You've won a FREE prize, call now!"
"""

import os
import sys

import joblib

from preprocess import clean_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models")


def load_artifacts():
    vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))
    model_name = joblib.load(os.path.join(MODEL_DIR, "best_model_name.joblib"))
    return vectorizer, model, model_name


def predict(text, vectorizer, model):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    label = "SPAM" if pred == 1 else "HAM"

    # LinearSVC has no predict_proba; use decision_function as a confidence proxy
    if hasattr(model, "decision_function"):
        score = model.decision_function(vec)[0]
        return label, score
    elif hasattr(model, "predict_proba"):
        prob = model.predict_proba(vec)[0][1]
        return label, prob
    return label, None


def main():
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "your message here"')
        sys.exit(1)

    text = " ".join(sys.argv[1:])
    vectorizer, model, model_name = load_artifacts()
    label, score = predict(text, vectorizer, model)

    print(f"Model: {model_name}")
    print(f"Message: {text!r}")
    print(f"Prediction: {label}")
    if score is not None:
        print(f"Confidence score: {score:.4f}")


if __name__ == "__main__":
    main()
