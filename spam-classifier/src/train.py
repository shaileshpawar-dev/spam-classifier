"""
train.py — Train and evaluate spam classifiers (Naive Bayes vs Linear SVM)
on the SMS Spam Collection dataset, using TF-IDF text features.

Usage:
    python src/train.py

Outputs:
    models/tfidf_vectorizer.joblib
    models/best_model.joblib          - whichever of NB/SVM scores higher on F1
    outputs/model_comparison.png
    outputs/confusion_matrix_nb.png
    outputs/confusion_matrix_svm.png
    outputs/top_spam_features.png
    outputs/metrics.txt
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocess import clean_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "spam.csv")
MODEL_DIR = os.path.join(ROOT, "models")
OUTPUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42


def load_data():
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df = df.iloc[:, :2]
    df.columns = ["label", "text"]
    df = df.dropna(subset=["text"])
    df["label_bin"] = (df["label"].str.strip().str.lower() == "spam").astype(int)
    return df


def plot_confusion(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=140)
    plt.close(fig)


def plot_model_comparison(results):
    labels = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, label in enumerate(labels):
        vals = [results[label][m] for m in metrics]
        ax.bar(x + i * width, vals, width, label=label)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_ylim(0.8, 1.0)
    ax.set_title("Model comparison — Naive Bayes vs Linear SVM")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=140)
    plt.close(fig)


def plot_top_spam_features(vectorizer, nb_model, top_n=20):
    """Show which tokens most strongly push toward the 'spam' class."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    # log P(token | spam) - log P(token | ham); higher = more spam-indicative
    log_prob_diff = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]
    top_idx = np.argsort(log_prob_diff)[-top_n:]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(feature_names[top_idx], log_prob_diff[top_idx], color="crimson")
    ax.set_xlabel("log P(token | spam) - log P(token | ham)")
    ax.set_title("Top tokens most indicative of spam")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "top_spam_features.png"), dpi=140)
    plt.close(fig)


def main():
    print("Loading dataset...")
    df = load_data()
    print(f"Total messages: {len(df)}  (spam={df['label_bin'].sum()}, ham={(1 - df['label_bin']).sum()})")

    print("Cleaning text (this downloads NLTK stopwords on first run)...")
    df["clean_text"] = df["text"].apply(clean_text)

    x_train, x_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label_bin"],
        test_size=0.2, random_state=SEED, stratify=df["label_bin"],
    )

    print("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    results = {}
    trained_models = {}

    print("\nTraining Multinomial Naive Bayes...")
    nb = MultinomialNB()
    nb.fit(x_train_vec, y_train)
    y_pred_nb = nb.predict(x_test_vec)
    results["Naive Bayes"] = {
        "accuracy": accuracy_score(y_test, y_pred_nb),
        "precision": precision_score(y_test, y_pred_nb),
        "recall": recall_score(y_test, y_pred_nb),
        "f1": f1_score(y_test, y_pred_nb),
    }
    trained_models["Naive Bayes"] = nb
    plot_confusion(y_test, y_pred_nb, "Naive Bayes — Confusion Matrix", "confusion_matrix_nb.png")

    print("Training Linear SVM...")
    svm = LinearSVC(class_weight="balanced", random_state=SEED)
    svm.fit(x_train_vec, y_train)
    y_pred_svm = svm.predict(x_test_vec)
    results["Linear SVM"] = {
        "accuracy": accuracy_score(y_test, y_pred_svm),
        "precision": precision_score(y_test, y_pred_svm),
        "recall": recall_score(y_test, y_pred_svm),
        "f1": f1_score(y_test, y_pred_svm),
    }
    trained_models["Linear SVM"] = svm
    plot_confusion(y_test, y_pred_svm, "Linear SVM — Confusion Matrix", "confusion_matrix_svm.png")

    print("\n=== Results ===")
    for name, m in results.items():
        print(f"{name}: acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
              f"rec={m['recall']:.4f} f1={m['f1']:.4f}")

    plot_model_comparison(results)
    plot_top_spam_features(vectorizer, nb)

    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = trained_models[best_name]
    print(f"\nBest model by F1: {best_name}")

    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.joblib"))
    joblib.dump(best_name, os.path.join(MODEL_DIR, "best_model_name.joblib"))

    y_pred_best = best_model.predict(x_test_vec)
    with open(os.path.join(OUTPUT_DIR, "metrics.txt"), "w") as f:
        f.write("=== Model comparison ===\n")
        for name, m in results.items():
            f.write(f"{name}: acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
                     f"rec={m['recall']:.4f} f1={m['f1']:.4f}\n")
        f.write(f"\nBest model: {best_name}\n\n")
        f.write("=== Classification report (best model) ===\n")
        f.write(classification_report(y_test, y_pred_best, target_names=["ham", "spam"], digits=4))

    print("\nSaved model, vectorizer, and evaluation plots to models/ and outputs/.")


if __name__ == "__main__":
    main()
