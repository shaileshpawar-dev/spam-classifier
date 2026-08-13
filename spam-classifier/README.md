# Spam Email / SMS Classifier

A text classifier that flags spam vs. legitimate ("ham") messages,
comparing Multinomial Naive Bayes against a Linear SVM on TF-IDF
features.

**Best model: Linear SVM — 98.48% accuracy, 94.35% F1** on spam.

## Overview

| | |
|---|---|
| Task | Binary text classification (spam / ham) |
| Dataset | SMS Spam Collection — 5,572 messages (747 spam, 4,825 ham) |
| Features | TF-IDF, unigrams + bigrams, top 5,000 terms |
| Models compared | Multinomial Naive Bayes, Linear SVM |
| Best model | Linear SVM |
| Accuracy | 98.48% |
| Spam F1 | 94.35% |

## Why compare two models

Naive Bayes is the classic baseline for spam filtering (it's fast, and
independence-of-words is a reasonable-enough assumption for short
messages), but it optimizes for precision at the cost of recall — it
missed 14% of spam messages here. A Linear SVM with `class_weight="balanced"`
recovers most of that lost recall with only a small precision trade-off,
which matters in a real spam filter: **missing spam (false negative) is
often worse than a rare false-positive ham flag.**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 98.03% | 99.22% | 85.91% | 92.09% |
| **Linear SVM** | **98.48%** | 93.42% | **95.30%** | **94.35%** |

![Model comparison](outputs/model_comparison.png)

## Results

**Confusion matrices**

Naive Bayes | Linear SVM
:---:|:---:
![NB confusion matrix](outputs/confusion_matrix_nb.png) | ![SVM confusion matrix](outputs/confusion_matrix_svm.png)

**What the model actually learned**

Naive Bayes' feature log-probabilities double as an interpretability
tool — the tokens below are the strongest spam indicators the model
found, and they line up with what any spam-savvy human would flag:
prize/cash-giveaway language, urgency, premium-rate numbers, and
call-to-action phrasing.

![Top spam features](outputs/top_spam_features.png)

Full classification report: [`outputs/metrics.txt`](outputs/metrics.txt).

## Project structure

```
spam-classifier/
├── data/
│   └── spam.csv              # SMS Spam Collection dataset
├── src/
│   ├── preprocess.py          # text cleaning: lowercase, strip URLs/numbers,
│   │                           #   remove stopwords, stem (NLTK)
│   ├── train.py                # trains + compares NB and SVM, saves best model
│   └── predict.py              # classify a message from the command line
├── models/                     # trained vectorizer + best model (joblib)
├── outputs/                     # comparison charts, confusion matrices, metrics
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

NLTK's `stopwords` corpus downloads automatically on first run.

## Usage

**1. Train and compare models**

```bash
python src/train.py
```

Trains both Naive Bayes and Linear SVM, evaluates on a held-out 20%
test split, and saves whichever model scores higher on F1.

**2. Classify a message**

```bash
python src/predict.py "Congratulations! You've won a FREE prize, call now to claim!"
python src/predict.py "Hey, are we still meeting for lunch tomorrow?"
```

## Design choices

- **TF-IDF over raw counts** — down-weights very common words (the,
  you, call) that appear in both classes, so the model focuses on
  terms that actually separate spam from ham.
- **Unigrams + bigrams** — bigrams like "call now" or "claim prize"
  are much stronger spam signals than either word alone.
- **Numbers/URLs/emails replaced with placeholders** rather than
  removed — spam messages disproportionately contain phone numbers
  and links, so keeping a signal for "this message had a number/URL"
  (without letting the model overfit to specific numbers) helps.
- **`class_weight="balanced"` on the SVM** — the dataset is ~87% ham,
  so an unweighted model would be biased toward predicting ham. This
  keeps recall on the minority (spam) class competitive.

## Possible extensions

- Try a lightweight transformer (e.g. DistilBERT) for a further
  accuracy bump, at the cost of more training time and complexity.
- Add a confusion-cost analysis (false negatives vs. false positives)
  tailored to a real deployment (e.g. email gateway vs. SMS filter).
- Wrap `predict.py` in a small FastAPI endpoint for real-time scoring.
