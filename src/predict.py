"""
Quick interactive inference using the from-scratch Logistic Regression
model. Retrains in-memory (fast) then classifies any text you pass.

Usage:
    python src/predict.py "this product is amazing, works great"
    python src/predict.py            # then type reviews interactively
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import preprocess_corpus, tokenize   # noqa: E402
from tfidf import TfidfVectorizer                     # noqa: E402
from logistic_regression import LogisticRegression    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    t, y = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t.append(r["text"]); y.append(int(r["label"]))
    return t, np.array(y)


def build_model():
    texts, y = load(os.path.join(ROOT, "data", "reviews_train.csv"))
    vec = TfidfVectorizer().fit(preprocess_corpus(texts))
    X = vec.transform(preprocess_corpus(texts))
    model = LogisticRegression(epochs=400).fit(X, y)
    return vec, model


def classify(vec, model, text):
    X = vec.transform([tokenize(text)])
    p = float(model.predict_proba(X)[0])
    label = "POSITIVE" if p >= 0.5 else "NEGATIVE"
    conf = p if p >= 0.5 else 1 - p
    return label, conf


if __name__ == "__main__":
    vec, model = build_model()
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        label, conf = classify(vec, model, text)
        print(f"{label}  ({conf*100:.1f}% confidence)")
    else:
        print("Type a review (blank line to quit):")
        for line in sys.stdin:
            line = line.strip()
            if not line:
                break
            label, conf = classify(vec, model, line)
            print(f"  -> {label}  ({conf*100:.1f}% confidence)")
