"""
End-to-end training driver for the from-scratch NumPy models.

Pipeline: load CSV -> preprocess -> TF-IDF -> train Naive Bayes and
Logistic Regression -> evaluate on held-out test set -> write metrics.json.

Usage:
    python src/train_baseline.py
    python src/train_baseline.py --train data/reviews_train.csv --test data/reviews_test.csv
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import preprocess_corpus          # noqa: E402
from tfidf import TfidfVectorizer                  # noqa: E402
from naive_bayes import MultinomialNB              # noqa: E402
from logistic_regression import LogisticRegression  # noqa: E402
from evaluate import metrics, print_report         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_csv(path):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            texts.append(r["text"])
            labels.append(int(r["label"]))
    return texts, np.array(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(ROOT, "data", "reviews_train.csv"))
    ap.add_argument("--test", default=os.path.join(ROOT, "data", "reviews_test.csv"))
    args = ap.parse_args()

    if not os.path.exists(args.train):
        print("No data found. Run:  python data/generate_sample_data.py")
        sys.exit(1)

    print("Loading data ...")
    X_train_text, y_train = load_csv(args.train)
    X_test_text, y_test = load_csv(args.test)
    print(f"  train={len(y_train)}  test={len(y_test)}  "
          f"pos_rate(train)={y_train.mean():.2f}")

    print("Preprocessing + tokenizing ...")
    train_tokens = preprocess_corpus(X_train_text)
    test_tokens = preprocess_corpus(X_test_text)

    print("Fitting TF-IDF vectorizer ...")
    vec = TfidfVectorizer(max_features=5000, min_df=2)
    Xtr = vec.fit_transform(train_tokens)
    Xte = vec.transform(test_tokens)
    print(f"  vocabulary size = {len(vec.vocab_)}")

    results = {}

    print("\nTraining Multinomial Naive Bayes ...")
    nb = MultinomialNB(vocab=vec.vocab_, alpha=1.0).fit(train_tokens, y_train)
    nb_pred = nb.predict(test_tokens)
    results["naive_bayes"] = metrics(y_test, nb_pred)
    print_report("Multinomial Naive Bayes", results["naive_bayes"])

    print("\nTraining Logistic Regression (gradient descent) ...")
    lr = LogisticRegression(lr=0.5, epochs=400, l2=1e-4).fit(Xtr, y_train, verbose=True)
    lr_pred = lr.predict(Xte)
    results["logistic_regression"] = metrics(y_test, lr_pred)
    print_report("Logistic Regression (TF-IDF)", results["logistic_regression"])

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", "metrics.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved metrics -> {out}")


if __name__ == "__main__":
    main()
