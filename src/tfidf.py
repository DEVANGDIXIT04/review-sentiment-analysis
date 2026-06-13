"""
TF-IDF vectorizer implemented from scratch with NumPy.

Builds a vocabulary from the training corpus, then maps documents to
sparse-ish dense TF-IDF matrices. Kept simple and readable so the math
is auditable in an interview setting.
"""
import math
import numpy as np


class TfidfVectorizer:
    def __init__(self, max_features=5000, min_df=2):
        self.max_features = max_features
        self.min_df = min_df
        self.vocab_ = {}          # term -> column index
        self.idf_ = None          # np.array aligned to vocab columns

    def fit(self, tokenized_docs):
        # document frequency per term
        df = {}
        for doc in tokenized_docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        # filter by min_df, then keep the most frequent up to max_features
        terms = [(t, c) for t, c in df.items() if c >= self.min_df]
        terms.sort(key=lambda x: (-x[1], x[0]))
        terms = terms[: self.max_features]

        n_docs = len(tokenized_docs)
        self.vocab_ = {t: i for i, (t, _) in enumerate(terms)}
        # smoothed idf: ln((1 + N) / (1 + df)) + 1
        self.idf_ = np.zeros(len(self.vocab_), dtype=np.float64)
        for t, i in self.vocab_.items():
            self.idf_[i] = math.log((1 + n_docs) / (1 + df[t])) + 1.0
        return self

    def transform(self, tokenized_docs):
        X = np.zeros((len(tokenized_docs), len(self.vocab_)), dtype=np.float64)
        for row, doc in enumerate(tokenized_docs):
            if not doc:
                continue
            counts = {}
            for term in doc:
                j = self.vocab_.get(term)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            length = len(doc)
            for j, c in counts.items():
                tf = c / length
                X[row, j] = tf * self.idf_[j]
        # L2 normalize rows (standard for TF-IDF + linear models)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms

    def fit_transform(self, tokenized_docs):
        return self.fit(tokenized_docs).transform(tokenized_docs)
