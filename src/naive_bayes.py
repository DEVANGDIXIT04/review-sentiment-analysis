"""
Multinomial Naive Bayes from scratch (NumPy), with Laplace smoothing.

Trained on raw term counts rather than TF-IDF (the generative assumption
fits counts). Works directly on the tokenized corpus + the vectorizer
vocabulary so it shares features with the logistic-regression model.
"""
import numpy as np


class MultinomialNB:
    def __init__(self, vocab, alpha=1.0):
        self.vocab = vocab
        self.alpha = alpha
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None

    def _counts(self, tokenized_docs):
        X = np.zeros((len(tokenized_docs), len(self.vocab)), dtype=np.float64)
        for row, doc in enumerate(tokenized_docs):
            for term in doc:
                j = self.vocab.get(term)
                if j is not None:
                    X[row, j] += 1.0
        return X

    def fit(self, tokenized_docs, y):
        X = self._counts(tokenized_docs)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_features = X.shape[1]
        self.class_log_prior_ = np.zeros(len(self.classes_))
        self.feature_log_prob_ = np.zeros((len(self.classes_), n_features))
        for idx, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.class_log_prior_[idx] = np.log(Xc.shape[0] / X.shape[0])
            term_counts = Xc.sum(axis=0) + self.alpha
            self.feature_log_prob_[idx] = np.log(
                term_counts / term_counts.sum()
            )
        return self

    def predict(self, tokenized_docs):
        X = self._counts(tokenized_docs)
        # log P(c) + sum counts * log P(term|c)
        scores = X @ self.feature_log_prob_.T + self.class_log_prior_
        return self.classes_[np.argmax(scores, axis=1)]
