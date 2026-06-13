"""
Binary logistic regression from scratch (NumPy), trained with full-batch
gradient descent and L2 regularization. Includes the sigmoid, the
cross-entropy loss, and an analytic gradient — the exact pieces the
Amazon ML test probes.
"""
import numpy as np


def sigmoid(z):
    # numerically stable sigmoid
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class LogisticRegression:
    def __init__(self, lr=0.5, epochs=300, l2=1e-4):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.w = None
        self.b = 0.0
        self.history_ = []

    def fit(self, X, y, verbose=False):
        n, d = X.shape
        y = np.asarray(y, dtype=np.float64)
        self.w = np.zeros(d)
        self.b = 0.0
        for epoch in range(self.epochs):
            z = X @ self.w + self.b
            p = sigmoid(z)
            # binary cross-entropy with L2
            eps = 1e-12
            loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            loss += self.l2 * np.sum(self.w ** 2)
            error = p - y
            grad_w = (X.T @ error) / n + 2 * self.l2 * self.w
            grad_b = np.mean(error)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            self.history_.append(loss)
            if verbose and epoch % 50 == 0:
                print(f"  epoch {epoch:4d}  loss={loss:.4f}")
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
