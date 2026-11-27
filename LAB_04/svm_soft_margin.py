import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score

class SVM:
    def __init__(self, C: float = 0.1, epochs: int = 100, lr: float = 0.01):
        self.W = None
        self.bias = None

        self.C = C
        self.epochs = epochs
        self.lr = lr

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, dim = X.shape
        self.W = np.zeros((dim, ))
        self.bias = 0

        rng = np.random.default_rng(42)

        for epoch in range(self.epochs):
            pbar = tqdm(range(N), desc=f"Epoch {epoch}")
            for ith in pbar:
                x = X[ith]  # (dim, )
                a = y[ith]
                y_predict = self.predict(np.expand_dims(x, axis=0)) # (dim, ) -> (1, dim)

                dw = None
                db = None
                if a * y_predict >= 1:
                    dw = self.W
                    db = 0
                else:
                    dw = self.W + self.C * (-a * x)
                    db = self.C * (-a)

                loss = self.loss_fn(y_predict, a)

                self.W = self.W - dw * self.lr
                self.bias = self.bias - db * self.lr

                pbar.set_postfix({
                    "loss": loss
                })

    def loss_fn(self, y_hat: np.ndarray, y: np.ndarray):
        return 0.5 * self.W.T @ self.W + self.C * np.where(
            1 - y * y_hat < 0, 0, 1 - y * y_hat
        ).sum()

    def predict(self, X: np.ndarray):
        y_predict = X @ self.W + self.bias

        return y_predict

    def evaluate(self, X: np.ndarray, y: np.ndarray):
        y_hat = self.predict(X)
        y_hat = np.where(y_hat > 0, 1, -1)

        precision = precision_score(y, y_hat, zero_division=0)
        recall = recall_score(y, y_hat, zero_division=0)
        f1 = f1_score(y, y_hat, zero_division=0)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
