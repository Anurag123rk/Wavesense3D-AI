"""Localization models: LSTM, GRU, 1D-CNN (PyTorch) and MLP, random forest, k-NN (scikit-learn).

All models share one interface: fit(Xtr, Ytr) with X (N, T, D) windows and Y (N, 3) metres,
predict(X) -> (N, 3). Non-sequence models see per-window summary statistics.
"""
from __future__ import annotations

import time
from typing import Dict

import numpy as np


def summary(X: np.ndarray) -> np.ndarray:
    """(N, T, D) -> (N, 4D): mean, std, last value, last-minus-first."""
    return np.concatenate([X.mean(1), X.std(1), X[:, -1], X[:, -1] - X[:, 0]], axis=1)


class _Torch:
    def __init__(self, kind: str, hidden: int = 128, layers: int = 2, lr: float = 1e-3, batch: int = 64,
                 max_epochs: int = 60, patience: int = 8, seed: int = 0, threads: int = 0, decim: int = 1):
        self.kind, self.hidden, self.layers, self.lr, self.batch = kind, hidden, layers, lr, batch
        self.max_epochs, self.patience, self.seed, self.threads, self.decim = max_epochs, patience, seed, threads, decim

    def _net(self, D: int):
        import torch.nn as nn

        class Rec(nn.Module):
            def __init__(s, cell):
                super().__init__()
                s.rnn = cell(D, self.hidden, self.layers, batch_first=True, dropout=0.2)
                s.head = nn.Sequential(nn.Linear(self.hidden, 64), nn.ReLU(), nn.Linear(64, 3))

            def forward(s, x):
                return s.head(s.rnn(x)[0][:, -1])

        class CNN(nn.Module):
            def __init__(s):
                super().__init__()
                s.f = nn.Sequential(nn.Conv1d(D, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                    nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                    nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
                s.head = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))

            def forward(s, x):
                return s.head(s.f(x.transpose(1, 2)))

        return {"lstm": lambda: Rec(nn.LSTM), "gru": lambda: Rec(nn.GRU), "cnn": CNN}[self.kind]()

    def fit(self, X, Y):
        import torch
        if self.threads:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        X = X[:, :: self.decim]
        self.xm, self.xs = X.mean((0, 1)), X.std((0, 1)) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-6
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(X)); nv = max(1, len(X) // 10)
        va, tr = perm[:nv], perm[nv:]
        Xt = torch.tensor((X - self.xm) / self.xs, dtype=torch.float32)
        Yt = torch.tensor((Y - self.ym) / self.ys, dtype=torch.float32)
        self.net = self._net(X.shape[2])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best, bad, state = np.inf, 0, None
        self.epochs = 0
        for ep in range(self.max_epochs):
            self.net.train()
            for b in np.array_split(rng.permutation(tr), max(1, len(tr) // self.batch)):
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(self.net(Xt[b]), Yt[b])
                loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                v = float(torch.nn.functional.mse_loss(self.net(Xt[va]), Yt[va]))
            self.epochs = ep + 1
            if v < best - 1e-4:
                best, bad = v, 0
                state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(state)
        return self

    def predict(self, X):
        import torch
        X = X[:, :: self.decim]
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor((X - self.xm) / self.xs, dtype=torch.float32)).numpy()
        return out * self.ys + self.ym


class _Sk:
    def __init__(self, kind: str, seed: int = 0):
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.model = {
            "mlp": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128), learning_rate_init=1e-3, batch_size=64,
                                                                early_stopping=True, max_iter=200, random_state=seed)),
            "rf": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=seed),
            "knn": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")),
        }[kind]

    def fit(self, X, Y):
        self.model.fit(summary(X), Y); return self

    def predict(self, X):
        return self.model.predict(summary(X))


MODELS = {"LSTM": lambda **k: _Torch("lstm", **k), "GRU": lambda **k: _Torch("gru", **k),
          "1D-CNN": lambda **k: _Torch("cnn", **k), "MLP": lambda **k: _Sk("mlp", k.get("seed", 0)),
          "Random forest": lambda **k: _Sk("rf", k.get("seed", 0)), "k-NN (k=5)": lambda **k: _Sk("knn", k.get("seed", 0))}


def run(name: str, Xtr, Ytr, Xte, **kw) -> Dict:
    """Train + predict, timing both. Inference time = ms per single window (batch of 1, median of 50)."""
    kw = {k: v for k, v in kw.items() if name in ("LSTM", "GRU", "1D-CNN") or k == "seed"}
    m = MODELS[name](**kw)
    t = time.perf_counter(); m.fit(Xtr, Ytr); train_s = time.perf_counter() - t
    pred = m.predict(Xte)
    ts = []
    for i in range(min(50, len(Xte))):
        t = time.perf_counter(); m.predict(Xte[i:i + 1]); ts.append(time.perf_counter() - t)
    return {"pred": pred, "train_s": train_s, "infer_ms": 1000 * float(np.median(ts)),
            "epochs": getattr(m, "epochs", None), "model": m}
