# Helpers for stability analyses: Latin Hypercube Sampling (LHS) and Partial Rank Correlation Coefficient (PRCC)
from __future__ import annotations
import numpy as np

# ---------- LHS + PRCC ----------
def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    X = np.zeros((n, d))
    for j in range(d):
        bins = (np.arange(n) + rng.random(n)) / n
        rng.shuffle(bins); X[:, j] = bins
    return X

def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x); r = np.empty_like(order, dtype=float); r[order] = np.arange(1, len(x)+1); return r

def prcc(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    R  = np.column_stack([_rank(X[:, j]) for j in range(X.shape[1])]).astype(float)
    Ry = _rank(y).astype(float)
    out = []
    for j in range(R.shape[1]):
        idx = [i for i in range(R.shape[1]) if i != j]
        Xj = R[:, idx]
        bj, *_ = np.linalg.lstsq(Xj, R[:, j], rcond=None); rj = R[:, j] - Xj @ bj
        by, *_ = np.linalg.lstsq(Xj, Ry,        rcond=None); ry = Ry      - Xj @ by
        out.append(np.corrcoef(rj, ry)[0, 1])
    return np.array(out)
