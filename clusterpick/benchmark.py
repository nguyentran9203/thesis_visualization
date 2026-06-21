"""Per-dataset benchmarking and ARI scoring (§3.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import ALGORITHMS
from .clusterers import run as run_algo


def score_ari(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """ARI with density-based noise points (-1) excluded (§3.3)."""
    if y_pred is None:
        return float("nan")
    mask = y_pred != -1
    if mask.sum() < 2 or len(np.unique(y_pred[mask])) < 2:
        return 0.0
    return float(adjusted_rand_score(y_true[mask], y_pred[mask]))


def benchmark_one(X: np.ndarray, y_true: np.ndarray, hint: dict) -> dict[str, float]:
    """Run all five algorithms and return their ARI scores."""
    scores: dict[str, float] = {}
    for name in ALGORITHMS:
        try:
            labels = run_algo(name, X, hint)
            scores[name] = score_ari(y_true, labels)
        except Exception:
            scores[name] = float("nan")
    return scores


def label_corpus(records: list[tuple[str, np.ndarray, np.ndarray, dict]]) -> pd.DataFrame:
    """Return a dataframe of per-algorithm ARI plus a best_algorithm column."""
    rows = []
    ids = []
    for dataset_id, X, y, hint in records:
        scores = benchmark_one(X, y, hint)
        best = max(ALGORITHMS, key=lambda name: scores.get(name, float("-inf")))
        rows.append({**scores, "best_algorithm": best})
        ids.append(dataset_id)
    df = pd.DataFrame(rows, index=ids)
    df.index.name = "dataset_id"
    return df
