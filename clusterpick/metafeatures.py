"""Meta-feature extraction (§3.2).

Combines PyMFE's general + statistical groups with four distance-based
descriptors from Ferrari and de Castro [18]: mean, std, skewness and
excess kurtosis of pairwise Euclidean distances.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pymfe.mfe import MFE
from scipy.spatial.distance import pdist
from scipy.stats import kurtosis, skew

PYMFE_GROUPS = ("general", "statistical")


def _pymfe_features(X: np.ndarray) -> dict[str, float]:
    mfe = MFE(groups=list(PYMFE_GROUPS), suppress_warnings=True)
    # PyMFE needs a target vector; pass a dummy one of zeros — we only use
    # the unsupervised summaries from general/statistical groups.
    mfe.fit(X, np.zeros(X.shape[0], dtype=int))
    names, values = mfe.extract(suppress_warnings=True)
    out: dict[str, float] = {}
    for name, value in zip(names, values):
        try:
            out[name] = float(value)
        except (TypeError, ValueError):
            out[name] = float("nan")
    return out


def _distance_features(X: np.ndarray, sample_cap: int = 800) -> dict[str, float]:
    """Distance-based summaries of normalized pairwise distances."""
    if X.shape[0] > sample_cap:
        rng = np.random.default_rng(0)
        idx = rng.choice(X.shape[0], size=sample_cap, replace=False)
        Xs = X[idx]
    else:
        Xs = X
    d = pdist(Xs, metric="euclidean")
    if d.size == 0 or d.max() == 0:
        return {"dist_mean": 0.0, "dist_std": 0.0, "dist_skew": 0.0, "dist_kurt": 0.0}
    d = d / d.max()
    return {
        "dist_mean": float(d.mean()),
        "dist_std": float(d.std()),
        "dist_skew": float(skew(d)),
        "dist_kurt": float(kurtosis(d)),
    }


def extract(X: np.ndarray) -> dict[str, float]:
    """Return a flat dict of all meta-features for a single dataset."""
    feats = _pymfe_features(X)
    feats.update(_distance_features(X))
    return feats


def extract_corpus(datasets: list[tuple[str, np.ndarray]]) -> pd.DataFrame:
    """Extract meta-features for a list of (dataset_id, X) and return a dataframe."""
    rows = []
    ids = []
    for dataset_id, X in datasets:
        rows.append(extract(X))
        ids.append(dataset_id)
    df = pd.DataFrame(rows, index=ids)
    df.index.name = "dataset_id"
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Mean-impute NaNs/infs and drop all-NaN columns (§3.2 of the thesis)."""
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=1, how="all")
    df = df.fillna(df.mean(numeric_only=True))
    df = df.dropna(axis=1)
    return df
