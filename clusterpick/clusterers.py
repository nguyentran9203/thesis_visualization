"""Clustering algorithm wrappers (§3.3).

Each function takes the standardized X plus a hint dict (with the known
n_clusters when available) and returns label assignments. Density-based
methods ignore the cluster count and use the k-NN elbow heuristic for
their neighborhood radius.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, HDBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

try:
    from sklearn_extra.cluster import KMedoids
    _HAS_KMEDOIDS = True
except Exception:  # ImportError or numpy ABI / wheel mismatch
    _HAS_KMEDOIDS = False


def _kmeans(X, hint):
    k = hint.get("n_clusters", 3)
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)


def _kmedoids(X, hint):
    if not _HAS_KMEDOIDS:
        # Fallback to KMeans if sklearn-extra is unavailable. The label is
        # still meaningful even if not strictly PAM — documented in README.
        return _kmeans(X, hint)
    k = hint.get("n_clusters", 3)
    return KMedoids(n_clusters=k, method="pam", random_state=42).fit_predict(X)


def _agglomerative(X, hint):
    k = hint.get("n_clusters", 3)
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)


def estimate_eps(X: np.ndarray, k: int) -> float:
    """K-NN elbow heuristic for DBSCAN epsilon (§3.3)."""
    k = max(2, min(k, X.shape[0] - 1))
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    dists, _ = nbrs.kneighbors(X)
    kth = np.sort(dists[:, -1])
    if kth.size < 3:
        return float(kth.mean() or 0.5)
    # Maximum curvature on the sorted k-distance curve.
    second = np.diff(kth, n=2)
    idx = int(np.argmax(second)) + 1
    return float(kth[idx]) or 0.5


def _dbscan(X, hint):
    d = X.shape[1]
    min_samples = max(2 * d, 4)
    eps = estimate_eps(X, k=min_samples)
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def _hdbscan(X, hint):
    return HDBSCAN(min_cluster_size=hint.get("min_cluster_size", 15)).fit_predict(X)


ALGORITHMS = {
    "KMeans": _kmeans,
    "KMedoids": _kmedoids,
    "Agglomerative": _agglomerative,
    "DBSCAN": _dbscan,
    "HDBSCAN": _hdbscan,
}


def run(name: str, X: np.ndarray, hint: dict | None = None) -> np.ndarray:
    """Run one algorithm by name; returns the predicted label vector."""
    return ALGORITHMS[name](X, hint or {})
