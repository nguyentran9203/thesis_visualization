"""Synthetic dataset generators (§3.1 of the thesis)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.preprocessing import StandardScaler

from . import RANDOM_SEED, SHAPES


@dataclass
class DatasetSpec:
    dataset_id: str
    shape: str
    seed: int
    n_samples: int
    n_features: int
    n_clusters: int
    cluster_std: float
    noise: float


def _sample_params(shape: str, rng: np.random.Generator) -> dict:
    n_samples = int(rng.integers(100, 1001))
    noise = float(rng.uniform(0.0, 0.30))
    if shape in {"blobs", "anisotropic", "varied_variance"}:
        return {
            "n_samples": n_samples,
            "n_features": int(rng.integers(2, 10)),
            "n_clusters": int(rng.integers(2, 9)),
            "cluster_std": float(rng.uniform(0.3, 2.5)),
            "noise": noise,
        }
    return {"n_samples": n_samples, "n_features": 2, "n_clusters": 2, "cluster_std": 0.0, "noise": noise}


def _generate_blobs(p, seed, rng):
    X, y = make_blobs(
        n_samples=p["n_samples"], n_features=p["n_features"], centers=p["n_clusters"],
        cluster_std=p["cluster_std"], random_state=seed,
    )
    if p["noise"] > 0:
        X = X + rng.normal(0, p["noise"], X.shape)
    return X, y


def _generate_anisotropic(p, seed, rng):
    X, y = make_blobs(
        n_samples=p["n_samples"], n_features=p["n_features"], centers=p["n_clusters"],
        cluster_std=p["cluster_std"], random_state=seed,
    )
    transform = rng.normal(0, 1, (p["n_features"], p["n_features"]))
    X = X @ transform
    if p["noise"] > 0:
        X = X + rng.normal(0, p["noise"], X.shape)
    return X, y


def _generate_varied(p, seed, rng):
    stds = rng.uniform(0.5, 3.0, size=p["n_clusters"])
    X, y = make_blobs(
        n_samples=p["n_samples"], n_features=p["n_features"], centers=p["n_clusters"],
        cluster_std=stds, random_state=seed,
    )
    if p["noise"] > 0:
        X = X + rng.normal(0, p["noise"], X.shape)
    return X, y


def _generate_moons(p, seed, _rng):
    X, y = make_moons(n_samples=p["n_samples"], noise=max(0.03, p["noise"]), random_state=seed)
    return X, y


def _generate_circles(p, seed, _rng):
    X, y = make_circles(n_samples=p["n_samples"], noise=max(0.04, p["noise"]), factor=0.5, random_state=seed)
    return X, y


_GENERATORS = {
    "blobs": _generate_blobs,
    "anisotropic": _generate_anisotropic,
    "varied_variance": _generate_varied,
    "moons": _generate_moons,
    "circles": _generate_circles,
}


def generate_one(shape: str, index: int, base_seed: int = RANDOM_SEED) -> tuple[np.ndarray, np.ndarray, DatasetSpec]:
    """Generate a single standardized dataset of the given shape."""
    seed = base_seed + hash(shape) % 1000 + index
    rng = np.random.default_rng(seed)
    params = _sample_params(shape, rng)
    X, y = _GENERATORS[shape](params, seed, rng)
    X = StandardScaler().fit_transform(X)
    spec = DatasetSpec(
        dataset_id=f"{shape}_{index:03d}",
        shape=shape,
        seed=seed,
        n_samples=int(X.shape[0]),
        n_features=int(X.shape[1]),
        n_clusters=int(params["n_clusters"]),
        cluster_std=float(params["cluster_std"]),
        noise=float(params["noise"]),
    )
    return X, y, spec


def iter_corpus(per_shape: int = 100, base_seed: int = RANDOM_SEED) -> Iterator[tuple[np.ndarray, np.ndarray, DatasetSpec]]:
    """Yield (X, y, spec) tuples for the full synthetic corpus."""
    for shape in SHAPES:
        for i in range(per_shape):
            yield generate_one(shape, i, base_seed)
