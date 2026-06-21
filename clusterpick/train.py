"""Train and persist the meta-learning classifiers (§3.4)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from . import ALGORITHMS, RANDOM_SEED
from .benchmark import label_corpus
from .generate import iter_corpus
from .metafeatures import clean, extract_corpus

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _build_corpus(per_shape: int):
    datasets, records, specs = [], [], []
    for X, y, spec in iter_corpus(per_shape=per_shape):
        datasets.append((spec.dataset_id, X))
        hint = {"n_clusters": spec.n_clusters, "min_cluster_size": 15}
        records.append((spec.dataset_id, X, y, hint))
        specs.append(asdict(spec))
    meta = extract_corpus(datasets)
    bench = label_corpus(records)
    return meta, bench, pd.DataFrame(specs).set_index("dataset_id")


def _make_classifiers():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, random_state=RANDOM_SEED),
        "SVM": SVC(C=1.0, kernel="linear", probability=True, random_state=RANDOM_SEED),
        "KNN": KNeighborsClassifier(n_neighbors=9),
    }


def train(per_shape: int = 100, models_dir: Path = MODELS_DIR) -> dict:
    """Generate the corpus, fit all classifiers, persist artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Building corpus ({per_shape} datasets per shape)…")
    meta, bench, specs = _build_corpus(per_shape)

    X = clean(meta)
    feature_names = list(X.columns)
    y = bench.loc[X.index, "best_algorithm"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED,
    )

    report = {}
    classifiers = _make_classifiers()
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        report[name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "f1_macro": float(f1_score(y_test, preds, average="macro")),
        }
        joblib.dump(clf, models_dir / f"{name}.joblib")
        print(f"  {name}: acc={report[name]['accuracy']:.3f}  f1_macro={report[name]['f1_macro']:.3f}")

    # Per-algorithm benchmark ARI lookup (used for predicted-ARI display)
    bench.to_csv(models_dir / "benchmark.csv")
    meta.to_csv(models_dir / "metafeatures_raw.csv")
    specs.to_csv(models_dir / "specs.csv")

    rf = classifiers["RandomForest"]
    importances = sorted(
        ({"name": n, "importance": float(v)} for n, v in zip(feature_names, rf.feature_importances_)),
        key=lambda r: r["importance"],
        reverse=True,
    )

    metadata = {
        "feature_names": feature_names,
        "algorithms": list(ALGORITHMS),
        "classes": list(rf.classes_),
        "per_shape": per_shape,
        "label_distribution": {k: int(v) for k, v in y.value_counts().items()},
        "test_report": report,
        "feature_importance_rf": importances,
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(classifiers)} models + metadata to {models_dir}")
    return metadata


def load(models_dir: Path = MODELS_DIR):
    """Load all artifacts produced by train(). Raises FileNotFoundError if missing."""
    meta_path = models_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {models_dir}. "
            "Run `python train_meta_model.py` to train one."
        )
    metadata = json.loads(meta_path.read_text())
    classifiers = {
        name: joblib.load(models_dir / f"{name}.joblib")
        for name in ("RandomForest", "GradientBoosting", "SVM", "KNN")
    }
    benchmark = pd.read_csv(models_dir / "benchmark.csv", index_col=0)
    return classifiers, metadata, benchmark
