# ClusterPick — Meta-Learning Clustering Algorithm Selector

A Streamlit tool that operationalizes the meta-learning pipeline from
the thesis *Predicting Clustering Performance From Meta-Learning On
Synthetic Datasets* (Tran, 2025). Upload a dataset, get a ranked
recommendation of which of five clustering algorithms — K-Means,
K-Medoids, DBSCAN, HDBSCAN, Agglomerative — will perform best, plus a
cluster diagram and the meta-features that drove the prediction.

## Layout

| Pane | What you see |
|---|---|
| **Left**  | Upload CSV · dataset settings (standardize, expected k) · meta-learner choice (RF / GB / SVM / KNN) |
| **Middle** | Detected geometry chips · top meta-features by RF importance · ranked recommendations · baseline strip |
| **Right** | Cluster diagram tabbed across all 5 algorithms · per-cluster metrics · noise-sensitivity gauge from §4.3 |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Train the meta-learner

```bash
python train_meta_model.py --per-shape 100      # full corpus (500 datasets, matches thesis)
python train_meta_model.py --per-shape 20       # quick smoke test (~100 datasets, much faster)
```

Artifacts land in `models/`:

- `RandomForest.joblib`, `GradientBoosting.joblib`, `SVM.joblib`, `KNN.joblib`
- `metadata.json` — feature names, RF importances, test accuracy / F1
- `benchmark.csv` — per-algorithm ARI on every training dataset
- `metafeatures_raw.csv`, `specs.csv` — raw extraction and dataset specs

`models/` is gitignored; the training run is reproducible from the
seed in `clusterpick/__init__.py`.

## Run the app

```bash
streamlit run app.py
```

Upload a CSV (numeric columns; optional last column = ground-truth
label) or tick the demo checkbox to use a built-in blob.

## Pipeline modules

| File | Maps to thesis section |
|---|---|
| `clusterpick/generate.py`     | §3.1 — five synthetic shape generators |
| `clusterpick/metafeatures.py` | §3.2 — PyMFE general+statistical + four distance-based descriptors |
| `clusterpick/clusterers.py`   | §3.3 — five algorithms incl. k-NN elbow eps for DBSCAN |
| `clusterpick/benchmark.py`    | §3.3 — ARI scoring with density-noise mask |
| `clusterpick/train.py`        | §3.4 — stratified 80/20 split, 4 classifiers, persistence |

## Notes

- `K-Medoids` requires `scikit-learn-extra`. If that package isn't
  installable on your platform, the wrapper transparently falls back to
  K-Means and prints a warning at first use — useful results, but not
  strictly PAM. See `clusterpick/clusterers.py`.
- Distance-based meta-features are computed on up to 800 sampled rows
  to keep pairwise-distance cost bounded; this is documented in
  `metafeatures._distance_features`.
- The "noise sensitivity" gauge plots the Random Forest row of
  Table 4.3 verbatim. To regenerate that curve on your own data, see
  the noise-experiment stub in §3.5 of the thesis.
