"""ClusterPick — Streamlit tool.

Three-column layout mirroring the Figma mockup:
  Left   – upload + dataset settings + meta-learner choice
  Middle – detected geometry + top meta-features + ranked recommendations + baseline
  Right  – cluster diagram + per-cluster metrics + noise-sensitivity gauge

Run with:  streamlit run app.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

# Ensure the directory containing this file is importable even when the
# host (e.g. Posit Cloud) launches Streamlit from a different cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from clusterpick import ALGORITHMS as ALGO_NAMES
from clusterpick.benchmark import score_ari
from clusterpick.clusterers import run as run_algo
from clusterpick.metafeatures import extract
from clusterpick.train import MODELS_DIR, load as load_artifacts, train as train_artifacts

# Random Forest accuracy by injected noise level (Table 4.3) — used for the
# bottom "noise sensitivity" gauge.
NOISE_CURVE_RF = [
    (0.00, 0.76), (0.05, 0.54), (0.10, 0.62), (0.15, 0.78), (0.20, 0.70),
    (0.25, 0.56), (0.30, 0.54), (0.50, 0.54), (0.65, 0.28), (0.95, 0.46),
]

CLUSTER_PALETTE = [
    "#3C82F6", "#F39C12", "#60BF56", "#D556BF", "#7C5BD5",
    "#16B197", "#E15A5A", "#9CA3AF", "#4C5666", "#F5C518",
]


# ---------- Page setup ----------
st.set_page_config(page_title="ClusterPick", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """
    <style>
      .small-muted { color: #606B7B; font-size: 12px; }
      .chip { display: inline-block; padding: 3px 8px; border-radius: 999px;
              background: #EDF1FC; color: #1E4ABC; font-size: 11px; margin-right: 4px; }
      .chip-success { background: #E8F7ED; color: #18A34A; }
      .chip-alt    { background: #F5F7FA; color: #606B7B; }
      .card { background: #F5F7FA; border: 1px solid #E2E6EC; border-radius: 10px; padding: 14px; }
      .metric-num { font-size: 22px; font-weight: 700; }
      .metric-label { font-size: 11px; color: #606B7B; }
      .footer { color: #8E99A8; font-size: 11px; padding-top: 16px; }
      .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)


AUTO_TRAIN_PER_SHAPE = 20  # quick model used as a self-heal fallback


@st.cache_resource
def _load():
    """Load trained artifacts; auto-train a small fallback if none are present.

    The auto-train branch keeps the deploy working on hosts that can't run
    setup commands (e.g. Streamlit Community Cloud) at the cost of a ~1 min
    cold start on the first session. For a thesis-canonical model, run
    `python train_meta_model.py --per-shape 100` and commit `models/`.
    """
    try:
        return load_artifacts(MODELS_DIR)
    except FileNotFoundError:
        with st.spinner(
            f"No trained model found — training a quick fallback ({AUTO_TRAIN_PER_SHAPE} "
            f"datasets per shape, ~1 min). For better accuracy, run "
            f"`python train_meta_model.py --per-shape 100` and commit `models/`."
        ):
            train_artifacts(per_shape=AUTO_TRAIN_PER_SHAPE, models_dir=MODELS_DIR)
        return load_artifacts(MODELS_DIR)


def _detect_shape_family(meta_row: dict) -> str:
    """Light-touch heuristic from distance-based meta-features."""
    skew = meta_row.get("dist_skew", 0.0) or 0.0
    kurt = meta_row.get("dist_kurt", 0.0) or 0.0
    if skew < -0.3 and kurt > 0:
        return "Concentric / Crescent"
    if skew > 0.4:
        return "Varied variance"
    if abs(skew) < 0.2 and abs(kurt) < 0.3:
        return "Spherical (blobs)"
    return "Anisotropic / mixed"


def _noise_band(meta_row: dict) -> tuple[str, str]:
    dstd = meta_row.get("dist_std", 0.0) or 0.0
    if dstd < 0.15:
        return "Low noise", "chip-success"
    if dstd < 0.22:
        return "Moderate noise", "chip-alt"
    return "High noise", "chip-alt"


def _read_csv(uploaded) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    df = pd.read_csv(uploaded)
    cols = [str(c) for c in df.columns]
    # Coerce non-numeric columns away.
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        raise ValueError("CSV needs at least two numeric columns.")
    return numeric.values, None, list(numeric.columns)


def _run_all(X: np.ndarray, hint: dict, y_true: np.ndarray | None) -> dict[str, dict]:
    out = {}
    for name in ALGO_NAMES:
        try:
            labels = run_algo(name, X, hint)
        except Exception as exc:  # noqa: BLE001
            out[name] = {"labels": None, "error": str(exc)}
            continue
        valid = labels != -1
        n_clusters = int(len(np.unique(labels[valid]))) if valid.any() else 0
        ari = score_ari(y_true, labels) if y_true is not None else None
        sil = None
        if valid.sum() > n_clusters and n_clusters >= 2:
            try:
                sil = float(silhouette_score(X[valid], labels[valid]))
            except Exception:  # noqa: BLE001
                sil = None
        out[name] = {
            "labels": labels,
            "n_clusters": n_clusters,
            "ari": ari,
            "silhouette": sil,
        }
    return out


def _scatter(ax, X2: np.ndarray, labels: np.ndarray, title: str):
    uniq = sorted(set(labels.tolist()))
    for i, lab in enumerate(uniq):
        mask = labels == lab
        color = "#B0B7C3" if lab == -1 else CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)]
        ax.scatter(X2[mask, 0], X2[mask, 1], s=14, color=color,
                   label=f"Noise ({mask.sum()})" if lab == -1 else f"Cluster {lab} ({mask.sum()})",
                   alpha=0.85, edgecolors="none")
    ax.set_xlabel("PC1", color="#606B7B"); ax.set_ylabel("PC2", color="#606B7B")
    ax.set_title(title, fontsize=11, color="#151B26")
    ax.tick_params(colors="#8E99A8")
    for spine in ax.spines.values():
        spine.set_color("#E2E6EC")
    ax.set_facecolor("#F5F7FA")
    ax.legend(fontsize=8, frameon=False, loc="lower right")


# ---------- Header ----------
hdr_l, hdr_r = st.columns([3, 2])
with hdr_l:
    st.markdown("### ClusterPick")
    st.markdown("<span class='small-muted'>Meta-learning clustering algorithm selector</span>",
                unsafe_allow_html=True)
with hdr_r:
    classifiers, metadata, benchmark_df = _load()
    st.markdown(
        f"<div style='text-align:right'>"
        f"<span class='chip'>Trained on {len(benchmark_df)} synthetic datasets</span>"
        f"<span class='chip chip-alt'>{len(metadata['feature_names'])} meta-features</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


st.markdown("---")

left, mid, right = st.columns([1.0, 1.3, 1.5])

# ============================================================
# LEFT COLUMN — input
# ============================================================
with left:
    st.markdown("##### 1 · Upload dataset")
    uploaded = st.file_uploader("CSV with at least two numeric columns",
                                type=["csv"], label_visibility="collapsed")
    use_demo = st.checkbox("Use built-in demo dataset", value=uploaded is None)
    has_ground_truth = st.checkbox("Last column is ground-truth label (enables ARI)", value=False)

    st.markdown("##### 2 · Dataset settings")
    standardize = st.checkbox("Standardize features (zero mean, unit variance)", value=True)
    k_hint = st.number_input("Expected number of clusters (k) — leave 0 to auto-detect",
                             min_value=0, max_value=20, value=0, step=1)
    min_cluster_size = st.number_input("HDBSCAN min_cluster_size", min_value=2, max_value=200, value=15)

    st.markdown("##### 3 · Meta-learner")
    test_report = metadata["test_report"]
    model_choice = st.radio(
        "Pick the classifier that drives the recommendation",
        options=["RandomForest", "GradientBoosting", "SVM", "KNN"],
        format_func=lambda n: {
            "RandomForest": f"Random Forest  ·  acc {test_report['RandomForest']['accuracy']:.2f}",
            "GradientBoosting": f"Gradient Boosting  ·  acc {test_report['GradientBoosting']['accuracy']:.2f}",
            "SVM": f"SVM  ·  acc {test_report['SVM']['accuracy']:.2f}",
            "KNN": f"KNN  ·  acc {test_report['KNN']['accuracy']:.2f}",
        }[n],
        index=0,
    )
    run = st.button("Run prediction →", type="primary", width="stretch")

# ============================================================
# Resolve the input data
# ============================================================
X = None
y_true = None
if uploaded is not None and not use_demo:
    try:
        X, y_true, _ = _read_csv(uploaded)
        if has_ground_truth and X.shape[1] >= 2:
            y_true = X[:, -1].astype(int)
            X = X[:, :-1]
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read CSV: {exc}")
        st.stop()
elif use_demo:
    from clusterpick.generate import generate_one
    X, y_true, _ = generate_one("blobs", index=7)

if X is None:
    st.info("Upload a CSV or tick the demo checkbox to get started.")
    st.stop()

if standardize:
    X = StandardScaler().fit_transform(X)

# Extract meta-features once.
with st.spinner("Extracting meta-features…"):
    meta_row = extract(X)

feat_series = pd.Series(meta_row).reindex(metadata["feature_names"])
feat_series = feat_series.fillna(feat_series.mean(skipna=True)).fillna(0.0)

clf = classifiers[model_choice]
proba = clf.predict_proba(feat_series.values.reshape(1, -1))[0]
class_order = list(clf.classes_)
confidence = dict(zip(class_order, proba))
predicted = class_order[int(np.argmax(proba))]

# Resolve clustering hint.
hint = {"min_cluster_size": int(min_cluster_size)}
if k_hint and k_hint > 0:
    hint["n_clusters"] = int(k_hint)
else:
    # Use the rank-1 algorithm's most likely k from the median of training-set k
    # for that label (computed lazily from specs.csv if present).
    specs_path = MODELS_DIR / "specs.csv"
    if specs_path.exists():
        specs = pd.read_csv(specs_path, index_col=0)
        merged = specs.join(benchmark_df[["best_algorithm"]])
        med = merged[merged["best_algorithm"] == predicted]["n_clusters"].median()
        if not np.isnan(med):
            hint["n_clusters"] = int(round(med))

# Run all five algorithms on the uploaded data.
with st.spinner("Running 5 clustering algorithms…"):
    results = _run_all(X, hint, y_true)

# ============================================================
# MIDDLE COLUMN — meta-features & ranked recommendations
# ============================================================
with mid:
    shape_guess = _detect_shape_family(meta_row)
    noise_label, noise_chip = _noise_band(meta_row)
    n_clusters_guess = hint.get("n_clusters", "?")
    st.markdown("##### Detected geometry")
    st.markdown(
        f"<span class='chip'>{shape_guess}</span>"
        f"<span class='chip {noise_chip}'>{noise_label}</span>"
        f"<span class='chip chip-alt'>Likely k ≈ {n_clusters_guess}</span>",
        unsafe_allow_html=True,
    )
    st.markdown(" ")

    st.markdown("##### Top meta-features driving this prediction")
    st.markdown("<span class='small-muted'>Random Forest MDI (Gini importance)</span>",
                unsafe_allow_html=True)
    importance = pd.DataFrame(metadata["feature_importance_rf"])
    top_n = importance.head(8).copy()
    max_imp = float(top_n["importance"].max()) or 1.0
    for _, row in top_n.iterrows():
        name = row["name"]
        imp = row["importance"]
        val = meta_row.get(name, float("nan"))
        st.markdown(
            f"<div style='margin-bottom:6px'>"
            f"<div style='display:flex;justify-content:space-between;font-size:12px'>"
            f"<span><code>{name}</code></span>"
            f"<span class='small-muted'>{val:.3f} · {imp/max_imp*100:.0f}%</span>"
            f"</div>"
            f"<div style='height:6px;background:#EDF1FC;border-radius:3px;'>"
            f"<div style='width:{imp/max_imp*100:.0f}%;height:6px;background:#2663EB;border-radius:3px;'></div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("##### Ranked algorithm recommendations")
    rank_rows = []
    for name in class_order:
        info = results.get(name, {})
        rank_rows.append({
            "Algorithm": name,
            "ARI": info.get("ari") if info.get("ari") is not None else float("nan"),
            "Silhouette": info.get("silhouette"),
            "Confidence": confidence[name],
        })
    rank_df = pd.DataFrame(rank_rows).sort_values("Confidence", ascending=False).reset_index(drop=True)
    rank_df.index = rank_df.index + 1
    st.dataframe(
        rank_df.style
            .format({"ARI": "{:.2f}", "Silhouette": "{:.2f}", "Confidence": "{:.0%}"}, na_rep="—")
            .bar(subset=["Confidence"], color="#2663EB", vmin=0, vmax=1)
            .bar(subset=["ARI"], color="#18A34A", vmin=0, vmax=1),
        width="stretch",
        height=240,
    )

    # Baseline strip
    ari_top = results.get(predicted, {}).get("ari")
    avg_ari = np.nanmean([results[a].get("ari") for a in ALGO_NAMES
                          if results[a].get("ari") is not None])
    baseline_l, baseline_r = st.columns([1, 1])
    with baseline_l:
        st.markdown("<div class='card'><span class='small-muted'>Meta-learner pick</span>"
                    f"<div class='metric-num' style='color:#18A34A'>"
                    f"{predicted} · ARI {ari_top:.2f}"
                    "</div></div>" if ari_top is not None else
                    "<div class='card'><span class='small-muted'>Meta-learner pick</span>"
                    f"<div class='metric-num'>{predicted}</div></div>",
                    unsafe_allow_html=True)
    with baseline_r:
        st.markdown(
            "<div class='card'><span class='small-muted'>Avg-across-algos baseline</span>"
            f"<div class='metric-num' style='color:#606B7B'>"
            f"ARI {avg_ari:.2f}</div></div>" if not np.isnan(avg_ari) else
            "<div class='card'><span class='small-muted'>Baseline</span>"
            "<div class='metric-num'>—</div></div>",
            unsafe_allow_html=True,
        )

# ============================================================
# RIGHT COLUMN — cluster diagram + metrics + noise gauge
# ============================================================
with right:
    st.markdown("##### Cluster diagram")
    st.markdown("<span class='small-muted'>2D PCA projection · colored by predicted cluster</span>",
                unsafe_allow_html=True)
    tabs = st.tabs(list(ALGO_NAMES))
    if X.shape[1] > 2:
        X2 = PCA(n_components=2, random_state=42).fit_transform(X)
    else:
        X2 = X
    for tab, name in zip(tabs, ALGO_NAMES):
        with tab:
            info = results.get(name, {})
            if info.get("labels") is None:
                st.warning(info.get("error", "Algorithm failed."))
                continue
            fig, ax = plt.subplots(figsize=(6, 4))
            _scatter(ax, X2, info["labels"], title=name)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")

            # Download labelled CSV
            out_df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
            out_df["cluster"] = info["labels"]
            buf = io.StringIO()
            out_df.to_csv(buf, index=False)
            st.download_button(
                "↓ Download labelled CSV",
                buf.getvalue(),
                file_name=f"clusterpick_{name}.csv",
                mime="text/csv",
                width="stretch",
            )

    # Per-cluster metrics for the top-1 algorithm
    top_info = results.get(predicted, {})
    labels = top_info.get("labels")
    valid = labels != -1 if labels is not None else None
    cols = st.columns(4)
    with cols[0]:
        v = top_info.get("ari")
        st.markdown(f"<div class='card'><div class='metric-label'>ARI</div>"
                    f"<div class='metric-num'>{v:.2f}" if v is not None else
                    "<div class='card'><div class='metric-label'>ARI</div><div class='metric-num'>—",
                    unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>vs. ground truth</div></div>", unsafe_allow_html=True)
    with cols[1]:
        v = top_info.get("silhouette")
        st.markdown("<div class='card'><div class='metric-label'>Silhouette</div>"
                    f"<div class='metric-num'>{v:.2f}</div>" if v is not None else
                    "<div class='card'><div class='metric-label'>Silhouette</div><div class='metric-num'>—</div>",
                    unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>higher = better</div></div>", unsafe_allow_html=True)
    with cols[2]:
        db = None
        if labels is not None and valid is not None and valid.sum() > 2 and len(np.unique(labels[valid])) >= 2:
            try:
                db = float(davies_bouldin_score(X[valid], labels[valid]))
            except Exception:  # noqa: BLE001
                db = None
        st.markdown("<div class='card'><div class='metric-label'>Davies–Bouldin</div>"
                    f"<div class='metric-num'>{db:.2f}</div>" if db is not None else
                    "<div class='card'><div class='metric-label'>Davies–Bouldin</div><div class='metric-num'>—</div>",
                    unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>lower = better</div></div>", unsafe_allow_html=True)
    with cols[3]:
        n = top_info.get("n_clusters", 0)
        st.markdown(f"<div class='card'><div class='metric-label'>Clusters</div>"
                    f"<div class='metric-num'>{n}</div>"
                    f"<div class='metric-label'>k inferred</div></div>",
                    unsafe_allow_html=True)

    # Noise sensitivity gauge (from §4.3, Random Forest row)
    st.markdown("##### Noise sensitivity")
    st.markdown("<span class='small-muted'>Random Forest accuracy vs. injected Gaussian noise "
                "(Table 4.3)</span>", unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(6, 1.7))
    xs, ys = zip(*NOISE_CURVE_RF)
    ax.plot(xs, ys, marker="o", color="#2663EB", linewidth=2, markersize=5)
    est_noise = meta_row.get("dist_std", 0.05) or 0.05
    est_noise = float(np.clip(est_noise * 0.6, 0.0, 0.95))
    ax.axvline(est_noise, color="#18A34A", linewidth=2, alpha=0.7)
    ax.set_ylim(0, 1); ax.set_xlim(0, 1)
    ax.set_ylabel("Accuracy", fontsize=9, color="#606B7B")
    ax.set_xlabel("σ (Gaussian noise)", fontsize=9, color="#606B7B")
    ax.tick_params(colors="#8E99A8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#E2E6EC")
    ax.set_facecolor("white")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")

# ---------- Footer ----------
st.markdown(
    "<div class='footer'>"
    "ClusterPick · pipeline: scikit-learn + PyMFE · "
    f"{len(benchmark_df)} training datasets · {len(metadata['feature_names'])} meta-features · "
    f"{len(ALGO_NAMES)} candidate algorithms"
    "</div>",
    unsafe_allow_html=True,
)
