"""ClusterPick — meta-learning clustering algorithm selector.

Pipeline mirrors the thesis (Tran, 2025):
  1. Synthetic dataset generation (5 shapes)
  2. Meta-feature extraction (PyMFE general + statistical + 4 distance-based)
  3. Clustering algorithm benchmarking (KMeans, KMedoids, DBSCAN, HDBSCAN, Agglomerative; ARI)
  4. Meta-learning classifier (RF / GB / SVM / KNN)
"""

SHAPES = ["blobs", "anisotropic", "varied_variance", "moons", "circles"]
ALGORITHMS = ["KMeans", "KMedoids", "Agglomerative", "DBSCAN", "HDBSCAN"]
RANDOM_SEED = 42
