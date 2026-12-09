"""
Phase 2 Unsupervised Filter Discovery (Euclidean K-Means, 51 Discovery Datasets).

Loads the 6,528 valid conv1 filters (L=8) extracted from the 51 discovery
datasets defined in results/dataset_split.json, applies per-filter z-score
normalization, clusters them with Euclidean K-Means (K=22, seed=42), and
reports geometric cohesion metrics (Euclidean Silhouette, mean intra-cluster
distance, and mean Pearson correlation with cluster centroids).
"""

import os
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def main():
    raw_path = "results/extracted_filters_51_raw.npy"
    split_path = "results/dataset_split.json"

    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"{raw_path} not found. Train base FCNs on the 51 discovery datasets "
            "and run src/extract.py first."
        )

    if os.path.exists(split_path):
        with open(split_path, "r", encoding="utf-8") as f:
            split = json.load(f)
        print(
            f"Deterministic split loaded: {len(split['discovery_51'])} discovery "
            f"/ {len(split['holdout_77'])} unseen holdout datasets."
        )

    X_raw = np.load(raw_path)
    valid_mask = ~np.isnan(X_raw).any(axis=1)
    X_valid = X_raw[valid_mask]

    # Per-filter z-score normalization (preserves phase alignment under L2)
    X_norm = (X_valid - X_valid.mean(axis=1, keepdims=True)) / (
        X_valid.std(axis=1, keepdims=True) + 1e-8
    )

    km = KMeans(n_clusters=22, random_state=42, n_init=20)
    labels = km.fit_predict(X_norm)
    centroids = km.cluster_centers_  # shape: (22, 8)

    sil = silhouette_score(X_norm, labels, metric="euclidean")
    dists = np.linalg.norm(X_norm - centroids[labels], axis=1)

    c_norm = (centroids - centroids.mean(axis=1, keepdims=True)) / (
        centroids.std(axis=1, keepdims=True) + 1e-8
    )
    corrs = np.sum(X_norm * c_norm[labels], axis=1) / X_norm.shape[1]

    print(f"Valid filters clustered : {len(X_norm)}")
    print(f"Euclidean Silhouette    : {sil:.4f}")
    print(f"Mean intra-cluster L2   : {dists.mean():.4f}")
    print(f"Mean Pearson corr.      : {corrs.mean():.4f}")

    os.makedirs("results", exist_ok=True)
    np.save("results/canonical_22_filters.npy", centroids[:, :, np.newaxis])
    print("Saved results/canonical_22_filters.npy with shape", centroids[:, :, np.newaxis].shape)


if __name__ == "__main__":
    main()
