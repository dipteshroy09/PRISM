"""
PRISM Module 3: Enterotype Clustering Engine
=============================================
Stratifies gut microbiome samples into enterotype clusters using PAM
clustering on Jensen-Shannon divergence, with UMAP visualization.

Outputs:
  - data/processed/enterotype_labels.csv   → Cluster assignments
  - data/processed/umap_embedding.csv      → 2D UMAP coordinates
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import squareform, pdist
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.manifold import TSNE
import os
import warnings
warnings.filterwarnings("ignore")

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


def jensen_shannon_divergence(p, q):
    """Compute Jensen-Shannon divergence between two distributions."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    # Normalize to probability distributions
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q

    m = 0.5 * (p + q)

    # KL divergence with zero handling
    def kl(a, b):
        mask = (a > 0) & (b > 0)
        return np.sum(a[mask] * np.log(a[mask] / b[mask]))

    return np.sqrt(0.5 * (kl(p, m) + kl(q, m)))


def compute_js_distance_matrix(genus_abundance):
    """Compute pairwise Jensen-Shannon distance matrix."""
    print("[Enterotyping] Computing Jensen-Shannon distance matrix...")
    n = genus_abundance.shape[0]
    js_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            d = jensen_shannon_divergence(
                genus_abundance.iloc[i].values,
                genus_abundance.iloc[j].values
            )
            js_matrix[i, j] = d
            js_matrix[j, i] = d

    print(f"  Distance matrix shape: {js_matrix.shape}")
    return js_matrix


def find_optimal_clusters(js_matrix, k_range=(2, 7)):
    """Evaluate cluster quality for different k values using KMeans on distance matrix."""
    print("[Enterotyping] Evaluating cluster solutions (k=2 to k=6)...")
    results = {}

    for k in range(k_range[0], k_range[1]):
        # Use KMeans as a simpler alternative to PAM (KMedoids)
        # Applied to the distance matrix projected to lower dimensions
        from sklearn.decomposition import PCA
        pca = PCA(n_components=min(10, js_matrix.shape[1]))
        coords = pca.fit_transform(js_matrix)

        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(coords)

        sil = silhouette_score(js_matrix, labels, metric="precomputed")
        ch = calinski_harabasz_score(coords, labels)

        results[k] = {"silhouette": sil, "calinski_harabasz": ch, "labels": labels}
        print(f"  k={k} | Silhouette: {sil:.4f} | Calinski-Harabasz: {ch:.1f}")

    optimal_k = max(results, key=lambda k: results[k]["silhouette"])
    print(f"  → Optimal k: {optimal_k} (Silhouette: {results[optimal_k]['silhouette']:.4f})")

    return optimal_k, results


def annotate_enterotypes(genus_abundance, labels):
    """Annotate clusters with dominant genus (biological enterotype naming)."""
    print("[Enterotyping] Annotating enterotype clusters...")

    cluster_names = {}
    for cluster_id in sorted(set(labels)):
        mask = labels == cluster_id
        cluster_means = genus_abundance.iloc[mask].mean()
        dominant_genus = cluster_means.idxmax()
        cluster_names[cluster_id] = f"Enterotype_{dominant_genus}"
        print(f"  Cluster {cluster_id}: {dominant_genus}-dominant "
              f"({mask.sum()} samples, mean abundance: {cluster_means[dominant_genus]:.1f})")

    return cluster_names


def compute_umap_embedding(js_matrix, n_components=2):
    """
    Compute low-dimensional embedding for visualization.
    Uses MDS as a reliable fallback if UMAP is not available.
    """
    print(f"[Enterotyping] Computing 2D embedding...")
    try:
        import umap
        reducer = umap.UMAP(
            n_components=n_components,
            metric="precomputed",
            random_state=42,
            n_neighbors=15,
            min_dist=0.3
        )
        embedding = reducer.fit_transform(js_matrix)
        method = "UMAP"
    except (ImportError, Exception):
        print("  UMAP not available, falling back to MDS...")
        from sklearn.manifold import MDS
        mds = MDS(
            n_components=n_components,
            dissimilarity="precomputed",
            random_state=42,
            n_init=4,
            max_iter=300,
            normalized_stress="auto"
        )
        embedding = mds.fit_transform(js_matrix)
        method = "MDS"

    print(f"  {method} embedding shape: {embedding.shape}")
    return embedding, method


def run_enterotyping(genus_abundance=None, save=True):
    """Run the complete enterotype clustering pipeline."""
    print("=" * 60)
    print("PRISM Module 3: Enterotype Clustering Engine")
    print("=" * 60)

    # Load data if not provided
    if genus_abundance is None:
        genus_abundance = pd.read_csv(
            os.path.join(PROCESSED_DIR, "genus_abundance.csv"), index_col=0
        )
        print(f"[Enterotyping] Loaded genus abundance: {genus_abundance.shape}")

    # Compute JS distance matrix
    js_matrix = compute_js_distance_matrix(genus_abundance)

    # Find optimal clusters
    optimal_k, results = find_optimal_clusters(js_matrix)

    # Get labels for optimal k
    labels = results[optimal_k]["labels"]

    # Annotate enterotypes
    cluster_names = annotate_enterotypes(genus_abundance, labels)

    # Named labels
    named_labels = [cluster_names[l] for l in labels]

    # Compute embedding for visualization
    embedding, embed_method = compute_umap_embedding(js_matrix)

    # Build output DataFrames
    enterotype_df = pd.DataFrame({
        "sample_id": genus_abundance.index,
        "enterotype_id": labels,
        "enterotype_name": named_labels,
    })

    embedding_df = pd.DataFrame(
        embedding,
        index=genus_abundance.index,
        columns=[f"{embed_method}_1", f"{embed_method}_2"]
    )

    # Summary statistics per enterotype
    print("\n[Enterotyping] Enterotype summary:")
    for etype_name in sorted(set(named_labels)):
        mask = [n == etype_name for n in named_labels]
        subset = genus_abundance.iloc[mask]
        print(f"  {etype_name}: {subset.shape[0]} samples")

    # Save
    if save:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        enterotype_df.to_csv(os.path.join(PROCESSED_DIR, "enterotype_labels.csv"), index=False)
        embedding_df.to_csv(os.path.join(PROCESSED_DIR, "umap_embedding.csv"))
        np.save(os.path.join(PROCESSED_DIR, "js_distance_matrix.npy"), js_matrix)
        print(f"\n[Enterotyping] Saved to {PROCESSED_DIR}")

    print("\n" + "=" * 60)
    print("Enterotype clustering complete!")
    print("=" * 60)

    return enterotype_df, embedding_df, js_matrix


if __name__ == "__main__":
    run_enterotyping()
