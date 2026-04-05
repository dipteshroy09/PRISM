"""
PRISM Module 2: Diversity Analytics Engine
===========================================
Computes alpha diversity (Shannon, Chao1), beta diversity (Bray-Curtis, PCoA),
and key biomarker ratios (F/B ratio, P/B ratio).

Outputs:
  - data/processed/diversity_features.csv  → Per-sample diversity metrics
  - data/processed/bray_curtis_matrix.csv  → Beta diversity distance matrix
"""

import pandas as pd
import numpy as np
from scipy.stats import entropy
from scipy.spatial.distance import braycurtis, squareform, pdist
from sklearn.decomposition import PCA
import os

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

# ─────────────────────────────────────────────
# Phylum mapping for biomarker ratios
# ─────────────────────────────────────────────
FIRMICUTES_GENERA = [
    "Faecalibacterium", "Ruminococcus", "Clostridium", "Eubacterium",
    "Roseburia", "Coprococcus", "Dorea", "Blautia", "Anaerostipes",
    "Lactobacillus", "Enterococcus", "Staphylococcus", "Streptococcus",
    "Veillonella", "Gemella", "Finegoldia", "Megasphaera", "Dialister",
    "Selenomonas", "Anaerococcus", "Peptoniphilus", "Weissella",
]

BACTEROIDETES_GENERA = [
    "Bacteroides", "Prevotella", "Parabacteroides", "Porphyromonas",
    "Capnocytophaga",
]


def compute_shannon(row):
    """Compute Shannon diversity index for a single sample."""
    row = row[row > 0]
    if row.sum() == 0:
        return 0.0
    proportions = row / row.sum()
    return entropy(proportions, base=np.e)


def compute_chao1(row):
    """Compute Chao1 richness estimator."""
    row = row[row > 0]
    s_obs = len(row)
    f1 = (row == 1).sum()  # singletons
    f2 = (row == 2).sum()  # doubletons
    if f2 == 0:
        chao1 = s_obs + (f1 * (f1 - 1)) / 2 if f1 > 0 else s_obs
    else:
        chao1 = s_obs + (f1 ** 2) / (2 * f2)
    return chao1


def compute_observed_species(row):
    """Count of non-zero genera in a sample."""
    return (row > 0).sum()


def compute_fb_ratio(row, genus_cols):
    """Compute Firmicutes-to-Bacteroidetes ratio."""
    firm_cols = [c for c in genus_cols if c in FIRMICUTES_GENERA]
    bact_cols = [c for c in genus_cols if c in BACTEROIDETES_GENERA]
    f_sum = row[firm_cols].sum() if firm_cols else 0
    b_sum = row[bact_cols].sum() if bact_cols else 0
    if b_sum == 0:
        return np.nan
    return f_sum / b_sum


def compute_pb_ratio(row, genus_cols):
    """Compute Prevotella-to-Bacteroides ratio."""
    p_val = row["Prevotella"] if "Prevotella" in genus_cols else 0
    b_val = row["Bacteroides"] if "Bacteroides" in genus_cols else 0
    if b_val == 0:
        return np.nan
    return p_val / b_val


def compute_bray_curtis_pcoa(genus_abundance, n_components=3):
    """
    Compute Bray-Curtis dissimilarity matrix and PCoA embedding.
    Uses classical MDS (PCoA) on the distance matrix.
    """
    print("[Diversity] Computing Bray-Curtis dissimilarity matrix...")
    n = genus_abundance.shape[0]

    # Compute pairwise Bray-Curtis distances
    bc_distances = pdist(genus_abundance.values, metric="braycurtis")
    bc_matrix = squareform(bc_distances)

    # Handle NaN values (from zero samples)
    bc_matrix = np.nan_to_num(bc_matrix, nan=1.0)

    print(f"  Distance matrix: {bc_matrix.shape}")

    # PCoA via classical MDS
    print(f"[Diversity] Computing PCoA ({n_components} components)...")

    # Center the distance matrix
    n = bc_matrix.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ (bc_matrix ** 2) @ H

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(B)

    # Sort by descending eigenvalue
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Take top components
    pos_mask = eigenvalues[:n_components] > 0
    coords = eigenvectors[:, :n_components] * np.sqrt(np.abs(eigenvalues[:n_components]))

    # Compute variance explained
    total_var = np.sum(np.abs(eigenvalues[eigenvalues > 0]))
    var_explained = np.sum(np.abs(eigenvalues[:n_components])) / total_var * 100

    print(f"  Variance explained by {n_components} PCoA axes: {var_explained:.1f}%")

    pcoa_df = pd.DataFrame(
        coords,
        index=genus_abundance.index,
        columns=[f"PCoA{i+1}" for i in range(n_components)]
    )

    return bc_matrix, pcoa_df, var_explained


def run_diversity(genus_abundance=None, save=True):
    """Run the complete diversity analytics pipeline."""
    print("=" * 60)
    print("PRISM Module 2: Diversity Analytics Engine")
    print("=" * 60)

    # Load data if not provided
    if genus_abundance is None:
        genus_abundance = pd.read_csv(
            os.path.join(PROCESSED_DIR, "genus_abundance.csv"), index_col=0
        )
        print(f"[Diversity] Loaded genus abundance: {genus_abundance.shape}")

    genus_cols = genus_abundance.columns.tolist()

    # ── Alpha Diversity ──
    print("\n[Diversity] Computing alpha diversity metrics...")
    diversity_features = pd.DataFrame(index=genus_abundance.index)

    diversity_features["shannon_index"] = genus_abundance.apply(compute_shannon, axis=1)
    diversity_features["chao1"] = genus_abundance.apply(compute_chao1, axis=1)
    diversity_features["observed_species"] = genus_abundance.apply(compute_observed_species, axis=1)

    print(f"  Shannon Index — Mean: {diversity_features['shannon_index'].mean():.2f}, "
          f"Std: {diversity_features['shannon_index'].std():.2f}")
    print(f"  Chao1 — Mean: {diversity_features['chao1'].mean():.1f}")
    print(f"  Observed Species — Mean: {diversity_features['observed_species'].mean():.1f}")

    # ── Biomarker Ratios ──
    print("\n[Diversity] Computing biomarker ratios...")
    diversity_features["fb_ratio"] = genus_abundance.apply(
        lambda r: compute_fb_ratio(r, genus_cols), axis=1
    )
    diversity_features["pb_ratio"] = genus_abundance.apply(
        lambda r: compute_pb_ratio(r, genus_cols), axis=1
    )

    fb_valid = diversity_features["fb_ratio"].dropna()
    print(f"  F/B Ratio — Mean: {fb_valid.mean():.2f}, "
          f"Elevated (>3.0): {(fb_valid > 3.0).sum()} ({(fb_valid > 3.0).mean():.1%})")

    # ── Risk Labeling ──
    print("\n[Diversity] Labeling diversity risk categories...")
    shannon_25th = diversity_features["shannon_index"].quantile(0.25)
    diversity_features["diversity_risk"] = (
        diversity_features["shannon_index"] < shannon_25th
    ).astype(int)  # 1 = low diversity (risk), 0 = normal

    n_risk = diversity_features["diversity_risk"].sum()
    print(f"  Shannon 25th percentile threshold: {shannon_25th:.2f}")
    print(f"  Low-diversity (risk) samples: {n_risk} ({n_risk / len(diversity_features):.1%})")

    # ── Beta Diversity & PCoA ──
    bc_matrix, pcoa_df, var_explained = compute_bray_curtis_pcoa(genus_abundance)

    # Merge PCoA coordinates into features
    diversity_features = diversity_features.join(pcoa_df)

    # ── Save ──
    if save:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        diversity_features.to_csv(os.path.join(PROCESSED_DIR, "diversity_features.csv"))
        bc_df = pd.DataFrame(bc_matrix, index=genus_abundance.index, columns=genus_abundance.index)
        bc_df.to_csv(os.path.join(PROCESSED_DIR, "bray_curtis_matrix.csv"))
        print(f"\n[Diversity] Saved to {PROCESSED_DIR}")

    print("\n" + "=" * 60)
    print("Diversity analytics complete!")
    print("=" * 60)

    return diversity_features, bc_matrix


if __name__ == "__main__":
    run_diversity()
