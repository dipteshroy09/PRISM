"""
PRISM Module 1: Data Ingestion & Preprocessing
================================================
Loads HMP OTU abundance table and metadata, filters to gut samples,
performs genus-level taxonomic aggregation, and applies CLR transformation.

Outputs:
  - data/processed/genus_abundance.csv   → Raw genus counts
  - data/processed/genus_clr.csv         → CLR-transformed features
  - data/processed/sample_metadata.csv   → Filtered metadata
"""

import pandas as pd
import numpy as np
import os
import sys

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
OTU_FILE = os.path.join(RAW_DIR, "otu_table.tsv")
META_FILE = os.path.join(RAW_DIR, "metadata.tsv")
PSEUDOCOUNT = 0.5


def load_otu_table(filepath=OTU_FILE):
    """Load OTU abundance table from TSV."""
    print("[Preprocessing] Loading OTU table...")
    otu = pd.read_csv(filepath, sep="\t")
    otu.rename(columns={"#OTU ID": "otu_id"}, inplace=True)
    print(f"  Loaded: {otu.shape[0]} OTUs × {otu.shape[1] - 2} samples")
    return otu


def load_metadata(filepath=META_FILE):
    """Load sample metadata from TSV."""
    print("[Preprocessing] Loading metadata...")
    meta = pd.read_csv(filepath, sep="\t")
    print(f"  Loaded: {meta.shape[0]} samples with columns: {list(meta.columns)}")
    return meta


def filter_to_body_site(otu, meta, body_site="Stool"):
    """Filter OTU table to samples from a specific body site."""
    print(f"[Preprocessing] Filtering to {body_site} samples...")
    site_samples = meta[meta["HMP_BODY_SITE"] == body_site]["SRS_SAMPLE_ID"].tolist()

    # Keep only matching sample columns
    sample_cols = [c for c in otu.columns if c in site_samples]
    otu_filtered = otu[["otu_id", "Consensus Lineage"] + sample_cols].copy()
    meta_filtered = meta[meta["SRS_SAMPLE_ID"].isin(sample_cols)].copy()

    print(f"  Retained: {len(sample_cols)} samples from {body_site}")
    return otu_filtered, meta_filtered


def extract_genus(lineage):
    """Extract genus from Consensus Lineage string."""
    if pd.isna(lineage):
        return "Unknown"
    parts = str(lineage).split(";")
    for p in parts:
        p = p.strip()
        if "g__" in p:
            genus = p.replace("g__", "").strip()
            return genus if genus else "Unknown"
    return "Unknown"


def aggregate_to_genus(otu, sample_cols):
    """Aggregate OTU counts to genus level."""
    print("[Preprocessing] Aggregating to genus level...")
    otu_copy = otu.copy()
    otu_copy["genus"] = otu_copy["Consensus Lineage"].apply(extract_genus)

    genus_df = otu_copy.groupby("genus")[sample_cols].sum()
    genus_df = genus_df.T  # samples as rows, genera as columns

    # Remove Unknown if it's very sparse
    if "Unknown" in genus_df.columns:
        unknown_pct = (genus_df["Unknown"] == 0).mean()
        if unknown_pct > 0.9:
            genus_df.drop(columns=["Unknown"], inplace=True)

    print(f"  Genus features after aggregation: {genus_df.shape[1]}")
    print(f"  Sample count: {genus_df.shape[0]}")
    print(f"  Sparsity: {(genus_df == 0).sum().sum() / genus_df.size:.1%}")
    return genus_df


def clr_transform(df, pseudocount=PSEUDOCOUNT):
    """
    Apply Centered Log-Ratio (CLR) transformation.
    Handles zero-inflation via pseudocount addition.
    """
    print(f"[Preprocessing] Applying CLR transformation (pseudocount={pseudocount})...")
    df_pseudo = df + pseudocount
    log_df = np.log(df_pseudo)
    geometric_mean = log_df.mean(axis=1)
    clr = log_df.subtract(geometric_mean, axis=0)

    print(f"  CLR matrix shape: {clr.shape}")
    print(f"  Mean skewness before CLR: {df.skew(axis=1).mean():.2f}")
    print(f"  Mean skewness after CLR:  {clr.skew(axis=1).mean():.2f}")
    return clr


def run_preprocessing(body_site="Stool", save=True):
    """Run the complete preprocessing pipeline."""
    print("=" * 60)
    print("PRISM Module 1: Data Ingestion & Preprocessing")
    print("=" * 60)

    # Load data
    otu = load_otu_table()
    meta = load_metadata()

    # Filter to body site
    otu_filtered, meta_filtered = filter_to_body_site(otu, meta, body_site)

    # Get sample columns
    sample_cols = [c for c in otu_filtered.columns if c not in ["otu_id", "Consensus Lineage"]]

    # Aggregate to genus
    genus_abundance = aggregate_to_genus(otu_filtered, sample_cols)

    # CLR transform
    genus_clr = clr_transform(genus_abundance)

    # Save
    if save:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        genus_abundance.to_csv(os.path.join(PROCESSED_DIR, "genus_abundance.csv"))
        genus_clr.to_csv(os.path.join(PROCESSED_DIR, "genus_clr.csv"))
        meta_filtered.to_csv(os.path.join(PROCESSED_DIR, "sample_metadata.csv"), index=False)
        print(f"\n[Preprocessing] Saved processed data to {PROCESSED_DIR}")

    # Also run full dataset for body-site classification
    print("\n[Preprocessing] Processing full dataset for body-site classification...")
    all_sample_cols = [c for c in otu.columns if c not in ["otu_id", "Consensus Lineage"]]
    genus_all = aggregate_to_genus(otu, all_sample_cols)
    genus_all_clr = clr_transform(genus_all)

    if save:
        genus_all_clr.to_csv(os.path.join(PROCESSED_DIR, "genus_clr_all_sites.csv"))
        meta.to_csv(os.path.join(PROCESSED_DIR, "metadata_all_sites.csv"), index=False)
        print(f"  Saved full-dataset CLR matrix: {genus_all_clr.shape}")

    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print("=" * 60)

    return genus_abundance, genus_clr, meta_filtered


if __name__ == "__main__":
    run_preprocessing()
