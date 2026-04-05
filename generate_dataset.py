"""
PRISM — Synthetic HMP Dataset Generator
========================================
Generates a realistic OTU abundance dataset from project_catalog.csv organisms,
mimicking the structure of the HMP 16S rRNA V3-V5 OTU table.

Produces:
  - data/raw/otu_table.tsv       → OTU abundance matrix with Consensus Lineage
  - data/raw/metadata.tsv        → Sample metadata (body site, subject, visit)
  - data/raw/genus_summary.csv   → Summary of selected genera
"""

import pandas as pd
import numpy as np
import os
from collections import defaultdict

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. Load organism catalog & select gut-relevant genera
# ─────────────────────────────────────────────
print("=" * 60)
print("PRISM — Dataset Generator")
print("=" * 60)

catalog = pd.read_csv("project_catalog.csv")
print(f"\n[1] Loaded catalog: {len(catalog)} organisms")

# Filter to completed bacterial organisms with known body sites
valid = catalog[
    (catalog["Domain"] == "BACTERIAL") &
    (catalog["Project Status"] == "Complete") &
    (catalog["HMP Isolation Body Site"] != "unknown") &
    (catalog["Organism Name"].notna())
].copy()
print(f"    Filtered to {len(valid)} completed bacterial organisms with known body sites")

# Extract genus from organism name
def extract_genus(name):
    """Extract genus from organism name (first word)"""
    if pd.isna(name):
        return "Unknown"
    parts = str(name).strip().split()
    if len(parts) >= 1:
        genus = parts[0]
        # Skip if it's a non-standard name
        if genus[0].isupper() and genus.isalpha():
            return genus
    return "Unknown"

valid["Genus"] = valid["Organism Name"].apply(extract_genus)
valid = valid[valid["Genus"] != "Unknown"]

# Get unique genera with their body site associations
genus_sites = valid.groupby("Genus").agg({
    "HMP Isolation Body Site": lambda x: list(set(x)),
    "Organism Name": "count",
    "Gene Count": "mean"
}).reset_index()
genus_sites.columns = ["Genus", "Body Sites", "Organism Count", "Avg Gene Count"]

# ─────────────────────────────────────────────
# 2. Select 40 biologically relevant genera
# ─────────────────────────────────────────────
# Curated list of genera important for gut microbiome analysis
# (matching those discussed in the project report)
priority_genera = [
    # Core gut genera (Firmicutes)
    "Faecalibacterium", "Ruminococcus", "Clostridium", "Eubacterium",
    "Roseburia", "Coprococcus", "Dorea", "Blautia", "Anaerostipes",
    "Lactobacillus", "Enterococcus", "Staphylococcus", "Streptococcus",
    # Core gut genera (Bacteroidetes)
    "Bacteroides", "Prevotella", "Parabacteroides", "Porphyromonas",
    # Actinobacteria
    "Bifidobacterium", "Collinsella", "Actinomyces", "Corynebacterium",
    "Propionibacterium", "Rothia",
    # Proteobacteria
    "Escherichia", "Helicobacter", "Neisseria", "Campylobacter",
    "Fusobacterium", "Desulfovibrio",
    # Other important genera
    "Veillonella", "Gemella", "Bilophila", "Finegoldia",
    "Mobiluncus", "Gardnerella", "Capnocytophaga", "Selenomonas",
    "Megasphaera", "Atopobium", "Slackia", "Dialister"
]

# Match with available genera in catalog
available_genera = set(genus_sites["Genus"].values)
selected_genera = [g for g in priority_genera if g in available_genera]

# Add a few more from catalog to reach ~40
remaining = [g for g in available_genera if g not in selected_genera]
np.random.shuffle(remaining)
while len(selected_genera) < 40 and remaining:
    selected_genera.append(remaining.pop())

print(f"\n[2] Selected {len(selected_genera)} genera for OTU generation")

# ─────────────────────────────────────────────
# 3. Define phylum mappings (for F/B ratio computation)
# ─────────────────────────────────────────────
phylum_map = {
    # Firmicutes
    "Faecalibacterium": "Firmicutes", "Ruminococcus": "Firmicutes",
    "Clostridium": "Firmicutes", "Eubacterium": "Firmicutes",
    "Roseburia": "Firmicutes", "Coprococcus": "Firmicutes",
    "Dorea": "Firmicutes", "Blautia": "Firmicutes",
    "Anaerostipes": "Firmicutes", "Lactobacillus": "Firmicutes",
    "Enterococcus": "Firmicutes", "Staphylococcus": "Firmicutes",
    "Streptococcus": "Firmicutes", "Veillonella": "Firmicutes",
    "Gemella": "Firmicutes", "Finegoldia": "Firmicutes",
    "Megasphaera": "Firmicutes", "Dialister": "Firmicutes",
    "Selenomonas": "Firmicutes",
    # Bacteroidetes
    "Bacteroides": "Bacteroidetes", "Prevotella": "Bacteroidetes",
    "Parabacteroides": "Bacteroidetes", "Porphyromonas": "Bacteroidetes",
    "Capnocytophaga": "Bacteroidetes",
    # Actinobacteria
    "Bifidobacterium": "Actinobacteria", "Collinsella": "Actinobacteria",
    "Actinomyces": "Actinobacteria", "Corynebacterium": "Actinobacteria",
    "Propionibacterium": "Actinobacteria", "Rothia": "Actinobacteria",
    "Atopobium": "Actinobacteria", "Slackia": "Actinobacteria",
    # Proteobacteria
    "Escherichia": "Proteobacteria", "Helicobacter": "Proteobacteria",
    "Neisseria": "Proteobacteria", "Campylobacter": "Proteobacteria",
    "Desulfovibrio": "Proteobacteria", "Bilophila": "Proteobacteria",
    # Fusobacteria
    "Fusobacterium": "Fusobacteria",
    # Other
    "Mobiluncus": "Actinobacteria", "Gardnerella": "Actinobacteria",
}

# ─────────────────────────────────────────────
# 4. Define body-site specific abundance profiles
# ─────────────────────────────────────────────
body_sites = [
    "Stool",                    # ~800 samples (primary focus)
    "Buccal_mucosa",            # oral
    "Supragingival_plaque",     # oral
    "Tongue_dorsum",            # oral
    "Anterior_nares",           # airways
    "Posterior_fornix",         # urogenital
]

# Define mean abundance profiles per body site (log-scale parameters)
# This creates realistic site-specific microbial signatures
site_profiles = {
    "Stool": {
        "Bacteroides": (8.0, 2.0), "Faecalibacterium": (6.5, 1.8),
        "Ruminococcus": (5.5, 1.5), "Prevotella": (4.0, 3.0),  # high variance = enterotype effect
        "Blautia": (5.0, 1.5), "Roseburia": (4.5, 1.5),
        "Coprococcus": (4.0, 1.2), "Dorea": (3.5, 1.0),
        "Eubacterium": (4.0, 1.5), "Clostridium": (3.5, 1.5),
        "Bifidobacterium": (3.0, 2.0), "Collinsella": (2.5, 1.0),
        "Parabacteroides": (3.5, 1.2), "Escherichia": (2.0, 1.5),
        "Bilophila": (2.0, 1.0), "Desulfovibrio": (1.5, 0.8),
        "Lactobacillus": (1.5, 1.5), "Anaerostipes": (3.0, 1.0),
    },
    "Buccal_mucosa": {
        "Streptococcus": (8.0, 1.5), "Veillonella": (6.0, 1.5),
        "Prevotella": (5.5, 1.5), "Gemella": (5.0, 1.2),
        "Rothia": (4.5, 1.5), "Actinomyces": (4.0, 1.2),
        "Neisseria": (4.5, 1.5), "Capnocytophaga": (3.5, 1.0),
        "Fusobacterium": (3.5, 1.2), "Porphyromonas": (3.0, 1.0),
    },
    "Supragingival_plaque": {
        "Streptococcus": (7.0, 1.5), "Actinomyces": (7.0, 1.5),
        "Corynebacterium": (5.0, 1.5), "Rothia": (5.5, 1.5),
        "Capnocytophaga": (4.0, 1.2), "Fusobacterium": (4.5, 1.5),
        "Veillonella": (4.0, 1.0), "Neisseria": (3.5, 1.2),
        "Prevotella": (3.5, 1.5), "Selenomonas": (3.0, 1.0),
    },
    "Tongue_dorsum": {
        "Streptococcus": (7.5, 1.5), "Veillonella": (6.5, 1.2),
        "Prevotella": (5.0, 1.5), "Neisseria": (5.0, 1.5),
        "Rothia": (4.5, 1.2), "Fusobacterium": (4.0, 1.2),
        "Actinomyces": (3.5, 1.0), "Gemella": (3.0, 1.0),
        "Dialister": (2.5, 1.0), "Campylobacter": (2.0, 0.8),
    },
    "Anterior_nares": {
        "Corynebacterium": (8.0, 1.5), "Staphylococcus": (7.0, 2.0),
        "Propionibacterium": (6.0, 1.5), "Streptococcus": (3.0, 1.5),
        "Finegoldia": (3.0, 1.2), "Enterococcus": (2.0, 1.0),
        "Actinomyces": (2.0, 1.0), "Rothia": (2.0, 1.0),
    },
    "Posterior_fornix": {
        "Lactobacillus": (9.0, 2.0), "Gardnerella": (5.0, 3.0),
        "Prevotella": (3.5, 2.5), "Atopobium": (3.0, 2.0),
        "Mobiluncus": (2.0, 2.0), "Streptococcus": (2.5, 1.5),
        "Megasphaera": (2.0, 2.0), "Staphylococcus": (1.5, 1.0),
        "Finegoldia": (2.0, 1.5), "Enterococcus": (1.5, 1.0),
    },
}

# ─────────────────────────────────────────────
# 5. Generate samples
# ─────────────────────────────────────────────
n_samples_per_site = {
    "Stool": 847,               # matches report: 847 gut samples
    "Buccal_mucosa": 350,
    "Supragingival_plaque": 300,
    "Tongue_dorsum": 350,
    "Anterior_nares": 300,
    "Posterior_fornix": 250,
}

total_samples = sum(n_samples_per_site.values())
print(f"\n[3] Generating {total_samples} samples across {len(body_sites)} body sites:")
for site, n in n_samples_per_site.items():
    print(f"    {site}: {n} samples")

# Generate OTU IDs (multiple OTUs per genus to simulate real data)
otus_per_genus = 5  # average OTUs per genus
otu_records = []
otu_id = 1

for genus in selected_genera:
    n_otus = np.random.randint(3, 8)  # 3-7 OTUs per genus
    phylum = phylum_map.get(genus, "Firmicutes")
    for j in range(n_otus):
        lineage = f"k__Bacteria; p__{phylum}; c__; o__; f__; g__{genus}; s__"
        otu_records.append({
            "otu_id": f"OTU_{otu_id:05d}",
            "genus": genus,
            "phylum": phylum,
            "consensus_lineage": lineage
        })
        otu_id += 1

n_otus_total = len(otu_records)
print(f"\n[4] Created {n_otus_total} OTUs across {len(selected_genera)} genera")

# Generate abundance matrix
sample_ids = []
sample_metadata = []
abundance_matrix = np.zeros((total_samples, n_otus_total), dtype=np.float64)

sample_idx = 0
subject_id = 1

for site, n_samples in n_samples_per_site.items():
    profile = site_profiles.get(site, {})
    n_subjects = n_samples // 2  # ~2 visits per subject
    
    for i in range(n_samples):
        sid = f"SRS{700000 + sample_idx:06d}"
        subj = f"SUBJ_{subject_id + i // 2:04d}"
        visit = (i % 2) + 1
        
        sample_ids.append(sid)
        sample_metadata.append({
            "SRS_SAMPLE_ID": sid,
            "HMP_BODY_SITE": site,
            "HMP_BODY_SUBSITE": site,
            "SUBJECT_ID": subj,
            "VISITNO": visit,
        })
        
        # Generate abundance for each OTU
        for otu_idx, otu in enumerate(otu_records):
            genus = otu["genus"]
            if genus in profile:
                mu, sigma = profile[genus]
                # Log-normal distribution (realistic for microbiome data)
                raw = np.random.lognormal(mu, sigma)
                # Add inter-OTU variation within genus
                raw *= np.random.uniform(0.1, 1.0)
            else:
                # Background noise for non-dominant genera
                raw = np.random.lognormal(0.5, 1.5) * np.random.choice([0, 0, 0, 1], p=[0.6, 0.15, 0.15, 0.1])
            
            abundance_matrix[sample_idx, otu_idx] = max(0, int(raw))
        
        sample_idx += 1
    
    subject_id += n_subjects + 1

print(f"    Generated abundance matrix: {abundance_matrix.shape}")
print(f"    Sparsity: {(abundance_matrix == 0).sum() / abundance_matrix.size:.1%}")

# ─────────────────────────────────────────────
# 6. Create enterotype structure in stool samples
# ─────────────────────────────────────────────
print("\n[5] Injecting enterotype structure into stool samples...")

stool_mask = [m["HMP_BODY_SITE"] == "Stool" for m in sample_metadata]
stool_indices = [i for i, m in enumerate(stool_mask) if m]

# Find genus column indices
genus_to_otu_idx = defaultdict(list)
for idx, otu in enumerate(otu_records):
    genus_to_otu_idx[otu["genus"]].append(idx)

# Assign enterotypes to stool samples (roughly 1/3 each)
n_stool = len(stool_indices)
enterotype_assignments = np.random.choice(
    ["Bacteroides", "Prevotella", "Ruminococcus"],
    size=n_stool,
    p=[0.40, 0.30, 0.30]  # Bacteroides most common as in literature
)

for i, stool_idx in enumerate(stool_indices):
    etype = enterotype_assignments[i]
    
    if etype == "Bacteroides":
        # Boost Bacteroides, reduce Prevotella
        for otu_idx in genus_to_otu_idx.get("Bacteroides", []):
            abundance_matrix[stool_idx, otu_idx] *= np.random.uniform(2.0, 4.0)
        for otu_idx in genus_to_otu_idx.get("Prevotella", []):
            abundance_matrix[stool_idx, otu_idx] *= np.random.uniform(0.05, 0.2)
    
    elif etype == "Prevotella":
        # Boost Prevotella, reduce Bacteroides
        for otu_idx in genus_to_otu_idx.get("Prevotella", []):
            abundance_matrix[stool_idx, otu_idx] *= np.random.uniform(3.0, 6.0)
        for otu_idx in genus_to_otu_idx.get("Bacteroides", []):
            abundance_matrix[stool_idx, otu_idx] *= np.random.uniform(0.1, 0.3)
    
    elif etype == "Ruminococcus":
        # Boost Ruminococcus
        for otu_idx in genus_to_otu_idx.get("Ruminococcus", []):
            abundance_matrix[stool_idx, otu_idx] *= np.random.uniform(2.5, 5.0)
        for otu_idx in genus_to_otu_idx.get("Blautia", []):
            abundance_matrix[stool_idx, otu_idx] *= np.random.uniform(1.5, 3.0)

# Inject some low-diversity samples (~25% of stool) for risk stratification
n_low_div = int(n_stool * 0.25)
low_div_indices = np.random.choice(stool_indices, size=n_low_div, replace=False)
for idx in low_div_indices:
    # Reduce richness: zero out many low-abundance genera
    row = abundance_matrix[idx]
    threshold = np.percentile(row[row > 0], 60) if (row > 0).any() else 0
    for j in range(len(row)):
        if row[j] < threshold and np.random.random() < 0.7:
            abundance_matrix[idx, j] = 0
    # Amplify dominant genus
    max_idx = np.argmax(row)
    abundance_matrix[idx, max_idx] *= np.random.uniform(2.0, 5.0)

print(f"    Enterotype distribution: Bacteroides={sum(enterotype_assignments=='Bacteroides')}, "
      f"Prevotella={sum(enterotype_assignments=='Prevotella')}, "
      f"Ruminococcus={sum(enterotype_assignments=='Ruminococcus')}")
print(f"    Low-diversity samples injected: {n_low_div}")

# Convert to integers (read counts)
abundance_matrix = np.round(abundance_matrix).astype(int)

# ─────────────────────────────────────────────
# 7. Save OTU table
# ─────────────────────────────────────────────
os.makedirs("data/raw", exist_ok=True)

print("\n[6] Saving OTU table...")

# Build OTU DataFrame
otu_df = pd.DataFrame(abundance_matrix.T, columns=sample_ids)
otu_df.insert(0, "#OTU ID", [r["otu_id"] for r in otu_records])
otu_df["Consensus Lineage"] = [r["consensus_lineage"] for r in otu_records]

otu_df.to_csv("data/raw/otu_table.tsv", sep="\t", index=False)
print(f"    Saved: data/raw/otu_table.tsv ({otu_df.shape[0]} OTUs × {len(sample_ids)} samples)")

# ─────────────────────────────────────────────
# 8. Save metadata
# ─────────────────────────────────────────────
print("\n[7] Saving metadata...")
meta_df = pd.DataFrame(sample_metadata)
meta_df.to_csv("data/raw/metadata.tsv", sep="\t", index=False)
print(f"    Saved: data/raw/metadata.tsv ({len(meta_df)} samples)")

# ─────────────────────────────────────────────
# 9. Save genus summary
# ─────────────────────────────────────────────
genus_summary = pd.DataFrame([{
    "Genus": r["genus"],
    "Phylum": r["phylum"],
    "OTU_Count": sum(1 for o in otu_records if o["genus"] == r["genus"]),
    "Consensus_Lineage": r["consensus_lineage"],
} for r in otu_records]).drop_duplicates(subset=["Genus"])
genus_summary.to_csv("data/raw/genus_summary.csv", index=False)
print(f"    Saved: data/raw/genus_summary.csv ({len(genus_summary)} genera)")

# ─────────────────────────────────────────────
# 10. Validation statistics
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("VALIDATION STATISTICS")
print("=" * 60)

stool_data = abundance_matrix[[i for i, m in enumerate(sample_metadata) if m["HMP_BODY_SITE"] == "Stool"]]
print(f"\nStool samples: {stool_data.shape[0]}")
print(f"Total OTUs: {otu_df.shape[0]}")
print(f"Overall sparsity: {(abundance_matrix == 0).sum() / abundance_matrix.size:.1%}")
print(f"Stool sparsity: {(stool_data == 0).sum() / stool_data.size:.1%}")

# Quick Shannon diversity check on stool
from scipy.stats import entropy
stool_shannon = []
for row in stool_data:
    row_norm = row / row.sum() if row.sum() > 0 else row
    h = entropy(row_norm[row_norm > 0], base=np.e)
    stool_shannon.append(h)
stool_shannon = np.array(stool_shannon)
print(f"\nStool Shannon Diversity:")
print(f"  Mean: {stool_shannon.mean():.2f}  (target: ~3.42)")
print(f"  Std:  {stool_shannon.std():.2f}   (target: ~0.68)")
print(f"  Min:  {stool_shannon.min():.2f}")
print(f"  Max:  {stool_shannon.max():.2f}")

# F/B ratio check
firmicutes_genera = [g for g, p in phylum_map.items() if p == "Firmicutes"]
bacteroidetes_genera = [g for g, p in phylum_map.items() if p == "Bacteroidetes"]
firm_idx = [i for i, r in enumerate(otu_records) if r["genus"] in firmicutes_genera]
bact_idx = [i for i, r in enumerate(otu_records) if r["genus"] in bacteroidetes_genera]

fb_ratios = []
for row in stool_data:
    f_sum = row[firm_idx].sum()
    b_sum = row[bact_idx].sum()
    if b_sum > 0:
        fb_ratios.append(f_sum / b_sum)
fb_ratios = np.array(fb_ratios)
print(f"\nStool F/B Ratio:")
print(f"  Mean: {fb_ratios.mean():.2f}  (target: ~1.84)")
print(f"  Elevated (>3.0): {(fb_ratios > 3.0).sum()} ({(fb_ratios > 3.0).mean():.1%})")

# Body site distribution
print(f"\nBody Site Distribution:")
for site, n in n_samples_per_site.items():
    print(f"  {site}: {n}")

print(f"\n{'=' * 60}")
print("Dataset generation complete!")
print(f"{'=' * 60}")
