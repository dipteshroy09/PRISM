"""
PRISM — Main Pipeline Runner
==============================
Executes all 6 modules sequentially:
  Module 1: Preprocessing → Module 2: Diversity → Module 3: Enterotyping
  → Module 4: Classification → Module 5: Advisory

Usage:
  python run_pipeline.py          # Run full pipeline
  python run_pipeline.py --step 1 # Run specific module
"""

import sys
import os
import time

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def run_full_pipeline():
    """Execute all PRISM pipeline modules sequentially."""
    banner = """
    ============================================================
    |                                                          |
    |   PRISM                                                  |
    |   Personalized Risk Intelligence via                     |
    |   Systemic Microbiome Analysis                           |
    |                                                          |
    ============================================================
    """
    print(banner)

    start = time.time()

    # ── Module 1: Preprocessing ──
    print("\n" + "█" * 60)
    print("  RUNNING MODULE 1: Data Ingestion & Preprocessing")
    print("█" * 60)
    from preprocessing import run_preprocessing
    genus_abundance, genus_clr, meta = run_preprocessing()

    # ── Module 2: Diversity Analytics ──
    print("\n\n" + "█" * 60)
    print("  RUNNING MODULE 2: Diversity Analytics Engine")
    print("█" * 60)
    from diversity import run_diversity
    diversity_features, bc_matrix = run_diversity(genus_abundance)

    # ── Module 3: Enterotype Clustering ──
    print("\n\n" + "█" * 60)
    print("  RUNNING MODULE 3: Enterotype Clustering Engine")
    print("█" * 60)
    from enterotyping import run_enterotyping
    enterotype_df, embedding_df, js_matrix = run_enterotyping(genus_abundance)

    # ── Module 4: Classification ──
    print("\n\n" + "█" * 60)
    print("  RUNNING MODULE 4: Health Risk Classification Engine")
    print("█" * 60)
    from classification import run_classification
    bodysite_results, risk_results = run_classification()

    # ── Module 5: Advisory Generation ──
    print("\n\n" + "█" * 60)
    print("  RUNNING MODULE 5: Advisory Generation Engine")
    print("█" * 60)
    from advisory import run_advisory_demo
    run_advisory_demo()

    elapsed = time.time() - start

    print("\n\n" + "═" * 60)
    print("  PRISM PIPELINE COMPLETE")
    print("═" * 60)
    print(f"  Total execution time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Processed data: data/processed/")
    print(f"  Trained models: models/")
    print(f"\n  To launch the web app:")
    print(f"    streamlit run app.py")
    print("═" * 60)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--step":
        step = int(sys.argv[2])
        if step == 1:
            from preprocessing import run_preprocessing
            run_preprocessing()
        elif step == 2:
            from diversity import run_diversity
            run_diversity()
        elif step == 3:
            from enterotyping import run_enterotyping
            run_enterotyping()
        elif step == 4:
            from classification import run_classification
            run_classification()
        elif step == 5:
            from advisory import run_advisory_demo
            run_advisory_demo()
    else:
        run_full_pipeline()
