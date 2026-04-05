"""
PRISM Module 5: Personalized Advisory Generation Engine
========================================================
Two-tier architecture:
  Tier 1 — Rule-based mapping from microbiome profile to recommendations
  Tier 2 — LLM-based natural language generation (optional)

Outputs:
  - Structured advisory dictionary per sample
  - Natural language health advisory text
"""

import pandas as pd
import numpy as np
import os

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


# ─────────────────────────────────────────────
# Tier 1: Rule-Based Mapping Layer
# ─────────────────────────────────────────────

def generate_dietary_recommendations(profile):
    """Map enterotype and F/B ratio to dietary recommendations."""
    recs = []
    enterotype = profile.get("enterotype_name", "")
    fb_ratio = profile.get("fb_ratio", 0)
    shannon = profile.get("shannon_index", 0)

    if "Bacteroides" in enterotype:
        if fb_ratio > 2.0:
            recs.append({
                "category": "Diet",
                "priority": "High",
                "recommendation": "Increase dietary fiber intake significantly",
                "details": "Include inulin-rich foods (chicory root, garlic, onions), "
                           "resistant starch (cooled potatoes, green bananas), and "
                           "fructooligosaccharides (asparagus, leeks) to shift microbiome "
                           "toward Prevotella enrichment and reduce Firmicutes dominance.",
                "evidence": "Kolodziejczyk et al. (2019); Wu et al. (2011)"
            })
        recs.append({
            "category": "Diet",
            "priority": "Medium",
            "recommendation": "Reduce processed meat and saturated fat intake",
            "details": "Bacteroides-dominant profiles are associated with high animal protein "
                       "and fat consumption. Shifting toward plant-based protein sources may "
                       "improve microbial diversity.",
            "evidence": "Wu et al. (2011)"
        })

    elif "Prevotella" in enterotype:
        if shannon < 3.0:
            recs.append({
                "category": "Diet",
                "priority": "High",
                "recommendation": "Increase dietary diversity",
                "details": "Despite fiber-favoring Prevotella dominance, low diversity suggests "
                           "limited food variety. Include fermented foods (yogurt, kefir, kimchi, "
                           "sauerkraut) to enrich Bifidobacterium populations.",
                "evidence": "Zeevi et al. (2015)"
            })
        recs.append({
            "category": "Diet",
            "priority": "Low",
            "recommendation": "Maintain current high-fiber dietary pattern",
            "details": "Your Prevotella-dominant profile indicates good fiber intake. "
                       "Continue with whole grains, legumes, and vegetables.",
            "evidence": "Arumugam et al. (2011)"
        })

    elif "Ruminococcus" in enterotype:
        recs.append({
            "category": "Diet",
            "priority": "Medium",
            "recommendation": "Optimize fiber fermentation with diverse fiber sources",
            "details": "Ruminococcus-dominant profiles excel at fiber fermentation. "
                       "Include mixed fiber sources: oats, barley, lentils, and varied "
                       "fruits and vegetables.",
            "evidence": "Arumugam et al. (2011)"
        })

    return recs


def generate_probiotic_recommendations(profile):
    """Map genus-level deficiencies to probiotic recommendations."""
    recs = []
    bifido_pct = profile.get("bifidobacterium_percentile", 50)
    faecali_pct = profile.get("faecalibacterium_percentile", 50)
    lacto_pct = profile.get("lactobacillus_percentile", 50)

    if bifido_pct < 25:
        recs.append({
            "category": "Probiotic",
            "priority": "High",
            "recommendation": "Consider Bifidobacterium supplementation",
            "details": "Your Bifidobacterium levels are below the 25th percentile of the "
                       "reference population. Consider B. longum or B. bifidum supplementation. "
                       "Prebiotic fiber (inulin, GOS) also promotes Bifidobacterium growth.",
            "evidence": "Kolodziejczyk et al. (2019)"
        })

    if faecali_pct < 25:
        recs.append({
            "category": "Probiotic",
            "priority": "Medium",
            "recommendation": "Support Faecalibacterium prausnitzii through diet",
            "details": "Low F. prausnitzii is associated with intestinal inflammation. "
                       "Increase butyrate-producing fiber intake (resistant starch, pectin). "
                       "Direct supplementation is not yet commercially available.",
            "evidence": "Qin et al. (2012)"
        })

    if lacto_pct < 25:
        recs.append({
            "category": "Probiotic",
            "priority": "Low",
            "recommendation": "Include fermented foods or Lactobacillus supplements",
            "details": "Consider daily intake of yogurt, kefir, or Lactobacillus-containing "
                       "supplements to support gut-brain axis health.",
            "evidence": "Cryan et al. (2019)"
        })

    return recs


def generate_lifestyle_recommendations(profile):
    """Map diversity metrics to lifestyle recommendations."""
    recs = []
    shannon = profile.get("shannon_index", 0)
    diversity_risk = profile.get("diversity_risk", 0)

    if diversity_risk == 1 or shannon < 3.0:
        recs.append({
            "category": "Lifestyle",
            "priority": "High",
            "recommendation": "Prioritize stress reduction and sleep quality",
            "details": "Low microbiome diversity is strongly associated with chronic stress "
                       "and poor sleep. Practice stress-reduction techniques (meditation, "
                       "yoga, deep breathing) and aim for 7-9 hours of quality sleep.",
            "evidence": "Cryan et al. (2019)"
        })
        recs.append({
            "category": "Lifestyle",
            "priority": "High",
            "recommendation": "Engage in regular moderate aerobic exercise",
            "details": "150+ minutes per week of moderate aerobic exercise has been shown "
                       "to increase gut microbiome diversity and beneficial bacterial populations.",
            "evidence": "HMP Consortium (2012)"
        })

    recs.append({
        "category": "Lifestyle",
        "priority": "Medium",
        "recommendation": "Practice antibiotic stewardship",
        "details": "Avoid unnecessary antibiotic use. When antibiotics are medically necessary, "
                   "consider concurrent probiotic supplementation and post-course microbiome "
                   "restoration through dietary diversity.",
        "evidence": "General microbiome literature consensus"
    })

    return recs


def generate_medical_flags(profile):
    """Generate medical consultation flags for concerning profiles."""
    flags = []
    shannon = profile.get("shannon_index", 0)
    fb_ratio = profile.get("fb_ratio", 0)
    faecali_pct = profile.get("faecalibacterium_percentile", 50)

    if shannon < 2.5 and fb_ratio > 3.0 and faecali_pct < 15:
        flags.append({
            "category": "Medical Flag",
            "priority": "Critical",
            "recommendation": "Consider consultation with a gastroenterologist",
            "details": "Your microbiome profile shows simultaneous low diversity, markedly "
                       "elevated Firmicutes-to-Bacteroidetes ratio, and depleted "
                       "Faecalibacterium prausnitzii — a combination strongly associated "
                       "with intestinal inflammation in published literature. This is NOT "
                       "a clinical diagnosis but warrants professional evaluation.",
            "evidence": "Qin et al. (2012); Cryan et al. (2019)"
        })

    elif diversity_risk_check(profile):
        flags.append({
            "category": "Medical Flag",
            "priority": "Advisory",
            "recommendation": "Monitor microbiome diversity over time",
            "details": "Your diversity metrics fall below the healthy reference range. "
                       "Consider retesting in 3-6 months after implementing dietary changes "
                       "to track improvement.",
            "evidence": "Wu et al. (2011)"
        })

    return flags


def diversity_risk_check(profile):
    """Check if profile warrants a monitoring advisory."""
    return profile.get("diversity_risk", 0) == 1


def generate_full_advisory(profile):
    """Generate complete advisory from a microbiome profile."""
    advisory = {
        "dietary": generate_dietary_recommendations(profile),
        "probiotic": generate_probiotic_recommendations(profile),
        "lifestyle": generate_lifestyle_recommendations(profile),
        "medical_flags": generate_medical_flags(profile),
    }

    # Count total recommendations
    total = sum(len(v) for v in advisory.values())
    high_priority = sum(
        1 for section in advisory.values()
        for rec in section if rec["priority"] in ["High", "Critical"]
    )

    advisory["summary"] = {
        "total_recommendations": total,
        "high_priority_count": high_priority,
        "overall_risk": "High" if high_priority >= 3 else "Moderate" if high_priority >= 1 else "Low",
    }

    return advisory


def format_advisory_text(advisory, profile):
    """Format advisory as readable text report."""
    lines = []
    lines.append("=" * 60)
    lines.append("PRISM — Personalized Microbiome Health Advisory")
    lines.append("=" * 60)

    # Profile summary
    lines.append("\n── YOUR MICROBIOME PROFILE ──")
    lines.append(f"  Enterotype: {profile.get('enterotype_name', 'N/A')}")
    lines.append(f"  Shannon Diversity: {profile.get('shannon_index', 0):.2f}")
    lines.append(f"  F/B Ratio: {profile.get('fb_ratio', 0):.2f}")
    lines.append(f"  Risk Level: {advisory['summary']['overall_risk']}")

    # Recommendations by section
    sections = [
        ("DIETARY RECOMMENDATIONS", "dietary"),
        ("PROBIOTIC RECOMMENDATIONS", "probiotic"),
        ("LIFESTYLE RECOMMENDATIONS", "lifestyle"),
        ("MEDICAL FLAGS", "medical_flags"),
    ]

    for title, key in sections:
        recs = advisory[key]
        if recs:
            lines.append(f"\n── {title} ──")
            for i, rec in enumerate(recs, 1):
                lines.append(f"\n  [{rec['priority']}] {rec['recommendation']}")
                lines.append(f"  {rec['details']}")
                lines.append(f"  📚 Evidence: {rec['evidence']}")

    # Disclaimer
    lines.append("\n" + "─" * 60)
    lines.append("DISCLAIMER: This advisory is generated based on microbiome")
    lines.append("science literature and is intended as health guidance only.")
    lines.append("It does NOT constitute medical advice or clinical diagnosis.")
    lines.append("Consult a healthcare professional for medical decisions.")
    lines.append("─" * 60)

    return "\n".join(lines)


# ─────────────────────────────────────────────
# Tier 2: LLM-Based Language Generation (Optional)
# ─────────────────────────────────────────────

def generate_llm_advisory(profile, advisory, api_key=None):
    """
    Generate natural language advisory using LLM API.
    Falls back to rule-based text if no API key is available.
    """
    if api_key is None:
        print("[Advisory] No LLM API key provided. Using rule-based text generation.")
        return format_advisory_text(advisory, profile)

    prompt = f"""You are a microbiome health advisor. Based on the following microbiome analysis results,
generate a comprehensive, personalized health advisory report. Frame all outputs as health guidance,
NOT medical diagnosis. Be informative, encouraging, and accessible to a general audience.

MICROBIOME PROFILE:
- Enterotype: {profile.get('enterotype_name', 'N/A')}
- Shannon Diversity Index: {profile.get('shannon_index', 0):.2f}
- Firmicutes/Bacteroidetes Ratio: {profile.get('fb_ratio', 0):.2f}
- Diversity Risk: {'Low Diversity (At Risk)' if profile.get('diversity_risk') else 'Normal'}
- Bifidobacterium Level: {profile.get('bifidobacterium_percentile', 50)}th percentile
- Faecalibacterium Level: {profile.get('faecalibacterium_percentile', 50)}th percentile

RULE-BASED RECOMMENDATIONS:
{advisory}

Generate a coherent advisory report with sections: Diet, Probiotics, Lifestyle, and Monitoring.
"""

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text
    except Exception:
        try:
            import openai
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are a microbiome health advisor."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=2000
            )
            return response.choices[0].message.content
        except Exception:
            return format_advisory_text(advisory, profile)


def run_advisory_demo():
    """Run advisory generation on sample profiles."""
    print("=" * 60)
    print("PRISM Module 5: Advisory Generation Demo")
    print("=" * 60)

    # Load processed data
    div_path = os.path.join(PROCESSED_DIR, "diversity_features.csv")
    ent_path = os.path.join(PROCESSED_DIR, "enterotype_labels.csv")
    genus_path = os.path.join(PROCESSED_DIR, "genus_abundance.csv")

    if not all(os.path.exists(p) for p in [div_path, ent_path, genus_path]):
        print("[!] Required processed data not found. Run previous modules first.")
        return

    diversity = pd.read_csv(div_path, index_col=0)
    enterotypes = pd.read_csv(ent_path)
    genus = pd.read_csv(genus_path, index_col=0)

    # Generate advisory for 3 sample profiles
    sample_indices = [0, len(diversity) // 2, len(diversity) - 1]

    for idx in sample_indices:
        sample_id = diversity.index[idx]
        ent_row = enterotypes[enterotypes["sample_id"] == sample_id]

        # Build profile
        profile = {
            "sample_id": sample_id,
            "shannon_index": diversity.loc[sample_id, "shannon_index"],
            "fb_ratio": diversity.loc[sample_id, "fb_ratio"],
            "diversity_risk": diversity.loc[sample_id, "diversity_risk"],
            "enterotype_name": ent_row["enterotype_name"].values[0] if len(ent_row) > 0 else "Unknown",
        }

        # Compute genus percentiles
        for genus_name in ["Bifidobacterium", "Faecalibacterium", "Lactobacillus"]:
            if genus_name in genus.columns:
                val = genus.loc[sample_id, genus_name]
                pct = (genus[genus_name] < val).mean() * 100
                profile[f"{genus_name.lower()}_percentile"] = pct

        # Generate advisory
        advisory = generate_full_advisory(profile)
        text = format_advisory_text(advisory, profile)

        print(f"\n{'─' * 60}")
        print(f"Sample: {sample_id}")
        print(text)

    print("\nAdvisory generation complete!")


if __name__ == "__main__":
    run_advisory_demo()
