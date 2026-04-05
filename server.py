"""
PRISM — Flask API Server
=========================
REST API backend serving all PRISM pipeline results.
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import json
import os
import sys
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

app = Flask(__name__, static_folder="web", static_url_path="")
CORS(app)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


def load_data():
    """Load all processed pipeline data."""
    data = {}
    try:
        data["genus_abundance"] = pd.read_csv(os.path.join(DATA_DIR, "genus_abundance.csv"), index_col=0)
        data["genus_clr"] = pd.read_csv(os.path.join(DATA_DIR, "genus_clr.csv"), index_col=0)
        data["diversity"] = pd.read_csv(os.path.join(DATA_DIR, "diversity_features.csv"), index_col=0)
        data["enterotypes"] = pd.read_csv(os.path.join(DATA_DIR, "enterotype_labels.csv"))
        data["metadata"] = pd.read_csv(os.path.join(DATA_DIR, "sample_metadata.csv"))
        data["embedding"] = pd.read_csv(os.path.join(DATA_DIR, "umap_embedding.csv"), index_col=0)
        if os.path.exists(os.path.join(DATA_DIR, "shap_importance.csv")):
            data["shap"] = pd.read_csv(os.path.join(DATA_DIR, "shap_importance.csv"), index_col=0, header=None)
    except Exception as e:
        print(f"[Server] Data loading warning: {e}")
    return data


DATA = load_data()


# ── Serve frontend ──
@app.route("/")
def index():
    return send_from_directory("web", "index.html")


# ── API: Overview stats ──
@app.route("/api/overview")
def overview():
    div = DATA.get("diversity")
    ent = DATA.get("enterotypes")
    meta = DATA.get("metadata")
    genus = DATA.get("genus_abundance")

    stats = {
        "total_samples": int(len(div)) if div is not None else 0,
        "total_genera": int(genus.shape[1]) if genus is not None else 0,
        "shannon_mean": round(float(div["shannon_index"].mean()), 2) if div is not None else 0,
        "shannon_std": round(float(div["shannon_index"].std()), 2) if div is not None else 0,
        "fb_ratio_mean": round(float(div["fb_ratio"].dropna().mean()), 2) if div is not None else 0,
        "risk_count": int(div["diversity_risk"].sum()) if div is not None else 0,
        "risk_pct": round(float(div["diversity_risk"].mean() * 100), 1) if div is not None else 0,
        "enterotype_counts": {},
    }

    if ent is not None:
        counts = ent["enterotype_name"].value_counts().to_dict()
        stats["enterotype_counts"] = {k: int(v) for k, v in counts.items()}

    return jsonify(stats)


# ── API: Diversity distribution ──
@app.route("/api/diversity")
def diversity():
    div = DATA.get("diversity")
    if div is None:
        return jsonify({"error": "No diversity data"}), 404

    result = {
        "shannon": {
            "values": div["shannon_index"].round(3).tolist(),
            "mean": round(float(div["shannon_index"].mean()), 3),
            "std": round(float(div["shannon_index"].std()), 3),
            "q25": round(float(div["shannon_index"].quantile(0.25)), 3),
            "q75": round(float(div["shannon_index"].quantile(0.75)), 3),
        },
        "chao1": {
            "values": div["chao1"].round(1).tolist(),
            "mean": round(float(div["chao1"].mean()), 1),
        },
        "fb_ratio": {
            "values": div["fb_ratio"].dropna().round(3).tolist(),
            "mean": round(float(div["fb_ratio"].dropna().mean()), 3),
            "elevated_count": int((div["fb_ratio"] > 3.0).sum()),
        },
        "risk_labels": div["diversity_risk"].tolist(),
        "sample_ids": div.index.tolist(),
    }
    return jsonify(result)


# ── API: Enterotype clusters ──
@app.route("/api/enterotypes")
def enterotypes():
    ent = DATA.get("enterotypes")
    emb = DATA.get("embedding")
    if ent is None:
        return jsonify({"error": "No enterotype data"}), 404

    result = {
        "labels": ent["enterotype_name"].tolist(),
        "ids": ent["enterotype_id"].tolist(),
        "sample_ids": ent["sample_id"].tolist(),
        "counts": {k: int(v) for k, v in ent["enterotype_name"].value_counts().to_dict().items()},
    }

    if emb is not None:
        cols = emb.columns.tolist()
        result["embedding_x"] = emb[cols[0]].round(4).tolist()
        result["embedding_y"] = emb[cols[1]].round(4).tolist()
        result["embedding_method"] = cols[0].rsplit("_", 1)[0]

    return jsonify(result)


# ── API: Genus composition ──
@app.route("/api/composition")
def composition():
    genus = DATA.get("genus_abundance")
    if genus is None:
        return jsonify({"error": "No genus data"}), 404

    # Mean abundance per genus
    means = genus.mean().sort_values(ascending=False)
    top_n = 20
    top = means.head(top_n)

    result = {
        "genera": top.index.tolist(),
        "mean_abundances": top.round(1).tolist(),
        "total_genera": int(genus.shape[1]),
    }
    return jsonify(result)


# ── API: SHAP features ──
@app.route("/api/shap")
def shap_features():
    shap_data = DATA.get("shap")
    if shap_data is None:
        return jsonify({"error": "No SHAP data"}), 404

    shap_data.columns = ["importance"]
    top = shap_data.nlargest(15, "importance")

    result = {
        "features": top.index.tolist(),
        "importance": top["importance"].round(4).tolist(),
    }
    return jsonify(result)


# ── API: Sample advisory ──
@app.route("/api/advisory/<sample_id>")
def advisory(sample_id):
    div = DATA.get("diversity")
    ent = DATA.get("enterotypes")
    genus = DATA.get("genus_abundance")

    if div is None or sample_id not in div.index:
        return jsonify({"error": f"Sample {sample_id} not found"}), 404

    from advisory import generate_full_advisory, format_advisory_text

    ent_row = ent[ent["sample_id"] == sample_id] if ent is not None else pd.DataFrame()

    profile = {
        "sample_id": sample_id,
        "shannon_index": float(div.loc[sample_id, "shannon_index"]),
        "fb_ratio": float(div.loc[sample_id, "fb_ratio"]) if not pd.isna(div.loc[sample_id, "fb_ratio"]) else 0,
        "diversity_risk": int(div.loc[sample_id, "diversity_risk"]),
        "enterotype_name": ent_row["enterotype_name"].values[0] if len(ent_row) > 0 else "Unknown",
    }

    if genus is not None and sample_id in genus.index:
        for gname in ["Bifidobacterium", "Faecalibacterium", "Lactobacillus"]:
            if gname in genus.columns:
                val = genus.loc[sample_id, gname]
                pct = float((genus[gname] < val).mean() * 100)
                profile[f"{gname.lower()}_percentile"] = pct

    adv = generate_full_advisory(profile)

    result = {
        "profile": profile,
        "advisory": adv,
    }
    return jsonify(result)


# ── API: Sample list ──
@app.route("/api/samples")
def samples():
    div = DATA.get("diversity")
    ent = DATA.get("enterotypes")
    if div is None:
        return jsonify([])

    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 20))
    start = (page - 1) * per_page
    end = start + per_page

    sample_ids = div.index.tolist()[start:end]
    results = []
    for sid in sample_ids:
        ent_row = ent[ent["sample_id"] == sid] if ent is not None else pd.DataFrame()
        results.append({
            "id": sid,
            "shannon": round(float(div.loc[sid, "shannon_index"]), 3),
            "chao1": round(float(div.loc[sid, "chao1"]), 1),
            "fb_ratio": round(float(div.loc[sid, "fb_ratio"]), 3) if not pd.isna(div.loc[sid, "fb_ratio"]) else None,
            "risk": int(div.loc[sid, "diversity_risk"]),
            "enterotype": ent_row["enterotype_name"].values[0] if len(ent_row) > 0 else "N/A",
        })

    return jsonify({
        "samples": results,
        "total": len(div),
        "page": page,
        "per_page": per_page,
    })


# ── API: PCoA data ──
@app.route("/api/pcoa")
def pcoa():
    div = DATA.get("diversity")
    ent = DATA.get("enterotypes")
    if div is None:
        return jsonify({"error": "No data"}), 404

    pcoa_cols = [c for c in div.columns if c.startswith("PCoA")]
    if len(pcoa_cols) < 2:
        return jsonify({"error": "No PCoA data"}), 404

    ent_map = {}
    if ent is not None:
        ent_map = dict(zip(ent["sample_id"], ent["enterotype_name"]))

    result = {
        "x": div[pcoa_cols[0]].round(4).tolist(),
        "y": div[pcoa_cols[1]].round(4).tolist(),
        "z": div[pcoa_cols[2]].round(4).tolist() if len(pcoa_cols) > 2 else [],
        "sample_ids": div.index.tolist(),
        "enterotypes": [ent_map.get(sid, "N/A") for sid in div.index],
        "risk": div["diversity_risk"].tolist(),
    }
    return jsonify(result)


if __name__ == "__main__":
    print("\n  PRISM Web Server starting...")
    print("  http://localhost:5000\n")
    app.run(debug=True, port=5000)
