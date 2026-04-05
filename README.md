# PRISM

**Personalized Risk Intelligence via Systemic Microbiome Analysis**

PRISM is a pipeline and web dashboard for analyzing 16S rRNA Operational Taxonomic Unit (OTU) data. It processes raw microbiome counts, computes diversity metrics, runs clustering for enterotypes, and uses machine learning models (XGBoost/Random Forest) to stratify health risks and generate explainable feature importance (SHAP). The results are served through a Flask API to a custom frontend dashboard.

## Overview

The project is broken into a backend Python pipeline and a vanilla web interface:
- `src/`: Core Python modules for data processing, clustering, model training, and rule-based advisories.
- `web/`: Vanilla HTML/CSS/JS frontend dashboard.
- `server.py`: Flask REST API that bridges the processed data with the web frontend.
- `run_pipeline.py`: The main entry script to generate models and output data from raw dataset files.

## Features

- **Preprocessing & CLR Transform**: Automatically filters body sites and aggregates taxonomy to the genus level before Centered Log-Ratio (CLR) transformation.
- **Diversity Analytics**: Calculates Alpha (Shannon, Chao1) and Beta diversity (Bray-Curtis) alongside Firmicutes/Bacteroidetes (F/B) ratios.
- **Unsupervised Enterotyping**: Uses Jensen-Shannon divergence and PAM clustering to define enterotypes across the dataset.
- **ML Risk Stratification**: Trains XGBoost and Random Forest classifiers for disease risk modeling, backed by SHAP value extraction to explain the impact of individual bacteria.
- **Personalized Recommendations**: A rule-based advisory engine that maps microbiome signatures to dietary, probiotic, and lifestyle suggestions.

## Setup and Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/dipteshroy09/PRISM.git
   cd PRISM
   ```

2. **Install dependencies:**
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

3. **Provide Data:**
   By default, the pipeline expects input data in `data/raw/` (e.g., `otu_table.tsv` and `metadata.tsv`). You can use `generate_dataset.py` to create a synthetic cohort if you just want to test the dashboard.

## Usage

**1. Run the Pipeline**
Process the data, train the models, and generate the final outputs:
```bash
python run_pipeline.py
```
This stores processed metrics in `data/processed/` and saved models in `models/`.

**2. Start the Dashboard**
Start the lightweight Flask server to host the API and serve the web assets:
```bash
python server.py
```
Then, open your browser and navigate to `http://localhost:5000` to view the dashboard interactively.

## Tech Stack
- **Backend:** Python, Pandas, scikit-learn, XGBoost, SHAP, Flask
- **Frontend:** HTML5, Vanilla CSS (Glassmorphic dark theme), JavaScript, Chart.js
