"""
PRISM Module 4: Health Risk Classification Engine
===================================================
Trains Random Forest and XGBoost classifiers for:
  Task 1 — Body-site classification (multi-class)
  Task 2 — Diversity risk stratification (binary)

Includes SHAP explainability analysis.

Outputs:
  - models/rf_bodysite.pkl
  - models/xgb_bodysite.pkl
  - models/xgb_risk.pkl
  - data/processed/classification_results.csv
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    accuracy_score, f1_score
)
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def train_body_site_classifier(save=True):
    """
    Task 1: Classify samples by body site using CLR-transformed genus features.
    Uses all body sites (18 classes reduced to available sites).
    """
    print("\n" + "─" * 50)
    print("Task 1: Body-Site Classification")
    print("─" * 50)

    # Load full-dataset CLR features and metadata
    clr_path = os.path.join(PROCESSED_DIR, "genus_clr_all_sites.csv")
    meta_path = os.path.join(PROCESSED_DIR, "metadata_all_sites.csv")

    if not os.path.exists(clr_path):
        print("  [!] Full-dataset CLR not found. Run preprocessing first.")
        return None, None

    X = pd.read_csv(clr_path, index_col=0)
    meta = pd.read_csv(meta_path)

    # Align samples
    common = list(set(X.index) & set(meta["SRS_SAMPLE_ID"]))
    X = X.loc[common]
    meta = meta[meta["SRS_SAMPLE_ID"].isin(common)].set_index("SRS_SAMPLE_ID").loc[common]

    y = meta["HMP_BODY_SITE"]
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    print(f"  Features: {X.shape}")
    print(f"  Classes: {len(le.classes_)} → {list(le.classes_)}")

    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
    )

    results = {}

    # Random Forest
    print("\n  Training Random Forest (500 trees)...")
    rf = RandomForestClassifier(
        n_estimators=500, max_depth=None, min_samples_leaf=2,
        max_features="sqrt", random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred, average="macro")

    # ROC-AUC (one-vs-rest)
    rf_proba = rf.predict_proba(X_test)
    try:
        rf_auc = roc_auc_score(y_test, rf_proba, multi_class="ovr", average="macro")
    except Exception:
        rf_auc = 0.0

    print(f"    Accuracy: {rf_acc:.3f}")
    print(f"    Macro F1: {rf_f1:.3f}")
    print(f"    ROC-AUC:  {rf_auc:.3f}")
    results["RF"] = {"accuracy": rf_acc, "f1": rf_f1, "auc": rf_auc}

    # XGBoost
    print("\n  Training XGBoost (400 trees)...")
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, use_label_encoder=False,
            eval_metric="mlogloss", verbosity=0
        )
        xgb.fit(X_train, y_train)
        xgb_pred = xgb.predict(X_test)
        xgb_acc = accuracy_score(y_test, xgb_pred)
        xgb_f1 = f1_score(y_test, xgb_pred, average="macro")

        xgb_proba = xgb.predict_proba(X_test)
        try:
            xgb_auc = roc_auc_score(y_test, xgb_proba, multi_class="ovr", average="macro")
        except Exception:
            xgb_auc = 0.0

        print(f"    Accuracy: {xgb_acc:.3f}")
        print(f"    Macro F1: {xgb_f1:.3f}")
        print(f"    ROC-AUC:  {xgb_auc:.3f}")
        results["XGBoost"] = {"accuracy": xgb_acc, "f1": xgb_f1, "auc": xgb_auc}

    except ImportError:
        print("    [!] XGBoost not installed. Skipping.")
        xgb = None

    # Save models
    if save:
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(rf, os.path.join(MODELS_DIR, "rf_bodysite.pkl"))
        joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder_bodysite.pkl"))
        print(f"\n  Saved RF model to {MODELS_DIR}/rf_bodysite.pkl")
        if xgb is not None:
            joblib.dump(xgb, os.path.join(MODELS_DIR, "xgb_bodysite.pkl"))
            print(f"  Saved XGBoost model to {MODELS_DIR}/xgb_bodysite.pkl")

    return results, (X_test, y_test, le)


def train_risk_classifier(save=True):
    """
    Task 2: Binary classification of low-diversity (dysbiosis risk) vs normal.
    Uses gut-only CLR features + diversity metrics.
    """
    print("\n" + "─" * 50)
    print("Task 2: Diversity Risk Stratification (Binary)")
    print("─" * 50)

    # Load gut-only CLR features and diversity labels
    X = pd.read_csv(os.path.join(PROCESSED_DIR, "genus_clr.csv"), index_col=0)
    div = pd.read_csv(os.path.join(PROCESSED_DIR, "diversity_features.csv"), index_col=0)

    # Align
    common = list(set(X.index) & set(div.index))
    X = X.loc[common]
    div = div.loc[common]

    y = div["diversity_risk"].astype(int)

    # Add diversity features to CLR features
    feature_cols = ["shannon_index", "chao1", "observed_species", "fb_ratio", "pb_ratio"]
    for col in feature_cols:
        if col in div.columns:
            X[col] = div[col].fillna(0)

    print(f"  Features: {X.shape}")
    print(f"  Class distribution: Normal={int((y == 0).sum())}, Risk={int((y == 1).sum())}")

    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Handle class imbalance with SMOTE-like oversampling
    from sklearn.utils import resample
    risk_train = X_train[y_train == 1]
    normal_train = X_train[y_train == 0]
    risk_upsampled = resample(risk_train, replace=True, n_samples=len(normal_train), random_state=42)
    X_train_balanced = pd.concat([normal_train, risk_upsampled])
    y_train_balanced = pd.concat([
        y_train[y_train == 0],
        pd.Series([1] * len(risk_upsampled), index=risk_upsampled.index)
    ])

    print(f"  After oversampling: {len(X_train_balanced)} training samples")

    results = {}

    # Random Forest
    print("\n  Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=500, max_depth=10, min_samples_leaf=5,
        max_features="sqrt", random_state=42, n_jobs=-1
    )
    rf.fit(X_train_balanced, y_train_balanced)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred)
    rf_auc = roc_auc_score(y_test, rf_proba)
    print(f"    Accuracy: {rf_acc:.3f}")
    print(f"    F1 Score: {rf_f1:.3f}")
    print(f"    ROC-AUC:  {rf_auc:.3f}")
    results["RF"] = {"accuracy": rf_acc, "f1": rf_f1, "auc": rf_auc}

    # XGBoost
    print("\n  Training XGBoost...")
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.0,
            scale_pos_weight=3,  # handle imbalance
            random_state=42, use_label_encoder=False,
            eval_metric="logloss", verbosity=0
        )
        xgb.fit(X_train, y_train)  # XGBoost handles imbalance via scale_pos_weight
        xgb_pred = xgb.predict(X_test)
        xgb_proba = xgb.predict_proba(X_test)[:, 1]
        xgb_acc = accuracy_score(y_test, xgb_pred)
        xgb_f1 = f1_score(y_test, xgb_pred)
        xgb_auc = roc_auc_score(y_test, xgb_proba)
        print(f"    Accuracy: {xgb_acc:.3f}")
        print(f"    F1 Score: {xgb_f1:.3f}")
        print(f"    ROC-AUC:  {xgb_auc:.3f}")
        results["XGBoost"] = {"accuracy": xgb_acc, "f1": xgb_f1, "auc": xgb_auc}

        if save:
            os.makedirs(MODELS_DIR, exist_ok=True)
            joblib.dump(xgb, os.path.join(MODELS_DIR, "xgb_risk.pkl"))
            print(f"\n  Saved XGBoost risk model to {MODELS_DIR}/xgb_risk.pkl")

    except ImportError:
        print("    [!] XGBoost not installed. Skipping.")

    # SHAP Analysis
    print("\n  Computing SHAP feature importance...")
    try:
        import shap
        model_for_shap = xgb if 'xgb' in dir() and xgb is not None else rf
        explainer = shap.TreeExplainer(model_for_shap)
        shap_values = explainer.shap_values(X_test)

        # Get top features
        if isinstance(shap_values, list):
            shap_importance = np.abs(shap_values[1]).mean(axis=0)
        else:
            shap_importance = np.abs(shap_values).mean(axis=0)

        feature_importance = pd.Series(shap_importance, index=X_test.columns)
        top_features = feature_importance.nlargest(15)

        print("\n  Top 15 SHAP Features (Risk Classification):")
        for feat, imp in top_features.items():
            print(f"    {feat:30s} → {imp:.4f}")

        if save:
            feature_importance.to_csv(os.path.join(PROCESSED_DIR, "shap_importance.csv"))

    except ImportError:
        print("    [!] SHAP not installed. Skipping explainability analysis.")
    except Exception as e:
        print(f"    [!] SHAP analysis failed: {e}")

    return results


def run_classification(save=True):
    """Run both classification tasks."""
    print("=" * 60)
    print("PRISM Module 4: Health Risk Classification Engine")
    print("=" * 60)

    # Task 1: Body-site classification
    bodysite_results, _ = train_body_site_classifier(save=save)

    # Task 2: Risk stratification
    risk_results = train_risk_classifier(save=save)

    # Summary
    print("\n" + "=" * 60)
    print("CLASSIFICATION SUMMARY")
    print("=" * 60)

    if bodysite_results:
        print("\nTask 1 — Body-Site Classification:")
        for model, metrics in bodysite_results.items():
            print(f"  {model}: Acc={metrics['accuracy']:.3f}, "
                  f"F1={metrics['f1']:.3f}, AUC={metrics['auc']:.3f}")

    if risk_results:
        print("\nTask 2 — Diversity Risk Stratification:")
        for model, metrics in risk_results.items():
            print(f"  {model}: Acc={metrics['accuracy']:.3f}, "
                  f"F1={metrics['f1']:.3f}, AUC={metrics['auc']:.3f}")

    print("\n" + "=" * 60)
    print("Classification complete!")
    print("=" * 60)

    return bodysite_results, risk_results


if __name__ == "__main__":
    run_classification()
