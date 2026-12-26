"""
Multi-LLM Model Evaluation Script
==================================
Evaluates a trained AI text detection model across multiple LLM datasets,
providing comprehensive metrics with focus on False Negatives and FNR.

Input Files:
    - new_data_features.csv (mixed: Gemini, GPT, DeepSeek)
    - deepseek_new_data_with_features.csv
    - openai_new_data_with_features.csv
    - gemini_new_data_with_features.csv (if exists)

Model: XGBoost_model.joblib (or any sklearn-compatible model)

Output:
    - multi_llm_evaluation_results.csv (detailed predictions)
    - evaluation_summary.txt (comprehensive metrics report)

Usage:
    python evaluate_multi_llm.py
"""

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# GLOBAL CONFIGURATION - EDIT THESE PATHS
# ============================================================

# Model path
MODEL_PATH = "/Users/shushanta/Downloads/XAI-main 6/codebase_scripts/coling_updated_model/SVM_model.joblib"

# Dataset paths
MIXED_DATA_PATH = "/Users/shushanta/Downloads/XAI-main 6/test/new_data_features.csv"
DEEPSEEK_DATA_PATH = "/Users/shushanta/Downloads/XAI-main 6/datasets/new model responses/deepseek_new_data_with_features.csv"
OPENAI_DATA_PATH = "/Users/shushanta/Downloads/XAI-main 6/datasets/new model responses/openai_new_data_with_features.csv"
GEMINI_DATA_PATH = "/Users/shushanta/Downloads/XAI-main 6/datasets/new model responses/gemini_data_with_features.csv"  # Optional

# Output paths
OUTPUT_PREDICTIONS_PATH = "multi_llm_evaluation_results.csv"
OUTPUT_SUMMARY_PATH = "evaluation_summary.txt"

# ============================================================
# Dataset Configuration
# ============================================================

DATASETS = {
    "mixed": {
        "path": MIXED_DATA_PATH,
        "has_model_col": False,
        "segments": [
            {"name": "Gemini", "start": 0, "end": 100},
            {"name": "GPT", "start": 100, "end": 200},
            {"name": "DeepSeek", "start": 200, "end": 300},
        ]
    },
    "deepseek": {
        "path": DEEPSEEK_DATA_PATH,
        "has_model_col": True,
        "model_name": "DeepSeek"
    },
    "openai": {
        "path": OPENAI_DATA_PATH,
        "has_model_col": True,
        "model_name": "GPT"
    },
    "gemini": {
        "path": GEMINI_DATA_PATH,
        "has_model_col": True,
        "model_name": "Gemini",
        "optional": True
    }
}

# Columns to exclude from features
NON_FEATURE_COLS = {
    "prompt", "generated_text", "model", "label", "text",
    "id", "author", "filename", "index", "source", "Unnamed: 0",
    "pos_counts",  # This seems to be a nested structure
}

# ============================================================
# Model Name Normalization
# ============================================================

def normalize_model_name(model_name):
    """
    Normalize model names to clean categories: GPT, DeepSeek, Gemini
    """
    if pd.isna(model_name):
        return "Unknown"
    
    model_str = str(model_name).lower().strip()
    
    # GPT variants
    if any(x in model_str for x in ['gpt', 'openai', 'chatgpt']):
        return "GPT"
    
    # DeepSeek variants
    if 'deepseek' in model_str:
        return "DeepSeek"
    
    # Gemini variants
    if 'gemini' in model_str:
        return "Gemini"
    
    # Claude variants (if you add them later)
    if 'claude' in model_str:
        return "Claude"
    
    # Llama variants
    if 'llama' in model_str:
        return "Llama"
    
    # If unknown, return original
    return model_name


# ============================================================
# Helper Functions
# ============================================================

def print_section(title, char="=", width=80):
    """Print formatted section header"""
    print(f"\n{char * width}")
    print(f" {title}")
    print(f"{char * width}")


def load_model(path):
    """Load trained model from .joblib file"""
    if not os.path.exists(path):
        sys.exit(f"❌ Model file not found: {path}")
    
    print(f"Loading model from {path} ...")
    model = joblib.load(path)
    print(f"  ✅ Model type: {type(model).__name__}")
    
    if hasattr(model, "classes_"):
        print(f"  Classes: {model.classes_}")
    if hasattr(model, "n_features_in_"):
        print(f"  Expected features: {model.n_features_in_}")
    
    return model


def load_dataset(config):
    """Load a single dataset based on configuration"""
    file_path = config["path"]
    
    if config.get("optional", False) and not os.path.exists(file_path):
        print(f"  ℹ️  Optional file not found: {file_path} (skipping)")
        return None
    
    if not os.path.exists(file_path):
        print(f"  ⚠️  File not found: {file_path} (skipping)")
        return None
    
    print(f"\n  Loading: {os.path.basename(file_path)}")
    df = pd.read_csv(file_path)
    print(f"    Rows: {len(df)}")
    print(f"    Columns: {len(df.columns)}")
    
    # Add model column if not present
    if not config["has_model_col"]:
        # Handle segmented dataset (mixed file)
        if "segments" in config:
            df["model"] = ""
            for seg in config["segments"]:
                df.loc[seg["start"]:seg["end"]-1, "model"] = seg["name"]
            print(f"    Segments added: {[s['name'] for s in config['segments']]}")
    else:
        # Standardize model column name
        if "model" not in df.columns and "model_name" in config:
            df["model"] = config["model_name"]
        else:
            # Normalize existing model column
            df["model"] = df["model"].apply(normalize_model_name)
        
        print(f"    Model column values: {df['model'].unique()}")
    
    # Ensure text column exists
    if "text" not in df.columns and "generated_text" in df.columns:
        df["text"] = df["generated_text"]
        print(f"    Created 'text' column from 'generated_text'")
    
    return df


def normalize_labels(series):
    """Map various label formats to binary 0/1"""
    LABEL_MAP = {
        "ai": 1, "machine": 1, "generated": 1, "1": 1, 1: 1,
        "human": 0, "real": 0, "0": 0, 0: 0,
    }
    
    def _map(val):
        if pd.isna(val):
            return np.nan
        lookup = str(val).strip().lower()
        if lookup in LABEL_MAP:
            return LABEL_MAP[lookup]
        try:
            return int(float(val))
        except (ValueError, TypeError):
            return np.nan
    
    mapped = series.map(_map)
    return mapped


def prepare_features(df, model):
    """Extract and align feature columns for prediction"""
    # Get feature columns (exclude metadata)
    feature_cols = [c for c in df.columns 
                   if c.lower() not in {x.lower() for x in NON_FEATURE_COLS}]
    
    # Align with model's expected features
    if hasattr(model, "feature_names_in_"):
        model_features = list(model.feature_names_in_)
        missing = [f for f in model_features if f not in df.columns]
        
        if missing:
            print(f"    ⚠️  Missing features (will fill with 0): {len(missing)} features")
            for col in missing:
                df[col] = 0
        
        feature_cols = model_features
    
    print(f"    Using {len(feature_cols)} features for prediction")
    
    X = df[feature_cols].copy()
    
    # Handle NaN and Inf
    nan_count = X.isna().sum().sum()
    if nan_count > 0:
        print(f"    ⚠️  Filling {nan_count} NaN values with 0")
        X = X.fillna(0)
    
    inf_mask = np.isinf(X.select_dtypes(include=[np.number]))
    if inf_mask.any().any():
        print(f"    ⚠️  Replacing Inf values with 0")
        X = X.replace([np.inf, -np.inf], 0)
    
    return X, feature_cols


def calculate_metrics(y_true, y_pred, model_name, total_samples):
    """Calculate comprehensive metrics including FN and FNR"""
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    # False Negative Rate (FNR) = FN / (FN + TP)
    # This is the proportion of actual AI texts that were incorrectly classified as human
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    # False Positive Rate (FPR) = FP / (FP + TN)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    # True Negative Rate (Specificity) = TN / (TN + FP)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    metrics = {
        "model": model_name,
        "total_samples": total_samples,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "fnr": fnr,  # Key metric: False Negative Rate
        "fpr": fpr,
        "specificity": specificity,
    }
    
    return metrics, cm


def print_model_metrics(metrics, cm):
    """Print detailed metrics for a single model"""
    m = metrics
    
    print(f"\n  📊 {m['model']} (n={m['total_samples']})")
    print(f"  {'─' * 70}")
    
    # Overall performance
    print(f"  Accuracy    : {m['accuracy']:.4f}")
    print(f"  Precision   : {m['precision']:.4f}")
    print(f"  Recall      : {m['recall']:.4f}")
    print(f"  F1-Score    : {m['f1_score']:.4f}")
    print(f"  Specificity : {m['specificity']:.4f}")
    
    # Confusion matrix
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted Human | Predicted AI")
    print(f"  Actual Human    TN={m['true_negatives']:4d}          FP={m['false_positives']:4d}")
    print(f"  Actual AI       FN={m['false_negatives']:4d}          TP={m['true_positives']:4d}")
    
    # False Negative Analysis (KEY FOCUS)
    print(f"\n  🔴 False Negative Analysis:")
    print(f"     False Negatives (AI detected as Human): {m['false_negatives']} / {m['total_samples']}")
    print(f"     False Negative Rate (FNR)            : {m['fnr']:.4f} ({m['fnr']*100:.2f}%)")
    print(f"     → {m['fnr']*100:.2f}% of AI texts were missed by the detector")
    
    # False Positive Analysis
    print(f"\n  False Positive Analysis:")
    print(f"     False Positives (Human detected as AI): {m['false_positives']} / {m['total_samples']}")
    print(f"     False Positive Rate (FPR)             : {m['fpr']:.4f} ({m['fpr']*100:.2f}%)")


def generate_summary_report(all_metrics, output_path):
    """Generate comprehensive text summary report"""
    
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write(" MULTI-LLM AI TEXT DETECTION EVALUATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        # Summary table
        f.write("SUMMARY TABLE\n")
        f.write("-" * 80 + "\n")
        
        df_summary = pd.DataFrame(all_metrics)
        
        # Reorder columns for clarity
        col_order = [
            "model", "total_samples", "accuracy", "precision", "recall", 
            "f1_score", "false_negatives", "fnr", "false_positives", "fpr"
        ]
        df_summary = df_summary[col_order]
        
        f.write(df_summary.to_string(index=False))
        f.write("\n\n")
        
        # Sort by FNR (ascending = better)
        df_sorted_fnr = df_summary.sort_values("fnr")
        
        f.write("RANKING BY FALSE NEGATIVE RATE (Lower is Better)\n")
        f.write("-" * 80 + "\n")
        for idx, row in df_sorted_fnr.iterrows():
            f.write(f"{row['model']:20s} | FNR: {row['fnr']:.4f} ({row['fnr']*100:.2f}%) | ")
            f.write(f"FN: {row['false_negatives']}/{row['total_samples']}\n")
        
        f.write("\n")
        f.write(f"🏆 Best (Lowest FNR)   : {df_sorted_fnr.iloc[0]['model']}\n")
        f.write(f"⚠️  Worst (Highest FNR) : {df_sorted_fnr.iloc[-1]['model']}\n")
        
        # Sort by F1
        df_sorted_f1 = df_summary.sort_values("f1_score", ascending=False)
        
        f.write("\n")
        f.write("RANKING BY F1-SCORE (Higher is Better)\n")
        f.write("-" * 80 + "\n")
        for idx, row in df_sorted_f1.iterrows():
            f.write(f"{row['model']:20s} | F1: {row['f1_score']:.4f}\n")
        
        # Detailed analysis
        f.write("\n\n")
        f.write("DETAILED ANALYSIS BY MODEL\n")
        f.write("=" * 80 + "\n")
        
        for metrics in all_metrics:
            f.write(f"\n{metrics['model']}\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Samples       : {metrics['total_samples']}\n")
            f.write(f"Accuracy            : {metrics['accuracy']:.4f}\n")
            f.write(f"Precision           : {metrics['precision']:.4f}\n")
            f.write(f"Recall (TPR)        : {metrics['recall']:.4f}\n")
            f.write(f"F1-Score            : {metrics['f1_score']:.4f}\n")
            f.write(f"Specificity (TNR)   : {metrics['specificity']:.4f}\n\n")
            
            f.write(f"True Positives (TP) : {metrics['true_positives']}\n")
            f.write(f"True Negatives (TN) : {metrics['true_negatives']}\n")
            f.write(f"False Positives (FP): {metrics['false_positives']}\n")
            f.write(f"False Negatives (FN): {metrics['false_negatives']}\n\n")
            
            f.write(f"False Negative Rate : {metrics['fnr']:.4f} ({metrics['fnr']*100:.2f}%)\n")
            f.write(f"False Positive Rate : {metrics['fpr']:.4f} ({metrics['fpr']*100:.2f}%)\n")
            f.write(f"\nInterpretation:\n")
            f.write(f"  - {metrics['false_negatives']} out of {metrics['total_samples']} ")
            f.write(f"AI-generated texts were incorrectly classified as human-written\n")
            f.write(f"  - Detection missed {metrics['fnr']*100:.2f}% of AI texts from this model\n")
            f.write("\n")
    
    print(f"\n✅ Summary report saved to: {output_path}")


# ============================================================
# Main Execution
# ============================================================

def main():
    
    print_section("MULTI-LLM AI TEXT DETECTION EVALUATION")
    
    # Load model
    model = load_model(MODEL_PATH)
    
    # Load all datasets
    print_section("LOADING DATASETS", char="-")
    
    all_dataframes = []
    
    for dataset_name, config in DATASETS.items():
        df = load_dataset(config)
        if df is not None:
            df["dataset_source"] = dataset_name
            all_dataframes.append(df)
    
    if not all_dataframes:
        sys.exit("❌ No datasets loaded successfully")
    
    # Combine all data
    print_section("PROCESSING ALL DATASETS", char="-")
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    
    # Normalize all model names to clean categories
    print("\n  Normalizing model names...")
    combined_df["model"] = combined_df["model"].apply(normalize_model_name)
    
    print(f"\n  Total samples across all datasets: {len(combined_df)}")
    
    unique_models = sorted(combined_df['model'].unique())
    print(f"  Unique models found: {len(unique_models)}")
    for model_name in unique_models:
        count = len(combined_df[combined_df['model'] == model_name])
        print(f"    - {model_name}: {count} samples")
    
    # Normalize labels
    if "label" in combined_df.columns:
        combined_df["label_int"] = normalize_labels(combined_df["label"])
        valid_labels = combined_df["label_int"].notna().sum()
        print(f"\n  Valid labels: {valid_labels}/{len(combined_df)}")
        
        if valid_labels == 0:
            sys.exit("❌ No valid labels found in datasets")
    else:
        sys.exit("❌ 'label' column not found in datasets")
    
    # Prepare features
    print("\n  Preparing features...")
    X, feature_cols = prepare_features(combined_df, model)
    
    # Run predictions
    print("\n  Running predictions...")
    combined_df["prediction"] = model.predict(X)
    
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        combined_df["prob_human"] = proba[:, 0]
        combined_df["prob_ai"] = proba[:, 1]
        print("  ✅ Probability scores generated")
    
    print(f"  ✅ {len(combined_df)} predictions completed")
    
    # Evaluate per model
    print_section("EVALUATION RESULTS BY MODEL")
    
    all_metrics = []
    models = sorted(combined_df["model"].unique())
    
    for model_name in models:
        model_df = combined_df[combined_df["model"] == model_name].copy()
        
        # Filter valid labels
        valid_mask = model_df["label_int"].notna()
        model_df = model_df[valid_mask]
        
        if len(model_df) == 0:
            print(f"\n  ⚠️  {model_name}: No valid samples (skipping)")
            continue
        
        y_true = model_df["label_int"].astype(int)
        y_pred = model_df["prediction"].astype(int)
        
        metrics, cm = calculate_metrics(y_true, y_pred, model_name, len(model_df))
        all_metrics.append(metrics)
        
        print_model_metrics(metrics, cm)
    
    # Overall summary
    print_section("OVERALL SUMMARY")
    
    df_metrics = pd.DataFrame(all_metrics)
    
    print("\n  Comparative Table:")
    comparison_cols = ["model", "total_samples", "accuracy", "f1_score", 
                       "false_negatives", "fnr"]
    print(df_metrics[comparison_cols].to_string(index=False))
    
    # Rankings
    print("\n  🔴 FALSE NEGATIVE RATE RANKING (Lower = Better):")
    df_sorted = df_metrics.sort_values("fnr")
    for idx, row in df_sorted.iterrows():
        rank = list(df_sorted.index).index(idx) + 1
        print(f"     {rank}. {row['model']:20s} | FNR: {row['fnr']:.4f} ({row['fnr']*100:.2f}%)")
    
    print(f"\n  🏆 Best Detection (Lowest FNR): {df_sorted.iloc[0]['model']}")
    print(f"  ⚠️  Worst Detection (Highest FNR): {df_sorted.iloc[-1]['model']}")
    
    # Save outputs
    print_section("SAVING RESULTS")
    
    # Save detailed predictions
    output_cols = ["dataset_source", "model", "text", "label", "label_int", 
                   "prediction"]
    
    # Add probability columns if available
    if "prob_human" in combined_df.columns:
        output_cols.extend(["prob_human", "prob_ai"])
    
    # Only include columns that exist
    output_cols = [c for c in output_cols if c in combined_df.columns]
    
    combined_df[output_cols].to_csv(OUTPUT_PREDICTIONS_PATH, index=False)
    print(f"  ✅ Detailed predictions saved: {OUTPUT_PREDICTIONS_PATH}")
    
    # Save summary report
    generate_summary_report(all_metrics, OUTPUT_SUMMARY_PATH)
    
    print_section("EVALUATION COMPLETE")


if __name__ == "__main__":
    main()