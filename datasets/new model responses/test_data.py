"""
Model Prediction & Evaluation on OpenAI Generations Dataset
=============================================================
Loads a trained model (.joblib), runs predictions on the feature-enriched
CSV produced by extract_features.py, and reports per-model detection results.

Input:  openai_data_with_features.csv  (from extract_features.py)
Model:  Random_Forest_model.joblib     (or any sklearn-compatible .joblib)
Output: openai_predictions.csv

Usage:
    python predict_and_evaluate.py

    Override paths via CLI (optional):
    python predict_and_evaluate.py --model path/to/model.joblib \
                                   --data  path/to/features.csv  \
                                   --output path/to/output.csv
"""

import argparse
import os
import sys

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
# Default paths  — edit these to match your local setup
# ============================================================
DEFAULT_MODEL_PATH = "/Users/shushanta/Downloads/XAI-main 6/codebase_scripts/panclef_model/XGBoost_model.joblib"
DEFAULT_DATA_PATH = "/Users/shushanta/Downloads/XAI-main 6/test/new_data_features.csv"
DEFAULT_OUTPUT_PATH = "mixed_new_results_predictions.csv"

# Columns that are NOT features (will be excluded before prediction)
NON_FEATURE_COLS = {
    "prompt", "generated_text", "model", "label",
    # safety net — also exclude these if present from other pipelines
    "text", "id", "author", "filename", "index", "source",
    "Unnamed: 0",
}

# The 35 features produced by extract_features.py, in order.
# Used to verify the loaded CSV matches what the model expects.
EXPECTED_FEATURES = [
    "character_count", "word_count", "sentence_count", "paragraph_count",
    "stopword_count", "unique_word_count", "sentiment_polarity",
    "sentiment_subjectivity", "discourse_marker_count", "vocab_size",
    "sentence_complexity", "punctuation_count", "sentence_length_difference",
    "type_token_ratio", "word_entropy", "flesch_reading_ease", "gzip_ratio",
    "negation_freq", "question_stmt_ratio", "clause_sentence_ratio",
    "modal_freq", "pronoun_ratio", "pos_diversity", "hapax_ratio",
    "sentence_length_variation", "repetition_rate", "personal_voice_score",
    "emotion_variation", "specificity_score", "figurative_language_score",
    "paragraph_coherence_consistency", "predictability_score",
    "hedge_uncertainty_score", "transition_variety_score",
    "grammatical_mistakes", "pos_2gram_variety", "pos_3gram_variety",
    "pos_4gram_variety",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run trained model predictions on feature-enriched text data."
    )
    parser.add_argument("--model",  default=DEFAULT_MODEL_PATH, help="Path to .joblib model file")
    parser.add_argument("--data",   default=DEFAULT_DATA_PATH,  help="Path to feature CSV")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Path for output CSV")
    return parser.parse_args()


def load_model(path):
    if not os.path.exists(path):
        sys.exit(f"❌ Model file not found: {path}")
    print(f"Loading model from {path} ...")
    model = joblib.load(path)
    print(f"  Model type : {type(model).__name__}")
    if hasattr(model, "classes_"):
        print(f"  Classes    : {model.classes_}")
    if hasattr(model, "n_features_in_"):
        print(f"  Expected # features: {model.n_features_in_}")
    return model


def load_data(path):
    if not os.path.exists(path):
        sys.exit(f"❌ Data file not found: {path}")
    print(f"\nLoading data from {path} ...")
    df = pd.read_csv(path)
    print(f"  Rows   : {len(df)}")
    print(f"  Columns: {df.columns.tolist()}")
    return df


def prepare_features(df, model):
    """Select feature columns, aligning with what the model was trained on."""

    # Identify feature columns = everything not in the exclusion set
    feature_cols = [c for c in df.columns if c.lower() not in {x.lower() for x in NON_FEATURE_COLS}]

    # If the model knows its training feature names, use those instead
    if hasattr(model, "feature_names_in_"):
        model_features = list(model.feature_names_in_)
        missing = [f for f in model_features if f not in df.columns]
        if missing:
            print(f"\n⚠️  Features expected by model but missing in CSV: {missing}")
            print("   These will be filled with 0.")
            for col in missing:
                df[col] = 0
        feature_cols = model_features

    print(f"\n  Using {len(feature_cols)} feature columns for prediction.")

    X = df[feature_cols]

    # Warn about NaN / Inf
    nan_count = X.isna().sum().sum()
    if nan_count > 0:
        print(f"  ⚠️  {nan_count} NaN values found — filling with 0.")
        X = X.fillna(0)

    inf_mask = np.isinf(X.select_dtypes(include=[np.number]))
    if inf_mask.any().any():
        print("  ⚠️  Inf values found — replacing with 0.")
        X = X.replace([np.inf, -np.inf], 0)

    return X, feature_cols


def print_section(title):
    print(f"\n{'=' * 80}")
    print(f" {title}")
    print(f"{'=' * 80}")


def normalize_labels(series):
    """Map string/mixed labels to int 0 (human) / 1 (ai).

    Handles: 'ai', 'AI', 'machine', 'generated', 1, '1'  → 1
             'human', 'Human', 'real', 0, '0'             → 0
    """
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
        # Try numeric cast as last resort
        try:
            return int(float(val))
        except (ValueError, TypeError):
            return np.nan

    mapped = series.map(_map)
    unmapped = series[mapped.isna()]
    if len(unmapped) > 0:
        unique_bad = unmapped.unique()
        print(f"  ⚠️  Could not map {len(unmapped)} label(s): {unique_bad}")
    return mapped


def evaluate(df):
    """Print detection metrics overall and per model source."""

    has_proba = "prob_ai" in df.columns

    # Normalise labels
    has_label = False
    if "label" in df.columns and df["label"].notna().all():
        df["label_int"] = normalize_labels(df["label"])
        has_label = df["label_int"].notna().all()
        if has_label:
            df["label_int"] = df["label_int"].astype(int)
            unique_labels = sorted(df["label_int"].unique())
            label_preview = dict(zip(df["label"].unique(), df["label_int"].unique()))
            print(f"\n  Label mapping applied: {label_preview}")
        else:
            print("  ⚠️  Some labels could not be mapped — skipping metric evaluation.")

    # ---------- overall ----------
    print_section("OVERALL RESULTS")

    if has_label:
        y_true = df["label_int"]
        y_pred = df["prediction"].astype(int)

        print(f"\n  Accuracy  : {accuracy_score(y_true, y_pred):.4f}")
        print(f"  Precision : {precision_score(y_true, y_pred, zero_division=0):.4f}")
        print(f"  Recall    : {recall_score(y_true, y_pred, zero_division=0):.4f}")
        print(f"  F1-score  : {f1_score(y_true, y_pred, zero_division=0):.4f}")
        print(f"\n  Confusion Matrix (rows=actual, cols=predicted):")
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        cm_labels = ["Human (0)", "AI (1)"]
        cm_df = pd.DataFrame(cm, index=cm_labels, columns=cm_labels)
        print(cm_df.to_string(index=True))
        print(f"\n  Classification Report:")
        print(classification_report(y_true, y_pred, labels=[0, 1],
                                    target_names=cm_labels, zero_division=0))
    else:
        total = len(df)
        ai_pred = (df["prediction"] == 1).sum()
        print(f"\n  Total samples        : {total}")
        print(f"  Predicted AI (1)     : {ai_pred}  ({ai_pred/total*100:.2f}%)")
        print(f"  Predicted Human (0)  : {total - ai_pred}  ({(total-ai_pred)/total*100:.2f}%)")

    if has_proba:
        print(f"\n  Mean P(AI)  : {df['prob_ai'].mean():.4f}")
        print(f"  Median P(AI): {df['prob_ai'].median():.4f}")

    # ---------- per model ----------
    if "model" not in df.columns:
        return

    models = sorted(df["model"].dropna().unique())
    if len(models) <= 1:
        return

    print_section("RESULTS BY SOURCE MODEL")

    summary_rows = []

    for src in models:
        sdf = df[df["model"] == src]
        n = len(sdf)

        print(f"\n  🤖 {src}  (n={n})")

        if has_label:
            yt = sdf["label_int"]
            yp = sdf["prediction"].astype(int)
            acc  = accuracy_score(yt, yp)
            prec = precision_score(yt, yp, zero_division=0)
            rec  = recall_score(yt, yp, zero_division=0)
            f1   = f1_score(yt, yp, zero_division=0)

            print(f"     Accuracy : {acc:.4f}")
            print(f"     Precision: {prec:.4f}")
            print(f"     Recall   : {rec:.4f}")
            print(f"     F1       : {f1:.4f}")

            cm = confusion_matrix(yt, yp, labels=[0, 1])
            print(f"     Confusion: TP={cm[1][1]}  FP={cm[0][1]}  FN={cm[1][0]}  TN={cm[0][0]}")

            summary_rows.append({
                "model": src, "n": n,
                "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            })
        else:
            ai_pred = (sdf["prediction"] == 1).sum()
            det_rate = ai_pred / n * 100
            print(f"     Predicted AI: {ai_pred}/{n}  ({det_rate:.2f}%)")
            summary_rows.append({"model": src, "n": n, "detection_rate_%": det_rate})

        if has_proba:
            print(f"     Mean P(AI): {sdf['prob_ai'].mean():.4f}  |  "
                  f"Std: {sdf['prob_ai'].std():.4f}  |  "
                  f"Min: {sdf['prob_ai'].min():.4f}  |  "
                  f"Max: {sdf['prob_ai'].max():.4f}")

    # ---------- comparative summary table ----------
    print_section("COMPARATIVE SUMMARY")

    summary_df = pd.DataFrame(summary_rows)
    sort_col = "f1" if "f1" in summary_df.columns else "detection_rate_%"
    summary_df = summary_df.sort_values(sort_col, ascending=False)
    print(f"\n{summary_df.to_string(index=False)}")

    if has_label:
        hardest = summary_df.iloc[-1]["model"]
        easiest = summary_df.iloc[0]["model"]
        print(f"\n  Easiest to detect : {easiest}")
        print(f"  Hardest to detect : {hardest}")


def main():
    args = parse_args()

    # Load
    model = load_model(args.model)
    df = load_data(args.data)

    # Prepare features
    X, feature_cols = prepare_features(df, model)

    # Predict
    print("\nRunning predictions...")
    df["prediction"] = model.predict(X)
    print(f"  ✅ {len(df)} predictions generated.")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        df["prob_human"] = proba[:, 0]
        df["prob_ai"] = proba[:, 1]
        print("  ✅ Probability scores generated.")

    # Evaluate
    evaluate(df)

    # Save (drop helper column)
    out_df = df.drop(columns=["label_int"], errors="ignore")
    out_df.to_csv(args.output, index=False)
    print(f"\n✅ Full results saved to: {args.output}")
    print("=" * 80)


if __name__ == "__main__":
    main()