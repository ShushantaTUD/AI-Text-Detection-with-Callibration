#!/usr/bin/env python3
"""
Data Analysis Report Generator for AI-Generated Text Detection Datasets.

Reads one or more CSV files (each representing a dataset), computes per-feature
averages grouped by label (Human=0, AI=1), and displays a consolidated report
table plus optional detailed analysis (effect sizes, drift, correlations).

Configuration: Edit the GLOBAL CONFIGURATION section below to set your
dataset paths, features, and analysis options.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# GLOBAL CONFIGURATION — Edit these variables as needed
# ============================================================

# Dataset definitions: dict of { "DisplayName": "path/to/file.csv" }
DATASETS = {
    "PAN": "/Users/shushanta/Downloads/XAI-main 6/pan_clef_train.csv",
    "COLING": "/Users/shushanta/Downloads/XAI-main 6/coling_train (1).csv",
    "Ghostbuster": "/Users/shushanta/Downloads/XAI-main 6/codebase_scripts/ghostbuster_dataset_filtered.csv",
}

# Label column name and values
LABEL_COL = "label"
HUMAN_LABEL = 0
AI_LABEL = 1

# Set to True to include detailed analysis (effect sizes, associations, drift)
DETAILED = False

# Set to True to include extended features beyond the default 24
USE_EXTENDED_FEATURES = False

# Set specific features here, or leave as None to auto-detect from CSVs
CUSTOM_FEATURES = None  # e.g. ["word_count", "sentence_count", "hapax_ratio"]


# ============================================================
# Feature Definitions
# ============================================================

DEFAULT_FEATURES = [
    "character_count",
    "word_count",
    "sentence_count",
    "paragraph_count",
    "stopword_count",
    "unique_word_count",
    "sentiment_polarity",
    "sentiment_subjectivity",
    "discourse_marker_count",
    "vocab_size",
    "sentence_complexity",
    "punctuation_count",
    "sentence_length_difference",
    "type_token_ratio",
    "word_entropy",
    "flesch_reading_ease",
    "gzip_ratio",
    "negation_freq",
    "question_stmt_ratio",
    "clause_sentence_ratio",
    "modal_freq",
    "pronoun_ratio",
    "pos_diversity",
    "hapax_ratio",
]

EXTENDED_FEATURES = [
    "sentence_length_variation",
    "repetition_rate",
    "personal_voice_score",
    "emotion_variation",
    "specificity_score",
    "figurative_language_score",
    "paragraph_coherence_consistency",
    "predictability_score",
    "hedge_uncertainty_score",
    "transition_variety_score",
]

FEATURE_DISPLAY_NAMES = {
    "character_count": "Character Count",
    "word_count": "Word Count",
    "sentence_count": "Sentence Count",
    "paragraph_count": "Paragraph Count",
    "stopword_count": "Stopword Count",
    "unique_word_count": "Unique Word Count",
    "sentiment_polarity": "Sentiment Polarity",
    "sentiment_subjectivity": "Sentiment Subjectivity",
    "discourse_marker_count": "Discourse Marker Count",
    "vocab_size": "Vocabulary Size",
    "sentence_complexity": "Sentence Complexity",
    "punctuation_count": "Punctuation Count",
    "sentence_length_difference": "Sentence Length Difference",
    "type_token_ratio": "Type-Token Ratio",
    "word_entropy": "Word Entropy",
    "flesch_reading_ease": "Flesch Reading Ease",
    "gzip_ratio": "Gzip Ratio",
    "negation_freq": "Negation Frequency",
    "question_stmt_ratio": "Question/Statement Ratio",
    "clause_sentence_ratio": "Clause/Sentence Ratio",
    "modal_freq": "Modal Frequency",
    "pronoun_ratio": "Pronoun Ratio",
    "pos_diversity": "POS Diversity",
    "hapax_ratio": "Hapax Ratio",
    "sentence_length_variation": "Sentence Length Variation",
    "repetition_rate": "Repetition Rate",
    "personal_voice_score": "Personal Voice Score",
    "emotion_variation": "Emotion Variation",
    "specificity_score": "Specificity Score",
    "figurative_language_score": "Figurative Language Score",
    "paragraph_coherence_consistency": "Paragraph Coherence Consistency",
    "predictability_score": "Predictability Score",
    "hedge_uncertainty_score": "Hedge/Uncertainty Score",
    "transition_variety_score": "Transition Variety Score",
}


# ============================================================
# Core Analysis Functions
# ============================================================


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load a CSV dataset and validate it has required columns."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    df = pd.read_csv(filepath)

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Dataset '{filepath}' is missing required column: '{LABEL_COL}'"
        )

    return df


def cohens_d(group1: pd.Series, group2: pd.Series) -> float:
    """Compute Cohen's d effect size between two groups."""
    mean1, mean2 = group1.mean(), group2.mean()
    var1, var2 = group1.var(), group2.var()
    n1, n2 = len(group1), len(group2)

    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0:
        return 0.0
    return (mean2 - mean1) / pooled_std


def compute_effect_sizes(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Compute Cohen's d effect size for each feature."""
    human_df = df[df[LABEL_COL] == HUMAN_LABEL]
    ai_df = df[df[LABEL_COL] == AI_LABEL]

    rows = []
    for feat in features:
        if feat not in df.columns:
            continue
        d = cohens_d(human_df[feat].dropna(), ai_df[feat].dropna())
        rows.append(
            {
                "Feature": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "Human_Mean": round(human_df[feat].mean(), 6),
                "AI_Mean": round(ai_df[feat].mean(), 6),
                "Effect_Size_d": round(d, 4),
                "Abs_Effect_Size": round(abs(d), 4),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("Abs_Effect_Size", ascending=False)
        .reset_index(drop=True)
    )


def compute_dataset_drift(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    features: list,
    name1: str = "Dataset1",
    name2: str = "Dataset2",
) -> pd.DataFrame:
    """Compute dataset drift (mean difference) between two datasets."""
    rows = []
    for feat in features:
        if feat not in df1.columns or feat not in df2.columns:
            continue
        mean1 = df1[feat].mean()
        mean2 = df2[feat].mean()
        rows.append(
            {
                "Feature": FEATURE_DISPLAY_NAMES.get(feat, feat),
                f"{name1}_Mean": round(mean1, 6),
                f"{name2}_Mean": round(mean2, 6),
                "Absolute_Drift": round(abs(mean1 - mean2), 6),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("Absolute_Drift", ascending=False)
        .reset_index(drop=True)
    )


def compute_feature_association(
    X: pd.DataFrame, y: pd.Series
) -> pd.DataFrame:
    """Compute feature-label association using Correlation, Mutual Information, and F-score."""
    try:
        from sklearn.feature_selection import mutual_info_classif, f_classif
        from scipy.stats import pearsonr
    except ImportError:
        print(
            "WARNING: scikit-learn and/or scipy not installed. "
            "Skipping feature association analysis."
        )
        return pd.DataFrame()

    X_clean = X.fillna(0)

    mi_scores = mutual_info_classif(X_clean, y, discrete_features=False, random_state=42)
    f_scores, _ = f_classif(X_clean, y)

    rows = []
    for idx, feat in enumerate(X_clean.columns):
        try:
            corr = pearsonr(X_clean[feat], y)[0]
        except Exception:
            corr = 0.0

        rows.append(
            {
                "Feature": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "Correlation": round(corr, 4),
                "Mutual_Information": round(mi_scores[idx], 4),
                "F_Score": round(f_scores[idx], 4),
                "Combined_Rank_Score": round(
                    abs(corr) + mi_scores[idx] + f_scores[idx], 4
                ),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("Combined_Rank_Score", ascending=False)
        .reset_index(drop=True)
    )


# ============================================================
# Report Builders
# ============================================================


def build_summary_report(
    datasets: dict, features: list
) -> pd.DataFrame:
    """
    Build the main summary report: Feature | Dataset1 Human Avg | Dataset1 AI Avg | ...
    """
    report_rows = []

    for feat in features:
        row = {"Feature": FEATURE_DISPLAY_NAMES.get(feat, feat)}

        for ds_name, df in datasets.items():
            if feat not in df.columns:
                row[f"{ds_name} Human Avg"] = np.nan
                row[f"{ds_name} AI Avg"] = np.nan
                continue

            human_vals = df[df[LABEL_COL] == HUMAN_LABEL][feat]
            ai_vals = df[df[LABEL_COL] == AI_LABEL][feat]

            row[f"{ds_name} Human Avg"] = round(human_vals.mean(), 6)
            row[f"{ds_name} AI Avg"] = round(ai_vals.mean(), 6)

        report_rows.append(row)

    return pd.DataFrame(report_rows)


def build_detailed_report(
    datasets: dict, features: list
) -> dict:
    """
    Build detailed analysis: effect sizes, feature associations, and cross-dataset drift.
    Returns a dict of DataFrames keyed by analysis type.
    """
    results = {}

    for ds_name, df in datasets.items():
        # Effect sizes
        results[f"{ds_name}_effect_sizes"] = compute_effect_sizes(df, features)

        # Feature association
        available_features = [f for f in features if f in df.columns]
        X = df[available_features].fillna(0)
        y = df[LABEL_COL]
        results[f"{ds_name}_feature_association"] = compute_feature_association(X, y)

    # Dataset drift (pairwise)
    ds_names = list(datasets.keys())
    for i in range(len(ds_names)):
        for j in range(i + 1, len(ds_names)):
            name1, name2 = ds_names[i], ds_names[j]
            drift_df = compute_dataset_drift(
                datasets[name1], datasets[name2], features, name1, name2
            )
            results[f"drift_{name1}_vs_{name2}"] = drift_df

    return results


# ============================================================
# Display Functions
# ============================================================


def print_section(title: str, char: str = "="):
    """Print a formatted section header."""
    line = char * 70
    print(f"\n{line}")
    print(f"  {title}")
    print(f"{line}")


def display_report(summary_df: pd.DataFrame, detailed: dict = None):
    """Display the full report to stdout."""
    print_section("FEATURE SUMMARY REPORT: Human vs AI Averages by Dataset")
    print()

    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        "display.width", 200,
        "display.float_format", "{:.6f}".format,
    ):
        print(summary_df.to_string(index=False))

    if detailed:
        for key, df in detailed.items():
            if df.empty:
                continue
            title = key.replace("_", " ").title()
            print_section(title, "-")
            with pd.option_context(
                "display.max_rows", None,
                "display.max_columns", None,
                "display.width", 200,
                "display.float_format", "{:.6f}".format,
            ):
                print(df.to_string(index=False))


# ============================================================
# Main
# ============================================================


def main():
    # --------------------------------------------------
    # 1. Load datasets
    # --------------------------------------------------
    loaded_datasets = {}
    for ds_name, filepath in DATASETS.items():
        print(f"Loading dataset '{ds_name}' from: {filepath}")
        df = load_dataset(filepath)

        human_count = (df[LABEL_COL] == HUMAN_LABEL).sum()
        ai_count = (df[LABEL_COL] == AI_LABEL).sum()
        print(f"  -> {len(df)} samples ({human_count} Human, {ai_count} AI)")

        loaded_datasets[ds_name] = df

    # --------------------------------------------------
    # 2. Determine features to analyze
    # --------------------------------------------------
    if CUSTOM_FEATURES:
        features = CUSTOM_FEATURES
    else:
        # Auto-detect: use features present in ALL datasets
        feature_pool = DEFAULT_FEATURES[:]
        if USE_EXTENDED_FEATURES:
            feature_pool += EXTENDED_FEATURES

        features = [
            f for f in feature_pool
            if all(f in df.columns for df in loaded_datasets.values())
        ]

        # Also pick up any extra numeric columns common to all datasets
        all_numeric_cols = [
            set(df.select_dtypes(include=[np.number]).columns)
            for df in loaded_datasets.values()
        ]
        common_numeric = set.intersection(*all_numeric_cols) if all_numeric_cols else set()
        known = set(features + [LABEL_COL])
        skip_cols = {"id", "Unnamed: 0"}
        for col in sorted(common_numeric - known - skip_cols):
            if col not in features:
                features.append(col)

    if not features:
        print("ERROR: No valid features found across the provided datasets.")
        sys.exit(1)

    print(f"\nAnalyzing {len(features)} features across {len(loaded_datasets)} dataset(s).")

    # --------------------------------------------------
    # 3. Build and display the summary report
    # --------------------------------------------------
    summary_df = build_summary_report(loaded_datasets, features)

    # --------------------------------------------------
    # 4. Build detailed reports (optional)
    # --------------------------------------------------
    detailed = None
    if DETAILED:
        print("\nComputing detailed analysis (effect sizes, associations, drift)...")
        detailed = build_detailed_report(loaded_datasets, features)

    # --------------------------------------------------
    # 5. Display
    # --------------------------------------------------
    display_report(summary_df, detailed)

    print("\nDone.")


if __name__ == "__main__":
    main()