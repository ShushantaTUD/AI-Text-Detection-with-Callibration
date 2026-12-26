"""
Train and explain AI-text detectors on raid_data_with_features.csv.

This keeps the same core modeling pipeline as updated_pipeline.py:
XGBoost, Random Forest, Logistic Regression, SVM, confusion matrices,
XGBoost feature importance, and SHAP analysis for the XGBoost model.

Examples:
    python codebase_scripts/training_pipeline_raid.py
    python codebase_scripts/training_pipeline_raid.py --data-csv raid_data_with_features.csv
    python codebase_scripts/training_pipeline_raid.py --skip-shap
"""

from __future__ import annotations

import argparse
import os
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "xdg-cache"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10


FEATURE_NAME_MAPPING = {
    "character_count": "Character Count",
    "word_count": "Word Count",
    "paragraph_count": "Paragraph Count",
    "stopword_count": "Stopword Count",
    "unique_word_count": "Unique Word Count",
    "sentiment_subjectivity": "Sentiment Subjectivity",
    "discourse_marker_count": "Discourse Marker Count",
    "sentence_complexity": "Sentence Complexity",
    "punctuation_count": "Punctuation Count",
    "sentence_length_difference": "Sentence Length Difference",
    "type_token_ratio": "Type-Token Ratio",
    "word_entropy": "Word Entropy",
    "flesch_reading_ease": "Flesch Reading Ease",
    "gzip_ratio": "GZIP Compression Ratio",
    "question_stmt_ratio": "Question-Statement Ratio",
    "clause_sentence_ratio": "Clause-Sentence Ratio",
    "modal_freq": "Modal Verb Frequency",
    "pronoun_ratio": "Pronoun Ratio",
    "pos_diversity": "POS Tag Diversity",
    "hapax_ratio": "Hapax Legomena Ratio",
    "sentence_length_variation": "Sentence Length Variation",
    "repetition_rate": "Repetition Rate",
    "specificity_score": "Specificity Score",
    "figurative_language_score": "Figurative Language Score",
    "paragraph_coherence_consistency": "Paragraph Coherence",
    "transition_variety_score": "Transition Variety",
    "grammatical_mistakes": "Grammatical Mistakes",
    "pos_2gram_variety": "POS 2-gram Variety",
    "pos_3gram_variety": "POS 3-gram Variety",
    "pos_4gram_variety": "POS 4-gram Variety",
}

FEATURES = [
    "character_count",
    "word_count",
    "paragraph_count",
    "stopword_count",
    "unique_word_count",
    "sentiment_subjectivity",
    "discourse_marker_count",
    "sentence_complexity",
    "punctuation_count",
    "sentence_length_difference",
    "type_token_ratio",
    "word_entropy",
    "flesch_reading_ease",
    "gzip_ratio",
    "question_stmt_ratio",
    "clause_sentence_ratio",
    "modal_freq",
    "pronoun_ratio",
    "pos_diversity",
    "hapax_ratio",
    "sentence_length_variation",
    "repetition_rate",
    "specificity_score",
    "figurative_language_score",
    "paragraph_coherence_consistency",
    "transition_variety_score",
    "grammatical_mistakes",
    "pos_2gram_variety",
    "pos_3gram_variety",
    "pos_4gram_variety",
]


class RAIDTextDetectionPipeline:
    def __init__(
        self,
        data_path: str,
        output_dir: str = "raid_model_outputs",
        test_path: str | None = None,
        test_size: float = 0.2,
        random_state: int = 47,
        skip_shap: bool = False,
        max_rows: int | None = None,
    ) -> None:
        self.data_path = Path(data_path)
        self.test_path = Path(test_path) if test_path else None
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.test_size = test_size
        self.random_state = random_state
        self.skip_shap = skip_shap
        self.max_rows = max_rows
        self.target = "label"
        self.models = {}
        self.results = []
        self.predictions = {}
        self.prediction_probabilities = {}
        self.text_column = None

    def get_readable_feature_names(self) -> list[str]:
        return [FEATURE_NAME_MAPPING.get(feature, feature) for feature in FEATURES]

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.target not in df.columns:
            if "model" not in df.columns:
                raise ValueError("Dataset must contain either 'label' or 'model'.")
            df = df.copy()
            df[self.target] = (df["model"].astype(str).str.lower() != "human").astype(int)

        missing = [feature for feature in FEATURES if feature not in df.columns]
        if missing:
            raise ValueError(
                "The dataset is missing required feature columns. Run "
                f"create_features_raid.py first. Missing: {missing}"
            )

        df = df.copy()
        df[FEATURES] = (
            df[FEATURES]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )
        df[self.target] = df[self.target].astype(int)
        return df

    def _limit_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.max_rows is None or len(df) <= self.max_rows:
            return df
        return (
            df.groupby(self.target, group_keys=False)
            .apply(
                lambda group: group.sample(
                    n=min(len(group), max(1, self.max_rows // df[self.target].nunique())),
                    random_state=self.random_state,
                )
            )
            .sample(frac=1.0, random_state=self.random_state)
            .head(self.max_rows)
            .reset_index(drop=True)
        )

    def _detect_text_column(self, df: pd.DataFrame) -> str | None:
        candidates = [
            "text",
            "generation",
            "generated_text",
            "content",
            "document",
            "body",
            "passage",
        ]
        for column in candidates:
            if column in df.columns:
                return column
        object_columns = [
            column
            for column in df.columns
            if df[column].dtype == "object" and column not in FEATURES and column != self.target
        ]
        return object_columns[0] if object_columns else None

    def load_data(self) -> "RAIDTextDetectionPipeline":
        print("=" * 80)
        print("LOADING RAID FEATURE DATA")
        print("=" * 80)

        if not self.data_path.exists():
            raise FileNotFoundError(f"Training data not found: {self.data_path}")

        train_df = self._limit_rows(self._prepare_dataframe(pd.read_csv(self.data_path)))
        self.text_column = self._detect_text_column(train_df)

        if self.test_path:
            if not self.test_path.exists():
                raise FileNotFoundError(f"Test data not found: {self.test_path}")
            test_df = self._limit_rows(self._prepare_dataframe(pd.read_csv(self.test_path)))
        else:
            train_df, test_df = train_test_split(
                train_df,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=train_df[self.target],
            )

        self.train_df = train_df.reset_index(drop=True)
        self.test_df = test_df.reset_index(drop=True)
        self.X_train = self.train_df[FEATURES]
        self.y_train = self.train_df[self.target]
        self.X_test = self.test_df[FEATURES]
        self.y_test = self.test_df[self.target]

        print(f"Training data shape: {self.train_df.shape}")
        print(f"Test data shape: {self.test_df.shape}")
        print(f"Number of features: {len(FEATURES)}")
        print("Class distribution (training):")
        print(self.y_train.value_counts().sort_index().to_string())
        print("Class distribution (test):")
        print(self.y_test.value_counts().sort_index().to_string())
        if self.text_column:
            print(f"Text column detected: {self.text_column}")
        return self

    def define_models(self) -> "RAIDTextDetectionPipeline":
        self.models = {
            "XGBoost": XGBClassifier(
                eval_metric="logloss",
                random_state=self.random_state,
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                use_label_encoder=False,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1,
            ),
            "Logistic Regression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(random_state=self.random_state, max_iter=1000),
                    ),
                ]
            ),
            "SVM": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        SVC(probability=True, random_state=self.random_state, kernel="rbf"),
                    ),
                ]
            ),
        }
        print(f"Defined {len(self.models)} models: {list(self.models.keys())}")
        return self

    def train_models(self) -> "RAIDTextDetectionPipeline":
        print("=" * 80)
        print("TRAINING MODELS")
        print("=" * 80)

        for model_name, model in self.models.items():
            print(f"Training: {model_name}")
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            self.predictions[model_name] = y_pred

            if hasattr(model, "predict_proba"):
                self.prediction_probabilities[model_name] = model.predict_proba(self.X_test)[:, 1]

            cm = confusion_matrix(self.y_test, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            result = {
                "Model": model_name,
                "Accuracy": accuracy_score(self.y_test, y_pred),
                "Precision": precision_score(self.y_test, y_pred, zero_division=0),
                "Recall": recall_score(self.y_test, y_pred, zero_division=0),
                "F1 Score": f1_score(self.y_test, y_pred, zero_division=0),
                "False Positive Rate": fp / (fp + tn) if (fp + tn) else 0.0,
                "False Negative Rate": fn / (fn + tp) if (fn + tp) else 0.0,
            }
            self.results.append(result)

            model_path = self.output_dir / f"{model_name.replace(' ', '_')}_model.joblib"
            joblib.dump(model, model_path)

            report_path = self.output_dir / (
                f"classification_report_{model_name.replace(' ', '_')}.txt"
            )
            report_path.write_text(
                classification_report(
                    self.y_test,
                    y_pred,
                    target_names=["Human", "AI-Generated"],
                    zero_division=0,
                )
            )

            print(
                f"  Accuracy={result['Accuracy']:.4f} "
                f"Precision={result['Precision']:.4f} "
                f"Recall={result['Recall']:.4f} "
                f"F1={result['F1 Score']:.4f}"
            )

        self.results_df = pd.DataFrame(self.results)
        self.results_df.to_csv(self.output_dir / "model_results.csv", index=False)
        print("Training complete.")
        print(self.results_df.to_string(index=False))
        return self

    def save_predictions(self) -> "RAIDTextDetectionPipeline":
        pred_df = self.test_df.copy()
        for model_name, y_pred in self.predictions.items():
            key = model_name.lower().replace(" ", "_")
            pred_df[f"{key}_prediction"] = y_pred
            if model_name in self.prediction_probabilities:
                pred_df[f"{key}_prob_ai"] = self.prediction_probabilities[model_name]
        pred_df.to_csv(self.output_dir / "test_predictions.csv", index=False)
        return self

    def plot_confusion_matrices(self) -> "RAIDTextDetectionPipeline":
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        for idx, (model_name, y_pred) in enumerate(self.predictions.items()):
            cm = confusion_matrix(self.y_test, y_pred, labels=[0, 1])
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=["Human", "AI-Generated"],
            )
            disp.plot(cmap="Blues", ax=axes[idx], colorbar=False)
            axes[idx].set_title(model_name, fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(self.output_dir / "confusion_matrices.png", bbox_inches="tight")
        plt.close()
        return self

    def plot_xgboost_importance(self) -> "RAIDTextDetectionPipeline":
        xgb_model = self.models["XGBoost"]
        importance_df = pd.DataFrame(
            {
                "Feature": self.get_readable_feature_names(),
                "feature_code": FEATURES,
                "Importance": xgb_model.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
        importance_df.to_csv(self.output_dir / "xgboost_feature_importance.csv", index=False)

        plot_data = importance_df.head(30).sort_values("Importance", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 12))
        ax.barh(range(len(plot_data)), plot_data["Importance"], color="steelblue")
        ax.set_yticks(range(len(plot_data)))
        ax.set_yticklabels(plot_data["Feature"])
        ax.set_xlabel("Importance", fontsize=12, fontweight="bold")
        ax.set_title("XGBoost Feature Importances", fontsize=14, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / "xgboost_feature_importance.png", bbox_inches="tight")
        plt.close()
        return self

    def _create_shap_explainer(self, model, background: pd.DataFrame):
        strategies = [
            lambda: shap.TreeExplainer(model, model_output="raw"),
            lambda: shap.TreeExplainer(model, feature_perturbation="tree_path_dependent"),
        ]
        for strategy in strategies:
            try:
                return strategy()
            except Exception:
                continue

        def predict_fn(values):
            frame = pd.DataFrame(values, columns=FEATURES)
            return model.predict_proba(frame)[:, 1]

        masker = shap.maskers.Independent(background, max_samples=min(100, len(background)))
        return shap.Explainer(predict_fn, masker)

    def comprehensive_shap_analysis(
        self, sample_indices: list[int] | None = None
    ) -> "RAIDTextDetectionPipeline":
        if self.skip_shap:
            print("Skipping SHAP analysis.")
            return self

        sample_indices = sample_indices or [0, 1, 2, 5, 10]
        viz_dir = self.output_dir / "shap_visualizations"
        viz_dir.mkdir(exist_ok=True)

        xgb_model = self.models["XGBoost"]
        sample_size = min(500, len(self.X_test))
        X_sample = self.X_test.iloc[:sample_size].copy()
        readable_names = self.get_readable_feature_names()

        try:
            explainer = self._create_shap_explainer(xgb_model, X_sample)
            shap_values = explainer(X_sample)
        except Exception as exc:
            print(f"SHAP analysis failed and will be skipped: {exc}")
            return self

        values = shap_values.values
        if values.ndim == 3:
            values = values[:, :, 1]

        try:
            shap.summary_plot(
                values,
                X_sample,
                feature_names=readable_names,
                plot_type="bar",
                show=False,
                max_display=20,
            )
            plt.title("Global Feature Importance", fontsize=14, fontweight="bold")
            plt.tight_layout()
            plt.savefig(viz_dir / "01_global_importance_bar.png", bbox_inches="tight")
            plt.close()
        except Exception as exc:
            print(f"Global SHAP bar plot failed: {exc}")

        try:
            shap.summary_plot(
                values,
                X_sample,
                feature_names=readable_names,
                show=False,
                max_display=25,
            )
            plt.title("SHAP Summary Plot", fontsize=14, fontweight="bold")
            plt.tight_layout()
            plt.savefig(viz_dir / "02_summary_beeswarm.png", bbox_inches="tight")
            plt.close()
        except Exception as exc:
            print(f"SHAP beeswarm plot failed: {exc}")

        self._save_sample_shap_outputs(
            sample_indices=sample_indices,
            shap_values=shap_values,
            shap_array=values,
            readable_names=readable_names,
            viz_dir=viz_dir,
        )
        return self

    def _save_sample_shap_outputs(
        self,
        sample_indices: list[int],
        shap_values,
        shap_array: np.ndarray,
        readable_names: list[str],
        viz_dir: Path,
    ) -> None:
        for sample_idx in sample_indices:
            if sample_idx >= len(self.X_test) or sample_idx >= len(shap_array):
                continue

            sample = self.X_test.iloc[sample_idx : sample_idx + 1]
            pred_label = self.predictions["XGBoost"][sample_idx]
            true_label = self.y_test.iloc[sample_idx]
            pred_proba = self.models["XGBoost"].predict_proba(sample)[0]
            shap_vals = shap_array[sample_idx]

            try:
                feature_df = pd.DataFrame(
                    {
                        "Feature": readable_names,
                        "feature_code": FEATURES,
                        "Value": sample.values[0],
                        "SHAP Value": shap_vals,
                        "Abs SHAP": np.abs(shap_vals),
                    }
                ).sort_values("Abs SHAP", ascending=False)
                feature_df.to_csv(viz_dir / f"sample_{sample_idx}_features.csv", index=False)

                top_indices = np.argsort(np.abs(shap_vals))[-15:]
                fig, ax = plt.subplots(figsize=(10, 8))
                colors = ["#b64040" if shap_vals[i] > 0 else "#3568a8" for i in top_indices]
                ax.barh(range(len(top_indices)), shap_vals[top_indices], color=colors)
                ax.set_yticks(range(len(top_indices)))
                ax.set_yticklabels([readable_names[i] for i in top_indices])
                ax.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
                ax.set_xlabel("SHAP Value")
                ax.set_title(
                    "Sample "
                    f"{sample_idx}: true={true_label}, pred={pred_label}, "
                    f"confidence={pred_proba[pred_label]:.3f}"
                )
                plt.tight_layout()
                plt.savefig(viz_dir / f"sample_{sample_idx}_bar.png", bbox_inches="tight")
                plt.close()

                if self.text_column and self.text_column in self.test_df.columns:
                    text_path = viz_dir / f"sample_{sample_idx}_text.txt"
                    text_path.write_text(str(self.test_df.iloc[sample_idx][self.text_column]))

                if hasattr(shap_values, "__getitem__"):
                    shap.plots.waterfall(shap_values[sample_idx], show=False, max_display=15)
                    plt.tight_layout()
                    plt.savefig(
                        viz_dir / f"sample_{sample_idx}_waterfall.png",
                        bbox_inches="tight",
                    )
                    plt.close()
            except Exception as exc:
                print(f"Sample SHAP output failed for index {sample_idx}: {exc}")

    def run_complete_pipeline(self) -> "RAIDTextDetectionPipeline":
        self.load_data()
        self.define_models()
        self.train_models()
        self.save_predictions()
        self.plot_confusion_matrices()
        self.plot_xgboost_importance()
        self.comprehensive_shap_analysis()
        print(f"All outputs saved to: {self.output_dir.resolve()}")
        return self


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-csv", default="raid_data_with_features.csv")
    parser.add_argument("--test-csv", default=None)
    parser.add_argument("--output-dir", default="raid_model_outputs")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=47)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--skip-shap", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    pipeline = RAIDTextDetectionPipeline(
        data_path=args.data_csv,
        test_path=args.test_csv,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        skip_shap=args.skip_shap,
        max_rows=args.max_rows,
    )
    pipeline.run_complete_pipeline()


if __name__ == "__main__":
    main()
