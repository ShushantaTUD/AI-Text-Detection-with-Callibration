"""
AI-Generated Text Detection Model Training and SHAP Analysis
==============================================================
ENHANCED VERSION: Comprehensive SHAP visualizations with human-readable labels
+ Targeted False Positive / False Negative analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import joblib

# ML libraries
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# Statistical testing
from scipy.stats import ttest_rel, wilcoxon
from itertools import combinations

# XGBoost
from xgboost import XGBClassifier
import xgboost as xgb

# SHAP
import shap

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10


class AITextDetectionPipeline:
    """Complete pipeline for AI text detection model training and analysis"""
    
    # Feature name mapping: code_name -> Human Readable Name
    FEATURE_NAME_MAPPING = {
        'character_count': 'Character Count',
        'word_count': 'Word Count',
        'paragraph_count': 'Paragraph Count',
        'stopword_count': 'Stopword Count',
        'unique_word_count': 'Unique Word Count',
        'sentiment_subjectivity': 'Sentiment Subjectivity',
        'discourse_marker_count': 'Discourse Marker Count',
        'sentence_complexity': 'Sentence Complexity',
        'punctuation_count': 'Punctuation Count',
        'sentence_length_difference': 'Sentence Length Difference',
        'type_token_ratio': 'Type-Token Ratio',
        'word_entropy': 'Word Entropy',
        'flesch_reading_ease': 'Flesch Reading Ease',
        'gzip_ratio': 'GZIP Compression Ratio',
        'question_stmt_ratio': 'Question-Statement Ratio',
        'clause_sentence_ratio': 'Clause-Sentence Ratio',
        'modal_freq': 'Modal Verb Frequency',
        'pronoun_ratio': 'Pronoun Ratio',
        'pos_diversity': 'POS Tag Diversity',
        'hapax_ratio': 'Hapax Legomena Ratio',
        'sentence_length_variation': 'Sentence Length Variation',
        'repetition_rate': 'Repetition Rate',
        'specificity_score': 'Specificity Score',
        'figurative_language_score': 'Figurative Language Score',
        'paragraph_coherence_consistency': 'Paragraph Coherence',
        'transition_variety_score': 'Transition Variety',
        'grammatical_mistakes': 'Grammatical Mistakes',
        'pos_2gram_variety': 'POS 2-gram Variety',
        'pos_3gram_variety': 'POS 3-gram Variety',
        'pos_4gram_variety': 'POS 4-gram Variety'
    }
    
    def __init__(self, train_path, test_path, output_dir='./outputs'):
        """
        Initialize the pipeline
        
        Args:
            train_path: Path to training CSV file
            test_path: Path to test CSV file
            output_dir: Directory to save outputs
        """
        self.train_path = train_path
        self.test_path = test_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Feature definitions
        self.FEATURES = [
            'character_count', 'word_count', 'paragraph_count', 'stopword_count',
            'unique_word_count', 'sentiment_subjectivity', 'discourse_marker_count',
            'sentence_complexity', 'punctuation_count', 'sentence_length_difference',
            'type_token_ratio', 'word_entropy', 'flesch_reading_ease', 'gzip_ratio',
            'question_stmt_ratio', 'clause_sentence_ratio', 'modal_freq', 'pronoun_ratio',
            'pos_diversity', 'hapax_ratio', 'sentence_length_variation', 'repetition_rate',
            'specificity_score', 'figurative_language_score', 'paragraph_coherence_consistency',
            'transition_variety_score', 'grammatical_mistakes', 'pos_2gram_variety',
            'pos_3gram_variety', 'pos_4gram_variety'
        ]
        self.TARGET = 'label'
        
        self.models = {}
        self.results = []
        self.predictions = {}
        
    def get_readable_feature_names(self):
        """Get list of human-readable feature names in order"""
        return [self.FEATURE_NAME_MAPPING.get(f, f) for f in self.FEATURES]
    
    def load_data(self):
        """Load and prepare training and test data"""
        print("=" * 80)
        print("LOADING DATA")
        print("=" * 80)
        
        self.train_df = pd.read_csv(self.train_path)
        self.test_df = pd.read_csv(self.test_path)
        
        print(f"\nTraining data shape: {self.train_df.shape}")
        print(f"Test data shape: {self.test_df.shape}")
        
        # Prepare features and labels
        self.X_train = self.train_df[self.FEATURES]
        self.y_train = self.train_df[self.TARGET]
        self.X_test = self.test_df[self.FEATURES]
        self.y_test = self.test_df[self.TARGET]
        
        print(f"\nNumber of features: {len(self.FEATURES)}")
        print(f"Training samples: {len(self.X_train)}")
        print(f"Test samples: {len(self.X_test)}")
        print(f"\nClass distribution (training):")
        print(self.y_train.value_counts())
        print(f"\nClass distribution (test):")
        print(self.y_test.value_counts())
        
        # Check for missing values
        train_missing = self.X_train.isnull().sum().sum()
        test_missing = self.X_test.isnull().sum().sum()
        print(f"\nMissing values - Train: {train_missing}, Test: {test_missing}")
        
        # Detect text column for sample storage
        self.text_column = None
        candidate_text_cols = ['text', 'Text', 'content', 'Content',
                               'document', 'body', 'essay', 'writing',
                               'passage', 'sample', 'input']
        for col in candidate_text_cols:
            if col in self.test_df.columns:
                self.text_column = col
                break
        # Fallback: first object/string column that isn't the label
        if self.text_column is None:
            obj_cols = [c for c in self.test_df.columns
                        if self.test_df[c].dtype == 'object'
                        and c != self.TARGET
                        and c not in self.FEATURES]
            if obj_cols:
                self.text_column = obj_cols[0]
        
        if self.text_column:
            print(f"Text column detected: '{self.text_column}'")
        else:
            print("⚠️  No text column found — sample text files will not be saved.")
        
        return self
    
    def define_models(self):
        """Define the ML models to train"""
        self.models = {
            'XGBoost': XGBClassifier(
                eval_metric='logloss',
                random_state=47,
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                use_label_encoder=False
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=47,
                n_jobs=-1
            ),
            'Logistic Regression': Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', LogisticRegression(
                    random_state=47,
                    max_iter=1000
                ))
            ]),
            'SVM': Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', SVC(
                    probability=True,
                    random_state=47,
                    kernel='rbf'
                ))
            ])
        }
        
        print(f"\nDefined {len(self.models)} models: {list(self.models.keys())}")
        return self
    
    def train_models(self):
        """Train all models and evaluate performance"""
        print("\n" + "=" * 80)
        print("TRAINING MODELS")
        print("=" * 80)
        
        for model_name, model in self.models.items():
            print(f"\n{'─' * 80}")
            print(f"Training: {model_name}")
            print(f"{'─' * 80}")
            
            # Train the model
            model.fit(self.X_train, self.y_train)
            
            # Predict on test data
            y_pred = model.predict(self.X_test)
            self.predictions[model_name] = y_pred
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            # Store results
            self.results.append({
                'Model': model_name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1 Score': f1
            })
            
            # Print metrics
            print(f"\nResults:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1 Score:  {f1:.4f}")
            
            # Save the model
            model_path = self.output_dir / f"{model_name.replace(' ', '_')}_model.joblib"
            joblib.dump(model, model_path)
            print(f"\nModel saved to: {model_path}")
        
        # Create results dataframe
        self.results_df = pd.DataFrame(self.results)
        
        print("\n" + "=" * 80)
        print("TRAINING COMPLETE - RESULTS SUMMARY")
        print("=" * 80)
        print(self.results_df.to_string(index=False))
        
        # Save results
        results_path = self.output_dir / "model_results.csv"
        self.results_df.to_csv(results_path, index=False)
        print(f"\nResults saved to: {results_path}")
        
        return self

    # ===================================================================
    # K-FOLD CROSS-VALIDATION
    # ===================================================================

    def kfold_cross_validation(self, n_folds=10):
        """
        Perform stratified K-fold cross-validation on the TRAINING data
        for all models, collecting per-fold Accuracy, Precision, Recall,
        F1, and ROC-AUC.

        Args:
            n_folds: number of folds (default 10)

        Stores:
            self.cv_results: dict  {model_name: DataFrame with per-fold metrics}
            self.cv_summary: DataFrame  with mean ± std per model per metric
        """
        print("\n" + "=" * 80)
        print(f"STRATIFIED {n_folds}-FOLD CROSS-VALIDATION")
        print("=" * 80)

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=47)
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']

        self.cv_results = {}   # per-fold scores
        self.cv_summary = []   # summary rows

        for model_name, model_template in self.models.items():
            print(f"\n{'─' * 80}")
            print(f"Cross-validating: {model_name}")
            print(f"{'─' * 80}")

            fold_scores = {m: [] for m in metric_names}

            for fold_idx, (train_idx, val_idx) in enumerate(
                    skf.split(self.X_train, self.y_train), 1):

                X_tr = self.X_train.iloc[train_idx]
                y_tr = self.y_train.iloc[train_idx]
                X_val = self.X_train.iloc[val_idx]
                y_val = self.y_train.iloc[val_idx]

                # Clone so each fold gets a fresh model
                model_clone = clone(model_template)
                model_clone.fit(X_tr, y_tr)

                y_pred = model_clone.predict(X_val)

                # ROC-AUC needs probabilities
                try:
                    y_proba = model_clone.predict_proba(X_val)[:, 1]
                    auc = roc_auc_score(y_val, y_proba)
                except Exception:
                    auc = np.nan

                fold_scores['Accuracy'].append(accuracy_score(y_val, y_pred))
                fold_scores['Precision'].append(
                    precision_score(y_val, y_pred, zero_division=0))
                fold_scores['Recall'].append(
                    recall_score(y_val, y_pred, zero_division=0))
                fold_scores['F1'].append(
                    f1_score(y_val, y_pred, zero_division=0))
                fold_scores['ROC-AUC'].append(auc)

            # Build per-fold DataFrame
            fold_df = pd.DataFrame(fold_scores)
            fold_df.index = [f'Fold {i}' for i in range(1, n_folds + 1)]
            fold_df.index.name = 'Fold'
            self.cv_results[model_name] = fold_df

            # Print per-fold table
            print(f"\n{model_name} — Per-Fold Results:")
            print(fold_df.to_string(float_format='%.4f'))

            # Compute summary
            for metric in metric_names:
                vals = fold_df[metric].dropna()
                self.cv_summary.append({
                    'Model': model_name,
                    'Metric': metric,
                    'Mean': vals.mean(),
                    'Std': vals.std(),
                    'Min': vals.min(),
                    'Max': vals.max(),
                })

            print(f"\n{model_name} — Summary:")
            for metric in metric_names:
                vals = fold_df[metric].dropna()
                print(f"  {metric:12s}: {vals.mean():.4f} ± {vals.std():.4f}  "
                      f"[{vals.min():.4f} – {vals.max():.4f}]")

        self.cv_summary_df = pd.DataFrame(self.cv_summary)

        # ---- Print compact comparison table ----
        print("\n" + "=" * 80)
        print(f"{n_folds}-FOLD CV SUMMARY  (Mean ± Std)")
        print("=" * 80)

        pivot = self.cv_summary_df.pivot(
            index='Model', columns='Metric', values='Mean'
        )[metric_names]
        pivot_std = self.cv_summary_df.pivot(
            index='Model', columns='Metric', values='Std'
        )[metric_names]

        display_rows = []
        for model in pivot.index:
            row = {'Model': model}
            for metric in metric_names:
                row[metric] = (f"{pivot.loc[model, metric]:.4f} "
                               f"± {pivot_std.loc[model, metric]:.4f}")
            display_rows.append(row)
        display_df = pd.DataFrame(display_rows)
        print(display_df.to_string(index=False))

        # ---- Save CSVs ----
        for model_name, fold_df in self.cv_results.items():
            safe = model_name.replace(' ', '_')
            path = self.output_dir / f"cv_{safe}_per_fold.csv"
            fold_df.to_csv(path)
            print(f"\nPer-fold scores saved: {path.name}")

        summary_path = self.output_dir / "cv_summary.csv"
        self.cv_summary_df.to_csv(summary_path, index=False)
        print(f"Summary saved: {summary_path.name}")

        # ---- Box-plot of F1 across folds ----
        self._plot_cv_boxplots(metric_names)

        return self

    def _plot_cv_boxplots(self, metric_names):
        """Box-plots comparing per-fold metric distributions across models."""
        try:
            n_metrics = len(metric_names)
            fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))
            if n_metrics == 1:
                axes = [axes]

            model_names = list(self.cv_results.keys())
            palette = sns.color_palette("Set2", len(model_names))

            for ax, metric in zip(axes, metric_names):
                data_for_plot = []
                for mn in model_names:
                    vals = self.cv_results[mn][metric].dropna().values
                    for v in vals:
                        data_for_plot.append({'Model': mn, metric: v})
                plot_df = pd.DataFrame(data_for_plot)

                sns.boxplot(data=plot_df, x='Model', y=metric, ax=ax,
                            palette=palette, width=0.5)
                sns.stripplot(data=plot_df, x='Model', y=metric, ax=ax,
                              color='black', size=3, alpha=0.6)
                ax.set_title(metric, fontsize=12, fontweight='bold')
                ax.set_xlabel('')
                ax.tick_params(axis='x', rotation=25)
                ax.grid(axis='y', alpha=0.3)

            plt.suptitle('K-Fold Cross-Validation: Per-Fold Metric Distributions',
                         fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()

            path = self.output_dir / "cv_metric_boxplots.png"
            plt.savefig(path, bbox_inches='tight')
            plt.close()
            print(f"\n✅ CV box-plots saved: {path.name}")
        except Exception as e:
            print(f"❌ CV box-plot failed: {e}")

    # ===================================================================
    # STATISTICAL TESTING
    # ===================================================================

    def statistical_testing(self, primary_metric='F1', alpha=0.05):
        """
        Perform pairwise statistical tests on cross-validation results.

        For each pair of models, runs:
          1. Paired t-test  (parametric, assumes normal difference distribution)
          2. Wilcoxon signed-rank test  (non-parametric alternative)

        Also identifies the best model and reports significance vs all others.

        Args:
            primary_metric: which CV metric to use for pairwise comparison
            alpha: significance level (default 0.05)

        Requires:
            self.cv_results populated by kfold_cross_validation()
        """
        print("\n" + "=" * 80)
        print(f"STATISTICAL SIGNIFICANCE TESTING  (metric: {primary_metric}, α={alpha})")
        print("=" * 80)

        if not hasattr(self, 'cv_results') or not self.cv_results:
            print("❌ No cross-validation results found. Run kfold_cross_validation() first.")
            return self

        model_names = list(self.cv_results.keys())
        n_models = len(model_names)

        if n_models < 2:
            print("⚠️  Need at least 2 models for pairwise comparison.")
            return self

        # ---- Collect per-fold scores for chosen metric ----
        scores = {}
        for mn in model_names:
            scores[mn] = self.cv_results[mn][primary_metric].dropna().values

        # ---- Pairwise tests ----
        print(f"\n{'─' * 80}")
        print(f"Pairwise Comparisons  ({primary_metric})")
        print(f"{'─' * 80}")

        pairwise_rows = []

        for model_a, model_b in combinations(model_names, 2):
            a_scores = scores[model_a]
            b_scores = scores[model_b]

            mean_a = a_scores.mean()
            mean_b = b_scores.mean()
            diff = mean_a - mean_b

            # Paired t-test
            t_stat, t_pval = ttest_rel(a_scores, b_scores)

            # Wilcoxon signed-rank test
            try:
                w_stat, w_pval = wilcoxon(a_scores, b_scores)
            except ValueError:
                # wilcoxon fails if all differences are zero
                w_stat, w_pval = np.nan, 1.0

            sig_t = '✅ Yes' if t_pval < alpha else '❌ No'
            sig_w = '✅ Yes' if w_pval < alpha else '❌ No'

            pairwise_rows.append({
                'Model A': model_a,
                'Model B': model_b,
                f'Mean {primary_metric} A': mean_a,
                f'Mean {primary_metric} B': mean_b,
                'Difference (A−B)': diff,
                't-statistic': t_stat,
                't-test p-value': t_pval,
                f't-test Sig (α={alpha})': sig_t,
                'Wilcoxon W': w_stat,
                'Wilcoxon p-value': w_pval,
                f'Wilcoxon Sig (α={alpha})': sig_w,
            })

            print(f"\n  {model_a}  vs  {model_b}")
            print(f"    Mean {primary_metric}: {mean_a:.4f}  vs  {mean_b:.4f}  "
                  f"(Δ = {diff:+.4f})")
            print(f"    Paired t-test:   t={t_stat:+.4f},  p={t_pval:.6f}  {sig_t}")
            print(f"    Wilcoxon test:   W={w_stat:.1f},   p={w_pval:.6f}  {sig_w}")

        self.pairwise_df = pd.DataFrame(pairwise_rows)

        # ---- Identify best model ----
        mean_scores = {mn: scores[mn].mean() for mn in model_names}
        best_model = max(mean_scores, key=mean_scores.get)

        print(f"\n{'─' * 80}")
        print(f"Best Model by Mean {primary_metric}: {best_model} "
              f"({mean_scores[best_model]:.4f})")
        print(f"{'─' * 80}")

        # ---- Paper-ready summary table ----
        print(f"\n{'─' * 80}")
        print(f"📝 Paper-Ready Summary Table")
        print(f"{'─' * 80}")

        paper_rows = []
        for mn in model_names:
            row = {
                'Model': mn,
                f'Mean {primary_metric}': f"{scores[mn].mean():.4f}",
                f'Std {primary_metric}': f"{scores[mn].std():.4f}",
            }
            if mn == best_model:
                row['p-value (vs best)'] = '—'
                row['Significant?'] = '(reference)'
            else:
                # Find the pairwise row for this model vs the best
                mask = (
                    ((self.pairwise_df['Model A'] == best_model) &
                     (self.pairwise_df['Model B'] == mn)) |
                    ((self.pairwise_df['Model A'] == mn) &
                     (self.pairwise_df['Model B'] == best_model))
                )
                if mask.any():
                    p_t = self.pairwise_df.loc[mask, 't-test p-value'].values[0]
                    p_w = self.pairwise_df.loc[mask, 'Wilcoxon p-value'].values[0]
                    row['p-value (t-test vs best)'] = f"{p_t:.6f}"
                    row['p-value (Wilcoxon vs best)'] = f"{p_w:.6f}"
                    row['Significant?'] = 'Yes' if p_t < alpha else 'No'
                else:
                    row['p-value (t-test vs best)'] = 'N/A'
                    row['p-value (Wilcoxon vs best)'] = 'N/A'
                    row['Significant?'] = 'N/A'
            paper_rows.append(row)

        self.paper_table_df = pd.DataFrame(paper_rows)
        print(self.paper_table_df.to_string(index=False))

        # ---- Run tests for ALL metrics (comprehensive table) ----
        print(f"\n{'─' * 80}")
        print("📝 Full Multi-Metric Statistical Comparison (vs Best per Metric)")
        print(f"{'─' * 80}")

        all_metric_rows = []
        metrics_to_test = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']

        for metric in metrics_to_test:
            m_scores = {}
            for mn in model_names:
                vals = self.cv_results[mn][metric].dropna().values
                m_scores[mn] = vals

            m_means = {mn: m_scores[mn].mean() for mn in model_names}
            m_best = max(m_means, key=m_means.get)

            for mn in model_names:
                row = {
                    'Metric': metric,
                    'Model': mn,
                    'Mean': m_scores[mn].mean(),
                    'Std': m_scores[mn].std(),
                    'Best?': '★' if mn == m_best else '',
                }
                if mn != m_best:
                    _, p_t = ttest_rel(m_scores[m_best], m_scores[mn])
                    try:
                        _, p_w = wilcoxon(m_scores[m_best], m_scores[mn])
                    except ValueError:
                        p_w = 1.0
                    row['p (t-test vs best)'] = p_t
                    row['p (Wilcoxon vs best)'] = p_w
                    row['Sig?'] = 'Yes' if p_t < alpha else 'No'
                else:
                    row['p (t-test vs best)'] = np.nan
                    row['p (Wilcoxon vs best)'] = np.nan
                    row['Sig?'] = 'ref'
                all_metric_rows.append(row)

        self.full_stat_df = pd.DataFrame(all_metric_rows)
        print(self.full_stat_df.to_string(index=False, float_format='%.4f',
                                           na_rep='—'))

        # ---- Save all tables ----
        pw_path = self.output_dir / "statistical_pairwise_tests.csv"
        self.pairwise_df.to_csv(pw_path, index=False)
        print(f"\n✅ Pairwise tests saved: {pw_path.name}")

        paper_path = self.output_dir / "statistical_paper_table.csv"
        self.paper_table_df.to_csv(paper_path, index=False)
        print(f"✅ Paper-ready table saved: {paper_path.name}")

        full_path = self.output_dir / "statistical_full_multi_metric.csv"
        self.full_stat_df.to_csv(full_path, index=False)
        print(f"✅ Full multi-metric table saved: {full_path.name}")

        # ---- Visualization: significance heatmap ----
        self._plot_significance_heatmap(scores, model_names, primary_metric, alpha)

        # ---- Visualization: CV scores with confidence intervals ----
        self._plot_cv_confidence_intervals(scores, model_names, primary_metric)

        return self

    def _plot_significance_heatmap(self, scores, model_names, metric, alpha):
        """Heatmap of pairwise t-test p-values."""
        try:
            n = len(model_names)
            p_matrix = np.ones((n, n))

            for i, j in combinations(range(n), 2):
                _, p = ttest_rel(scores[model_names[i]], scores[model_names[j]])
                p_matrix[i, j] = p
                p_matrix[j, i] = p

            # Mask the diagonal
            np.fill_diagonal(p_matrix, np.nan)

            fig, ax = plt.subplots(figsize=(8, 6))
            mask = np.eye(n, dtype=bool)
            sns.heatmap(
                p_matrix, annot=True, fmt='.4f',
                xticklabels=model_names, yticklabels=model_names,
                cmap='RdYlGn_r', vmin=0, vmax=0.1,
                mask=mask, linewidths=0.5, ax=ax,
                cbar_kws={'label': 'p-value (paired t-test)'}
            )
            # Highlight significance threshold
            for i in range(n):
                for j in range(n):
                    if i != j and p_matrix[i, j] < alpha:
                        ax.add_patch(plt.Rectangle(
                            (j, i), 1, 1, fill=False,
                            edgecolor='black', linewidth=2
                        ))

            ax.set_title(
                f'Pairwise Significance (Paired t-test, {metric})\n'
                f'Bold border = significant at α={alpha}',
                fontsize=13, fontweight='bold', pad=15
            )
            plt.tight_layout()
            path = self.output_dir / "statistical_significance_heatmap.png"
            plt.savefig(path, bbox_inches='tight')
            plt.close()
            print(f"\n✅ Significance heatmap saved: {path.name}")
        except Exception as e:
            print(f"❌ Significance heatmap failed: {e}")

    def _plot_cv_confidence_intervals(self, scores, model_names, metric):
        """Bar chart with 95% confidence intervals from CV folds."""
        try:
            means = [scores[mn].mean() for mn in model_names]
            stds = [scores[mn].std() for mn in model_names]
            n_folds = len(scores[model_names[0]])
            # 95% CI: mean ± 1.96 * std / sqrt(k)
            ci95 = [1.96 * s / np.sqrt(n_folds) for s in stds]

            fig, ax = plt.subplots(figsize=(8, 5))
            colors = sns.color_palette("Set2", len(model_names))
            bars = ax.bar(model_names, means, yerr=ci95, capsize=8,
                          color=colors, edgecolor='black', linewidth=0.8)

            # Annotate bars
            for bar, m, c in zip(bars, means, ci95):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + c + 0.002,
                        f'{m:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

            ax.set_ylabel(f'Mean {metric}', fontsize=12, fontweight='bold')
            ax.set_title(f'Cross-Validation {metric} with 95% Confidence Intervals',
                         fontsize=13, fontweight='bold', pad=15)
            ax.grid(axis='y', alpha=0.3)

            # Set y-axis range for readability
            y_min = min(m - c for m, c in zip(means, ci95))
            ax.set_ylim(max(0, y_min - 0.02), 1.0)

            plt.tight_layout()
            path = self.output_dir / "cv_confidence_intervals.png"
            plt.savefig(path, bbox_inches='tight')
            plt.close()
            print(f"✅ Confidence interval plot saved: {path.name}")
        except Exception as e:
            print(f"❌ Confidence interval plot failed: {e}")
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        print("\n" + "=" * 80)
        print("GENERATING CONFUSION MATRICES")
        print("=" * 80)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for idx, (model_name, y_pred) in enumerate(self.predictions.items()):
            cm = confusion_matrix(self.y_test, y_pred, labels=[0, 1])
            
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=['Human', 'AI-Generated']
            )
            disp.plot(cmap='Blues', ax=axes[idx], colorbar=False)
            axes[idx].set_title(f'{model_name}', fontsize=12, fontweight='bold')
            
            # Add text annotations
            for i in range(2):
                for j in range(2):
                    axes[idx].text(j, i, f'{cm[i, j]}',
                                 ha='center', va='center',
                                 color='white' if cm[i, j] > cm.max()/2 else 'black',
                                 fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        cm_path = self.output_dir / "confusion_matrices.png"
        plt.savefig(cm_path, bbox_inches='tight')
        print(f"Confusion matrices saved to: {cm_path}")
        plt.close()
        
        return self
    
    def plot_xgboost_importance(self):
        """Plot XGBoost feature importance with readable names"""
        print("\n" + "=" * 80)
        print("PLOTTING XGBOOST FEATURE IMPORTANCE")
        print("=" * 80)
        
        xgb_model = self.models['XGBoost']
        
        # Get feature importances with readable names
        importance_df = pd.DataFrame({
            'Feature': self.get_readable_feature_names(),
            'feature_code': self.FEATURES,
            'Importance': xgb_model.feature_importances_
        }).sort_values(by='Importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(importance_df[['Feature', 'Importance']].head(10).to_string(index=False))
        
        # Plot with readable names
        fig, ax = plt.subplots(figsize=(10, 12))
        
        top_n = 30
        plot_data = importance_df.head(top_n).sort_values('Importance', ascending=True)
        
        ax.barh(range(len(plot_data)), plot_data['Importance'], color='steelblue')
        ax.set_yticks(range(len(plot_data)))
        ax.set_yticklabels(plot_data['Feature'])
        ax.set_xlabel('Importance (Gain)', fontsize=12, fontweight='bold')
        ax.set_title(f'XGBoost Feature Importances (Top {top_n})', 
                     fontsize=14, fontweight='bold', pad=15)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        importance_path = self.output_dir / "xgboost_feature_importance.png"
        plt.savefig(importance_path, bbox_inches='tight')
        print(f"\nFeature importance plot saved to: {importance_path}")
        plt.close()
        
        # Save importance scores
        importance_csv = self.output_dir / "xgboost_feature_importance.csv"
        importance_df.to_csv(importance_csv, index=False)
        print(f"Feature importance scores saved to: {importance_csv}")
        
        return self
    
    def _create_shap_explainer(self, model, X_sample):
        """Create SHAP explainer with multiple fallback strategies"""
        print("\n🔧 Attempting to create SHAP explainer...")
        
        # Strategy 1: Try TreeExplainer with model_output='raw'
        try:
            print("   Strategy 1: TreeExplainer with model_output='raw'...")
            explainer = shap.TreeExplainer(model, model_output='raw')
            print("   ✅ SUCCESS: Using TreeExplainer with raw output")
            return explainer, "TreeExplainer (raw)"
        except Exception as e:
            print(f"   ❌ Failed: {str(e)[:100]}")
        
        # Strategy 2: Try TreeExplainer with model_output='probability'
        try:
            print("   Strategy 2: TreeExplainer with model_output='probability'...")
            explainer = shap.TreeExplainer(model, model_output='probability')
            print("   ✅ SUCCESS: Using TreeExplainer with probability output")
            return explainer, "TreeExplainer (probability)"
        except Exception as e:
            print(f"   ❌ Failed: {str(e)[:100]}")
        
        # Strategy 3: Try TreeExplainer with feature_perturbation='tree_path_dependent'
        try:
            print("   Strategy 3: TreeExplainer with feature_perturbation...")
            explainer = shap.TreeExplainer(
                model, 
                feature_perturbation='tree_path_dependent'
            )
            print("   ✅ SUCCESS: Using TreeExplainer with tree_path_dependent")
            return explainer, "TreeExplainer (tree_path_dependent)"
        except Exception as e:
            print(f"   ❌ Failed: {str(e)[:100]}")
        
        # Strategy 4: Use predict_proba wrapper with Explainer
        try:
            print("   Strategy 4: General Explainer with predict_proba wrapper...")
            
            def model_predict(X):
                return model.predict_proba(X)[:, 1]
            
            masker = shap.maskers.Independent(X_sample, max_samples=100)
            explainer = shap.Explainer(model_predict, masker)
            print("   ✅ SUCCESS: Using general Explainer with predict_proba")
            return explainer, "Explainer (predict_proba)"
        except Exception as e:
            print(f"   ❌ Failed: {str(e)[:100]}")
        
        # Strategy 5: KernelExplainer (slowest but most reliable)
        try:
            print("   Strategy 5: KernelExplainer (slowest, most reliable)...")
            
            background = shap.sample(X_sample, min(100, len(X_sample)))
            
            def predict_fn(X):
                return model.predict_proba(X)[:, 1]
            
            explainer = shap.KernelExplainer(predict_fn, background)
            print("   ✅ SUCCESS: Using KernelExplainer")
            print("   ⚠️  Note: This will be slower than TreeExplainer")
            return explainer, "KernelExplainer"
        except Exception as e:
            print(f"   ❌ Failed: {str(e)[:100]}")
        
        raise RuntimeError(
            "❌ ALL STRATEGIES FAILED!\n"
            "Could not create SHAP explainer with any method.\n"
            "Try: pip install --upgrade shap xgboost\n"
            "Or: pip install xgboost==1.7.6 shap==0.44.0"
        )

    # ===================================================================
    # NEW: Methods for identifying and selecting FP/FN/TP/TN samples
    # ===================================================================

    def _get_prediction_categories(self, model_name='XGBoost'):
        """
        Categorise every test sample as TP, TN, FP, or FN.

        Returns:
            dict with keys 'TP', 'TN', 'FP', 'FN', each mapping to a
            numpy array of test-set indices.
        """
        y_true = self.y_test.values
        y_pred = self.predictions[model_name]

        categories = {
            'TP': np.where((y_true == 1) & (y_pred == 1))[0],
            'TN': np.where((y_true == 0) & (y_pred == 0))[0],
            'FP': np.where((y_true == 0) & (y_pred == 1))[0],  # Human misclassified as AI
            'FN': np.where((y_true == 1) & (y_pred == 0))[0],  # AI misclassified as Human
        }

        for cat, indices in categories.items():
            print(f"   {cat}: {len(indices)} samples")

        return categories

    def _select_samples_by_confidence(self, model, indices, n=5, mode='diverse'):
        """
        Select n samples from the given indices based on prediction confidence.

        Args:
            model: trained model with predict_proba
            indices: array of test-set indices to choose from
            n: number of samples to return
            mode: 'diverse'  – pick from high, medium, and low confidence
                  'highest'  – pick the n most confident misclassifications
                  'lowest'   – pick the n least confident (borderline) ones

        Returns:
            list of selected test-set indices
        """
        if len(indices) == 0:
            return []

        n = min(n, len(indices))

        # Get predicted probability for the *predicted* class
        probas = model.predict_proba(self.X_test.iloc[indices])
        pred_labels = self.predictions['XGBoost'][indices]
        # confidence = P(predicted class)
        confidences = np.array([
            probas[i, int(pred_labels[i])] for i in range(len(indices))
        ])

        if mode == 'highest':
            order = np.argsort(confidences)[::-1]
            return indices[order[:n]].tolist()

        elif mode == 'lowest':
            order = np.argsort(confidences)
            return indices[order[:n]].tolist()

        else:  # 'diverse' – spread across the confidence range
            order = np.argsort(confidences)
            pick_positions = np.linspace(0, len(order) - 1, n, dtype=int)
            return indices[order[pick_positions]].tolist()

    # ===================================================================
    # NEW: Dedicated FP / FN SHAP analysis
    # ===================================================================

    def shap_error_analysis(self, n_fp=5, n_fn=5, n_tp=3, n_tn=3):
        """
        Perform targeted SHAP analysis on FP, FN, TP, and TN samples.

        Generates per-sample waterfall / force / bar plots AND a
        comparative summary showing average SHAP profiles for each
        prediction category.

        Args:
            n_fp: number of false-positive samples to analyse
            n_fn: number of false-negative samples to analyse
            n_tp: number of true-positive samples (for reference)
            n_tn: number of true-negative samples (for reference)
        """
        print("\n" + "=" * 80)
        print("TARGETED ERROR ANALYSIS  (FP / FN / TP / TN)")
        print("=" * 80)

        xgb_model = self.models['XGBoost']
        readable_names = self.get_readable_feature_names()

        # ----- Identify prediction categories -----
        print("\n📋 Prediction category breakdown:")
        categories = self._get_prediction_categories('XGBoost')

        # ----- Select representative samples per category -----
        selected = {}
        for cat, desired_n in [('FP', n_fp), ('FN', n_fn),
                                ('TP', n_tp), ('TN', n_tn)]:
            selected[cat] = self._select_samples_by_confidence(
                xgb_model, categories[cat], n=desired_n, mode='diverse'
            )
            print(f"   Selected {len(selected[cat])} {cat} samples: {selected[cat]}")

        # ----- Collect all selected indices for a single SHAP run -----
        all_indices = sorted(set(
            idx for idxs in selected.values() for idx in idxs
        ))
        if not all_indices:
            print("\n⚠️  No misclassifications found – model is perfect on test set!")
            return self

        X_selected = self.X_test.iloc[all_indices].copy()

        # ----- Create explainer & compute SHAP values -----
        print(f"\n🔧 Computing SHAP values for {len(all_indices)} selected samples...")
        explainer, explainer_type = self._create_shap_explainer(xgb_model, X_selected)
        shap_values = explainer(X_selected)
        print("✅ SHAP values computed.")

        # Build a map from test-set index → position in shap_values
        idx_to_pos = {idx: pos for pos, idx in enumerate(all_indices)}

        # ----- Create output directory -----
        err_dir = self.output_dir / "shap_error_analysis"
        err_dir.mkdir(exist_ok=True)

        # =====================================================================
        # PER-SAMPLE VISUALISATIONS  (waterfall + bar for each FP/FN/TP/TN)
        # =====================================================================
        for cat in ['FP', 'FN', 'TP', 'TN']:
            cat_dir = err_dir / cat
            cat_dir.mkdir(exist_ok=True)

            cat_long = {
                'FP': 'False Positive (Human → predicted AI)',
                'FN': 'False Negative (AI → predicted Human)',
                'TP': 'True Positive  (AI → predicted AI)',
                'TN': 'True Negative  (Human → predicted Human)',
            }[cat]

            print(f"\n{'─' * 80}")
            print(f"📊 {cat_long}  –  {len(selected[cat])} samples")
            print(f"{'─' * 80}")

            for sample_idx in selected[cat]:
                pos = idx_to_pos[sample_idx]
                self._analyze_single_sample_v2(
                    sample_idx=sample_idx,
                    shap_pos=pos,
                    model=xgb_model,
                    explainer=explainer,
                    shap_values=shap_values,
                    readable_names=readable_names,
                    viz_dir=cat_dir,
                    category_label=cat,
                )

        # =====================================================================
        # COMPARATIVE SUMMARY: mean |SHAP| per category
        # =====================================================================
        print("\n" + "─" * 80)
        print("📊 Comparative Summary: Mean |SHAP| by Prediction Category")
        print("─" * 80)

        self._plot_comparative_shap_summary(
            categories_selected=selected,
            idx_to_pos=idx_to_pos,
            shap_values=shap_values,
            readable_names=readable_names,
            viz_dir=err_dir,
        )

        # =====================================================================
        # FP vs FN SHAP difference plot
        # =====================================================================
        print("\n" + "─" * 80)
        print("📊 FP vs FN: Which features drive each error type?")
        print("─" * 80)

        self._plot_fp_vs_fn_shap(
            categories_selected=selected,
            idx_to_pos=idx_to_pos,
            shap_values=shap_values,
            readable_names=readable_names,
            viz_dir=err_dir,
        )

        # =====================================================================
        # Save error-analysis summary CSV
        # =====================================================================
        self._save_error_summary_csv(
            categories_selected=selected,
            model=xgb_model,
            viz_dir=err_dir,
        )

        print("\n" + "=" * 80)
        print("✅ ERROR ANALYSIS COMPLETE")
        print(f"   All outputs in: {err_dir.absolute()}")
        print("=" * 80)

        return self

    # ------------------------------------------------------------------
    # Helper: single-sample analysis (v2 – category-aware)
    # ------------------------------------------------------------------

    def _analyze_single_sample_v2(self, sample_idx, shap_pos, model, explainer,
                                   shap_values, readable_names, viz_dir,
                                   category_label):
        """Produce waterfall + bar plot for one sample, tagged by category."""

        sample = self.X_test.iloc[sample_idx:sample_idx + 1]
        true_label = self.y_test.iloc[sample_idx]
        pred_label = self.predictions['XGBoost'][sample_idx]
        pred_proba = model.predict_proba(sample)[0]

        true_str = 'AI-Generated' if true_label == 1 else 'Human-Written'
        pred_str = 'AI-Generated' if pred_label == 1 else 'Human-Written'
        conf = pred_proba[int(pred_label)]

        single_shap = shap_values[shap_pos:shap_pos + 1]

        print(f"   Sample #{sample_idx}  [{category_label}]  "
              f"True={true_str}  Pred={pred_str}  Conf={conf:.1%}")

        tag = f"{category_label}_sample{sample_idx}"

        # --- Waterfall plot ---
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            shap.plots.waterfall(single_shap[0], show=False, max_display=15)
            plt.title(
                f'[{category_label}] Sample #{sample_idx}: Waterfall Plot\n'
                f'True: {true_str} | Predicted: {pred_str} ({conf:.1%} conf)',
                fontsize=11, fontweight='bold', pad=15
            )
            plt.tight_layout()
            path = viz_dir / f"{tag}_waterfall.png"
            plt.savefig(path, bbox_inches='tight')
            plt.close()
            print(f"      ✅ Waterfall saved")
        except Exception as e:
            print(f"      ❌ Waterfall failed: {e}")

        # --- Force plot ---
        try:
            fig, ax = plt.subplots(figsize=(20, 3))
            shap.plots.force(single_shap[0], matplotlib=True, show=False)
            plt.title(f'[{category_label}] Sample #{sample_idx}: Force Plot',
                      fontsize=11, fontweight='bold', pad=10)
            path = viz_dir / f"{tag}_force.png"
            plt.savefig(path, bbox_inches='tight')
            plt.close()
            print(f"      ✅ Force plot saved")
        except Exception as e:
            print(f"      ❌ Force plot failed: {e}")

        # --- Bar plot (top 15 features) ---
        try:
            shap_vals = single_shap.values[0]
            top_indices = np.argsort(np.abs(shap_vals))[-15:]

            fig, ax = plt.subplots(figsize=(10, 8))
            colors = ['#ff4444' if v > 0 else '#4444ff' for v in shap_vals[top_indices]]
            ax.barh(range(len(top_indices)), shap_vals[top_indices], color=colors)
            ax.set_yticks(range(len(top_indices)))
            ax.set_yticklabels([readable_names[i] for i in top_indices])
            ax.set_xlabel('SHAP Value', fontsize=12, fontweight='bold')
            ax.set_title(
                f'[{category_label}] Sample #{sample_idx}: Top 15 Feature Contributions\n'
                f'True: {true_str} | Predicted: {pred_str} ({conf:.1%} conf)\n'
                f'Red → AI | Blue → Human',
                fontsize=11, fontweight='bold', pad=15
            )
            ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            path = viz_dir / f"{tag}_bar.png"
            plt.savefig(path, bbox_inches='tight')
            plt.close()
            print(f"      ✅ Bar plot saved")
        except Exception as e:
            print(f"      ❌ Bar plot failed: {e}")

        # --- Save feature CSV ---
        try:
            shap_vals = single_shap.values[0]
            feature_df = pd.DataFrame({
                'Feature': readable_names,
                'Value': sample.values[0],
                'SHAP_Value': shap_vals,
                'Abs_SHAP': np.abs(shap_vals),
                'Category': category_label,
                'True_Label': true_str,
                'Predicted_Label': pred_str,
                'Confidence': conf,
            }).sort_values('Abs_SHAP', ascending=False)
            path = viz_dir / f"{tag}_features.csv"
            feature_df.to_csv(path, index=False)
            print(f"      ✅ Feature CSV saved")
        except Exception as e:
            print(f"      ❌ Feature CSV failed: {e}")

        # --- Save sample text to file ---
        try:
            if self.text_column and self.text_column in self.test_df.columns:
                sample_text = str(self.test_df.iloc[sample_idx][self.text_column])
                text_path = viz_dir / f"{tag}_text.txt"
                with open(text_path, 'w', encoding='utf-8') as f:
                    f.write(f"{'=' * 80}\n")
                    f.write(f"Sample #{sample_idx}  |  Category: {category_label}\n")
                    f.write(f"True Label: {true_str}  |  Predicted: {pred_str}  "
                            f"|  Confidence: {conf:.4f}\n")
                    f.write(f"{'=' * 80}\n\n")
                    f.write(sample_text)
                    f.write(f"\n\n{'=' * 80}\n")
                    f.write(f"Text length: {len(sample_text)} characters, "
                            f"{len(sample_text.split())} words\n")
                print(f"      ✅ Sample text saved ({len(sample_text.split())} words)")
            else:
                print(f"      ⚠️  No text column — skipping text file")
        except Exception as e:
            print(f"      ❌ Sample text save failed: {e}")

    # ------------------------------------------------------------------
    # Comparative mean |SHAP| across TP / TN / FP / FN
    # ------------------------------------------------------------------

    def _plot_comparative_shap_summary(self, categories_selected, idx_to_pos,
                                        shap_values, readable_names, viz_dir):
        """Bar chart comparing mean |SHAP| for top features across categories."""
        try:
            records = []
            for cat, idxs in categories_selected.items():
                if not idxs:
                    continue
                positions = [idx_to_pos[i] for i in idxs]
                mean_abs = np.abs(shap_values.values[positions]).mean(axis=0)
                for fi, val in enumerate(mean_abs):
                    records.append({
                        'Feature': readable_names[fi],
                        'Mean |SHAP|': val,
                        'Category': cat,
                    })

            df = pd.DataFrame(records)

            # Pick top 15 features by overall mean |SHAP|
            top_features = (
                df.groupby('Feature')['Mean |SHAP|']
                .mean()
                .nlargest(15)
                .index.tolist()
            )
            df_top = df[df['Feature'].isin(top_features)]

            # Pivot for grouped bar chart
            pivot = df_top.pivot_table(
                index='Feature', columns='Category',
                values='Mean |SHAP|', aggfunc='mean'
            ).reindex(top_features)

            # Ensure column order
            col_order = [c for c in ['TP', 'TN', 'FP', 'FN'] if c in pivot.columns]
            pivot = pivot[col_order]

            fig, ax = plt.subplots(figsize=(12, 8))
            cat_colors = {'TP': '#2ca02c', 'TN': '#1f77b4',
                          'FP': '#ff7f0e', 'FN': '#d62728'}
            pivot.plot.barh(
                ax=ax,
                color=[cat_colors.get(c, 'grey') for c in pivot.columns],
            )
            ax.set_xlabel('Mean |SHAP Value|', fontsize=12, fontweight='bold')
            ax.set_title(
                'Comparative Feature Importance by Prediction Category\n'
                'TP=green  TN=blue  FP=orange  FN=red',
                fontsize=13, fontweight='bold', pad=15
            )
            ax.legend(title='Category', fontsize=10)
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()

            path = viz_dir / "comparative_shap_by_category.png"
            plt.savefig(path, bbox_inches='tight')
            plt.close()
            print(f"✅ Comparative summary saved: {path.name}")
        except Exception as e:
            print(f"❌ Comparative summary failed: {e}")

    # ------------------------------------------------------------------
    # FP vs FN difference plot
    # ------------------------------------------------------------------

    def _plot_fp_vs_fn_shap(self, categories_selected, idx_to_pos,
                             shap_values, readable_names, viz_dir):
        """
        Show which features have the biggest SHAP difference between
        FP and FN errors – i.e., which features are responsible for
        each type of mistake.
        """
        try:
            fp_idxs = categories_selected.get('FP', [])
            fn_idxs = categories_selected.get('FN', [])

            if not fp_idxs or not fn_idxs:
                print("   ⚠️  Need both FP and FN samples for this plot – skipping.")
                return

            fp_pos = [idx_to_pos[i] for i in fp_idxs]
            fn_pos = [idx_to_pos[i] for i in fn_idxs]

            # Mean SHAP (signed) per category
            fp_mean = shap_values.values[fp_pos].mean(axis=0)
            fn_mean = shap_values.values[fn_pos].mean(axis=0)
            diff = fp_mean - fn_mean  # positive = more "AI-pushing" in FPs

            order = np.argsort(np.abs(diff))[-20:][::-1]

            fig, ax = plt.subplots(figsize=(10, 10))
            colors = ['#ff7f0e' if d > 0 else '#d62728' for d in diff[order]]
            ax.barh(range(len(order)), diff[order], color=colors)
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels([readable_names[i] for i in order])
            ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
            ax.set_xlabel('Mean SHAP Difference (FP − FN)', fontsize=12, fontweight='bold')
            ax.set_title(
                'Feature Drivers: False Positives vs False Negatives\n'
                'Orange → feature pushes FPs toward AI | '
                'Red → feature pushes FNs toward Human',
                fontsize=12, fontweight='bold', pad=15
            )
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()

            path = viz_dir / "fp_vs_fn_shap_difference.png"
            plt.savefig(path, bbox_inches='tight')
            plt.close()
            print(f"✅ FP vs FN difference plot saved: {path.name}")

            # Also save as CSV
            diff_df = pd.DataFrame({
                'Feature': [readable_names[i] for i in order],
                'FP_Mean_SHAP': fp_mean[order],
                'FN_Mean_SHAP': fn_mean[order],
                'Difference_FP_minus_FN': diff[order],
            })
            csv_path = viz_dir / "fp_vs_fn_shap_difference.csv"
            diff_df.to_csv(csv_path, index=False)
            print(f"✅ FP vs FN CSV saved: {csv_path.name}")

        except Exception as e:
            print(f"❌ FP vs FN plot failed: {e}")

    # ------------------------------------------------------------------
    # Error summary CSV
    # ------------------------------------------------------------------

    def _save_error_summary_csv(self, categories_selected, model, viz_dir):
        """Save a CSV listing every selected sample with metadata and text."""
        try:
            rows = []
            for cat, idxs in categories_selected.items():
                for idx in idxs:
                    sample = self.X_test.iloc[idx:idx + 1]
                    proba = model.predict_proba(sample)[0]
                    row = {
                        'Test_Index': idx,
                        'Category': cat,
                        'True_Label': int(self.y_test.iloc[idx]),
                        'Predicted_Label': int(self.predictions['XGBoost'][idx]),
                        'P(Human)': proba[0],
                        'P(AI)': proba[1],
                        'Confidence': max(proba),
                    }
                    # Include text snippet if available
                    if self.text_column and self.text_column in self.test_df.columns:
                        full_text = str(self.test_df.iloc[idx][self.text_column])
                        row['Text_Preview'] = full_text[:200] + ('...' if len(full_text) > 200 else '')
                        row['Text_Length_Chars'] = len(full_text)
                        row['Text_Length_Words'] = len(full_text.split())
                    rows.append(row)

            df = pd.DataFrame(rows).sort_values(['Category', 'Confidence'],
                                                 ascending=[True, False])
            path = viz_dir / "error_analysis_summary.csv"
            df.to_csv(path, index=False)
            print(f"\n✅ Error summary CSV saved: {path.name}")

            # Save a combined text file with all samples grouped by category
            if self.text_column and self.text_column in self.test_df.columns:
                combined_path = viz_dir / "all_samples_text.txt"
                with open(combined_path, 'w', encoding='utf-8') as f:
                    label_map = {0: 'Human-Written', 1: 'AI-Generated'}
                    for cat in ['FP', 'FN', 'TP', 'TN']:
                        idxs = categories_selected.get(cat, [])
                        if not idxs:
                            continue
                        cat_desc = {
                            'FP': 'FALSE POSITIVES  (Human text misclassified as AI)',
                            'FN': 'FALSE NEGATIVES  (AI text misclassified as Human)',
                            'TP': 'TRUE POSITIVES   (AI text correctly classified)',
                            'TN': 'TRUE NEGATIVES   (Human text correctly classified)',
                        }[cat]
                        f.write(f"\n{'#' * 80}\n")
                        f.write(f"#  {cat_desc}\n")
                        f.write(f"#  ({len(idxs)} samples)\n")
                        f.write(f"{'#' * 80}\n\n")

                        for idx in idxs:
                            proba = model.predict_proba(
                                self.X_test.iloc[idx:idx + 1])[0]
                            text = str(self.test_df.iloc[idx][self.text_column])
                            f.write(f"{'─' * 80}\n")
                            f.write(f"[{cat}] Sample #{idx}  |  "
                                    f"True: {label_map[int(self.y_test.iloc[idx])]}  |  "
                                    f"Pred: {label_map[int(self.predictions['XGBoost'][idx])]}  |  "
                                    f"Conf: {max(proba):.4f}\n")
                            f.write(f"Words: {len(text.split())}  |  "
                                    f"Chars: {len(text)}\n")
                            f.write(f"{'─' * 80}\n")
                            f.write(text)
                            f.write(f"\n\n")

                print(f"✅ Combined sample text file saved: {combined_path.name}")

        except Exception as e:
            print(f"❌ Error summary CSV failed: {e}")

    # ===================================================================
    # Detailed testing data CSV (ALL TP, FP, FN, TN samples)
    # ===================================================================

    def save_detailed_testing_data(self, model_name='XGBoost'):
        """
        Save a CSV with one row per test sample, categorised as TP/FP/FN/TN,
        along with confidence score, word count, paragraph count, and GZIP
        compression ratio.

        Output columns:
            Sample, Type, Confidence score, Words, Paragraph,
            GZIP Compression ratio

        Saved to: <output_dir>/detailed_testing_data.csv
        """
        print("\n" + "=" * 80)
        print("SAVING DETAILED TESTING DATA  (all TP / FP / FN / TN)")
        print("=" * 80)

        model = self.models[model_name]
        y_true = self.y_test.values
        y_pred = self.predictions[model_name]

        # Predicted probabilities for every test sample
        probas = model.predict_proba(self.X_test)

        rows = []
        for i in range(len(self.X_test)):
            true_label = int(y_true[i])
            pred_label = int(y_pred[i])

            # Determine category
            if true_label == 1 and pred_label == 1:
                cat = 'TP'
            elif true_label == 0 and pred_label == 0:
                cat = 'TN'
            elif true_label == 0 and pred_label == 1:
                cat = 'FP'
            else:  # true == 1, pred == 0
                cat = 'FN'

            # Confidence = P(predicted class)
            confidence = probas[i][pred_label]

            # Feature values
            word_count = self.X_test.iloc[i]['word_count']
            paragraph_count = self.X_test.iloc[i]['paragraph_count']
            gzip_ratio = self.X_test.iloc[i]['gzip_ratio']

            rows.append({
                'Sample': f'#{i}',
                'Type': cat,
                'Confidence score': round(confidence, 3),
                'Words': int(word_count),
                'Paragraph': int(paragraph_count),
                'GZIP Compression ratio': round(gzip_ratio, 3),
            })

        detail_df = pd.DataFrame(rows)

        # Sort: FP first (desc confidence), then FN, TP, TN
        type_order = {'FP': 0, 'FN': 1, 'TP': 2, 'TN': 3}
        detail_df['_sort'] = detail_df['Type'].map(type_order)
        detail_df = detail_df.sort_values(
            ['_sort', 'Confidence score'], ascending=[True, False]
        ).drop(columns='_sort').reset_index(drop=True)

        path = self.output_dir / "detailed_testing_data.csv"
        detail_df.to_csv(path, index=False)

        # Print summary counts
        counts = detail_df['Type'].value_counts()
        print(f"\n   TP: {counts.get('TP', 0):>6}")
        print(f"   TN: {counts.get('TN', 0):>6}")
        print(f"   FP: {counts.get('FP', 0):>6}")
        print(f"   FN: {counts.get('FN', 0):>6}")
        print(f"   Total: {len(detail_df)}")
        print(f"\n✅ Detailed testing data saved to: {path}")

        return self

    # ===================================================================
    # Original comprehensive_shap_analysis (unchanged)
    # ===================================================================

    def comprehensive_shap_analysis(self, sample_indices=[0, 1, 2]):
        """
        Perform comprehensive SHAP analysis with multiple visualization types
        
        Args:
            sample_indices: List of sample indices for detailed analysis
        """
        print("\n" + "=" * 80)
        print("COMPREHENSIVE SHAP EXPLAINABILITY ANALYSIS")
        print("=" * 80)
        
        xgb_model = self.models['XGBoost']
        
        # Use a sample for faster computation
        sample_size = min(500, len(self.X_test))
        X_test_sample = self.X_test.iloc[:sample_size].copy()
        
        # Get human-readable feature names
        readable_names = self.get_readable_feature_names()
        
        print(f"\nInitializing SHAP explainer...")
        print(f"Using {sample_size} test samples for analysis")
        
        # Create SHAP explainer
        try:
            explainer, explainer_type = self._create_shap_explainer(xgb_model, X_test_sample)
            print(f"\n✅ Explainer created successfully: {explainer_type}")
        except Exception as e:
            print(f"\n❌ CRITICAL ERROR: {e}")
            print("\nSkipping SHAP analysis...")
            return self
        
        # Calculate SHAP values
        print("\n📊 Calculating SHAP values...")
        print("   (This may take a few minutes...)")
        
        try:
            shap_values = explainer(X_test_sample)
            print("✅ SHAP values calculated successfully!")
        except Exception as e:
            print(f"❌ Error calculating SHAP values: {e}")
            print("Skipping SHAP analysis...")
            return self
        
        # Create visualizations directory
        viz_dir = self.output_dir / "shap_visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # ===================================================================
        # VISUALIZATION 1: Global Feature Importance (Bar Plot)
        # ===================================================================
        print("\n" + "─" * 80)
        print("📊 Visualization 1: Global Feature Importance (Bar Plot)")
        print("─" * 80)
        
        try:
            fig, ax = plt.subplots(figsize=(10, 10))
            shap.summary_plot(
                shap_values.values,
                X_test_sample,
                feature_names=readable_names,
                plot_type='bar',
                show=False,
                max_display=20
            )
            plt.title('Global Feature Importance\n(Mean Absolute SHAP Value)', 
                     fontsize=14, fontweight='bold', pad=20)
            plt.xlabel('Mean |SHAP Value|', fontsize=12)
            plt.tight_layout()
            
            path = viz_dir / "01_global_importance_bar.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"✅ Saved: {path.name}")
            plt.close()
        except Exception as e:
            print(f"❌ Error: {e}")
        
        # ===================================================================
        # VISUALIZATION 2: SHAP Summary Plot (Beeswarm)
        # ===================================================================
        print("\n" + "─" * 80)
        print("📊 Visualization 2: Summary Plot (Beeswarm) - Feature Impact")
        print("─" * 80)
        
        try:
            fig, ax = plt.subplots(figsize=(10, 12))
            shap.summary_plot(
                shap_values.values,
                X_test_sample,
                feature_names=readable_names,
                show=False,
                max_display=25
            )
            plt.title('SHAP Summary Plot: Feature Impact on Predictions\n' + 
                     'Red = High Feature Value | Blue = Low Feature Value',
                     fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            
            path = viz_dir / "02_summary_beeswarm.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"✅ Saved: {path.name}")
            plt.close()
        except Exception as e:
            print(f"❌ Error: {e}")
        
        # ===================================================================
        # VISUALIZATION 3: SHAP Violin Plot
        # ===================================================================
        print("\n" + "─" * 80)
        print("📊 Visualization 3: Violin Plot - Distribution of Feature Impact")
        print("─" * 80)
        
        try:
            fig, ax = plt.subplots(figsize=(10, 12))
            shap.summary_plot(
                shap_values.values,
                X_test_sample,
                feature_names=readable_names,
                plot_type='violin',
                show=False,
                max_display=20
            )
            plt.title('SHAP Violin Plot: Distribution of Feature Impact', 
                     fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            
            path = viz_dir / "03_violin_plot.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"✅ Saved: {path.name}")
            plt.close()
        except Exception as e:
            print(f"❌ Error: {e}")
        
        # ===================================================================
        # VISUALIZATION 4: Dependence Plots for Top Features
        # ===================================================================
        print("\n" + "─" * 80)
        print("📊 Visualization 4: Dependence Plots (Top 6 Features)")
        print("─" * 80)
        
        try:
            # Get top 6 features by mean absolute SHAP value
            mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
            top_feature_indices = np.argsort(mean_abs_shap)[-6:][::-1]
            
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            axes = axes.ravel()
            
            for idx, feat_idx in enumerate(top_feature_indices):
                try:
                    shap.dependence_plot(
                        feat_idx,
                        shap_values.values,
                        X_test_sample.values,
                        feature_names=readable_names,
                        ax=axes[idx],
                        show=False
                    )
                    axes[idx].set_title(f'{readable_names[feat_idx]}', 
                                      fontsize=11, fontweight='bold')
                except:
                    axes[idx].text(0.5, 0.5, 'Plot failed', 
                                 ha='center', va='center')
            
            plt.suptitle('SHAP Dependence Plots: Top 6 Features\n'
                        'Showing how feature values affect predictions',
                        fontsize=14, fontweight='bold', y=1.00)
            plt.tight_layout()
            
            path = viz_dir / "04_dependence_plots_top6.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"✅ Saved: {path.name}")
            plt.close()
        except Exception as e:
            print(f"❌ Error: {e}")
        
        # ===================================================================
        # VISUALIZATION 5: Decision Plot (Multiple Samples)
        # ===================================================================
        print("\n" + "─" * 80)
        print("📊 Visualization 5: Decision Plot (Sample Predictions)")
        print("─" * 80)
        
        try:
            # Select diverse samples
            sample_subset = min(20, len(shap_values))
            indices = np.linspace(0, len(shap_values)-1, sample_subset, dtype=int)
            
            fig, ax = plt.subplots(figsize=(10, 12))
            shap.decision_plot(
                explainer.expected_value if hasattr(explainer, 'expected_value') 
                else shap_values.base_values[0],
                shap_values.values[indices],
                feature_names=readable_names,
                show=False,
                feature_display_range=slice(-1, -16, -1)  # Top 15 features
            )
            plt.title('SHAP Decision Plot: Prediction Paths\n'
                     'Shows how features accumulate to final prediction',
                     fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            
            path = viz_dir / "05_decision_plot.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"✅ Saved: {path.name}")
            plt.close()
        except Exception as e:
            print(f"❌ Error: {e}")
        
        # ===================================================================
        # VISUALIZATION 6: Heatmap of SHAP Values
        # ===================================================================
        print("\n" + "─" * 80)
        print("📊 Visualization 6: Heatmap (SHAP Values for Multiple Samples)")
        print("─" * 80)
        
        try:
            # Select subset of samples and features
            n_samples = min(50, len(shap_values))
            n_features = 15
            
            # Get top features
            mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
            top_indices = np.argsort(mean_abs_shap)[-n_features:][::-1]
            
            # Create heatmap data
            heatmap_data = shap_values.values[:n_samples, top_indices]
            feature_labels = [readable_names[i] for i in top_indices]
            
            fig, ax = plt.subplots(figsize=(12, 10))
            sns.heatmap(
                heatmap_data.T,
                cmap='RdBu_r',
                center=0,
                yticklabels=feature_labels,
                xticklabels=False,
                cbar_kws={'label': 'SHAP Value'},
                ax=ax
            )
            ax.set_title(f'SHAP Values Heatmap\n'
                        f'Top {n_features} Features × {n_samples} Samples',
                        fontsize=14, fontweight='bold', pad=20)
            ax.set_xlabel('Test Samples', fontsize=12)
            ax.set_ylabel('Features', fontsize=12)
            plt.tight_layout()
            
            path = viz_dir / "06_shap_heatmap.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"✅ Saved: {path.name}")
            plt.close()
        except Exception as e:
            print(f"❌ Error: {e}")
        
        # ===================================================================
        # VISUALIZATION 7-9: Individual Sample Analyses
        # ===================================================================
        print("\n" + "─" * 80)
        print(f"📊 Visualizations 7+: Individual Sample Analyses")
        print("─" * 80)
        
        for sample_idx in sample_indices:
            if sample_idx >= len(self.X_test):
                print(f"⚠️  Sample {sample_idx} out of range, skipping...")
                continue
            
            self._analyze_single_sample(
                sample_idx, 
                xgb_model, 
                explainer, 
                shap_values, 
                X_test_sample, 
                readable_names,
                viz_dir
            )
        
        # ===================================================================
        # VISUALIZATION: Feature Interaction Analysis
        # ===================================================================
        print("\n" + "─" * 80)
        print("📊 Visualization: Feature Interactions (Top Feature Pairs)")
        print("─" * 80)
        
        try:
            # Get top 4 features
            mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
            top_4_indices = np.argsort(mean_abs_shap)[-4:][::-1]
            
            # Create interaction plots for top pairs
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
            axes = axes.ravel()
            
            for idx in range(min(4, len(top_4_indices))):
                try:
                    main_feature = top_4_indices[idx]
                    # Find interacting feature
                    interaction_feature = top_4_indices[(idx + 1) % len(top_4_indices)]
                    
                    shap.dependence_plot(
                        main_feature,
                        shap_values.values,
                        X_test_sample.values,
                        feature_names=readable_names,
                        interaction_index=interaction_feature,
                        ax=axes[idx],
                        show=False
                    )
                    axes[idx].set_title(
                        f'{readable_names[main_feature]} × {readable_names[interaction_feature]}',
                        fontsize=10, fontweight='bold'
                    )
                except:
                    pass
            
            plt.suptitle('Feature Interaction Analysis\n'
                        'Color shows interaction with second feature',
                        fontsize=14, fontweight='bold', y=0.995)
            plt.tight_layout()
            
            path = viz_dir / "10_feature_interactions.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"✅ Saved: {path.name}")
            plt.close()
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("\n" + "=" * 80)
        print("✅ COMPREHENSIVE SHAP ANALYSIS COMPLETE")
        print("=" * 80)
        print(f"\nAll visualizations saved to: {viz_dir.absolute()}")
        
        return self
    
    def _analyze_single_sample(self, sample_idx, model, explainer, shap_values, 
                               X_test_sample, readable_names, viz_dir):
        """Analyze and visualize a single sample prediction"""
        
        print(f"\n📌 Analyzing Sample #{sample_idx}...")
        
        # Get sample data
        sample = self.X_test.iloc[sample_idx:sample_idx+1]
        
        true_label = self.y_test.iloc[sample_idx]
        pred_label = self.predictions['XGBoost'][sample_idx]
        pred_proba = model.predict_proba(sample)[0]
        
        # Get SHAP values for this sample
        if sample_idx < len(X_test_sample):
            single_shap = shap_values[sample_idx:sample_idx+1]
        else:
            single_shap = explainer(sample)
        
        print(f"   True: {'AI' if true_label == 1 else 'Human'} | "
              f"Pred: {'AI' if pred_label == 1 else 'Human'} | "
              f"Conf: {pred_proba[pred_label]:.1%}")
        
        # Waterfall plot
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            shap.plots.waterfall(single_shap[0], show=False, max_display=15)
            plt.title(
                f'Sample #{sample_idx}: Waterfall Plot\n'
                f'True Label: {"AI-Generated" if true_label == 1 else "Human-Written"} | '
                f'Predicted: {"AI-Generated" if pred_label == 1 else "Human-Written"} '
                f'({pred_proba[pred_label]:.1%} confidence)',
                fontsize=11, fontweight='bold', pad=15
            )
            plt.tight_layout()
            
            path = viz_dir / f"sample_{sample_idx}_waterfall.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"   ✅ Waterfall plot saved")
            plt.close()
        except Exception as e:
            print(f"   ❌ Waterfall plot failed: {e}")
        
        # Force plot
        try:
            fig, ax = plt.subplots(figsize=(20, 3))
            shap.plots.force(single_shap[0], matplotlib=True, show=False)
            plt.title(f'Sample #{sample_idx}: Force Plot', 
                     fontsize=11, fontweight='bold', pad=10)
            
            path = viz_dir / f"sample_{sample_idx}_force.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"   ✅ Force plot saved")
            plt.close()
        except Exception as e:
            print(f"   ❌ Force plot failed: {e}")
        
        # Bar plot of SHAP values with readable names
        try:
            shap_vals = single_shap.values[0] if hasattr(single_shap, 'values') else single_shap[0]
            
            # Get top 15 features by absolute SHAP value
            top_indices = np.argsort(np.abs(shap_vals))[-15:]
            
            fig, ax = plt.subplots(figsize=(10, 8))
            colors = ['#ff4444' if val > 0 else '#4444ff' for val in shap_vals[top_indices]]
            
            ax.barh(range(len(top_indices)), shap_vals[top_indices], color=colors)
            ax.set_yticks(range(len(top_indices)))
            ax.set_yticklabels([readable_names[i] for i in top_indices])
            ax.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=12, fontweight='bold')
            ax.set_title(
                f'Sample #{sample_idx}: Top 15 Feature Contributions\n'
                f'Red = Pushes toward AI | Blue = Pushes toward Human',
                fontsize=11, fontweight='bold', pad=15
            )
            ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            
            path = viz_dir / f"sample_{sample_idx}_bar.png"
            plt.savefig(path, bbox_inches='tight')
            print(f"   ✅ Bar plot saved")
            plt.close()
        except Exception as e:
            print(f"   ❌ Bar plot failed: {e}")
        
        # Save feature values with readable names
        try:
            shap_vals = single_shap.values[0] if hasattr(single_shap, 'values') else single_shap[0]
            
            feature_df = pd.DataFrame({
                'Feature': readable_names,
                'Value': sample.values[0],
                'SHAP Value': shap_vals,
                'Abs SHAP': np.abs(shap_vals)
            }).sort_values('Abs SHAP', ascending=False)
            
            path = viz_dir / f"sample_{sample_idx}_features.csv"
            feature_df.to_csv(path, index=False)
            print(f"   ✅ Feature values saved")
        except Exception as e:
            print(f"   ❌ Feature CSV failed: {e}")
        
        # Save sample text to file
        try:
            if self.text_column and self.text_column in self.test_df.columns:
                sample_text = str(self.test_df.iloc[sample_idx][self.text_column])
                text_path = viz_dir / f"sample_{sample_idx}_text.txt"
                with open(text_path, 'w', encoding='utf-8') as f:
                    f.write(f"{'=' * 80}\n")
                    f.write(f"Sample #{sample_idx}\n")
                    f.write(f"True Label: {'AI-Generated' if true_label == 1 else 'Human-Written'}"
                            f"  |  Predicted: {'AI-Generated' if pred_label == 1 else 'Human-Written'}"
                            f"  |  Confidence: {pred_proba[pred_label]:.4f}\n")
                    f.write(f"{'=' * 80}\n\n")
                    f.write(sample_text)
                    f.write(f"\n\n{'=' * 80}\n")
                    f.write(f"Text length: {len(sample_text)} characters, "
                            f"{len(sample_text.split())} words\n")
                print(f"   ✅ Sample text saved ({len(sample_text.split())} words)")
        except Exception as e:
            print(f"   ❌ Sample text save failed: {e}")
    
    def run_complete_pipeline(self, shap_sample_indices=[0, 1, 2],
                              n_fp=5, n_fn=5, n_tp=3, n_tn=3,
                              n_folds=10, stat_metric='F1', alpha=0.05):
        """
        Run the complete pipeline with comprehensive analysis
        
        Args:
            shap_sample_indices: List of sample indices for detailed SHAP analysis
            n_fp: number of false-positive samples for error analysis
            n_fn: number of false-negative samples for error analysis
            n_tp: number of true-positive samples for error analysis
            n_tn: number of true-negative samples for error analysis
            n_folds: number of folds for cross-validation
            stat_metric: primary metric for statistical testing
            alpha: significance level for statistical tests
        """
        print("\n" + "🚀" * 40)
        print(" " * 15 + "AI TEXT DETECTION PIPELINE")
        print(" " * 12 + "(Enhanced with Comprehensive SHAP)")
        print("🚀" * 40 + "\n")
        
        # Load data
        self.load_data()
        
        # Define models
        self.define_models()
        
        # Train models (on full train set, evaluate on held-out test set)
        self.train_models()

        # K-fold cross-validation (on training data)
        self.kfold_cross_validation(n_folds=n_folds)

        # Statistical significance testing
        self.statistical_testing(primary_metric=stat_metric, alpha=alpha)
        
        # Plot confusion matrices
        self.plot_confusion_matrices()
        
        # Plot XGBoost importance
        self.plot_xgboost_importance()
        
        # Comprehensive SHAP analysis (global plots + arbitrary samples)
        self.comprehensive_shap_analysis(sample_indices=shap_sample_indices)

        # Targeted FP / FN / TP / TN error analysis
        self.shap_error_analysis(n_fp=n_fp, n_fn=n_fn, n_tp=n_tp, n_tn=n_tn)

        # Save detailed testing data CSV (all TP/FP/FN/TN with metadata)
        self.save_detailed_testing_data()
        
        print("\n" + "🎉" * 40)
        print(" " * 15 + "PIPELINE COMPLETE - ALL OUTPUTS SAVED")
        print("🎉" * 40)
        print(f"\nAll outputs saved to: {self.output_dir.absolute()}")
        print(f"SHAP visualizations in: {(self.output_dir / 'shap_visualizations').absolute()}")
        print(f"Error analysis in:      {(self.output_dir / 'shap_error_analysis').absolute()}")
        
        return self


def main():
    """Main execution function"""
    
    # File paths - UPDATE THESE TO YOUR ACTUAL PATHS
    TRAIN_PATH = '/Users/shushanta/Downloads/XAI-main 6/coling_train (1).csv'
    TEST_PATH = '/Users/shushanta/Downloads/XAI-main 6/coling_test.csv'
    OUTPUT_DIR = './coling_model'
    
    # Create and run pipeline
    pipeline = AITextDetectionPipeline(
        train_path=TRAIN_PATH,
        test_path=TEST_PATH,
        output_dir=OUTPUT_DIR
    )
    
    # Run complete pipeline
    # - shap_sample_indices: arbitrary samples for the global SHAP section
    # - n_fp / n_fn: how many FP and FN samples to deep-dive into
    # - n_tp / n_tn: reference correct predictions for comparison
    # - n_folds: K for K-fold cross-validation
    # - stat_metric: primary metric for pairwise statistical tests
    # - alpha: significance level
    pipeline.run_complete_pipeline(
        shap_sample_indices=[0, 1, 2, 5, 10],
        n_fp=5,
        n_fn=5,
        n_tp=3,
        n_tn=3,
        n_folds=10,
        stat_metric='F1',
        alpha=0.05,
    )
    
    print("\n" + "📊" * 40)
    print("FINAL RESULTS SUMMARY")
    print("📊" * 40)
    print("\nModel Performance (Test Set):")
    print(pipeline.results_df.to_string(index=False))

    if hasattr(pipeline, 'cv_summary_df'):
        print("\n\nCross-Validation Summary (Mean ± Std):")
        print(pipeline.cv_summary_df.to_string(index=False, float_format='%.4f'))

    if hasattr(pipeline, 'paper_table_df'):
        print("\n\nPaper-Ready Statistical Comparison:")
        print(pipeline.paper_table_df.to_string(index=False))
    
    print("\n" + "✅" * 40)
    print("ALL DONE!")
    print("✅" * 40)


if __name__ == "__main__":
    main()