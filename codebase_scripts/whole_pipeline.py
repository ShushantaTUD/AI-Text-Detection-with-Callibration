"""
AI-Generated Text Detection Model Training and SHAP Analysis
==============================================================
ENHANCED VERSION: Comprehensive SHAP visualizations with human-readable labels
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import joblib

# ML libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# XGBoost
from xgboost import XGBClassifier
import xgboost as xgb

# SHAP
import shap

from metrics.calibration_metrics import *
from metrics.proper_scoring_rules import *
from metrics.common_metrics import *

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

calibration_metrics_to_compute = ["ECE","ECE stable-binning","MCE","RMSCE",
                                  "classwise-ECE","SCE","ACE",
                                  "SKCE unbiased-linear","SKCE unbiased-quadratic",
                                  "top_k_calibration_error","overconfidence_error"]
proper_scoring_rules_to_compute = ["Brier", "NLL"]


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
        self.probabilities = {}
        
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

            # Predict probability values associated with the predicted labels
            probabilities = model.predict_proba(self.X_test)
            self.probabilities[model_name] = probabilities
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            # Calculate FPR and FNR from confusion matrix
            cm = confusion_matrix(self.y_test, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

            calibration_metrics = compute_calibration_metrics(probabilities=probabilities,
                                                              labels=np.asarray(self.y_test),
                                                              metrics_to_compute=calibration_metrics_to_compute,
                                                              k=2, n_bins=15, n_bins_classwise_ece=100,
                                                              gamma_skce_unbiased_linear=1.0,
                                                              gamma_skce_unbiased_quadratic=1.0)
            
            proper_scoring_rules = compute_proper_scoring_rules(probabilities=probabilities, labels=self.y_test, metrics_to_compute=proper_scoring_rules_to_compute, eps=1e-15)

            # Store results, append the calibration-related dictionaries
            self.results.append({
                'Model': model_name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1 Score': f1,
                'FPR': fpr,
                'FNR': fnr
                , **calibration_metrics
                , **proper_scoring_rules
            }
            )

            # Print metrics
            # print(f"\nResults:")
            # print(f"  Accuracy:  {accuracy:.4f}")
            # print(f"  Precision: {precision:.4f}")
            # print(f"  Recall:    {recall:.4f}")
            # print(f"  F1 Score:  {f1:.4f}")
            # print(f"  FPR:       {fpr:.4f}")
            # print(f"  FNR:       {fnr:.4f}")
            print(f"{self.results}\n")
            
            # Save the model
            model_path = self.output_dir / f"{model_name.replace(' ', '_')}_model.joblib"
            joblib.dump(model, model_path)
            print(f"\nModel saved to: {model_path}")
        
        # Create results dataframe
        self.results_df = pd.DataFrame(self.results)
        print(f"self.results_df: {self.results_df}\n")

        print("\n" + "=" * 80)
        print("TRAINING COMPLETE - RESULTS SUMMARY")
        print("=" * 80)
        print(self.results_df.to_string(index=False))
        
        # Save results
        results_path = self.output_dir / "model_results.csv"
        self.results_df.to_csv(results_path, index=False)
        print(f"\nResults saved to: {results_path}")

        return self
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models with improved readability"""
        print("\n" + "=" * 80)
        print("GENERATING CONFUSION MATRICES")
        print("=" * 80)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.ravel()
        
        # High-contrast colormap
        cmap = sns.color_palette("Blues", as_cmap=True)
        
        for idx, (model_name, y_pred) in enumerate(self.predictions.items()):
            cm = confusion_matrix(self.y_test, y_pred, labels=[0, 1])
            cm_total = cm.sum()
            
            # Plot heatmap manually for full control
            ax = axes[idx]
            sns.heatmap(
                cm, annot=False, cmap=cmap, ax=ax,
                cbar=False, linewidths=2, linecolor='white',
                vmin=0, vmax=cm.max(),
                xticklabels=['Human', 'AI-Generated'],
                yticklabels=['Human', 'AI-Generated']
            )
            
            # Add enlarged annotations with counts AND percentages
            for i in range(2):
                for j in range(2):
                    count = cm[i, j]
                    pct = 100.0 * count / cm_total
                    text_color = 'white' if count > cm.max() * 0.45 else 'black'
                    ax.text(
                        j + 0.5, i + 0.5,
                        f'{count}\n({pct:.1f}%)',
                        ha='center', va='center',
                        color=text_color,
                        fontsize=18, fontweight='bold'
                    )
            
            ax.set_title(f'{model_name}', fontsize=14, fontweight='bold', pad=10)
            ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
            ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
            ax.tick_params(labelsize=11)
            # Bold tick labels
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontweight('bold')
        
        plt.suptitle('Confusion Matrices', fontsize=16, fontweight='bold', y=1.01)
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
    
    def run_complete_pipeline(self, shap_sample_indices=[0, 1, 2]):
        """
        Run the complete pipeline with comprehensive analysis
        
        Args:
            shap_sample_indices: List of sample indices for detailed SHAP analysis
        """
        print("\n" + "🚀" * 40)
        print(" " * 15 + "AI TEXT DETECTION PIPELINE")
        print(" " * 12 + "(Enhanced with Comprehensive SHAP)")
        print("🚀" * 40 + "\n")
        
        # Load data
        self.load_data()
        
        # Define models
        self.define_models()
        
        # Train models
        self.train_models()
        
        # Plot confusion matrices
        self.plot_confusion_matrices()
        
        # Plot XGBoost importance
        self.plot_xgboost_importance()
        
        # Comprehensive SHAP analysis
        self.comprehensive_shap_analysis(sample_indices=shap_sample_indices)
        
        print("\n" + "🎉" * 40)
        print(" " * 15 + "PIPELINE COMPLETE - ALL OUTPUTS SAVED")
        print("🎉" * 40)
        print(f"\nAll outputs saved to: {self.output_dir.absolute()}")
        print(f"SHAP visualizations in: {(self.output_dir / 'shap_visualizations').absolute()}")
        
        return self


def main():
    """Main execution function"""
    
    # File paths - UPDATE THESE TO YOUR ACTUAL PATHS
    TRAIN_PATH = '/project/home/p201307/colin_data/pan_clef_train.csv'
    TEST_PATH = '/project/home/p201307/colin_data/pan_clef_test.csv'
    OUTPUT_DIR = './panclef_model'
    
    # Create and run pipeline
    pipeline = AITextDetectionPipeline(
        train_path=TRAIN_PATH,
        test_path=TEST_PATH,
        output_dir=OUTPUT_DIR
    )
    
    # Run complete pipeline with detailed SHAP analysis on samples 0, 1, 2, 5, 10
    pipeline.run_complete_pipeline(shap_sample_indices=[0, 1, 2, 5, 10])
    
    print("\n" + "📊" * 40)
    print("FINAL RESULTS SUMMARY")
    print("📊" * 40)
    print("\nModel Performance:")

    print(pipeline.results_df.to_string(index=False))
    
    print("\n" + "✅" * 40)
    print("ALL DONE!")
    print("✅" * 40)


if __name__ == "__main__":
    main()