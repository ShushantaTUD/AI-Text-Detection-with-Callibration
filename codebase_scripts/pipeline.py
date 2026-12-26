"""
AI-Generated Text Detection Model Training and SHAP Analysis
==============================================================
FIXED VERSION: Resolves XGBoost-SHAP compatibility issues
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

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10


class AITextDetectionPipeline:
    """Complete pipeline for AI text detection model training and analysis"""
    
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
                display_labels=['Human (0)', 'AI (1)']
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
        """Plot XGBoost feature importance"""
        print("\n" + "=" * 80)
        print("PLOTTING XGBOOST FEATURE IMPORTANCE")
        print("=" * 80)
        
        xgb_model = self.models['XGBoost']
        
        # Get feature importances
        importance_df = pd.DataFrame({
            'feature': self.FEATURES,
            'importance': xgb_model.feature_importances_
        }).sort_values(by='importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(importance_df.head(10).to_string(index=False))
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 12))
        xgb.plot_importance(
            xgb_model,
            max_num_features=30,
            importance_type="gain",
            ax=ax,
            show_values=True,
            grid=False
        )
        ax.set_title("XGBoost Feature Importances (Top 30)", fontsize=14, fontweight='bold')
        ax.tick_params(axis="both", labelsize=10)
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
        """
        Create SHAP explainer with multiple fallback strategies
        
        This handles the XGBoost-SHAP compatibility issue
        """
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
            
            # Create a wrapper function
            def model_predict(X):
                return model.predict_proba(X)[:, 1]  # Return probability of class 1
            
            # Use masker for tabular data
            masker = shap.maskers.Independent(X_sample, max_samples=100)
            explainer = shap.Explainer(model_predict, masker)
            print("   ✅ SUCCESS: Using general Explainer with predict_proba")
            return explainer, "Explainer (predict_proba)"
        except Exception as e:
            print(f"   ❌ Failed: {str(e)[:100]}")
        
        # Strategy 5: KernelExplainer (slowest but most reliable)
        try:
            print("   Strategy 5: KernelExplainer (slowest, most reliable)...")
            
            # Use a smaller background dataset for KernelExplainer
            background = shap.sample(X_sample, min(100, len(X_sample)))
            
            # Create prediction function
            def predict_fn(X):
                return model.predict_proba(X)[:, 1]
            
            explainer = shap.KernelExplainer(predict_fn, background)
            print("   ✅ SUCCESS: Using KernelExplainer")
            print("   ⚠️  Note: This will be slower than TreeExplainer")
            return explainer, "KernelExplainer"
        except Exception as e:
            print(f"   ❌ Failed: {str(e)[:100]}")
        
        # If all strategies fail
        raise RuntimeError(
            "❌ ALL STRATEGIES FAILED!\n"
            "Could not create SHAP explainer with any method.\n"
            "This might be due to incompatible versions.\n"
            "Try: pip install --upgrade shap xgboost\n"
            "Or: pip install xgboost==1.7.6 shap==0.44.0"
        )
    
    def shap_analysis(self, sample_index=0):
        """
        Perform SHAP analysis on XGBoost model
        
        Args:
            sample_index: Index of test sample for single observation analysis
        """
        print("\n" + "=" * 80)
        print("SHAP EXPLAINABILITY ANALYSIS")
        print("=" * 80)
        
        xgb_model = self.models['XGBoost']
        
        # Use a sample for faster computation
        sample_size = min(500, len(self.X_test))
        X_test_sample = self.X_test.iloc[:sample_size].copy()
        
        print(f"\nInitializing SHAP explainer...")
        print(f"Using {sample_size} test samples for analysis")
        
        # Create SHAP explainer with robust fallback strategies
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
        
        # 1. Global Feature Importance (Bar Plot)
        print("\n" + "─" * 80)
        print("1. GLOBAL FEATURE IMPORTANCE")
        print("─" * 80)
        
        try:
            fig, ax = plt.subplots(figsize=(10, 10))
            shap.summary_plot(
                shap_values,
                X_test_sample,
                plot_type='bar',
                show=False,
                max_display=20
            )
            plt.title('SHAP Global Feature Importance (Top 20)', fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            
            global_path = self.output_dir / "shap_global_importance.png"
            plt.savefig(global_path, bbox_inches='tight')
            print(f"✅ Global importance plot saved to: {global_path}")
            plt.close()
        except Exception as e:
            print(f"❌ Error creating global importance plot: {e}")
        
        # 2. SHAP Summary Plot (Beeswarm)
        print("\n" + "─" * 80)
        print("2. SHAP SUMMARY PLOT (Feature Impact)")
        print("─" * 80)
        print("\nColor interpretation:")
        print("  • Red = Higher feature values")
        print("  • Blue = Lower feature values")
        print("  • Right = Pushes toward AI-generated (1)")
        print("  • Left = Pushes toward human-written (0)")
        
        try:
            fig, ax = plt.subplots(figsize=(10, 12))
            shap.summary_plot(
                shap_values,
                X_test_sample,
                show=False,
                max_display=20
            )
            plt.title('SHAP Summary Plot: Feature Impact on Predictions', 
                     fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            
            summary_path = self.output_dir / "shap_summary_plot.png"
            plt.savefig(summary_path, bbox_inches='tight')
            print(f"✅ Summary plot saved to: {summary_path}")
            plt.close()
        except Exception as e:
            print(f"❌ Error creating summary plot: {e}")
        
        # 3. Single Observation Analysis
        print("\n" + "─" * 80)
        print(f"3. SINGLE OBSERVATION ANALYSIS (Sample #{sample_index})")
        print("─" * 80)
        
        try:
            # Get the sample
            sample = self.X_test.iloc[sample_index:sample_index+1]
            true_label = self.y_test.iloc[sample_index]
            pred_label = self.predictions['XGBoost'][sample_index]
            pred_proba = xgb_model.predict_proba(sample)[0]
            
            print(f"\nSample Information:")
            print(f"  True Label: {'AI-generated' if true_label == 1 else 'Human-written'} ({true_label})")
            print(f"  Predicted Label: {'AI-generated' if pred_label == 1 else 'Human-written'} ({pred_label})")
            print(f"  Prediction Confidence: {pred_proba[pred_label]:.2%}")
            print(f"  Probabilities: [Human: {pred_proba[0]:.2%}, AI: {pred_proba[1]:.2%}]")
            
            # Calculate SHAP values for single sample
            if sample_index < len(X_test_sample):
                single_shap = shap_values[sample_index:sample_index+1]
            else:
                # Recalculate if sample is outside the sample range
                single_shap = explainer(sample)
            
            # Waterfall plot
            try:
                fig, ax = plt.subplots(figsize=(10, 8))
                shap.plots.waterfall(single_shap[0], show=False, max_display=20)
                plt.title(f'SHAP Waterfall Plot for Sample #{sample_index}\n'
                         f'True: {true_label}, Predicted: {pred_label}',
                         fontsize=12, fontweight='bold')
                plt.tight_layout()
                
                waterfall_path = self.output_dir / f"shap_waterfall_sample_{sample_index}.png"
                plt.savefig(waterfall_path, bbox_inches='tight')
                print(f"\n✅ Waterfall plot saved to: {waterfall_path}")
                plt.close()
            except Exception as e:
                print(f"❌ Error creating waterfall plot: {e}")
            
            # Force plot (as image)
            try:
                print("\n📊 Generating force plot...")
                fig, ax = plt.subplots(figsize=(20, 3))
                shap.plots.force(single_shap[0], matplotlib=True, show=False)
                
                force_path = self.output_dir / f"shap_force_plot_sample_{sample_index}.png"
                plt.savefig(force_path, bbox_inches='tight')
                print(f"✅ Force plot saved to: {force_path}")
                plt.close()
            except Exception as e:
                print(f"❌ Error creating force plot: {e}")
            
            # Feature values for the sample
            print("\n📋 Top 10 Feature Values for this Sample:")
            
            # Get SHAP values properly
            if hasattr(single_shap, 'values'):
                shap_vals = single_shap.values[0]
            else:
                shap_vals = single_shap[0]
            
            feature_values = pd.DataFrame({
                'Feature': self.FEATURES,
                'Value': sample.values[0],
                'SHAP Value': shap_vals
            }).sort_values(by='SHAP Value', key=abs, ascending=False)
            
            print(feature_values.head(10).to_string(index=False))
            
            # Save feature values
            feature_values_path = self.output_dir / f"sample_{sample_index}_feature_values.csv"
            feature_values.to_csv(feature_values_path, index=False)
            print(f"\n✅ Feature values saved to: {feature_values_path}")
            
        except Exception as e:
            print(f"❌ Error in single observation analysis: {e}")
            import traceback
            traceback.print_exc()
        
        print("\n" + "=" * 80)
        print("SHAP ANALYSIS COMPLETE")
        print("=" * 80)
        
        return self
    
    def run_complete_pipeline(self, shap_sample_indices=[0, 1, 2]):
        """
        Run the complete pipeline
        
        Args:
            shap_sample_indices: List of sample indices for single observation SHAP analysis
        """
        print("\n" + "🚀" * 40)
        print(" " * 20 + "AI TEXT DETECTION PIPELINE")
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
        
        # SHAP analysis on multiple samples
        for idx in shap_sample_indices:
            if idx < len(self.X_test):
                self.shap_analysis(sample_index=idx)
            else:
                print(f"\n⚠️  Sample index {idx} is out of range (max: {len(self.X_test)-1}), skipping...")
        
        print("\n" + "🎉" * 40)
        print(" " * 15 + "PIPELINE COMPLETE - ALL OUTPUTS SAVED")
        print("🎉" * 40)
        print(f"\nAll outputs saved to: {self.output_dir.absolute()}")
        
        return self


def main():
    """Main execution function"""
    
    # File paths - UPDATE THESE TO YOUR ACTUAL PATHS
    TRAIN_PATH = '/Users/shushanta/Downloads/coling_train (1).csv'
    TEST_PATH = '/Users/shushanta/Downloads/coling_test.csv'
    OUTPUT_DIR = './model_outputs'
    
    # Create and run pipeline
    pipeline = AITextDetectionPipeline(
        train_path=TRAIN_PATH,
        test_path=TEST_PATH,
        output_dir=OUTPUT_DIR
    )
    
    # Run complete pipeline with SHAP analysis on samples 0, 1, and 2
    pipeline.run_complete_pipeline(shap_sample_indices=[0, 1, 2])
    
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