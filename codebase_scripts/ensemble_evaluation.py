#!/usr/bin/env python3
"""
Cross-Dataset Ensemble Evaluation Script

This script tests ensemble performance when models are trained on different datasets
and evaluated on an independent test dataset (Ghostbuster).

Usage:
    1. Set the configuration variables below
    2. Run: python ensemble_evaluation.py
"""

# ============================================================================
# CONFIGURATION - MODIFY THESE VARIABLES
# ============================================================================

# Training Dataset 1 (e.g., PAN CLEF)
DATASET1_TRAIN_PATH = '/Users/shushanta/Downloads/XAI-main 6/pan_clef_train.csv'
DATASET1_TEST_PATH = '/Users/shushanta/Downloads/XAI-main 6/pan_clef_test.csv'

# Training Dataset 2 (e.g., COLING)
DATASET2_TRAIN_PATH = '/Users/shushanta/Downloads/XAI-main 6/coling_train (1).csv'
DATASET2_TEST_PATH = '/Users/shushanta/Downloads/XAI-main 6/coling_test.csv'

# Independent Test Dataset (e.g., Ghostbuster) - for cross-dataset generalization
INDEPENDENT_TEST_PATH = '/Users/shushanta/Downloads/XAI-main 6/ghostbuster_wp_with_features.csv'

# Output configuration
OUTPUT_DIR = './results'

# Model configuration
N_FOLDS = 5  # Number of cross-validation folds
RANDOM_STATE = 47  # Random seed for reproducibility (matches training pipeline)
TARGET_COLUMN = 'label'  # Name of the target column

# Optional: Specify features manually (leave as None to auto-detect)
# If None, all columns except TARGET_COLUMN will be used as features
FEATURES = [
    'character_count',
    'clause_sentence_ratio',
    'discourse_marker_count',
    'figurative_language_score',
    'flesch_reading_ease',
    'grammatical_mistakes',
    'gzip_ratio',
    'hapax_ratio',
    'modal_freq',
    'paragraph_coherence_consistency',
    'paragraph_count',
    'pos_2gram_variety',
    'pos_3gram_variety',
    'pos_4gram_variety',
    'pos_diversity',
    'pronoun_ratio',
    'punctuation_count',
    'question_stmt_ratio',
    'repetition_rate',
    'sentence_complexity',
    'sentence_length_difference',
    'sentence_length_variation',
    'sentiment_subjectivity',
    'specificity_score',
    'stopword_count',
    'transition_variety_score',
    'type_token_ratio',
    'unique_word_count',
    'word_count',
    'word_entropy',
]

# ============================================================================
# END OF CONFIGURATION
# ============================================================================

import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold
from sklearn.svm import SVC
from xgboost import XGBClassifier


class CrossDatasetEnsemble:
    """
    Ensemble model that trains base models on different datasets
    and combines predictions using stacking or averaging.
    """
    
    def __init__(self, features, target='label', n_folds=5, random_state=42, output_dir='./results'):
        """
        Initialize the ensemble.
        
        Args:
            features: List of feature column names
            target: Target column name
            n_folds: Number of folds for cross-validation
            random_state: Random seed for reproducibility
            output_dir: Directory to save results and plots
        """
        self.features = features
        self.target = target
        self.n_folds = n_folds
        self.random_state = random_state
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Define base models
        self.models = {
            'XGBoost': XGBClassifier(
                eval_metric='logloss',
                random_state=random_state,
                n_jobs=-1
            ),
            'Random Forest': RandomForestClassifier(
                random_state=random_state,
                n_jobs=-1
            ),
            'Logistic Regression': LogisticRegression(
                random_state=random_state,
                max_iter=2000
            ),
            'SVM': SVC(
                probability=True,
                random_state=random_state
            ),
        }
        
        # Stacker model
        self.stacker = LogisticRegression(
            max_iter=2000,
            random_state=random_state
        )
        
    def train_and_predict_kfold(self, model, train_data, test_data, model_name, dataset_name):
        """
        Train a model using K-Fold CV for OOF predictions (stacking), then train on
        FULL training data for test-set predictions (consistent with standard evaluation).
        
        Args:
            model: Sklearn-compatible model
            train_data: Training DataFrame with features and target
            test_data: Test DataFrame with features only
            model_name: Name of the model for logging
            dataset_name: Name of the training dataset
            
        Returns:
            test_preds: Test predictions from full-data model (probabilities)
            oof_preds: Out-of-fold predictions for training data (for stacking)
        """
        print(f"  Fold ", end='')
        
        # Initialize predictions
        oof_preds = np.zeros(train_data.shape[0])
        
        # Prepare data
        X_train = train_data[self.features]
        y_train = train_data[self.target]
        X_test = test_data[self.features]
        
        # K-Fold cross-validation (for OOF predictions only)
        kf = KFold(n_splits=self.n_folds, random_state=self.random_state, shuffle=True)
        
        fold_metrics = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train), 1):
            print(f"{fold}...", end=' ')
            
            # Split data
            X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
            
            # Clone and train model
            fold_model = clone(model)
            fold_model.fit(X_tr, y_tr)
            
            # Predict on validation set (OOF)
            val_preds_proba = fold_model.predict_proba(X_val)[:, 1]
            oof_preds[val_idx] = val_preds_proba
            
            # Calculate metrics
            val_preds_binary = (val_preds_proba > 0.5).astype(int)
            fold_f1 = f1_score(y_val, val_preds_binary)
            fold_auc = roc_auc_score(y_val, val_preds_proba)
            
            fold_metrics.append({'fold': fold, 'f1': fold_f1, 'auc': fold_auc})
        
        # Calculate overall OOF metrics
        oof_preds_binary = (oof_preds > 0.5).astype(int)
        overall_f1 = f1_score(y_train, oof_preds_binary)
        overall_auc = roc_auc_score(y_train, oof_preds)
        
        print(f"OOF F1={overall_f1:.4f}, AUC={overall_auc:.4f} | ", end='')
        
        # Train on FULL training data for test predictions
        full_model = clone(model)
        full_model.fit(X_train, y_train)
        test_preds = full_model.predict_proba(X_test)[:, 1]
        
        print(f"Done! (full-data model trained for test predictions)")
        
        return test_preds, oof_preds
    
    def train_on_datasets(self, dataset1_train, dataset1_test, dataset2_train, dataset2_test, independent_test):
        """
        Train all base models on both datasets and generate predictions on multiple test sets.
        
        Each model is trained ONCE per dataset (full training data), then predictions are
        generated for all relevant test sets from that single trained model.
        K-Fold is used only for OOF predictions needed by the stacker.
        
        Args:
            dataset1_train: First training DataFrame
            dataset1_test: First dataset's test DataFrame
            dataset2_train: Second training DataFrame
            dataset2_test: Second dataset's test DataFrame
            independent_test: Independent test DataFrame (e.g., Ghostbuster)
        """
        print(f"\n{'#'*80}")
        print(f"# TRAINING PHASE")
        print(f"{'#'*80}")
        
        # Storage for predictions on different test sets
        dataset1_on_d1test_preds = pd.DataFrame()
        dataset2_on_d2test_preds = pd.DataFrame()
        dataset1_on_indep_preds = pd.DataFrame()
        dataset2_on_indep_preds = pd.DataFrame()
        dataset1_oof = pd.DataFrame()
        dataset2_oof = pd.DataFrame()
        
        # Prepare test feature matrices once
        X_d1test = dataset1_test[self.features]
        X_d2test = dataset2_test[self.features]
        X_indep = independent_test[self.features]
        
        # Train each model on both datasets
        for model_name, model in self.models.items():
            # --- Dataset 1 ---
            print(f"\n{model_name} on Dataset 1:")
            d1_on_d1test, d1_oof = self.train_and_predict_kfold(
                model, dataset1_train, dataset1_test, model_name, "Dataset 1"
            )
            dataset1_on_d1test_preds[model_name] = d1_on_d1test
            dataset1_oof[model_name] = d1_oof
            
            # Reuse the full-data model to predict on independent test
            # (train full model again identically — same data, same clone)
            print(f"  → Predicting on Independent Test with same full-data model...")
            full_model_d1 = clone(model)
            full_model_d1.fit(dataset1_train[self.features], dataset1_train[self.target])
            dataset1_on_indep_preds[model_name] = full_model_d1.predict_proba(X_indep)[:, 1]
            
            # --- Dataset 2 ---
            print(f"\n{model_name} on Dataset 2:")
            d2_on_d2test, d2_oof = self.train_and_predict_kfold(
                model, dataset2_train, dataset2_test, model_name, "Dataset 2"
            )
            dataset2_on_d2test_preds[model_name] = d2_on_d2test
            dataset2_oof[model_name] = d2_oof
            
            # Reuse the full-data model to predict on independent test
            print(f"  → Predicting on Independent Test with same full-data model...")
            full_model_d2 = clone(model)
            full_model_d2.fit(dataset2_train[self.features], dataset2_train[self.target])
            dataset2_on_indep_preds[model_name] = full_model_d2.predict_proba(X_indep)[:, 1]
        
        # Store all predictions
        self.dataset1_on_d1test_preds = dataset1_on_d1test_preds
        self.dataset2_on_d2test_preds = dataset2_on_d2test_preds
        self.dataset1_on_indep_preds = dataset1_on_indep_preds
        self.dataset2_on_indep_preds = dataset2_on_indep_preds
        self.dataset1_oof = dataset1_oof
        self.dataset2_oof = dataset2_oof
        
        # Train stacker on combined OOF predictions
        print(f"\n{'='*80}")
        print("Training Stacker Model on Combined OOF Predictions")
        print(f"{'='*80}")
        
        n_samples_d1 = dataset1_train.shape[0]
        n_samples_d2 = dataset2_train.shape[0]
        
        # Create feature names for combined predictions
        feature_names = []
        for model_name in self.models.keys():
            feature_names.append(f"{model_name}_D1")
            feature_names.append(f"{model_name}_D2")
        
        # Initialize combined OOF matrix
        combined_oof = np.zeros((n_samples_d1 + n_samples_d2, len(feature_names)))
        
        # Fill Dataset 1 OOF (top rows)
        for i, model_name in enumerate(self.models.keys()):
            combined_oof[:n_samples_d1, i*2] = dataset1_oof[model_name].values
            combined_oof[:n_samples_d1, i*2 + 1] = 0
        
        # Fill Dataset 2 OOF (bottom rows)
        for i, model_name in enumerate(self.models.keys()):
            combined_oof[n_samples_d1:, i*2] = 0
            combined_oof[n_samples_d1:, i*2 + 1] = dataset2_oof[model_name].values
        
        # Combine targets
        combined_targets = pd.concat([dataset1_train[self.target], dataset2_train[self.target]], axis=0)
        
        # Convert to DataFrame for consistency
        combined_oof_df = pd.DataFrame(combined_oof, columns=feature_names)
        
        self.stacker.fit(combined_oof_df, combined_targets)
        print("  Stacker training complete!")
        
    def evaluate_on_independent_test(self, dataset1_test, dataset2_test, independent_test):
        """
        Evaluate ensemble strategies on the independent test dataset.
        
        Args:
            dataset1_test: Dataset 1's own test set (for in-domain baseline)
            dataset2_test: Dataset 2's own test set (for in-domain baseline)
            independent_test: Independent test set (e.g., Ghostbuster)
            
        Returns:
            results: Dictionary containing evaluation results
        """
        
        # Print in-domain performance for context
        print(f"\n{'#'*80}")
        print(f"# IN-DOMAIN PERFORMANCE (FOR REFERENCE)")
        print(f"{'#'*80}")
        
        print(f"\nDataset 1 models on Dataset 1 test set:")
        print("="*80)
        for model_name in self.dataset1_on_d1test_preds.columns:
            preds_proba = self.dataset1_on_d1test_preds[model_name].values
            preds_binary = (preds_proba > 0.5).astype(int)
            f1 = f1_score(dataset1_test[self.target].values, preds_binary)
            print(f"  {model_name:20s} - F1: {f1:.4f}")
        
        ensemble_d1 = self.dataset1_on_d1test_preds.mean(axis=1).values
        ensemble_d1_binary = (ensemble_d1 > 0.5).astype(int)
        ensemble_d1_f1 = f1_score(dataset1_test[self.target].values, ensemble_d1_binary)
        print(f"  {'Ensemble':20s} - F1: {ensemble_d1_f1:.4f}")
        
        print(f"\nDataset 2 models on Dataset 2 test set:")
        print("="*80)
        for model_name in self.dataset2_on_d2test_preds.columns:
            preds_proba = self.dataset2_on_d2test_preds[model_name].values
            preds_binary = (preds_proba > 0.5).astype(int)
            f1 = f1_score(dataset2_test[self.target].values, preds_binary)
            print(f"  {model_name:20s} - F1: {f1:.4f}")
        
        ensemble_d2 = self.dataset2_on_d2test_preds.mean(axis=1).values
        ensemble_d2_binary = (ensemble_d2 > 0.5).astype(int)
        ensemble_d2_f1 = f1_score(dataset2_test[self.target].values, ensemble_d2_binary)
        print(f"  {'Ensemble':20s} - F1: {ensemble_d2_f1:.4f}")
        
        # Main evaluation
        print(f"\n{'#'*80}")
        print(f"# MAIN EVALUATION: CROSS-DATASET GENERALIZATION ON GHOSTBUSTER")
        print(f"{'#'*80}")
        
        y_true = independent_test[self.target].values
        results = {
            'dataset_name': 'Independent_Test_Ghostbuster',
            'timestamp': datetime.now().isoformat(),
            'strategies': {}
        }
        
        # Strategy 1: Models trained on Dataset 1
        print(f"\n{'='*80}")
        print("Strategy 1: Ensemble of models trained on Dataset 1")
        print(f"{'='*80}")
        results['strategies']['dataset1_ensemble'] = self._evaluate_strategy_with_full_report(
            self.dataset1_on_indep_preds, y_true, "Dataset1_on_Ghostbuster"
        )
        
        # Strategy 2: Models trained on Dataset 2
        print(f"\n{'='*80}")
        print("Strategy 2: Ensemble of models trained on Dataset 2")
        print(f"{'='*80}")
        results['strategies']['dataset2_ensemble'] = self._evaluate_strategy_with_full_report(
            self.dataset2_on_indep_preds, y_true, "Dataset2_on_Ghostbuster"
        )
        
        # Strategy 3: Cross-dataset averaging (model-wise)
        print(f"\n{'='*80}")
        print("Strategy 3: Cross-dataset averaging (per model)")
        print(f"{'='*80}")
        cross_avg_results = {}
        for model_name in self.models.keys():
            avg_preds = (self.dataset1_on_indep_preds[model_name] + 
                        self.dataset2_on_indep_preds[model_name]) / 2
            model_results = self._evaluate_single_with_full_report(
                avg_preds, y_true, f"CrossAvg_{model_name.replace(' ', '_')}_on_Ghostbuster"
            )
            cross_avg_results[model_name] = model_results
        results['strategies']['cross_dataset_averaging'] = cross_avg_results
        
        # Strategy 4: Combined ensemble (all predictions from both datasets)
        print(f"\n{'='*80}")
        print("Strategy 4: Combined ensemble (all models from both datasets)")
        print(f"{'='*80}")
        
        dataset1_renamed = self.dataset1_on_indep_preds.copy()
        dataset2_renamed = self.dataset2_on_indep_preds.copy()
        
        dataset1_renamed.columns = [f"{col}_D1" for col in dataset1_renamed.columns]
        dataset2_renamed.columns = [f"{col}_D2" for col in dataset2_renamed.columns]
        
        combined_preds = pd.concat([dataset1_renamed, dataset2_renamed], axis=1)
        results['strategies']['combined_ensemble'] = self._evaluate_strategy_with_full_report(
            combined_preds, y_true, "Combined_Ensemble_on_Ghostbuster"
        )
        
        # Breakdown analysis by source (LLM generator)
        if 'source' in independent_test.columns:
            print(f"\n{'#'*80}")
            print(f"# BREAKDOWN BY SOURCE (LLM GENERATOR)")
            print(f"{'#'*80}")
            results['breakdown_by_source'] = self._evaluate_by_source(
                independent_test, self.dataset1_on_indep_preds, self.dataset2_on_indep_preds
            )
            # Save source breakdown to CSV
            self._save_breakdown_csv(results['breakdown_by_source'], 'breakdown_by_source.csv')
        
        # Breakdown analysis by category
        if 'category' in independent_test.columns:
            print(f"\n{'#'*80}")
            print(f"# BREAKDOWN BY CATEGORY")
            print(f"{'#'*80}")
            results['breakdown_by_category'] = self._evaluate_by_category(
                independent_test, self.dataset1_on_indep_preds, self.dataset2_on_indep_preds
            )
            # Save category breakdown to CSV
            self._save_breakdown_csv(results['breakdown_by_category'], 'breakdown_by_category.csv')
        
        return results
    
    def _evaluate_by_source(self, test_data, dataset1_preds, dataset2_preds):
        """Evaluate ensemble performance broken down by source (LLM generator)."""
        breakdown = {}
        sources = test_data['source'].unique()
        
        for source in sorted(sources):
            print(f"\n{'='*80}")
            print(f"Source: {source}")
            print(f"{'='*80}")
            
            source_mask = test_data['source'] == source
            source_indices = test_data[source_mask].index.tolist()
            y_true_source = test_data.loc[source_mask, self.target].values
            
            d1_preds_source = dataset1_preds.loc[source_indices]
            d2_preds_source = dataset2_preds.loc[source_indices]
            
            source_results = {'n_samples': len(source_indices), 'strategies': {}}
            
            # Dataset 1 ensemble
            d1_ensemble = d1_preds_source.mean(axis=1).values
            d1_ensemble_binary = (d1_ensemble > 0.5).astype(int)
            source_results['strategies']['dataset1_ensemble'] = {
                'f1': f1_score(y_true_source, d1_ensemble_binary, zero_division=0),
                'precision': precision_score(y_true_source, d1_ensemble_binary, zero_division=0),
                'recall': recall_score(y_true_source, d1_ensemble_binary, zero_division=0),
                'accuracy': accuracy_score(y_true_source, d1_ensemble_binary)
            }
            
            # Dataset 2 ensemble
            d2_ensemble = d2_preds_source.mean(axis=1).values
            d2_ensemble_binary = (d2_ensemble > 0.5).astype(int)
            source_results['strategies']['dataset2_ensemble'] = {
                'f1': f1_score(y_true_source, d2_ensemble_binary, zero_division=0),
                'precision': precision_score(y_true_source, d2_ensemble_binary, zero_division=0),
                'recall': recall_score(y_true_source, d2_ensemble_binary, zero_division=0),
                'accuracy': accuracy_score(y_true_source, d2_ensemble_binary)
            }
            
            # Combined ensemble
            combined_ensemble = pd.concat([d1_preds_source, d2_preds_source], axis=1).mean(axis=1).values
            combined_ensemble_binary = (combined_ensemble > 0.5).astype(int)
            source_results['strategies']['combined_ensemble'] = {
                'f1': f1_score(y_true_source, combined_ensemble_binary, zero_division=0),
                'precision': precision_score(y_true_source, combined_ensemble_binary, zero_division=0),
                'recall': recall_score(y_true_source, combined_ensemble_binary, zero_division=0),
                'accuracy': accuracy_score(y_true_source, combined_ensemble_binary)
            }
            
            breakdown[source] = source_results
            
            print(f"  Samples: {source_results['n_samples']}")
            print(f"\n  Strategy Performance:")
            for strategy_name, metrics in source_results['strategies'].items():
                print(f"    {strategy_name:20s} - F1: {metrics['f1']:.4f}, "
                      f"Precision: {metrics['precision']:.4f}, "
                      f"Recall: {metrics['recall']:.4f}")
        
        return breakdown
    
    def _evaluate_by_category(self, test_data, dataset1_preds, dataset2_preds):
        """Evaluate ensemble performance broken down by category."""
        breakdown = {}
        categories = test_data['category'].unique()
        
        for category in sorted(categories):
            print(f"\n{'='*80}")
            print(f"Category: {category}")
            print(f"{'='*80}")
            
            cat_mask = test_data['category'] == category
            cat_indices = test_data[cat_mask].index.tolist()
            y_true_cat = test_data.loc[cat_mask, self.target].values
            
            d1_preds_cat = dataset1_preds.loc[cat_indices]
            d2_preds_cat = dataset2_preds.loc[cat_indices]
            
            cat_results = {'n_samples': len(cat_indices), 'strategies': {}}
            
            # Dataset 1 ensemble
            d1_ensemble = d1_preds_cat.mean(axis=1).values
            d1_ensemble_binary = (d1_ensemble > 0.5).astype(int)
            cat_results['strategies']['dataset1_ensemble'] = {
                'f1': f1_score(y_true_cat, d1_ensemble_binary, zero_division=0),
                'precision': precision_score(y_true_cat, d1_ensemble_binary, zero_division=0),
                'recall': recall_score(y_true_cat, d1_ensemble_binary, zero_division=0),
                'accuracy': accuracy_score(y_true_cat, d1_ensemble_binary)
            }
            
            # Dataset 2 ensemble
            d2_ensemble = d2_preds_cat.mean(axis=1).values
            d2_ensemble_binary = (d2_ensemble > 0.5).astype(int)
            cat_results['strategies']['dataset2_ensemble'] = {
                'f1': f1_score(y_true_cat, d2_ensemble_binary, zero_division=0),
                'precision': precision_score(y_true_cat, d2_ensemble_binary, zero_division=0),
                'recall': recall_score(y_true_cat, d2_ensemble_binary, zero_division=0),
                'accuracy': accuracy_score(y_true_cat, d2_ensemble_binary)
            }
            
            # Combined ensemble
            combined_ensemble = pd.concat([d1_preds_cat, d2_preds_cat], axis=1).mean(axis=1).values
            combined_ensemble_binary = (combined_ensemble > 0.5).astype(int)
            cat_results['strategies']['combined_ensemble'] = {
                'f1': f1_score(y_true_cat, combined_ensemble_binary, zero_division=0),
                'precision': precision_score(y_true_cat, combined_ensemble_binary, zero_division=0),
                'recall': recall_score(y_true_cat, combined_ensemble_binary, zero_division=0),
                'accuracy': accuracy_score(y_true_cat, combined_ensemble_binary)
            }
            
            breakdown[category] = cat_results
            
            print(f"  Samples: {cat_results['n_samples']}")
            print(f"\n  Strategy Performance:")
            for strategy_name, metrics in cat_results['strategies'].items():
                print(f"    {strategy_name:20s} - F1: {metrics['f1']:.4f}, "
                      f"Precision: {metrics['precision']:.4f}, "
                      f"Recall: {metrics['recall']:.4f}")
        
        return breakdown
    
    def _save_breakdown_csv(self, breakdown_data, filename):
        """Save breakdown analysis to CSV file."""
        rows = []
        for group_name, group_data in breakdown_data.items():
            for strategy_name, metrics in group_data['strategies'].items():
                rows.append({
                    'Group': group_name,
                    'N_Samples': group_data['n_samples'],
                    'Strategy': strategy_name,
                    'F1': metrics['f1'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'Accuracy': metrics['accuracy']
                })
        
        df = pd.DataFrame(rows)
        csv_path = self.output_dir / filename
        df.to_csv(csv_path, index=False)
        print(f"\n  Breakdown CSV saved to: {csv_path}")
    
    def _evaluate_strategy_with_full_report(self, predictions_df, y_true, strategy_name):
        """
        Evaluate a strategy with multiple model predictions and generate full classification report.
        
        Args:
            predictions_df: DataFrame with prediction probabilities from multiple models
            y_true: True labels
            strategy_name: Name for saving plots
            
        Returns:
            results: Dictionary with metrics and model-wise results
        """
        results = {'individual_models': {}, 'ensemble': {}}
        
        # Evaluate each model individually
        print("\n  Individual Model Performance:")
        for model_name in predictions_df.columns:
            preds_proba = predictions_df[model_name].values
            preds_binary = (preds_proba > 0.5).astype(int)
            
            # Calculate metrics
            model_metrics = {
                'accuracy': accuracy_score(y_true, preds_binary),
                'precision': precision_score(y_true, preds_binary, zero_division=0),
                'recall': recall_score(y_true, preds_binary, zero_division=0),
                'f1': f1_score(y_true, preds_binary, zero_division=0),
                'auc': roc_auc_score(y_true, preds_proba),
            }
            
            results['individual_models'][model_name] = model_metrics
            print(f"    {model_name:20s} - F1: {model_metrics['f1']:.4f}, "
                  f"Precision: {model_metrics['precision']:.4f}, "
                  f"Recall: {model_metrics['recall']:.4f}, "
                  f"AUC: {model_metrics['auc']:.4f}")
            
            # Save individual model classification report
            self._save_classification_report(
                y_true, preds_binary, f"{strategy_name}_{model_name.replace(' ', '_')}"
            )
        
        # Ensemble: Average predictions
        print(f"\n  Ensemble (Mean Averaging):")
        ensemble_preds = predictions_df.mean(axis=1).values
        ensemble_preds_binary = (ensemble_preds > 0.5).astype(int)
        
        ensemble_results = {
            'accuracy': accuracy_score(y_true, ensemble_preds_binary),
            'precision': precision_score(y_true, ensemble_preds_binary, zero_division=0),
            'recall': recall_score(y_true, ensemble_preds_binary, zero_division=0),
            'f1': f1_score(y_true, ensemble_preds_binary, zero_division=0),
            'auc': roc_auc_score(y_true, ensemble_preds),
        }
        
        results['ensemble'] = ensemble_results
        print(f"    Ensemble F1:        {ensemble_results['f1']:.4f}")
        print(f"    Ensemble Precision: {ensemble_results['precision']:.4f}")
        print(f"    Ensemble Recall:    {ensemble_results['recall']:.4f}")
        print(f"    Ensemble Accuracy:  {ensemble_results['accuracy']:.4f}")
        print(f"    Ensemble AUC:       {ensemble_results['auc']:.4f}")
        
        # Save ensemble classification report
        self._save_classification_report(
            y_true, ensemble_preds_binary, f"{strategy_name}_Ensemble"
        )
        
        # Print ensemble classification report to console
        print(f"\n  Full Classification Report (Ensemble):")
        print("  " + "="*76)
        report_str = classification_report(
            y_true, ensemble_preds_binary,
            target_names=['Human', 'AI-Generated'],
            digits=4
        )
        for line in report_str.split('\n'):
            print(f"  {line}")
        
        # Generate plots
        self._plot_roc_curve(predictions_df, y_true, strategy_name)
        self._plot_confusion_matrix(ensemble_preds, y_true, f"{strategy_name}_Ensemble")
        
        return results
    
    def _evaluate_single_with_full_report(self, preds_proba, y_true, strategy_name):
        """Evaluate a single prediction strategy with full classification report."""
        preds_binary = (preds_proba > 0.5).astype(int)
        
        results = {
            'accuracy': accuracy_score(y_true, preds_binary),
            'precision': precision_score(y_true, preds_binary, zero_division=0),
            'recall': recall_score(y_true, preds_binary, zero_division=0),
            'f1': f1_score(y_true, preds_binary, zero_division=0),
            'auc': roc_auc_score(y_true, preds_proba),
        }
        
        print(f"\n  Performance:")
        print(f"    F1:        {results['f1']:.4f}")
        print(f"    Precision: {results['precision']:.4f}")
        print(f"    Recall:    {results['recall']:.4f}")
        print(f"    Accuracy:  {results['accuracy']:.4f}")
        print(f"    AUC:       {results['auc']:.4f}")
        
        # Save classification report
        self._save_classification_report(y_true, preds_binary, strategy_name)
        
        # Print classification report to console
        print(f"\n  Full Classification Report:")
        print("  " + "="*76)
        report_str = classification_report(
            y_true, preds_binary,
            target_names=['Human', 'AI-Generated'],
            digits=4
        )
        for line in report_str.split('\n'):
            print(f"  {line}")
        
        self._plot_confusion_matrix(preds_proba, y_true, strategy_name)
        
        return results
    
    def _save_classification_report(self, y_true, y_pred, name):
        """Save detailed classification report to file."""
        report_path = self.output_dir / f"classification_report_{name}.txt"
        
        with open(report_path, 'w') as f:
            f.write(f"Classification Report: {name}\n")
            f.write("="*80 + "\n\n")
            
            # Full classification report
            f.write(classification_report(
                y_true, y_pred,
                target_names=['Human', 'AI-Generated'],
                digits=4
            ))
            
            # Confusion matrix
            f.write("\n\nConfusion Matrix:\n")
            f.write("-"*80 + "\n")
            cm = confusion_matrix(y_true, y_pred)
            f.write(f"\n{cm}\n\n")
            f.write(f"                Predicted\n")
            f.write(f"              Human  AI-Gen\n")
            f.write(f"Actual Human   {cm[0,0]:5d}  {cm[0,1]:5d}\n")
            f.write(f"       AI-Gen  {cm[1,0]:5d}  {cm[1,1]:5d}\n")
        
        print(f"    Classification report saved to: {report_path}")
    
    def _evaluate_strategy(self, predictions_df, y_true, strategy_name):
        """
        Evaluate a strategy with multiple model predictions.
        
        Args:
            predictions_df: DataFrame with prediction probabilities from multiple models
            y_true: True labels
            strategy_name: Name for saving plots
            
        Returns:
            results: Dictionary with metrics and model-wise results
        """
        results = {'individual_models': {}, 'ensemble': {}}
        
        # Evaluate each model individually
        print("\n  Individual Model Performance:")
        for model_name in predictions_df.columns:
            preds_proba = predictions_df[model_name].values
            model_results = self._evaluate_single_model(
                preds_proba, y_true, model_name
            )
            results['individual_models'][model_name] = model_results
            print(f"    {model_name:20s} - F1: {model_results['f1']:.4f}, "
                  f"AUC: {model_results['auc']:.4f}")
        
        # Ensemble: Average predictions
        print(f"\n  Ensemble (Mean Averaging):")
        ensemble_preds = predictions_df.mean(axis=1).values
        ensemble_results = self._evaluate_single_model(
            ensemble_preds, y_true, f"{strategy_name}_Ensemble"
        )
        results['ensemble'] = ensemble_results
        print(f"    Ensemble F1:  {ensemble_results['f1']:.4f}")
        print(f"    Ensemble AUC: {ensemble_results['auc']:.4f}")
        
        # Generate plots
        self._plot_roc_curve(predictions_df, y_true, strategy_name)
        self._plot_confusion_matrix(ensemble_preds, y_true, strategy_name)
        
        return results
    
    def _evaluate_single_strategy(self, preds_proba, y_true, strategy_name):
        """Evaluate a single prediction strategy."""
        print(f"\n  Performance:")
        results = self._evaluate_single_model(preds_proba, y_true, strategy_name)
        print(f"    F1:        {results['f1']:.4f}")
        print(f"    Precision: {results['precision']:.4f}")
        print(f"    Recall:    {results['recall']:.4f}")
        print(f"    Accuracy:  {results['accuracy']:.4f}")
        print(f"    AUC:       {results['auc']:.4f}")
        
        self._plot_confusion_matrix(preds_proba, y_true, strategy_name)
        
        return results
    
    def _evaluate_single_model(self, preds_proba, y_true, model_name):
        """
        Evaluate a single model's predictions and return metrics.
        
        Args:
            preds_proba: Prediction probabilities
            y_true: True labels
            model_name: Name for saving reports
            
        Returns:
            results: Dictionary with all metrics
        """
        preds_binary = (preds_proba > 0.5).astype(int)
        
        results = {
            'accuracy': accuracy_score(y_true, preds_binary),
            'precision': precision_score(y_true, preds_binary, zero_division=0),
            'recall': recall_score(y_true, preds_binary, zero_division=0),
            'f1': f1_score(y_true, preds_binary, zero_division=0),
            'auc': roc_auc_score(y_true, preds_proba),
        }
        
        return results
    
    def _plot_roc_curve(self, predictions_df, y_true, strategy_name):
        """Plot ROC curves for all models in the strategy."""
        plt.figure(figsize=(10, 8))
        
        for model_name in predictions_df.columns:
            preds_proba = predictions_df[model_name].values
            fpr, tpr, _ = roc_curve(y_true, preds_proba)
            auc_score = roc_auc_score(y_true, preds_proba)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC={auc_score:.3f})', linewidth=2)
        
        ensemble_preds = predictions_df.mean(axis=1).values
        fpr, tpr, _ = roc_curve(y_true, ensemble_preds)
        auc_score = roc_auc_score(y_true, ensemble_preds)
        plt.plot(fpr, tpr, label=f'Ensemble (AUC={auc_score:.3f})', 
                linewidth=3, linestyle='--', color='black')
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curves - {strategy_name}', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = self.output_dir / f"roc_curve_{strategy_name}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ROC curve saved to: {plot_path}")
    
    def _plot_confusion_matrix(self, preds_proba, y_true, strategy_name):
        """Plot confusion matrix."""
        preds_binary = (preds_proba > 0.5).astype(int)
        cm = confusion_matrix(y_true, preds_binary)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Human', 'AI-Generated'],
                   yticklabels=['Human', 'AI-Generated'],
                   cbar_kws={'label': 'Count'})
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.title(f'Confusion Matrix - {strategy_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        plot_path = self.output_dir / f"confusion_matrix_{strategy_name}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_results(self, results, filename='evaluation_results.json'):
        """Save evaluation results to JSON file."""
        output_path = self.output_dir / filename
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")
    
    def generate_summary_report(self, results):
        """Generate a summary report of all strategies."""
        report_path = self.output_dir / "summary_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("CROSS-DATASET ENSEMBLE EVALUATION ON GHOSTBUSTER\n")
            f.write("="*80 + "\n\n")
            f.write(f"Test Dataset: {results['dataset_name']}\n")
            f.write(f"Timestamp: {results['timestamp']}\n\n")
            
            # Create summary table
            summary_data = []
            
            for strategy_name, strategy_results in results['strategies'].items():
                if 'ensemble' in strategy_results:
                    # Multi-model strategy (has ensemble results)
                    metrics = strategy_results['ensemble']
                    summary_data.append({
                        'Strategy': f"{strategy_name}_ensemble",
                        'F1': metrics['f1'],
                        'Precision': metrics['precision'],
                        'Recall': metrics['recall'],
                        'Accuracy': metrics['accuracy'],
                        'AUC': metrics['auc']
                    })
                    
                    # Also add individual models
                    for model_name, model_metrics in strategy_results['individual_models'].items():
                        summary_data.append({
                            'Strategy': f"{strategy_name}_{model_name}",
                            'F1': model_metrics['f1'],
                            'Precision': model_metrics['precision'],
                            'Recall': model_metrics['recall'],
                            'Accuracy': model_metrics['accuracy'],
                            'AUC': model_metrics['auc']
                        })
                        
                elif strategy_name == 'cross_dataset_averaging':
                    # Cross-dataset averaging has per-model results
                    for model_name, metrics in strategy_results.items():
                        summary_data.append({
                            'Strategy': f"cross_avg_{model_name}",
                            'F1': metrics['f1'],
                            'Precision': metrics['precision'],
                            'Recall': metrics['recall'],
                            'Accuracy': metrics['accuracy'],
                            'AUC': metrics['auc']
                        })
                else:
                    # Single prediction strategy
                    summary_data.append({
                        'Strategy': strategy_name,
                        'F1': strategy_results['f1'],
                        'Precision': strategy_results['precision'],
                        'Recall': strategy_results['recall'],
                        'Accuracy': strategy_results['accuracy'],
                        'AUC': strategy_results['auc']
                    })
            
            summary_df = pd.DataFrame(summary_data)
            summary_df = summary_df.sort_values('F1', ascending=False)
            
            # Write full summary table
            f.write("FULL PERFORMANCE SUMMARY (Sorted by F1 Score)\n")
            f.write("-"*80 + "\n\n")
            f.write(summary_df.to_string(index=False))
            f.write("\n\n")
            
            # Ensemble-only summary
            ensemble_only = summary_df[summary_df['Strategy'].str.contains('ensemble')]
            f.write("="*80 + "\n")
            f.write("ENSEMBLE-ONLY COMPARISON\n")
            f.write("="*80 + "\n\n")
            f.write(ensemble_only.to_string(index=False))
            f.write("\n\n")
            
            # Best performing strategy overall
            best_strategy = summary_df.iloc[0]
            f.write("="*80 + "\n")
            f.write("BEST PERFORMING STRATEGY (Overall)\n")
            f.write("="*80 + "\n\n")
            f.write(f"Strategy: {best_strategy['Strategy']}\n")
            f.write(f"F1 Score:  {best_strategy['F1']:.4f}\n")
            f.write(f"Precision: {best_strategy['Precision']:.4f}\n")
            f.write(f"Recall:    {best_strategy['Recall']:.4f}\n")
            f.write(f"Accuracy:  {best_strategy['Accuracy']:.4f}\n")
            f.write(f"AUC:       {best_strategy['AUC']:.4f}\n\n")
            
            # Best performing ensemble
            best_ensemble = ensemble_only.iloc[0]
            f.write("="*80 + "\n")
            f.write("BEST PERFORMING ENSEMBLE\n")
            f.write("="*80 + "\n\n")
            f.write(f"Strategy: {best_ensemble['Strategy']}\n")
            f.write(f"F1 Score:  {best_ensemble['F1']:.4f}\n")
            f.write(f"Precision: {best_ensemble['Precision']:.4f}\n")
            f.write(f"Recall:    {best_ensemble['Recall']:.4f}\n")
            f.write(f"Accuracy:  {best_ensemble['Accuracy']:.4f}\n")
            f.write(f"AUC:       {best_ensemble['AUC']:.4f}\n")
        
        print(f"\nSummary report saved to: {report_path}")
        
        csv_path = self.output_dir / "summary_results.csv"
        summary_df.to_csv(csv_path, index=False)
        print(f"Summary CSV saved to: {csv_path}")
        
        # Also save ensemble-only CSV
        ensemble_csv_path = self.output_dir / "ensemble_only_results.csv"
        ensemble_only = summary_df[summary_df['Strategy'].str.contains('ensemble')]
        ensemble_only.to_csv(ensemble_csv_path, index=False)
        print(f"Ensemble-only CSV saved to: {ensemble_csv_path}")


def main():
    """Main execution function."""
    print("="*80)
    print("CROSS-DATASET ENSEMBLE EVALUATION")
    print("="*80)
    print("\nConfiguration:")
    print(f"  Dataset 1 Train: {DATASET1_TRAIN_PATH}")
    print(f"  Dataset 1 Test: {DATASET1_TEST_PATH}")
    print(f"  Dataset 2 Train: {DATASET2_TRAIN_PATH}")
    print(f"  Dataset 2 Test: {DATASET2_TEST_PATH}")
    print(f"  Independent Test: {INDEPENDENT_TEST_PATH}")
    print(f"  Output Directory: {OUTPUT_DIR}")
    print(f"  N-Folds: {N_FOLDS}")
    print(f"  Random State: {RANDOM_STATE}")
    print(f"  Target Column: {TARGET_COLUMN}")
    
    # Load datasets
    print("\nLoading datasets...")
    try:
        dataset1_train = pd.read_csv(DATASET1_TRAIN_PATH)
        dataset1_test = pd.read_csv(DATASET1_TEST_PATH)
        dataset2_train = pd.read_csv(DATASET2_TRAIN_PATH)
        dataset2_test = pd.read_csv(DATASET2_TEST_PATH)
        independent_test = pd.read_csv(INDEPENDENT_TEST_PATH)
    except FileNotFoundError as e:
        print(f"\nERROR: Could not find file - {e}")
        print("\nPlease update the dataset paths in the configuration section.")
        return
    except Exception as e:
        print(f"\nERROR: Failed to load datasets - {e}")
        return
    
    print(f"  Dataset 1 Train: {dataset1_train.shape}")
    print(f"  Dataset 1 Test: {dataset1_test.shape}")
    print(f"  Dataset 2 Train: {dataset2_train.shape}")
    print(f"  Dataset 2 Test: {dataset2_test.shape}")
    print(f"  Independent Test: {independent_test.shape}")
    
    # Define features
    if FEATURES is None:
        features = [col for col in dataset1_train.columns if col != TARGET_COLUMN]
        print(f"\nAuto-detected {len(features)} features")
    else:
        features = FEATURES
        print(f"\nUsing {len(features)} manually specified features")
    
    # Validate features
    all_datasets = [
        ('Dataset 1 Train', dataset1_train),
        ('Dataset 1 Test', dataset1_test),
        ('Dataset 2 Train', dataset2_train),
        ('Dataset 2 Test', dataset2_test),
        ('Independent Test', independent_test)
    ]
    
    for df_name, df in all_datasets:
        missing_features = set(features) - set(df.columns)
        if missing_features:
            print(f"\nERROR: {df_name} is missing features: {missing_features}")
            return
        if TARGET_COLUMN not in df.columns:
            print(f"\nERROR: {df_name} is missing target column '{TARGET_COLUMN}'")
            return
    
    # Filter non-numeric columns
    print("\nFiltering features to numeric types only...")
    numeric_features = []
    non_numeric_features = []
    
    for feature in features:
        is_numeric = True
        for _, df in all_datasets:
            if not pd.api.types.is_numeric_dtype(df[feature]):
                is_numeric = False
                break
        
        if is_numeric:
            numeric_features.append(feature)
        else:
            non_numeric_features.append(feature)
    
    if non_numeric_features:
        print(f"  Excluded {len(non_numeric_features)} non-numeric features")
    
    features = numeric_features
    print(f"  Using {len(features)} numeric features for training")
    
    # Initialize ensemble
    ensemble = CrossDatasetEnsemble(
        features=features,
        target=TARGET_COLUMN,
        n_folds=N_FOLDS,
        random_state=RANDOM_STATE,
        output_dir=OUTPUT_DIR
    )
    
    # Train models
    ensemble.train_on_datasets(dataset1_train, dataset1_test, dataset2_train, dataset2_test, independent_test)
    
    # Evaluate on independent test set
    results = ensemble.evaluate_on_independent_test(dataset1_test, dataset2_test, independent_test)
    
    # Save results
    ensemble.save_results(results)
    ensemble.generate_summary_report(results)
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE!")
    print("="*80)
    print(f"All results saved to: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()