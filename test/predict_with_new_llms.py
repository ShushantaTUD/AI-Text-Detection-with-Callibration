"""
XGBoost Model Predictions with Source-based Analysis
Analyzes detection performance for Gemini, DeepSeek, and GPT-4 generated texts
"""


import sklearn.tree._tree
import numpy as np

# Patch the tree dtype to match old format
TREE_LEAF = -1
TREE_UNDEFINED = -2

# Add this before loading the model
old_dtype = np.dtype([
    ('left_child', '<i8'),
    ('right_child', '<i8'),
    ('feature', '<i8'),
    ('threshold', '<f8'),
    ('impurity', '<f8'),
    ('n_node_samples', '<i8'),
    ('weighted_n_node_samples', '<f8')
])

import joblib
import pandas as pd
import numpy as np
import os

# ========== CONFIGURATION ==========
MODEL_PATH = r"/Users/shushanta/Downloads/XAI-main 6/src/xai/Random_Forest_model.joblib"
DATA_PATH = "/Users/shushanta/Downloads/new_data_features.csv"  # UPDATE THIS
OUTPUT_PATH = "/Users/shushanta/Desktop/phd_experiment_explainable_ai/output_pred.csv"

# ========== LOAD MODEL ==========
print("Loading model...")
if os.path.exists(MODEL_PATH):
    loaded_model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully!")
    print(f"Model type: {type(loaded_model)}")
    
    if hasattr(loaded_model, 'classes_'):
        print(f"Classes: {loaded_model.classes_}")
else:
    raise FileNotFoundError(f"❌ Model file not found at: {MODEL_PATH}")

# ========== LOAD DATA ==========
print(f"\nLoading data from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)
print(f"✅ Loaded {len(df)} observations")
print(f"Columns: {df.columns.tolist()}")

# ========== ADD SOURCE LABELS ==========
# Create source column based on index position
sources = []
for i in range(len(df)):
    if i < 100:
        sources.append('Gemini-3')
    elif i < 200:
        sources.append('DeepSeek')
    else:
        sources.append('GPT-5')

df['source'] = sources
print(f"\n✅ Added source labels")
print(f"Source distribution:\n{df['source'].value_counts()}")

# ========== PREPARE FEATURES ==========
# Exclude non-feature columns
exclude_cols = ['label', 'id', 'text', 'author', 'filename', 'index', 'source']
feature_columns = [col for col in df.columns if col.lower() not in exclude_cols]

print(f"\nFeature columns: {feature_columns}")
print(f"Number of features: {len(feature_columns)}")

# Extract feature matrix
X = df[feature_columns]
print(f"Feature matrix shape: {X.shape}")

# ========== MAKE PREDICTIONS ==========
print("\nMaking predictions...")

try:
    # Get predictions
    predictions = loaded_model.predict(X)
    df['prediction'] = predictions
    print(f"✅ Generated {len(predictions)} predictions")
    
    # Get prediction probabilities
    if hasattr(loaded_model, 'predict_proba'):
        probabilities = loaded_model.predict_proba(X)
        df['prob_human'] = probabilities[:, 0]  # Probability of class 0 (human)
        df['prob_ai'] = probabilities[:, 1]      # Probability of class 1 (AI)
        print(f"✅ Generated probability scores")
    
except Exception as e:
    print(f"❌ Error during prediction: {e}")
    raise

# ========== ANALYSIS BY SOURCE ==========
print("\n" + "="*80)
print("DETECTION RESULTS BY AI MODEL SOURCE")
print("="*80)
print("\nNote: All texts are AI-generated (true label = 1)")
print("      Prediction 0 = Human-written (incorrect)")
print("      Prediction 1 = AI-generated (correct)")
print("="*80)

for source in ['Gemini-3', 'DeepSeek', 'GPT-5']:
    source_df = df[df['source'] == source]
    total = len(source_df)
    
    # Since all are AI-generated, correct prediction is 1
    correctly_detected = (source_df['prediction'] == 1).sum()
    incorrectly_classified = (source_df['prediction'] == 0).sum()
    
    detection_rate = (correctly_detected / total) * 100
    
    print(f"\n🤖 {source}:")
    print(f"   Total samples: {total}")
    print(f"   ✅ Correctly detected as AI-generated: {correctly_detected}/{total} ({detection_rate:.2f}%)")
    print(f"   ❌ Incorrectly classified as Human: {incorrectly_classified}/{total} ({100-detection_rate:.2f}%)")
    
    # Show probability statistics
    if 'prob_ai' in source_df.columns:
        avg_confidence = source_df['prob_ai'].mean()
        print(f"   📊 Average AI probability: {avg_confidence:.4f}")

# ========== OVERALL SUMMARY ==========
print("\n" + "="*80)
print("OVERALL SUMMARY")
print("="*80)

total_samples = len(df)
total_correct = (df['prediction'] == 1).sum()
total_incorrect = (df['prediction'] == 0).sum()
overall_detection_rate = (total_correct / total_samples) * 100

print(f"\nTotal samples: {total_samples}")
print(f"✅ Correctly detected as AI-generated: {total_correct}/{total_samples} ({overall_detection_rate:.2f}%)")
print(f"❌ Incorrectly classified as Human: {total_incorrect}/{total_samples} ({100-overall_detection_rate:.2f}%)")

if 'prob_ai' in df.columns:
    print(f"\n📊 Average AI probability across all samples: {df['prob_ai'].mean():.4f}")

# ========== COMPARATIVE ANALYSIS ==========
print("\n" + "="*80)
print("COMPARATIVE ANALYSIS")
print("="*80)

detection_rates = {}
for source in ['Gemini-3', 'DeepSeek', 'GPT-5']:
    source_df = df[df['source'] == source]
    detection_rate = (source_df['prediction'] == 1).sum() / len(source_df) * 100
    detection_rates[source] = detection_rate

# Sort by detection rate
sorted_sources = sorted(detection_rates.items(), key=lambda x: x[1], reverse=True)

print("\nRanking (Hardest to detect → Easiest to detect):")
for rank, (source, rate) in enumerate(sorted_sources[::-1], 1):
    print(f"{rank}. {source}: {rate:.2f}% detection rate")

print("\nInterpretation:")
print("• Lower detection rate = Model produces more human-like text (harder to detect)")
print("• Higher detection rate = Model produces more detectable AI patterns")

# ========== SAVE RESULTS ==========
df.to_csv(OUTPUT_PATH, index=False)
print(f"\n✅ Detailed results saved to: {OUTPUT_PATH}")

# ========== ADDITIONAL STATISTICS ==========
if 'prob_ai' in df.columns:
    print("\n" + "="*80)
    print("CONFIDENCE STATISTICS BY SOURCE")
    print("="*80)
    
    for source in ['Gemini-3', 'DeepSeek', 'GPT-5']:
        source_df = df[df['source'] == source]
        
        print(f"\n{source}:")
        print(f"   Mean AI probability: {source_df['prob_ai'].mean():.4f}")
        print(f"   Median AI probability: {source_df['prob_ai'].median():.4f}")
        print(f"   Std AI probability: {source_df['prob_ai'].std():.4f}")
        print(f"   Min AI probability: {source_df['prob_ai'].min():.4f}")
        print(f"   Max AI probability: {source_df['prob_ai'].max():.4f}")

print("\n" + "="*80)
print("✅ Analysis complete!")
print("="*80)