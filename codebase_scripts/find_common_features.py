#!/usr/bin/env python3
"""
Helper script to find common features across multiple datasets.
This will help you configure FEATURES in the main script.
"""

import pandas as pd

# ============================================================================
# CONFIGURATION - Update these paths to match your datasets
# ============================================================================
DATASET1_PATH = '/Users/shushanta/Downloads/XAI-main 6/pan_clef_train.csv'
DATASET2_PATH = '/Users/shushanta/Downloads/XAI-main 6/coling_train (1).csv'
TEST_DATASET_PATH = '/Users/shushanta/Downloads/XAI-main 6/ghostbuster_essay_data_with_features.csv'
TARGET_COLUMN = 'label'

# ============================================================================

def find_common_features():
    """Find common features across all datasets."""
    print("="*80)
    print("FINDING COMMON FEATURES")
    print("="*80)
    
    # Load datasets
    print("\nLoading datasets...")
    try:
        df1 = pd.read_csv(DATASET1_PATH)
        df2 = pd.read_csv(DATASET2_PATH)
        df_test = pd.read_csv(TEST_DATASET_PATH)
    except Exception as e:
        print(f"ERROR: Failed to load datasets - {e}")
        return
    
    print(f"  Dataset 1: {df1.shape}")
    print(f"  Dataset 2: {df2.shape}")
    print(f"  Test Dataset: {df_test.shape}")
    
    # Get features (excluding target)
    features1 = set([col for col in df1.columns if col != TARGET_COLUMN])
    features2 = set([col for col in df2.columns if col != TARGET_COLUMN])
    features_test = set([col for col in df_test.columns if col != TARGET_COLUMN])
    
    print(f"\n  Dataset 1 features: {len(features1)}")
    print(f"  Dataset 2 features: {len(features2)}")
    print(f"  Test Dataset features: {len(features_test)}")
    
    # Find common features
    common_features = features1 & features2 & features_test
    
    print(f"\n{'='*80}")
    print(f"COMMON FEATURES ACROSS ALL DATASETS: {len(common_features)}")
    print(f"{'='*80}")
    
    # Sort for readability
    common_features_list = sorted(list(common_features))
    
    print("\nCommon features:")
    for i, feature in enumerate(common_features_list, 1):
        print(f"  {i:2d}. {feature}")
    
    # Show missing features per dataset
    print(f"\n{'='*80}")
    print("MISSING FEATURES PER DATASET")
    print(f"{'='*80}")
    
    missing_in_df1 = (features2 | features_test) - features1
    missing_in_df2 = (features1 | features_test) - features2
    missing_in_test = (features1 | features2) - features_test
    
    if missing_in_df1:
        print(f"\nDataset 1 is missing ({len(missing_in_df1)}):")
        for f in sorted(missing_in_df1):
            print(f"  - {f}")
    
    if missing_in_df2:
        print(f"\nDataset 2 is missing ({len(missing_in_df2)}):")
        for f in sorted(missing_in_df2):
            print(f"  - {f}")
    
    if missing_in_test:
        print(f"\nTest Dataset is missing ({len(missing_in_test)}):")
        for f in sorted(missing_in_test):
            print(f"  - {f}")
    
    # Generate Python list for easy copy-paste
    print(f"\n{'='*80}")
    print("COPY THIS INTO YOUR SCRIPT")
    print(f"{'='*80}")
    print("\nFEATURES = [")
    for feature in common_features_list:
        print(f"    '{feature}',")
    print("]")
    
    print(f"\n{'='*80}")
    print(f"Total common features: {len(common_features_list)}")
    print(f"{'='*80}")
    
    # Save to file
    output_file = 'common_features.txt'
    with open(output_file, 'w') as f:
        f.write("COMMON FEATURES = [\n")
        for feature in common_features_list:
            f.write(f"    '{feature}',\n")
        f.write("]\n")
    
    print(f"\nCommon features also saved to: {output_file}")

if __name__ == '__main__':
    find_common_features()