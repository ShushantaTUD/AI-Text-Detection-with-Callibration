import joblib
import pandas as pd

model = joblib.load("/Users/shushanta/Downloads/XAI-main 6/src/xai/Random_Forest_model.joblib")
df = pd.read_csv("/Users/shushanta/Downloads/new_data_features.csv")

expected = set(model.feature_names_in_)
available = set(df.columns) - {'text', 'label', 'pos_counts'}

print("Missing features (need to add):")
for f in sorted(expected - available):
    print(f"  - {f}")

print("\nExtra features (in CSV but not needed):")
for f in sorted(available - expected):
    print(f"  - {f}")