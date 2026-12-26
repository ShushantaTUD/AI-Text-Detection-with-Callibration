import pandas as pd

df = pd.read_csv("/Users/shushanta/Downloads/XAI-main 6/codebase_scripts/coling_model/detailed_testing_data.csv")

numeric_cols = ["Words", "Paragraph", "GZIP Compression ratio"]

# Count
counts = df["Type"].value_counts().rename("Count")

# Descriptive stats by Type
desc = df.groupby("Type")[numeric_cols].describe().round(4)

# Mean
means = df.groupby("Type")[numeric_cols].mean().round(4)
means.insert(0, "Count", counts)
print("=== Mean ===")
print(means.to_markdown())

# Median
medians = df.groupby("Type")[numeric_cols].median().round(4)
medians.insert(0, "Count", counts)
print("\n=== Median ===")
print(medians.to_markdown())

# Mode
modes = df.groupby("Type")[numeric_cols].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None).round(4)
modes.insert(0, "Count", counts)
print("\n=== Mode ===")
print(modes.to_markdown())

# Std Dev
stds = df.groupby("Type")[numeric_cols].std().round(4)
stds.insert(0, "Count", counts)
print("\n=== Std Dev ===")
print(stds.to_markdown())

# Full describe (count, mean, std, min, 25%, 50%, 75%, max)
print("\n=== Full Descriptive Stats ===")
for t in df["Type"].unique():
    subset = df[df["Type"] == t][numeric_cols]
    print(f"\n--- {t} (n={len(subset)}) ---")
    print(subset.describe().round(4).to_markdown())