import pandas as pd

# File paths (update these with your actual file names/paths)
file1 = "/Users/shushanta/Downloads/XAI-main 6/ghostbuster_essay_data_with_features.csv"
file2 = "/Users/shushanta/Downloads/XAI-main 6/ghostbuster_reuter_data_with_features.csv"
file3 = "/Users/shushanta/Downloads/XAI-main 6/ghostbuster_wp_with_features.csv"

# Read the CSV files
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)
df3 = pd.read_csv(file3)

# Combine the DataFrames (since columns are the same)
combined_df = pd.concat([df1, df2, df3], ignore_index=True)

# Save to a new CSV file
output_file = "ghostbuster_dataset.csv"
combined_df.to_csv(output_file, index=False)

print(f"Combined CSV saved successfully as '{output_file}'")
