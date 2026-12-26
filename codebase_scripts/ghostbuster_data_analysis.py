import pandas as pd

dataset = pd.read_csv("/Users/shushanta/Downloads/XAI-main 6/ghostbuster_dataset.csv")

# Keep only selected sources
filtered_dataset = dataset[dataset['source'].isin(['human', 'gpt', 'claude'])]

# Optional: reset index
filtered_dataset = filtered_dataset.reset_index(drop=True)

# Check result
print(filtered_dataset['source'].value_counts())

filtered_dataset.to_csv('ghostbuster_dataset_filtered.csv')

