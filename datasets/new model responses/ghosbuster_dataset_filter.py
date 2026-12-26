from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("polsci/ghostbuster-essay-cleaned")

df_train = ds["train"].to_pandas()

df_test  = ds["test"].to_pandas()

import pandas as pd

# get unique prompts from each split
train_prompts = df_train["prompt"].unique()
test_prompts  = df_test["prompt"].unique()

# combine + deduplicate
all_prompts = pd.unique(
    pd.concat([
        pd.Series(train_prompts),
        pd.Series(test_prompts)
    ])
)

# construct new dataframe
df_prompts = pd.DataFrame({
    "prompt": all_prompts
})

print(df_prompts.shape)
df_prompts.head()

df_prompts.to_csv("prompts.csv")


breakpoint()