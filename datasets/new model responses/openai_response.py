"""
Step 1: Generate responses from OpenAI GPT-5.2.
Run:  python step1_openai.py
Output: openai_generations.csv

IMPORTANT FIX: GPT-5.2 is a "Thinking" (reasoning) model.
max_completion_tokens includes BOTH reasoning tokens + visible output.
With only 300 tokens, the model uses them all for thinking and returns
content=None (NaN in CSV). Fix: use a higher budget OR use the
non-thinking variant "gpt-5.2-chat-latest".

Options:
  A) MODEL = "gpt-5.2"              + MAX_TOKENS = 4096  (thinking mode, higher budget)
  B) MODEL = "gpt-5.2-chat-latest"  + MAX_TOKENS = 300   (instant/non-thinking, cheaper)
"""
import os
import time
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

# ======================
# CONFIG
# ======================
INPUT_CSV  = "prompts.csv"
OUTPUT_CSV = "openai_generations.csv"

# Option A: Thinking mode (needs higher token budget for reasoning + output)
MODEL      = "gpt-5.2"
MAX_TOKENS = 4096   # reasoning tokens + output tokens combined

# Option B: Non-thinking mode (cheaper, faster, 300 tokens is fine)
# MODEL      = "gpt-5.2-chat-latest"
# MAX_TOKENS = 300

TEMPERATURE = 0.7
DELAY       = 1  # seconds between calls

# ======================
# SETUP
# ======================
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

df_prompts = pd.read_csv(INPUT_CSV)
assert "prompt" in df_prompts.columns, "CSV must contain a 'prompt' column"

# ======================
# RESUME SUPPORT: skip already completed prompts
# Only count rows that actually have generated text (not NaN)
# ======================
start_idx = 0
records = []
if os.path.exists(OUTPUT_CSV):
    df_existing = pd.read_csv(OUTPUT_CSV)
    # Filter out rows where generated_text is NaN (failed/empty)
    df_valid = df_existing.dropna(subset=["generated_text"])
    if len(df_valid) < len(df_existing):
        print(f"⚠️  Found {len(df_existing) - len(df_valid)} rows with empty generated_text — will redo those")
    records = df_valid.to_dict("records")
    start_idx = len(records)
    print(f"Resuming from prompt {start_idx} ({start_idx} valid records)")

# ======================
# GENERATE
# ======================
remaining = len(df_prompts) - start_idx
print(f"\n{'='*50}")
print(f"OpenAI {MODEL} — {remaining} prompts remaining")
print(f"max_completion_tokens: {MAX_TOKENS}")
print(f"{'='*50}\n")

for idx in tqdm(range(start_idx, len(df_prompts)), desc="OpenAI"):
    prompt = df_prompts.iloc[idx]["prompt"]

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                max_completion_tokens=MAX_TOKENS,
            )
            content = response.choices[0].message.content

            # Validate: GPT-5.2 thinking mode can return content=None
            if content is None or content.strip() == "":
                raise ValueError(
                    f"Empty response (content=None). "
                    f"Reasoning tokens may have consumed the full budget. "
                    f"Try increasing MAX_TOKENS or use gpt-5.2-chat-latest."
                )

            records.append({
                "prompt": prompt,
                "generated_text": content.strip(),
                "model": "openai_gpt5.2",
                "label": "ai",
            })
            break
        except Exception as e:
            if attempt < 2:
                wait = 15 * (attempt + 1)
                print(f"\n  Retry {attempt+1}/3 in {wait}s: {str(e)[:80]}")
                time.sleep(wait)
            else:
                print(f"\n[FAILED] prompt {idx}: {str(e)[:100]}")

    # Save every 50 prompts
    if (idx + 1) % 50 == 0:
        pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)
        print(f"\n  💾 Checkpoint saved: {len(records)} records")

    time.sleep(DELAY)

# Final save
df_out = pd.DataFrame(records)
df_out.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ Done! Saved {len(df_out)} records to {OUTPUT_CSV}")

# Validate
nan_count = df_out["generated_text"].isna().sum()
if nan_count > 0:
    print(f"⚠️  WARNING: {nan_count} rows still have empty generated_text!")
else:
    print("✅ All rows have valid generated text.")