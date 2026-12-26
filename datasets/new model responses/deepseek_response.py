"""
Step 2: Generate responses from DeepSeek only.
Run:  python step2_deepseek.py
Output: deepseek_generations.csv
"""
import os
import time
import requests
import pandas as pd
from tqdm import tqdm

# ======================
# CONFIG
# ======================
INPUT_CSV  = "prompts.csv"
OUTPUT_CSV = "deepseek_generations_updated.csv"
MODEL      = "deepseek-reasoner"
MAX_TOKENS = 300
TEMPERATURE = 0.7
DELAY       = 1  # seconds between calls

# ======================
# SETUP
# ======================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
assert DEEPSEEK_API_KEY, "Set DEEPSEEK_API_KEY environment variable"

df_prompts = pd.read_csv(INPUT_CSV)
assert "prompt" in df_prompts.columns, "CSV must contain a 'prompt' column"

# ======================
# RESUME SUPPORT
# ======================
start_idx = 0
records = []
if os.path.exists(OUTPUT_CSV):
    df_existing = pd.read_csv(OUTPUT_CSV)
    records = df_existing.to_dict("records")
    start_idx = len(records)
    print(f"Resuming from prompt {start_idx} ({start_idx} already done)")

# ======================
# GENERATE
# ======================
print(f"\n{'='*50}")
print(f"DeepSeek {MODEL} — {len(df_prompts) - start_idx} prompts remaining")
print(f"{'='*50}\n")

for idx in tqdm(range(start_idx, len(df_prompts)), desc="DeepSeek"):
    prompt = df_prompts.iloc[idx]["prompt"]

    for attempt in range(3):
        try:
            url = "https://api.deepseek.com/chat/completions"
            headers = {
                "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
            }
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
            records.append({
                "prompt": prompt,
                "generated_text": text,
                "model": "deepseek_chat",
                "label": "ai",
            })
            break
        except Exception as e:
            if attempt < 2:
                wait = 15 * (attempt + 1)
                print(f"\n  Retry {attempt+1}/3 in {wait}s: {str(e)[:60]}")
                time.sleep(wait)
            else:
                print(f"\n[FAILED] prompt {idx}: {str(e)[:80]}")

    # Save every 50 prompts
    if (idx + 1) % 50 == 0:
        pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)
        print(f"\n  💾 Checkpoint saved: {len(records)} records")

    time.sleep(DELAY)

# Final save
df_out = pd.DataFrame(records)
df_out.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ Done! Saved {len(df_out)} records to {OUTPUT_CSV}")