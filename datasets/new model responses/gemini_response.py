"""
Step 3: Generate responses from Gemini (Paid Tier 1).
Run:  python step3_gemini.py
Output: gemini_generations.csv

Tier 1 limits for gemini-2.5-flash-lite:
  - 200+ RPM, 1M+ TPM, no strict daily cap
  - Pricing: $0.10/M input tokens, $0.40/M output tokens
  - 994 prompts ≈ $0.05-0.15 total cost
"""
import os
import time
import warnings
import pandas as pd
from tqdm import tqdm

from google import genai
from google.genai import types

warnings.filterwarnings("ignore", category=FutureWarning)

# ======================
# CONFIG
# ======================
INPUT_CSV  = "prompts.csv"
OUTPUT_CSV = "gemini_generations.csv"

MODEL       = "gemini-2.5-flash-lite"
MAX_TOKENS  = 300
TEMPERATURE = 0.7
DELAY       = 1        # Tier 1 has 200+ RPM, so 1s is safe
MAX_RETRIES = 5
RETRY_DELAY = 10       # shorter retry since Tier 1 rarely rate-limits

# ======================
# SETUP
# ======================
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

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
remaining = len(df_prompts) - start_idx
est_min = remaining * (DELAY + 1) / 60

print(f"\n{'='*50}")
print(f"Gemini {MODEL} (Paid Tier 1)")
print(f"Prompts remaining: {remaining}")
print(f"Delay: {DELAY}s | Estimated: ~{est_min:.0f} min")
print(f"{'='*50}\n")

for idx in tqdm(range(start_idx, len(df_prompts)), desc="Gemini"):
    prompt = df_prompts.iloc[idx]["prompt"]

    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=TEMPERATURE,
                    max_output_tokens=MAX_TOKENS,
                ),
            )
            # Extract only text parts (skip thought_signature etc.)
            text_parts = []
            for part in response.candidates[0].content.parts:
                if hasattr(part, 'text') and part.text:
                    text_parts.append(part.text)
            text = "".join(text_parts).strip()

            records.append({
                "prompt": prompt,
                "generated_text": text,
                "model": "gemini_2_5_flash_lite",
                "label": "ai",
            })
            break

        except Exception as e:
            error_str = str(e)
            is_rate_limit = "429" in error_str or "RESOURCE_EXHAUSTED" in error_str

            if attempt < MAX_RETRIES - 1:
                wait = RETRY_DELAY * (2 ** attempt) if is_rate_limit else 5
                print(f"\n  ⏳ {'Rate limited' if is_rate_limit else 'Error'}. "
                      f"Waiting {wait}s (attempt {attempt+1}/{MAX_RETRIES})...")
                time.sleep(wait)
            else:
                print(f"\n[FAILED] prompt {idx}: {error_str[:80]}")

    # Checkpoint every 50
    if (idx + 1) % 50 == 0:
        pd.DataFrame(records).to_csv(OUTPUT_CSV, index=False)
        print(f"\n  💾 Checkpoint: {len(records)} records saved")

    time.sleep(DELAY)

# Final save
df_out = pd.DataFrame(records)
df_out.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ Done! Saved {len(df_out)} records to {OUTPUT_CSV}")