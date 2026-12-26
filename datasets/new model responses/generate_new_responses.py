import os
import time
import requests
import pandas as pd
from tqdm import tqdm
import warnings

from openai import OpenAI
from google import genai
from google.genai import types

# Suppress the Python 3.9 deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# ======================
# CONFIG
# ======================
INPUT_CSV  = "prompts.csv"
OUTPUT_CSV = "llm_generations.csv"

OPENAI_MODEL   = "gpt-5.2"
DEEPSEEK_MODEL = "deepseek-chat"
GEMINI_MODEL   = "gemini-2.0-flash"  # Changed to stable model (less rate limiting)

MAX_TOKENS = 300
TEMPERATURE = 0.7

# Retry settings
MAX_RETRIES = 5
RETRY_DELAY = 30  # seconds to wait on rate limit

# Delays between API calls (per model)
DELAYS = {
    "openai": 1,
    "deepseek": 1,
    "gemini": 4,  # Gemini needs longer delay to avoid rate limits
}

# ======================
# SETUP CLIENTS
# ======================
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# ======================
# LOAD PROMPTS
# ======================
df_prompts = pd.read_csv(INPUT_CSV)
assert "prompt" in df_prompts.columns, "CSV must contain a 'prompt' column"

# ======================
# GENERATION FUNCTIONS
# ======================
def generate_openai(prompt):
    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()


def generate_deepseek(prompt):
    url = "https://api.deepseek.com/chat/completions"
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def generate_gemini(prompt):
    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=TEMPERATURE,
            max_output_tokens=MAX_TOKENS,
        ),
    )
    # Extract only text parts (ignore thought_signature, etc.)
    text_parts = []
    for part in response.candidates[0].content.parts:
        if hasattr(part, 'text') and part.text:
            text_parts.append(part.text)
    return "".join(text_parts).strip()


def call_with_retry(func, prompt, model_name, max_retries=MAX_RETRIES):
    """Call API with retry logic for rate limits."""
    for attempt in range(max_retries):
        try:
            return func(prompt)
        except Exception as e:
            error_str = str(e)
            is_rate_limit = "429" in error_str or "RESOURCE_EXHAUSTED" in error_str or "overloaded" in error_str.lower()
            
            if is_rate_limit and attempt < max_retries - 1:
                wait_time = RETRY_DELAY * (attempt + 1)
                print(f"\n  ⏳ {model_name} rate limited. Waiting {wait_time}s (attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait_time)
            elif attempt < max_retries - 1:
                wait_time = 10
                print(f"\n  ⚠️ {model_name} error. Retrying in {wait_time}s: {error_str[:50]}...")
                time.sleep(wait_time)
            else:
                raise e
    return None


# ======================
# PROCESS EACH MODEL SEPARATELY
# ======================
all_records = []

models_config = [
    ("openai_gpt5.2", generate_openai, DELAYS["openai"]),
    ("deepseek_chat", generate_deepseek, DELAYS["deepseek"]),
    ("gemini_2.0_flash", generate_gemini, DELAYS["gemini"]),
]

for model_name, generator, delay in models_config:
    print(f"\n{'='*60}")
    print(f"Processing {model_name}...")
    print(f"{'='*60}")
    
    records = []
    failed = []
    
    for idx, row in tqdm(df_prompts.iterrows(), total=len(df_prompts), desc=model_name):
        prompt = row["prompt"]
        
        try:
            output = call_with_retry(generator, prompt, model_name)
            records.append({
                "prompt": prompt,
                "generated_text": output,
                "model": model_name,
                "label": "ai",
            })
        except Exception as e:
            print(f"\n[FAILED] {model_name} prompt {idx}: {str(e)[:60]}")
            failed.append({"idx": idx, "prompt": prompt, "error": str(e)})
        
        time.sleep(delay)
    
    all_records.extend(records)
    print(f"\n✅ {model_name}: {len(records)} successful, {len(failed)} failed")
    
    # Save intermediate results after each model
    df_temp = pd.DataFrame(all_records)
    df_temp.to_csv(f"partial_{OUTPUT_CSV}", index=False)
    print(f"💾 Intermediate save: partial_{OUTPUT_CSV}")
    
    if failed:
        pd.DataFrame(failed).to_csv(f"failed_{model_name}.csv", index=False)

# ======================
# SAVE FINAL DATASET
# ======================
df_out = pd.DataFrame(all_records)
df_out.to_csv(OUTPUT_CSV, index=False)

print(f"\n{'='*60}")
print(f"🎉 COMPLETE! Saved {len(df_out)} total generations to {OUTPUT_CSV}")
print(f"{'='*60}")