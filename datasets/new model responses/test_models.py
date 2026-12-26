import os
import requests
from openai import OpenAI
from google import genai
from google.genai import types

# ======================
# CONFIG
# ======================
OPENAI_MODEL   = "gpt-5.2"
DEEPSEEK_MODEL = "deepseek-chat"
GEMINI_MODEL   = "gemini-3-flash-preview"

MAX_TOKENS = 300
TEMPERATURE = 0.7

# ======================
# SETUP CLIENTS
# ======================
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# ======================
# TEST PROMPT
# ======================
TEST_PROMPT = "Explain what machine learning is in 2-3 sentences."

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
    # Handle response with thinking/thought parts
    text_parts = []
    for part in response.candidates[0].content.parts:
        if hasattr(part, 'text') and part.text:
            text_parts.append(part.text)
    return "".join(text_parts).strip()


# ======================
# TEST EACH MODEL
# ======================
print("=" * 60)
print("TESTING ALL MODELS")
print("=" * 60)
print(f"\nTest prompt: '{TEST_PROMPT}'\n")

# Test OpenAI
print("-" * 40)
print("1. Testing OpenAI (gpt-5.2)...")
print("-" * 40)
try:
    result = generate_openai(TEST_PROMPT)
    print(f"✅ SUCCESS!\nResponse: {result}\n")
except Exception as e:
    print(f"❌ FAILED: {e}\n")

# Test DeepSeek
print("-" * 40)
print("2. Testing DeepSeek...")
print("-" * 40)
try:
    result = generate_deepseek(TEST_PROMPT)
    print(f"✅ SUCCESS!\nResponse: {result}\n")
except Exception as e:
    print(f"❌ FAILED: {e}\n")

# Test Gemini
print("-" * 40)
print("3. Testing Gemini (gemini-3-flash-preview)...")
print("-" * 40)
try:
    result = generate_gemini(TEST_PROMPT)
    print(f"✅ SUCCESS!\nResponse: {result}\n")
except Exception as e:
    print(f"❌ FAILED: {e}\n")

print("=" * 60)
print("TEST COMPLETE")
print("=" * 60)