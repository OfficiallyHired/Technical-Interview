import os
from google import genai

key = os.environ.get("GOOGLE_API_KEY", "AQ.Ab8RN6LeXZyZX2BZQaDxsUXTs2pmsjxuJbg13h9LwwCC0mUPHA")
client = genai.Client(api_key=key)

candidates = [
    "gemini-2.5-flash",
    "gemini-1.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-pro",
    "gemini-1.5-pro",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-flash-latest",
]

for m in candidates:
    try:
        res = client.models.generate_content(model=m, contents="hi")
        print(f"[OK] {m}: SUCCESS -> {res.text.strip()}")
    except Exception as e:
        print(f"[FAIL] {m}: {type(e).__name__} -> {e}")
