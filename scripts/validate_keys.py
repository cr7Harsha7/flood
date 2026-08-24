"""
validate_keys.py — test every key in your .env once, up front, with proper
error handling (unlike a raw one-liner, this won't crash on the first bad
key — it tests all of them and gives you a clean report).

Usage:
    python validate_keys.py ..\\data\\.env
"""
import sys, pathlib
from key_pool import KeyPool
from google import genai

def main():
    env_path = sys.argv[1] if len(sys.argv) > 1 else r"E:\Flood\data\.env"
    pool = KeyPool(env_path)
    print(f"Testing {len(pool.keys)} keys from {env_path}\n")

    good, bad = [], []
    for i, k in enumerate(pool.keys, 1):
        label = f"...{k[-6:]}"
        try:
            client = genai.Client(api_key=k)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents="Say OK",
            )
            print(f"[{i}/{len(pool.keys)}] {label}  OK   -> {resp.text.strip()[:40]}")
            good.append(k)
        except Exception as e:
            msg = str(e)[:150]
            print(f"[{i}/{len(pool.keys)}] {label}  BAD  -> {msg}")
            bad.append((k, msg))

    print(f"\n{'='*60}")
    print(f"GOOD: {len(good)} / {len(pool.keys)}")
    print(f"BAD:  {len(bad)} / {len(pool.keys)}")
    if bad:
        print("\nBad key suffixes and reasons:")
        for k, msg in bad:
            print(f"  ...{k[-6:]}: {msg}")

if __name__ == "__main__":
    main()