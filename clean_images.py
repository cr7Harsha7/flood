"""
FloodSaathi — Image Cleaner
Removes duplicates (perceptual hash) and non-flood images (Claude vision).

Install deps first:
    pip install anthropic imagehash pillow tqdm

Set your Anthropic API key:
    Windows:  set ANTHROPIC_API_KEY=sk-ant-...
    Mac/Linux: export ANTHROPIC_API_KEY=sk-ant-...

Then run:
    python clean_images.py
"""

import os, sys, json, base64, hashlib, shutil, time
from pathlib import Path
from collections import defaultdict

# ── third-party ─────────────────────────────────────────────────────────────
try:
    import anthropic
    from PIL import Image
    import imagehash
    from tqdm import tqdm
except ImportError:
    sys.exit("Run:  pip install anthropic imagehash pillow tqdm")

# ── Config ───────────────────────────────────────────────────────────────────
IMAGES_DIR   = Path(__file__).parent / "images"
DELETED_DIR  = Path(__file__).parent / "images_removed"   # soft-delete bucket
REPORT_FILE  = Path(__file__).parent / "clean_report.json"

HASH_THRESHOLD  = 8      # perceptual-hash hamming distance — lower = stricter
MODEL           = "claude-haiku-4-5-20251001"   # fast + cheap for binary classification
BATCH_PAUSE     = 0.3    # seconds between API calls
DRY_RUN         = False  # set True to log only, not actually move files

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

# ────────────────────────────────────────────────────────────────────────────

def img_files():
    return sorted(p for p in IMAGES_DIR.iterdir()
                  if p.suffix.lower() in SUPPORTED_EXT)


def phash(path: Path):
    try:
        return imagehash.phash(Image.open(path).convert("RGB"))
    except Exception:
        return None


def to_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode()


def media_type(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".webp": "image/webp",
        ".gif":  "image/gif",
    }.get(ext, "image/jpeg")


def is_flood_image(client, path: Path) -> tuple[bool, str]:
    """Ask Claude whether the image shows flood/waterlogging. Returns (bool, reason)."""
    try:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=60,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type(path),
                            "data": to_b64(path),
                        },
                    },
                    {
                        "type": "text",
                        "text": (
                            "Does this image show flooding, waterlogging, inundated roads, "
                            "or water accumulated on streets/underpasses/buildings? "
                            "Answer with exactly one word: YES or NO. "
                            "Then one short phrase explaining why."
                        ),
                    },
                ],
            }],
        )
        text = resp.content[0].text.strip()
        verdict = text.upper().startswith("YES")
        return verdict, text
    except Exception as e:
        # On API error keep the image (fail-safe)
        return True, f"API_ERROR: {e}"


def move(src: Path, reason: str):
    DELETED_DIR.mkdir(exist_ok=True)
    dst = DELETED_DIR / src.name
    if dst.exists():                          # name collision in deleted bucket
        dst = DELETED_DIR / (src.stem + "_" + hashlib.md5(src.name.encode()).hexdigest()[:6] + src.suffix)
    if not DRY_RUN:
        shutil.move(str(src), str(dst))
    return dst


# ── Step 1: Deduplicate ──────────────────────────────────────────────────────

def deduplicate(files):
    print(f"\n{'='*60}")
    print(f"STEP 1 — Deduplication  ({len(files)} images)")
    print(f"{'='*60}")

    hash_map = {}        # hash → Path of first (largest) file seen
    duplicates = []      # (path, kept_path)

    for path in tqdm(files, desc="Hashing"):
        h = phash(path)
        if h is None:
            print(f"  [skip] cannot hash: {path.name}")
            continue

        # Check against existing hashes
        matched = None
        for existing_h, existing_path in hash_map.items():
            if abs(h - existing_h) <= HASH_THRESHOLD:
                matched = existing_path
                break

        if matched:
            # Keep the larger file
            if path.stat().st_size > matched.stat().st_size:
                duplicates.append((matched, path))
                del hash_map[existing_h]
                hash_map[h] = path
            else:
                duplicates.append((path, matched))
        else:
            hash_map[h] = path

    print(f"\nDuplicates found: {len(duplicates)}")
    removed_paths = []
    for dup, kept in duplicates:
        dst = move(dup, f"duplicate of {kept.name}")
        print(f"  REMOVED  {dup.name}  (duplicate of {kept.name})")
        removed_paths.append(str(dup.name))

    survivors = [p for p in files if p.name not in removed_paths and p.exists()]
    print(f"Survivors after dedup: {len(survivors)}")
    return survivors, duplicates


# ── Step 2: Flood classification ─────────────────────────────────────────────

def classify(files, client):
    print(f"\n{'='*60}")
    print(f"STEP 2 — Flood classification  ({len(files)} images)")
    print(f"{'='*60}")

    results = {}   # filename → {"flood": bool, "reason": str}
    to_remove = []

    for path in tqdm(files, desc="Classifying"):
        flood, reason = is_flood_image(client, path)
        results[path.name] = {"flood": flood, "reason": reason}

        if not flood:
            dst = move(path, reason)
            to_remove.append(path.name)
            tqdm.write(f"  REMOVED  {path.name}  — {reason}")
        else:
            tqdm.write(f"  KEPT     {path.name}  — {reason}")

        time.sleep(BATCH_PAUSE)

    kept    = [f for f, v in results.items() if v["flood"]]
    removed = [f for f, v in results.items() if not v["flood"]]
    print(f"\nKept:    {len(kept)}")
    print(f"Removed: {len(removed)}")
    return results, to_remove


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        sys.exit("Set ANTHROPIC_API_KEY environment variable first.")

    client = anthropic.Anthropic(api_key=api_key)

    files = img_files()
    if not files:
        sys.exit(f"No images found in {IMAGES_DIR}")

    print(f"Images dir : {IMAGES_DIR}")
    print(f"Removed dir: {DELETED_DIR}  (files moved here, not permanently deleted)")
    print(f"Total files: {len(files)}")
    if DRY_RUN:
        print("** DRY RUN — no files will be moved **")

    # Step 1
    survivors, dup_list = deduplicate(files)

    # Step 2
    clf_results, removed_by_clf = classify(survivors, client)

    # Report
    report = {
        "total_input":          len(files),
        "duplicates_removed":   len(dup_list),
        "non_flood_removed":    len(removed_by_clf),
        "final_kept":           len(survivors) - len(removed_by_clf),
        "duplicates": [
            {"removed": d.name, "kept": k.name} for d, k in dup_list
        ],
        "classification": clf_results,
    }
    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Started with          : {report['total_input']}")
    print(f"Duplicates removed    : {report['duplicates_removed']}")
    print(f"Non-flood removed     : {report['non_flood_removed']}")
    print(f"Final kept            : {report['final_kept']}")
    print(f"Removed files in      : {DELETED_DIR}")
    print(f"Full report           : {REPORT_FILE}")
    print("\nDone.")


if __name__ == "__main__":
    main()
