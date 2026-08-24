"""
FloodSaathi extraction runner v3
- constrained decoding via Ollama `format` = JSON Schema (kills null-enum bugs)
- image preprocessing (magic-byte sniffing, resize, quarantine)
- post-validation for things schemas can't enforce (generic landmark phrases)

Usage:
    python run_extraction_v3.py --images E:\\Flood\\data\\images --limit 30
"""

import argparse, base64, hashlib, io, json, pathlib, re, sys, time
from datetime import datetime, timezone

import requests
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False  # we WANT truncated files to fail loudly

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:9b"

HERE = pathlib.Path(__file__).parent
SCHEMA = json.loads((HERE / "extraction_schema_v4.json").read_text(encoding="utf-8"))
SCHEMA.pop("_comment", None)

# Paste the v3 SYSTEM PROMPT here, or load from the md file.
SYSTEM_PROMPT = (HERE / "extraction_system_prompt_v4.txt").read_text(encoding="utf-8")

# FIX 1 enforcement: schemas can constrain enums but not free text, so the
# generic-phrase blacklist has to be a post-check.
GENERIC_BLACKLIST = [
    r"lower bumper", r"tire level", r"tyre level", r"partially submerged",
    r"lower portion", r"mid-?level", r"lower part", r"bottom part",
    r"lower section", r"submerged portion", r"water level",
]
GENERIC_RE = re.compile("|".join(GENERIC_BLACKLIST), re.I)

MAGIC = {
    b"\xff\xd8\xff": "JPEG", b"\x89PNG": "PNG", b"GIF8": "GIF",
    b"BM": "BMP", b"II*\x00": "TIFF", b"MM\x00*": "TIFF",
}


def sniff(path: pathlib.Path) -> str:
    head = path.open("rb").read(16)
    for sig, name in MAGIC.items():
        if head.startswith(sig):
            return name
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WEBP"
    if head[4:12] == b"ftypavif":
        return "AVIF"
    if head[:5].lower() in (b"<!doc", b"<html"):
        return "HTML_NOT_IMAGE"
    return f"UNKNOWN:{head[:8]!r}"


def preprocess(path: pathlib.Path, max_edge=1024):
    """Return (base64_jpeg, real_format). Raises on non-images."""
    fmt = sniff(path)
    if fmt.startswith("HTML") or fmt.startswith("UNKNOWN"):
        raise ValueError(f"not_an_image:{fmt}")
    im = Image.open(path)
    im.load()                       # forces decode; catches truncation now
    im = im.convert("RGB")
    im.thumbnail((max_edge, max_edge), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode(), fmt


def call_ollama(b64: str, timeout=600):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": "Extract the database record for this image.",
             "images": [b64]},
        ],
        "stream": False,
        "format": SCHEMA,          # <-- constrained decoding, the whole point
        "think": False,            # thinking mode off for extraction
        "options": {
            "temperature": 0,
            "top_p": 1,
            "presence_penalty": 0,   # model default is 1.5 — fights repeated keys
            "frequency_penalty": 0,
            "num_predict": 4096,
            "num_ctx": 8192,
        },
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


GROUNDING_ENUM = {"grounded","floating","on_floating_object","fallen_over","drifting_displaced","unclear"}


def check_quality(rec: dict) -> list:
    """Post-checks the schema can't express, plus a belt-and-braces enum audit.
    v3 leaked grounding_state='on_vehicle' past constrained decoding 7 times,
    so we no longer trust the grammar alone."""
    issues = []
    for i, o in enumerate(rec.get("objects", [])):
        lm = o.get("waterline_landmark")
        if lm and GENERIC_RE.search(lm):
            issues.append(f"obj{i}: generic landmark '{lm}'")
        gb = (o.get("grounding_basis") or "").strip()
        if len(gb) < 5:
            issues.append(f"obj{i}: empty grounding_basis")
        if o.get("submergence_state") == "partially_submerged" and not lm:
            issues.append(f"obj{i}: submerged but no landmark named")
        if o.get("grounding_state") not in GROUNDING_ENUM:
            issues.append(f"obj{i}: ENUM LEAK grounding_state={o.get('grounding_state')!r}")
        if o.get("category") == "infrastructure":
            if o.get("infra_subtype") in (None, "not_applicable"):
                issues.append(f"obj{i}: infrastructure without infra_subtype")
            if lm and lm.strip().lower() == "base":
                issues.append(f"obj{i}: bare 'base' landmark on infrastructure")
    # P3: template-filling detector
    bases = [(o.get("grounding_basis") or "").strip().lower() for o in rec.get("objects", [])]
    if len(bases) >= 3 and len(set(bases)) == 1:
        issues.append(f"template_filling: all {len(bases)} grounding_basis identical")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="data/extractions_full_v4.jsonl")
    ap.add_argument("--fail", default="data/extraction_failures_v4.jsonl")
    ap.add_argument("--limit", type=int, default=30)
    a = ap.parse_args()

    files = sorted(p for p in pathlib.Path(a.images).iterdir() if p.is_file())[:a.limit]
    out = open(a.out, "w", encoding="utf-8")
    fail = open(a.fail, "w", encoding="utf-8")

    for n, p in enumerate(files, 1):
        image_id = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        t0 = time.time()
        try:
            b64, fmt = preprocess(p)
        except Exception as e:
            fail.write(json.dumps({"image_id": image_id, "source_file": p.name,
                                   "reason": "preprocess", "detail": str(e)}) + "\n")
            print(f"[{n}/{len(files)}] {p.name} QUARANTINE {e}")
            continue

        rec, err = None, None
        for attempt in (1, 2):                     # one retry
            try:
                rec = call_ollama(b64)
                break
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                time.sleep(2)

        dt = time.time() - t0
        if rec is None:
            fail.write(json.dumps({"image_id": image_id, "source_file": p.name,
                                   "reason": "api_error", "detail": err}) + "\n")
            print(f"[{n}/{len(files)}] {p.name} FAILED {err} ({dt:.0f}s)")
            continue

        issues = check_quality(rec)
        out.write(json.dumps({
            "image_id": image_id, "source_file": p.name, "real_format": fmt,
            "extraction": rec, "quality_issues": issues,
            "extraction_model": MODEL, "prompt_version": "v4",
            "elapsed_s": round(dt, 1),
            "extraction_ts": datetime.now(timezone.utc).isoformat(),
        }, ensure_ascii=False) + "\n")
        out.flush()

        nobj = len(rec.get("objects", []))
        flag = f" ISSUES:{len(issues)}" if issues else ""
        print(f"[{n}/{len(files)}] {p.name} ok objs={nobj} {dt:.0f}s{flag}")

    out.close(); fail.close()
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
