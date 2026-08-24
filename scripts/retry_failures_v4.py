"""
Re-runs images listed in extraction_failures_v4.jsonl.
Appends successes to extractions_full_v4.jsonl.
Writes remaining failures to extraction_failures_v4_retry.jsonl.
"""

import base64, hashlib, io, json, pathlib, re, time
from datetime import datetime, timezone

import requests
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:9b"

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
SCHEMA = json.loads((HERE / "extraction_schema_v4.json").read_text(encoding="utf-8"))
SCHEMA.pop("_comment", None)
SYSTEM_PROMPT = (HERE / "extraction_system_prompt_v4.txt").read_text(encoding="utf-8")

GENERIC_BLACKLIST = [
    r"lower bumper", r"tire level", r"tyre level", r"partially submerged",
    r"lower portion", r"mid-?level", r"lower part", r"bottom part",
    r"lower section", r"submerged portion", r"water level",
]
GENERIC_RE = re.compile("|".join(GENERIC_BLACKLIST), re.I)
GROUNDING_ENUM = {"grounded","floating","on_floating_object","fallen_over","drifting_displaced","unclear"}

MAGIC = {
    b"\xff\xd8\xff": "JPEG", b"\x89PNG": "PNG", b"GIF8": "GIF",
    b"BM": "BMP", b"II*\x00": "TIFF", b"MM\x00*": "TIFF",
}

def sniff(path):
    head = path.open("rb").read(16)
    for sig, name in MAGIC.items():
        if head.startswith(sig): return name
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP": return "WEBP"
    if head[4:12] == b"ftypavif": return "AVIF"
    if head[:5].lower() in (b"<!doc", b"<html"): return "HTML_NOT_IMAGE"
    return f"UNKNOWN:{head[:8]!r}"

def preprocess(path, max_edge=1024):
    fmt = sniff(path)
    if fmt.startswith("HTML") or fmt.startswith("UNKNOWN"):
        raise ValueError(f"not_an_image:{fmt}")
    im = Image.open(path)
    im.load()
    im = im.convert("RGB")
    im.thumbnail((max_edge, max_edge), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode(), fmt

def call_ollama(b64, timeout=600):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Extract the database record for this image.", "images": [b64]},
        ],
        "stream": False,
        "format": SCHEMA,
        "think": False,
        "options": {"temperature": 0, "top_p": 1, "presence_penalty": 0,
                    "frequency_penalty": 0, "num_predict": 4096, "num_ctx": 8192},
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])

def check_quality(rec):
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
    bases = [(o.get("grounding_basis") or "").strip().lower() for o in rec.get("objects", [])]
    if len(bases) >= 3 and len(set(bases)) == 1:
        issues.append(f"template_filling: all {len(bases)} grounding_basis identical")
    return issues

IMAGES_DIR = ROOT / "data" / "images"
FAIL_IN  = ROOT / "data" / "extraction_failures_v4.jsonl"
OUT      = ROOT / "data" / "extractions_full_v4.jsonl"
FAIL_OUT = ROOT / "data" / "extraction_failures_v4_retry.jsonl"

failures = [json.loads(l) for l in FAIL_IN.read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"Re-running {len(failures)} failed images")

out  = open(OUT, "a", encoding="utf-8")
fail = open(FAIL_OUT, "w", encoding="utf-8")

for n, entry in enumerate(failures, 1):
    fname = entry["source_file"]
    p = IMAGES_DIR / fname
    image_id = entry["image_id"]
    t0 = time.time()

    if not p.exists():
        fail.write(json.dumps({"image_id": image_id, "source_file": fname,
                               "reason": "file_not_found", "detail": str(p)}) + "\n")
        print(f"[{n}/{len(failures)}] {fname} NOT FOUND")
        continue

    try:
        b64, fmt = preprocess(p)
    except Exception as e:
        fail.write(json.dumps({"image_id": image_id, "source_file": fname,
                               "reason": "preprocess", "detail": str(e)}) + "\n")
        print(f"[{n}/{len(failures)}] {fname} QUARANTINE {e}")
        continue

    rec, err = None, None
    for attempt in (1, 2):
        try:
            rec = call_ollama(b64)
            break
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(5)

    dt = time.time() - t0
    if rec is None:
        fail.write(json.dumps({"image_id": image_id, "source_file": fname,
                               "reason": "api_error", "detail": err}) + "\n")
        print(f"[{n}/{len(failures)}] {fname} FAILED {err} ({dt:.0f}s)")
        continue

    issues = check_quality(rec)
    out.write(json.dumps({
        "image_id": image_id, "source_file": fname, "real_format": fmt,
        "extraction": rec, "quality_issues": issues,
        "extraction_model": MODEL, "prompt_version": "v4",
        "elapsed_s": round(dt, 1),
        "extraction_ts": datetime.now(timezone.utc).isoformat(),
    }, ensure_ascii=False) + "\n")
    out.flush()

    nobj = len(rec.get("objects", []))
    flag = f" ISSUES:{len(issues)}" if issues else ""
    print(f"[{n}/{len(failures)}] {fname} ok objs={nobj} {dt:.0f}s{flag}")

out.close(); fail.close()
print(f"\nAppended successes to {OUT}")
print(f"Remaining failures → {FAIL_OUT}")
