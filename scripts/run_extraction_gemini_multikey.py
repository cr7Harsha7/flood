"""
FloodSaathi extraction runner — GEMINI version, MULTI-KEY.
Runs the IDENTICAL v4 system prompt and schema used for the Qwen extraction,
against the same 267 images, so outputs are directly comparable per-object.

Rotates across many API keys (free-tier quota per key is small) using
key_pool.py: round-robins keys, rests a key ~65s after a per-minute
rate-limit hit, and permanently retires a key for the run after a daily
quota or auth error — without ever losing track of the other keys.

Requires: pip install google-genai pillow

Keys file: a .env containing many keys, one per line, e.g.
    GEMINI_API_KEY_1=AIza...
    GEMINI_API_KEY_2=AIza...
    ...
  or a single line: GEMINI_API_KEYS=AIza...,AIza...,AIza...
This file should be gitignored — do not commit it.

Usage:
    python run_extraction_gemini_multikey.py --images E:\Flood\data\images ^
        --keys E:\Flood\data\.env --limit 267
"""

from key_pool import KeyPool, ExhaustedError

import argparse, base64, hashlib, io, json, os, pathlib, re, sys, time
from datetime import datetime, timezone

from google import genai
from google.genai import types
from PIL import Image

HERE = pathlib.Path(__file__).parent
MODEL = "gemini-3.6-flash"        # good accuracy/cost/speed balance for this task
# swap to "gemini-2.5-flash-lite" if you hit free-tier quota limits and need
# more requests/day at the cost of some accuracy

def _strip_for_gemini(node):
    """Gemini's response_schema (OpenAPI 3.0 subset) rejects some plain
    JSON-Schema keywords (additionalProperties, our _comment field, etc)
    AND rejects JSON-Schema's type:["string","null"] list syntax — it
    wants a single type string plus a separate nullable:true flag.
    Recursively keep only what Gemini accepts and convert nullable-list
    types, so we can load the SAME extraction_schema_v4.json file used
    for the Ollama/Qwen run directly, with no separately-maintained
    converted copy."""
    KEEP = {"type", "properties", "required", "enum", "items",
            "minLength", "maxItems"}
    if not isinstance(node, dict):
        return node
    out = {}
    for k in KEEP:
        if k not in node:
            continue
        if k == "properties":
            out["properties"] = {
                fname: _strip_for_gemini(fschema)
                for fname, fschema in node["properties"].items()
            }
        elif k == "items":
            out["items"] = _strip_for_gemini(node["items"])
        elif k == "type" and isinstance(node["type"], list):
            # e.g. ["string", "null"] -> type: "string", nullable: true
            types = [t for t in node["type"] if t != "null"]
            out["type"] = (types[0] if types else "string").upper()
            if "null" in node["type"]:
                out["nullable"] = True
        elif k == "type":
            out["type"] = node["type"].upper()
        else:
            out[k] = node[k]
    return out


_raw_schema = json.loads((HERE / "extraction_schema_v4.json").read_text(encoding="utf-8"))
_raw_schema.pop("_comment", None)
SCHEMA = _strip_for_gemini(_raw_schema)
SYSTEM_PROMPT = (HERE / "extraction_system_prompt_v4.txt").read_text(encoding="utf-8")

GENERIC_BLACKLIST = [
    r"lower bumper", r"tire level", r"tyre level", r"partially submerged",
    r"lower portion", r"mid-?level", r"lower part", r"bottom part",
    r"lower section", r"submerged portion", r"water level",
]
GENERIC_RE = re.compile("|".join(GENERIC_BLACKLIST), re.I)

GROUNDING_ENUM = {"grounded", "floating", "on_floating_object",
                   "fallen_over", "drifting_displaced", "unclear"}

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


def preprocess(path: pathlib.Path, max_edge=1024) -> bytes:
    fmt = sniff(path)
    if fmt.startswith("HTML") or fmt.startswith("UNKNOWN"):
        raise ValueError(f"not_an_image:{fmt}")
    im = Image.open(path)
    im.load()
    im = im.convert("RGB")
    im.thumbnail((max_edge, max_edge), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue(), fmt


def call_gemini(api_key: str, image_bytes: bytes, timeout=120):
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            "Extract the database record for this image.",
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=SCHEMA,
            temperature=0,
            top_p=1,
            max_output_tokens=4096,
        ),
    )
    return json.loads(resp.text)


def check_quality(rec: dict) -> list:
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
    bases = [(o.get("grounding_basis") or "").strip().lower()
             for o in rec.get("objects", [])]
    if len(bases) >= 3 and len(set(bases)) == 1:
        issues.append(f"template_filling: all {len(bases)} grounding_basis identical")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="data/extractions_full_v4_gemini.jsonl")
    ap.add_argument("--fail", default="data/extraction_failures_v4_gemini.jsonl")
    ap.add_argument("--limit", type=int, default=267)
    ap.add_argument("--sleep", type=float, default=1.0,
                     help="seconds between calls (kept low since many keys "
                          "share the load; raise if you still see 429s)")
    ap.add_argument("--keys", required=True,
                     help="path to .env file containing GEMINI_API_KEY_n= "
                          "lines or a GEMINI_API_KEYS= comma list")
    ap.add_argument("--cooldown", type=int, default=65,
                     help="seconds to rest a key after a rate-limit hit")
    ap.add_argument("--max-wait", type=int, default=600,
                     help="max seconds to wait if all keys are busy before "
                          "giving up on the whole run")
    a = ap.parse_args()

    pool = KeyPool(a.keys, cooldown_s=a.cooldown, max_wait_s=a.max_wait)
    pool.set_log(str(pathlib.Path(a.out).with_suffix("")) + "_keypool.log")
    print(f"Loaded {len(pool.keys)} keys from {a.keys}")

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    # resume support: skip files already done
    done = set()
    outp = pathlib.Path(a.out)
    if outp.exists():
        for line in open(outp, encoding="utf-8"):
            try:
                done.add(json.loads(line)["source_file"])
            except Exception:
                pass

    files = sorted(p for p in pathlib.Path(a.images).iterdir() if p.is_file())[:a.limit]
    out = open(a.out, "a", encoding="utf-8")
    fail = open(a.fail, "a", encoding="utf-8")

    for n, p in enumerate(files, 1):
        if p.name in done:
            print(f"[{n}/{len(files)}] {p.name} SKIP (already done)")
            continue

        image_id = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        t0 = time.time()
        try:
            img_bytes, fmt = preprocess(p)
        except Exception as e:
            fail.write(json.dumps({"image_id": image_id, "source_file": p.name,
                                   "reason": "preprocess", "detail": str(e)}) + "\n")
            fail.flush()
            print(f"[{n}/{len(files)}] {p.name} QUARANTINE {e}")
            continue

        rec, err = None, None
        for attempt in (1, 2, 3):
            try:
                key = pool.acquire()
            except ExhaustedError as e:
                fail.write(json.dumps({"image_id": image_id, "source_file": p.name,
                                       "reason": "all_keys_exhausted", "detail": str(e)}) + "\n")
                fail.flush()
                sys.exit(f"\nAll API keys exhausted or resting past max-wait. "
                          f"{pool.status_summary()}\nStop here and resume "
                          f"later — the run is resumable via --out.")
            try:
                rec = call_gemini(key, img_bytes)
                pool.report_success(key)
                break
            except Exception as e:
                if type(e).__name__ == "ValidationError":
                    # this is a SCHEMA bug, not a key/quota problem — it will
                    # fail identically on every key, so retrying wastes
                    # quota across your whole pool for nothing. Fail fast,
                    # do not charge this to the key.
                    err = f"SCHEMA_BUG {type(e).__name__}: {e}"
                    break
                pool.report_error(key, e)
                err = f"{type(e).__name__}: {e}"
                # no fixed sleep here: key_pool already rested the bad key;
                # acquire() will hand us a different available key next loop

        dt = time.time() - t0
        if rec is None:
            fail.write(json.dumps({"image_id": image_id, "source_file": p.name,
                                   "reason": "api_error", "detail": err}) + "\n")
            fail.flush()
            print(f"[{n}/{len(files)}] {p.name} FAILED {err} ({dt:.0f}s)")
            time.sleep(a.sleep)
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
        print(f"[{n}/{len(files)}] {p.name} ok objs={nobj} {dt:.1f}s{flag}")
        if n % 20 == 0:
            print(f"    pool: {pool.status_summary()}")
        time.sleep(a.sleep)

    out.close(); fail.close()
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()