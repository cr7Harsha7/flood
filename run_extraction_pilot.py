"""
Pilot object-extraction pass (30 images, sequential, temperature 0).

- system prompt   : data/part_b_system_prompt.txt  (Part B, verbatim)
- user message    : "Extract the database record for this image."  (verbatim)
- output          : data/extractions_pilot30.jsonl  (one line per image)
                    {image_id, source_file, extraction, extraction_model, extraction_ts}
- malformed / broken responses -> data/extraction_failures.jsonl (never retried
  silently; transport errors get a few backoff retries, model-output problems
  do not)
- soft schema deviations are kept in the main output and also recorded in
  data/extraction_warnings.jsonl for the report.

Resumable: image_ids already present in the output or failures files are
skipped, so a re-run continues where it stopped.
"""
import os, sys, io, json, base64, time
from pathlib import Path
from datetime import datetime, timezone

try:
    import anthropic
    from PIL import Image
except ImportError:
    sys.exit("Run:  pip install anthropic pillow")

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from part_b_schema import validate

HERE        = Path(__file__).resolve().parent
IMAGES      = HERE / "images"
SELECTION   = HERE / "pilot30_selection.csv"
SYS_PROMPT  = HERE / "part_b_system_prompt.txt"
OUT_MAIN    = HERE / "extractions_pilot30.jsonl"
OUT_FAIL    = HERE / "extraction_failures.jsonl"
OUT_WARN    = HERE / "extraction_warnings.jsonl"
KEY_FILE    = HERE / "anthropic_key.env"   # fallback if ANTHROPIC_API_KEY not set

MODEL       = os.environ.get("EXTRACTION_MODEL", "claude-haiku-4-5-20251001")
MAX_TOKENS  = 4096
TEMPERATURE = 0
PAUSE       = 0.5           # seconds between images
MAX_EDGE    = 1568          # long-edge px; matches server-side resize, controls cost
API_RETRIES = 3             # transport/rate-limit only, NOT malformed output
USER_MSG    = "Extract the database record for this image."


def load_selection():
    import csv
    rows = []
    with open(SELECTION, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((r["image_id"], r["source_file"]))
    return rows


def already_done():
    done = set()
    for p in (OUT_MAIN, OUT_FAIL):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["image_id"])
                except Exception:
                    pass
    return done


def encode_image(path: Path):
    """Downscale to MAX_EDGE long edge, return (media_type, b64)."""
    im = Image.open(path)
    if getattr(im, "is_animated", False):
        im.seek(0)
    im = im.convert("RGB")
    if max(im.size) > MAX_EDGE:
        im.thumbnail((MAX_EDGE, MAX_EDGE))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "image/jpeg", base64.standard_b64encode(buf.getvalue()).decode()


def parse_json(text):
    """Parse strict JSON; tolerate accidental ```json fences. Return (obj|None, cleaned_text)."""
    t = text.strip()
    try:
        return json.loads(t), t
    except Exception:
        pass
    if t.startswith("```"):
        inner = t.strip("`")
        if inner.lstrip().lower().startswith("json"):
            inner = inner.lstrip()[4:]
        inner = inner.strip()
        try:
            return json.loads(inner), inner
        except Exception:
            pass
    # last resort: slice between first { and last }
    i, j = t.find("{"), t.rfind("}")
    if 0 <= i < j:
        cand = t[i:j + 1]
        try:
            return json.loads(cand), cand
        except Exception:
            pass
    return None, t


def call_model(client, media_type, b64):
    last = None
    for attempt in range(1, API_RETRIES + 1):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                system=SYS_PROMPT.read_text(encoding="utf-8-sig"),
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image",
                         "source": {"type": "base64", "media_type": media_type, "data": b64}},
                        {"type": "text", "text": USER_MSG},
                    ],
                }],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            usage = getattr(resp, "usage", None)
            return {"ok": True, "text": text, "stop_reason": resp.stop_reason,
                    "usage": {"in": getattr(usage, "input_tokens", None),
                              "out": getattr(usage, "output_tokens", None)}}
        except Exception as e:
            last = e
            transient = any(s in type(e).__name__.lower() for s in
                            ("ratelimit", "apiconnection", "internalserver", "overloaded", "apistatus", "apitimeout"))
            if attempt < API_RETRIES and transient:
                time.sleep(2 ** attempt)
                continue
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return {"ok": False, "error": f"{type(last).__name__}: {last}"}


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY", "") or (
        KEY_FILE.read_text(encoding="utf-8-sig").strip() if KEY_FILE.exists() else "")
    if not api_key:
        sys.exit(f"No API key. Set ANTHROPIC_API_KEY, or put the key (one line) in "
                 f"{KEY_FILE}. Records are resumable, so a re-run continues cleanly.")
    client = anthropic.Anthropic(api_key=api_key)

    sel = load_selection()
    done = already_done()
    todo = [(i, f) for (i, f) in sel if i not in done]
    print(f"Model: {MODEL} | selection: {len(sel)} | already done: {len(done)} | to do: {len(todo)}")

    fmain = open(OUT_MAIN, "a", encoding="utf-8")
    ffail = open(OUT_FAIL, "a", encoding="utf-8")
    fwarn = open(OUT_WARN, "a", encoding="utf-8")

    ok = fail = 0
    for n, (image_id, source_file) in enumerate(todo, 1):
        path = IMAGES / source_file
        ts = datetime.now(timezone.utc).isoformat()
        if not path.exists():
            ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                    "reason": "file_not_found", "extraction_ts": ts}) + "\n")
            ffail.flush(); fail += 1
            print(f"  [{n}/{len(todo)}] {image_id}  FAIL file_not_found")
            continue
        try:
            media_type, b64 = encode_image(path)
        except Exception as e:
            ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                    "reason": f"encode_error: {e}", "extraction_ts": ts}) + "\n")
            ffail.flush(); fail += 1
            print(f"  [{n}/{len(todo)}] {image_id}  FAIL encode")
            continue

        res = call_model(client, media_type, b64)
        ts = datetime.now(timezone.utc).isoformat()
        if not res["ok"]:
            ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                    "reason": "api_error", "detail": res["error"],
                                    "extraction_ts": ts}) + "\n")
            ffail.flush(); fail += 1
            print(f"  [{n}/{len(todo)}] {image_id}  FAIL api: {res['error'][:60]}")
            time.sleep(PAUSE); continue

        obj, cleaned = parse_json(res["text"])
        if obj is None:
            ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                    "reason": "json_parse_error", "stop_reason": res.get("stop_reason"),
                                    "raw_text": res["text"][:8000], "extraction_ts": ts}) + "\n")
            ffail.flush(); fail += 1
            print(f"  [{n}/{len(todo)}] {image_id}  FAIL json_parse (stop={res.get('stop_reason')})")
            time.sleep(PAUSE); continue

        hard, warns = validate(obj)
        if hard:
            ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                    "reason": "schema_hard_error", "errors": hard,
                                    "raw_text": res["text"][:8000], "extraction_ts": ts}) + "\n")
            ffail.flush(); fail += 1
            print(f"  [{n}/{len(todo)}] {image_id}  FAIL schema: {hard}")
            time.sleep(PAUSE); continue

        # success (spec-exact line)
        fmain.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                "extraction": obj, "extraction_model": MODEL,
                                "extraction_ts": ts}, ensure_ascii=False) + "\n")
        fmain.flush(); ok += 1
        if warns:
            fwarn.write(json.dumps({"image_id": image_id, "warnings": warns,
                                    "usage": res.get("usage")}, ensure_ascii=False) + "\n")
            fwarn.flush()
        nobj = len(obj.get("objects", []))
        print(f"  [{n}/{len(todo)}] {image_id}  OK  objs={nobj} warns={len(warns)} "
              f"flood={obj.get('is_flood_scene')} band={obj.get('scene', {}).get('ordinal_band_guess')}")
        time.sleep(PAUSE)

    fmain.close(); ffail.close(); fwarn.close()
    print(f"\nDONE  ok={ok}  fail={fail}  -> {OUT_MAIN.name} / {OUT_FAIL.name}")


if __name__ == "__main__":
    main()
