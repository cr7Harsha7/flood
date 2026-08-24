"""
Pilot object-extraction pass (30 images, sequential, temperature 0).
Uses local Qwen3.5:9b via Ollama OpenAI-compatible endpoint.

Output is written to _qwen-suffixed files so it can be diffed against
a Claude run on the identical 30 images.

- model          : qwen3.5:9b  (Ollama at http://localhost:11434/v1)
- system prompt  : data/part_b_system_prompt.txt  (Part B, verbatim)
- user message   : "/no_think\\nExtract the database record for this image."
- temperature=0, top_p=1, presence_penalty=0, frequency_penalty=0
- num_predict=4096, num_ctx=8192, format=json  (Ollama options)
- thinking       : disabled via /no_think prefix
- image prep     : sniff real format from magic bytes; RGB JPEG ≤1024px q88;
                   HTML pages and truncated files quarantined with reason
- JSON repair    : strip markdown fences, trim preamble before json.loads
- output         : data/extractions_pilot30_qwen.jsonl
- failures       : data/extraction_failures_qwen.jsonl
- warnings       : data/extraction_warnings_qwen.jsonl

Resumable: image_ids already in output or failures are skipped on re-run.
"""
import sys, io, json, base64, time
from pathlib import Path
from datetime import datetime, timezone

try:
    from PIL import Image
    import httpx
except ImportError:
    sys.exit("Run:  pip install pillow httpx")

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from part_b_schema import validate

HERE       = Path(__file__).resolve().parent
IMAGES     = HERE / "images"
SELECTION  = HERE / "pilot30_selection.csv"
SYS_PROMPT = HERE / "part_b_system_prompt.txt"
OUT_MAIN   = HERE / "extractions_pilot30_qwen.jsonl"
OUT_FAIL   = HERE / "extraction_failures_qwen.jsonl"
OUT_WARN   = HERE / "extraction_warnings_qwen.jsonl"

OLLAMA_URL = "http://localhost:11434/v1/chat/completions"
MODEL      = "qwen3.5:9b"
MAX_EDGE    = 1024
PAUSE       = 0.5
API_RETRIES = 2          # 1 retry on timeout/API error before writing to failures
CLIENT_TIMEOUT = 600

# /no_think disables the Qwen3-series chain-of-thought scratchpad.
USER_MSG = "/no_think\nExtract the database record for this image."

# All parameters sent verbatim in every request body.
_BASE_BODY = {
    "model":             MODEL,
    "temperature":       0,
    "top_p":             1,
    "presence_penalty":  0,
    "frequency_penalty": 0,
    "stream":            False,
    "format":            "json",       # Ollama structured-output mode
    "options": {
        "num_predict":   4096,
        "num_ctx":       8192,
    },
}

# ── magic-byte image sniffing ─────────────────────────────────────────────────

_SIGS = [
    (b"\xff\xd8\xff",        "jpeg"),
    (b"\x89PNG\r\n\x1a\n",  "png"),
    (b"GIF87a",              "gif"),
    (b"GIF89a",              "gif"),
    (b"BM",                  "bmp"),
    (b"II\x2a\x00",         "tiff"),
    (b"MM\x00\x2a",         "tiff"),
    (b"RIFF",                "webp"),
]
_HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx",
                b"mif1", b"msf1", b"avif", b"avis"}


def sniff_format(path: Path) -> str:
    """Return image format string from magic bytes, or raise ValueError."""
    raw = path.read_bytes()
    if len(raw) < 12:
        raise ValueError(f"truncated file ({len(raw)} bytes)")
    header = raw[:16]
    # HTML / text pages served instead of images
    text_start = header.lstrip()
    if text_start[:1] in (b"<", b"{", b"[") and not header[:2] in (b"\xff\xd8", b"\x89P"):
        snippet = raw[:120].decode("utf-8", errors="replace").replace("\n", " ")
        raise ValueError(f"non-image content: {snippet[:80]!r}")
    for sig, fmt in _SIGS:
        if header[:len(sig)] == sig:
            if fmt == "webp" and header[8:12] != b"WEBP":
                continue
            return fmt
    # ISOBMFF: size(4) + 'ftyp'(4) + brand(4)
    if header[4:8] == b"ftyp" and header[8:12] in _HEIF_BRANDS:
        return "heif"
    raise ValueError(f"unrecognised format (magic={header[:8].hex()})")


def encode_image(path: Path):
    """Sniff, open, convert to RGB JPEG ≤MAX_EDGE px. Return (media_type, b64)."""
    sniff_format(path)                  # ValueError → quarantine upstream
    im = Image.open(path)
    try:
        im.seek(0)                      # animated: use first frame
    except (AttributeError, EOFError):
        pass
    im = im.convert("RGB")
    if max(im.size) > MAX_EDGE:
        im.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    b64 = base64.standard_b64encode(buf.getvalue()).decode()
    return "image/jpeg", b64


# ── JSON repair ───────────────────────────────────────────────────────────────

def repair_json(text: str):
    """Strip markdown fences and preamble, return (obj|None, cleaned_text)."""
    t = text.strip()

    # strip ```json … ``` or ``` … ```
    if t.startswith("```"):
        t = t.lstrip("`").strip()
        if t.lower().startswith("json"):
            t = t[4:].strip()
        t = t.rstrip("`").strip()

    # trim non-JSON preamble: advance to first { or [
    for ch in ("{", "["):
        idx = t.find(ch)
        if 0 < idx < 200:               # only trim short preambles
            t = t[idx:]
            break

    try:
        return json.loads(t), t
    except Exception:
        pass

    # last resort: slice between outermost braces
    i, j = t.find("{"), t.rfind("}")
    if 0 <= i < j:
        try:
            return json.loads(t[i:j + 1]), t[i:j + 1]
        except Exception:
            pass

    return None, text.strip()


# ── Ollama API call ───────────────────────────────────────────────────────────

def call_model(client: httpx.Client, sys_text: str, media_type: str, b64: str):
    body = {
        **_BASE_BODY,
        "messages": [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:{media_type};base64,{b64}"}},
                {"type": "text", "text": USER_MSG},
            ]},
        ],
    }
    last = None
    for attempt in range(1, API_RETRIES + 1):
        try:
            r = client.post(OLLAMA_URL, json=body)
            r.raise_for_status()
            data    = r.json()
            content = data["choices"][0]["message"]["content"]
            usage   = data.get("usage", {})
            return {
                "ok":          True,
                "text":        content,
                "stop_reason": data["choices"][0].get("finish_reason"),
                "usage":       {"in":  usage.get("prompt_tokens"),
                                "out": usage.get("completion_tokens")},
            }
        except Exception as e:
            last = e
            name = type(e).__name__.lower()
            transient = any(s in name for s in
                            ("timeout", "connect", "network", "remoteprot"))
            if attempt < API_RETRIES and transient:
                time.sleep(2 ** attempt)
                continue
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return {"ok": False, "error": f"{type(last).__name__}: {last}"}


# ── helpers ───────────────────────────────────────────────────────────────────

def load_selection():
    import csv
    with open(SELECTION, encoding="utf-8") as f:
        return [(r["image_id"], r["source_file"]) for r in csv.DictReader(f)]


def already_done():
    done = set()
    for p in (OUT_MAIN, OUT_FAIL):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["image_id"])
            except Exception:
                pass
    return done


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    sys_text = SYS_PROMPT.read_text(encoding="utf-8-sig")

    sel  = load_selection()
    done = already_done()
    todo = [(i, f) for (i, f) in sel if i not in done]
    print(f"Model: {MODEL} | selection: {len(sel)} | done: {len(done)} | todo: {len(todo)}")

    with (
        open(OUT_MAIN, "a", encoding="utf-8") as fmain,
        open(OUT_FAIL, "a", encoding="utf-8") as ffail,
        open(OUT_WARN, "a", encoding="utf-8") as fwarn,
        httpx.Client(timeout=CLIENT_TIMEOUT) as client,
    ):
        ok = fail = 0
        for n, (image_id, source_file) in enumerate(todo, 1):
            t0   = time.monotonic()
            path = IMAGES / source_file
            ts   = datetime.now(timezone.utc).isoformat()
            tag  = f"[{n}/{len(todo)}] {image_id}"

            if not path.exists():
                ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                        "reason": "file_not_found",
                                        "extraction_ts": ts}) + "\n")
                ffail.flush(); fail += 1
                print(f"  {tag}  FAIL file_not_found  {time.monotonic()-t0:.1f}s")
                continue

            try:
                media_type, b64 = encode_image(path)
            except ValueError as e:
                ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                        "reason": f"quarantine: {e}",
                                        "extraction_ts": ts}) + "\n")
                ffail.flush(); fail += 1
                print(f"  {tag}  QUARANTINE {e}  {time.monotonic()-t0:.1f}s")
                continue
            except Exception as e:
                ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                        "reason": f"encode_error: {e}",
                                        "extraction_ts": ts}) + "\n")
                ffail.flush(); fail += 1
                print(f"  {tag}  FAIL encode: {e}  {time.monotonic()-t0:.1f}s")
                continue

            res = call_model(client, sys_text, media_type, b64)
            ts  = datetime.now(timezone.utc).isoformat()
            elapsed = f"{time.monotonic()-t0:.1f}s"

            if not res["ok"]:
                ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                        "reason": "api_error", "detail": res["error"],
                                        "extraction_ts": ts}) + "\n")
                ffail.flush(); fail += 1
                print(f"  {tag}  FAIL api: {str(res['error'])[:80]}  {elapsed}")
                time.sleep(PAUSE); continue

            obj, cleaned = repair_json(res["text"])
            if obj is None:
                ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                        "reason": "json_parse_error",
                                        "stop_reason": res.get("stop_reason"),
                                        "raw_text": res["text"][:8000],
                                        "extraction_ts": ts}) + "\n")
                ffail.flush(); fail += 1
                print(f"  {tag}  FAIL json (stop={res.get('stop_reason')})  {elapsed}")
                time.sleep(PAUSE); continue

            hard, warns = validate(obj)
            if hard:
                ffail.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                        "reason": "schema_hard_error", "errors": hard,
                                        "raw_text": res["text"][:8000],
                                        "extraction_ts": ts}) + "\n")
                ffail.flush(); fail += 1
                print(f"  {tag}  FAIL schema: {hard}  {elapsed}")
                time.sleep(PAUSE); continue

            fmain.write(json.dumps({"image_id": image_id, "source_file": source_file,
                                    "extraction": obj, "extraction_model": MODEL,
                                    "extraction_ts": ts},
                                   ensure_ascii=False) + "\n")
            fmain.flush(); ok += 1
            if warns:
                fwarn.write(json.dumps({"image_id": image_id, "warnings": warns,
                                        "usage": res.get("usage")},
                                       ensure_ascii=False) + "\n")
                fwarn.flush()
            nobj = len(obj.get("objects", []))
            print(f"  {tag}  OK  "
                  f"objs={nobj} warns={len(warns)} "
                  f"flood={obj.get('is_flood_scene')} "
                  f"band={obj.get('scene', {}).get('ordinal_band_guess')}  {elapsed}")
            time.sleep(PAUSE)

    print(f"\nDONE  ok={ok}  fail={fail}  -> {OUT_MAIN.name} / {OUT_FAIL.name}")


if __name__ == "__main__":
    main()
