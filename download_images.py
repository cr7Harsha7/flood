"""
FloodSaathi — Bengaluru Batch 01 Image Downloader
Run this on your local machine:
    pip install requests beautifulsoup4
    python download_images.py
"""

import json, os, re, csv, hashlib, time
from urllib.parse import urlparse, urljoin
import requests
from bs4 import BeautifulSoup

# --- Config ---
JSONL    = os.path.join(os.path.dirname(__file__), "candidates_bengaluru_batch01.jsonl")
OUT_DIR  = os.path.join(os.path.dirname(__file__), "images")
MANIFEST = os.path.join(os.path.dirname(__file__), "download_manifest.csv")
os.makedirs(OUT_DIR, exist_ok=True)

SKIP_DOMAINS = {
    "instagram.com", "facebook.com", "youtube.com", "youtu.be",
    "lookaside.instagram.com", "lookaside.fbsbx.com", "fb.com",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.google.com/",
}

MIN_BYTES     = 30_000   # ~30 KB — rejects icons, avatars, small thumbnails
MIN_WIDTH_PX  = 500      # declared width below this → skip

# ── URL-path noise keywords ────────────────────────────────────────────────
# If any of these appear in the image URL path, it is almost certainly not
# a flood photo (it's a logo, avatar, ad, related-article thumb, etc.)
NOISE_URL_FRAGMENTS = [
    "logo", "icon", "avatar", "author", "profile", "headshot",
    "sponsor", "advertisement", "adsense", "doubleclick",
    "banner", "widget", "sidebar", "related", "recommended",
    "placeholder", "blank", "spacer", "pixel", "tracker",
    "favicon", "apple-touch", "og-default", "no-image",
    "weather", "forecast", "radar", "map", "chart", "graph",
    "infographic", "illustration", "cartoon", "graphic",
]

# ── CSS selectors that always contain noise ────────────────────────────────
NOISE_SELECTORS = [
    "header", "footer", "nav", "aside",
    ".related", ".recommended", ".also-read", ".more-stories",
    ".sidebar", ".ad", ".advertisement", ".widget",
    ".author", ".byline", ".reporter",
    ".social", ".share", ".newsletter",
    ".logo", ".brand", ".sponsor",
    "#comments", ".comment",
]

# ── CSS selectors where article images actually live ──────────────────────
ARTICLE_SELECTORS = [
    "article",
    "[class*='article-body']", "[class*='story-body']",
    "[class*='article-content']", "[class*='story-content']",
    "[class*='article__body']", "[class*='story__body']",
    "[class*='entry-content']", "[class*='post-content']",
    "[class*='field-body']", "[class*='node-body']",
    "main .content", ".article-wrap", ".story-wrap",
    ".photo-gallery", ".gallery", "[class*='gallery']",
    "figure", "picture",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def domain_of(url):
    try:
        return urlparse(url).netloc.lstrip("www.")
    except Exception:
        return ""


def is_social(url):
    d = domain_of(url)
    return any(s in d for s in SKIP_DOMAINS)


def url_hash(url):
    return hashlib.md5(url.encode()).hexdigest()[:12]


def ext_from_url(url):
    path = urlparse(url).path
    m = re.search(r"\.(jpe?g|png|webp|gif)(\?|$)", path, re.I)
    return "." + m.group(1).lower() if m else ".jpg"


def is_noisy_url(url):
    """Return True if the URL path looks like a logo/ad/avatar/map/etc."""
    path = urlparse(url).path.lower()
    return any(frag in path for frag in NOISE_URL_FRAGMENTS)


def pick_best_src(img_tag, base_url):
    """
    Extract the best (largest) image URL from an <img> tag,
    preferring srcset over src, and resolving relative paths.
    """
    srcset = img_tag.get("srcset") or img_tag.get("data-srcset") or ""
    if srcset:
        entries = [
            (int(m.group(2)) if m.group(2) else 0, m.group(1))
            for m in re.finditer(r"(\S+)\s+(\d+)w", srcset)
        ]
        if entries:
            return urljoin(base_url, max(entries, key=lambda x: x[0])[1])

    src = (
        img_tag.get("data-src")
        or img_tag.get("data-lazy-src")
        or img_tag.get("data-original")
        or img_tag.get("src")
        or ""
    )
    return urljoin(base_url, src) if src and not src.startswith("data:") else ""


def declared_width(img_tag):
    """Return the declared pixel width from width attr or style, else 0."""
    w = img_tag.get("width") or ""
    try:
        return int(re.sub(r"\D", "", str(w)) or "0")
    except Exception:
        return 0


def download_image(img_url, *, label="direct", candidate_id="", extra=None):
    """Download one image. Returns a manifest-row dict, or None if skipped."""
    extra = extra or {}

    if is_social(img_url) or is_noisy_url(img_url):
        return None

    h     = url_hash(img_url)
    ext   = ext_from_url(img_url)
    fname = f"{h}{ext}"
    fpath = os.path.join(OUT_DIR, fname)

    if os.path.exists(fpath):
        return dict(candidate_id=candidate_id, file=fname, image_url=img_url,
                    status="already_exists", label=label, **extra)
    try:
        resp = requests.get(img_url, headers=HEADERS, timeout=20, stream=True)
        if resp.status_code != 200:
            return dict(candidate_id=candidate_id, file="", image_url=img_url,
                        status=f"http_{resp.status_code}", label=label, **extra)

        ct = resp.headers.get("content-type", "")
        if "image" not in ct and "octet" not in ct:
            return dict(candidate_id=candidate_id, file="", image_url=img_url,
                        status=f"not_image:{ct[:40]}", label=label, **extra)

        size = 0
        with open(fpath, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
                size += len(chunk)

        if size < MIN_BYTES:
            os.remove(fpath)
            return dict(candidate_id=candidate_id, file="", image_url=img_url,
                        status="too_small", label=label, **extra)

        return dict(candidate_id=candidate_id, file=fname, image_url=img_url,
                    status="ok", bytes=size, label=label, **extra)

    except Exception as exc:
        return dict(candidate_id=candidate_id, file="", image_url=img_url,
                    status=f"error:{str(exc)[:80]}", label=label, **extra)


def scrape_page_images(page_url, candidate_id, extra):
    """
    Fetch the article page and extract flood-relevant images only.
    Strategy:
      1. og:image — always the hero image, nearly always the right one.
      2. <img> tags inside article-body selectors only (not header/footer/sidebar).
      3. Skip any img whose URL contains noise fragments or whose declared width < MIN_WIDTH_PX.
      4. Deduplicate by resolved URL.
    """
    if is_social(page_url):
        return []

    rows = []
    try:
        resp = requests.get(
            page_url,
            headers={**HEADERS, "Accept": "text/html,application/xhtml+xml"},
            timeout=25,
            allow_redirects=True,
        )
        if resp.status_code != 200:
            return []

        soup = BeautifulSoup(resp.text, "html.parser")

        # ── Remove noise containers before searching ───────────────────────
        for sel in NOISE_SELECTORS:
            for el in soup.select(sel):
                el.decompose()

        seen_urls = set()

        # 1. og:image (hero shot — highest signal)
        og_tag = soup.find("meta", property="og:image")
        og_url = og_tag["content"].strip() if og_tag and og_tag.get("content") else None
        if og_url and not is_noisy_url(og_url):
            seen_urls.add(og_url)
            r = download_image(og_url, label="og:image",
                               candidate_id=candidate_id, extra=extra)
            if r:
                rows.append(r)

        # 2. Article-body images
        # Find the narrowest matching container
        article_el = None
        for sel in ARTICLE_SELECTORS:
            article_el = soup.select_one(sel)
            if article_el:
                break
        if article_el is None:
            article_el = soup.find("body") or soup

        for img in article_el.find_all("img"):
            src = pick_best_src(img, page_url)
            if not src:
                continue
            if src in seen_urls:
                continue
            if is_noisy_url(src):
                continue
            w = declared_width(img)
            if w and w < MIN_WIDTH_PX:
                continue
            seen_urls.add(src)

            r = download_image(src, label="article_img",
                               candidate_id=candidate_id, extra=extra)
            if r and r.get("status") == "ok":
                rows.append(r)

    except Exception as exc:
        print(f"  [scrape error] {page_url[:70]}: {exc}")

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    with open(JSONL, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    news_records = [
        r for r in records if not is_social(r.get("source_domain", ""))
    ]
    print(f"Records to process : {len(news_records)} / {len(records)} total")
    print(f"Images folder      : {OUT_DIR}")
    print(f"Manifest           : {MANIFEST}\n")

    manifest_rows = []
    seen_page_urls = set()
    counts = {"ok": 0, "already_exists": 0, "fail": 0}

    for i, rec in enumerate(news_records):
        cid      = f"c{i+1:03d}"
        img_url  = rec.get("image_url", "") or ""
        page_url = rec.get("page_url",  "") or ""
        extra = {
            "page_url":           page_url,
            "source_domain":      rec.get("source_domain", ""),
            "headline":           (rec.get("headline_caption") or "")[:100],
            "claimed_locality":   rec.get("claimed_locality", ""),
            "scene_type_guess":   rec.get("scene_type_guess", ""),
            "claimed_event_date": rec.get("claimed_event_date", ""),
            "published_date":     rec.get("published_date", ""),
        }

        # 1. Direct image_url
        if img_url:
            row = download_image(img_url, label="direct",
                                 candidate_id=cid, extra=extra)
            if row:
                manifest_rows.append(row)
                s = row["status"]
                if s == "ok":
                    counts["ok"] += 1
                    print(f"  [{cid}] OK      {img_url[:70]}")
                elif s == "already_exists":
                    counts["already_exists"] += 1
                else:
                    counts["fail"] += 1
                    print(f"  [{cid}] FAIL    {s}  {img_url[:60]}")
            time.sleep(0.4)

        # 2. Scrape page for additional images (once per unique page_url)
        if page_url and page_url not in seen_page_urls and not is_social(page_url):
            seen_page_urls.add(page_url)
            extras = scrape_page_images(page_url, cid, extra)
            if extras:
                new_ok = sum(1 for r in extras if r.get("status") == "ok")
                if new_ok:
                    print(f"  [{cid}] PAGE+{new_ok} imgs  {page_url[:65]}")
                counts["ok"] += new_ok
                manifest_rows.extend(extras)
            time.sleep(0.6)

        if (i + 1) % 20 == 0:
            print(f"--- {i+1}/{len(news_records)} | "
                  f"ok={counts['ok']} cached={counts['already_exists']} "
                  f"fail={counts['fail']} ---")

    # Write manifest
    fields = [
        "candidate_id", "file", "image_url", "page_url", "source_domain",
        "headline", "claimed_locality", "scene_type_guess",
        "claimed_event_date", "published_date", "label", "status", "bytes",
    ]
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(manifest_rows)

    print("\n=== DONE ===")
    print(f"Downloaded OK    : {counts['ok']}")
    print(f"Already cached   : {counts['already_exists']}")
    print(f"Failed / skipped : {counts['fail']}")
    print(f"Manifest rows    : {len(manifest_rows)}")
    print(f"Images saved to  : {OUT_DIR}")


if __name__ == "__main__":
    main()
