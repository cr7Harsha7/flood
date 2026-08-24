"""
Select 30 pilot images that SPAN the Bengaluru flood corpus.

We have no reliable day/night metadata at selection time, so day/night is
approximated here (caption heuristic) and MEASURED for real in the report from
the model's scene.weather field. The axes we can stratify on from metadata:
    scene_type, depth_band (apparent depth), locality, source, and an
    image-quality / authenticity flag.

Join: on-disk file  --download_manifest.csv-->  image_url  --flood_images.csv-->
curated fields (locality, scene_type, depth_band, authenticity, notes).

Selection = greedy max-diversity: repeatedly add the candidate that maximizes
marginal coverage, scoring each unpicked candidate as
    sum_over_dims  weight_d / (1 + times_that_value_already_picked)
so the least-represented values stay most attractive. Deterministic tie-break
by image_id. Hard constraints: unique file; never two from the same non-null
duplicate_group.
"""
import csv, re
from pathlib import Path

HERE      = Path(__file__).resolve().parent
ROOT      = HERE.parent
IMAGES    = HERE / "images"
MANIFEST  = HERE / "download_manifest.csv"
CURATED   = ROOT / "flood_images.csv"
OUT_CSV   = HERE / "pilot30_selection.csv"

N_PICK    = 30
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

# primary axes the task names get more weight
DIM_WEIGHT = {
    "scene_type": 2.0,
    "depth_band": 2.0,
    "locality":   1.5,
    "source":     1.0,
    "quality":    1.0,   # boolean: has a quality/authenticity concern
    "night":      1.0,   # boolean: caption-heuristic likely low-light
    "year":       0.8,
}

NIGHT_HINTS = ("night", "overnight", "midnight", "dusk", "dawn", "evening",
               "1 am", "2 am", "3 am", "4 am", "pre-dawn")


def norm_url(u):
    u = (u or "").strip().lower()
    if not u or u == "null":
        return ""
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")


def norm_scene(curated, manifest):
    s = (curated or "").strip().lower()
    if not s:
        s = (manifest or "").strip().lower()
    if "underpass" in s:                       return "underpass"
    if "arterial" in s or "ring road" in s or "orr" in s: return "arterial"
    if "residential" in s:                     return "residential"
    if "market" in s:                          return "market"
    if "waterbody" in s or "lake" in s:        return "waterbody"
    if s in ("", "other", "null"):             return "unknown"
    return "other"


def norm_band(b):
    b = (b or "").strip().upper()
    return b if re.fullmatch(r"B[0-4]", b) else "unknown"


def norm_source(curated, domain):
    s = (curated or "").strip().lower()
    if s in ("news", "social", "citizen_report", "citizen", "cctv", "video", "field"):
        return "social" if s == "citizen" else s
    d = (domain or "").lower()
    if "reddit" in d or "twitter" in d or "x.com" in d or "instagram" in d:
        return "social"
    return "news"


def short_locality(loc):
    loc = (loc or "").strip()
    if not loc or loc.lower() == "null":
        return "unknown"
    # collapse compound localities to the first named place for bucketing
    first = re.split(r"[/,]", loc)[0].strip()
    return (first[:40] or "unknown")


def year_of(*vals):
    for v in vals:
        if not v:
            continue
        m = re.search(r"(20\d{2})", str(v))
        if m:
            return m.group(1)
    return "unknown"


def load():
    # curated indexed two ways: exact image_url, and article (source_url).
    # Most on-disk files were page-scraped, so their image_url differs from the
    # curated one; the article URL (manifest.page_url == flood_images.source_url)
    # lets us inherit article-level locality/scene/band as a selection proxy.
    cur_by_img, cur_by_art = {}, {}
    with open(CURATED, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            iu = norm_url(r.get("image_url"))
            au = norm_url(r.get("source_url"))
            if iu:
                cur_by_img[iu] = r
            if au and au not in cur_by_art:      # first row wins per article
                cur_by_art[au] = r

    # manifest: file -> best row (prefer status ok / non-empty file)
    man = {}
    with open(MANIFEST, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fn = (r.get("file") or "").strip()
            if not fn:
                continue
            if fn not in man or (r.get("status") == "ok" and man[fn].get("status") != "ok"):
                man[fn] = r

    on_disk = {p.name for p in IMAGES.iterdir() if p.suffix.lower() in SUPPORTED}

    cands = []
    for fn in sorted(on_disk):
        m = man.get(fn, {})
        url = (m.get("image_url") or "").strip()
        c = cur_by_img.get(norm_url(url)) or cur_by_art.get(norm_url(m.get("page_url"))) or {}
        joined_via = ("image" if norm_url(url) in cur_by_img
                      else "article" if norm_url(m.get("page_url")) in cur_by_art
                      else "none")
        headline = (m.get("headline") or "")
        notes    = (c.get("notes") or "")
        text     = f"{headline} {notes} {m.get('claimed_locality','')} {c.get('locality','')}".lower()

        auth = (c.get("authenticity_suspicion") or "").strip().lower()
        lic  = (c.get("license_status") or "").strip().lower()
        lowres = bool(re.search(r"low res|400px|480px|low-res", notes.lower()))
        quality_concern = bool(
            (auth and auth != "null") or lic == "excluded" or lowres
        )

        cands.append({
            "image_id":   Path(fn).stem,
            "source_file": fn,
            "scene_type": norm_scene(c.get("scene_type"), m.get("scene_type_guess")),
            "depth_band": norm_band(c.get("depth_band")),
            "locality":   short_locality(c.get("locality") or m.get("claimed_locality")),
            "source":     norm_source(c.get("source"), m.get("source_domain")),
            "quality":    "concern" if quality_concern else "clean",
            "night":      "likely_night" if any(h in text for h in NIGHT_HINTS) else "day_or_unk",
            "year":       year_of(c.get("capture_datetime"), m.get("claimed_event_date"), m.get("published_date")),
            "image_url":  url,
            "ref_url":    (c.get("source_url") or m.get("page_url") or "").strip(),
            "dup_group":  (c.get("duplicate_group") or "").strip(),
            "auth":       auth if auth and auth != "null" else "",
            "curated":    bool(c),
            "joined_via": joined_via,
            "bytes":      (m.get("bytes") or "").strip(),
            "notes_short": (notes[:80] or headline[:80]).replace("\n", " "),
        })
    return cands


def select(cands, n=N_PICK):
    seen = {d: {} for d in DIM_WEIGHT}
    used_dup = set()
    used_url = set()      # exact same image via two files
    used_sig = set()      # same (bytes, headline) -> likely same photo
    picked = []
    pool = list(cands)

    def score(c):
        s = 0.0
        for d, w in DIM_WEIGHT.items():
            s += w / (1.0 + seen[d].get(c[d], 0))
        # small nudge toward curated rows (richer metadata) and, on ties, deep water
        s += 0.05 if c["curated"] else 0.0
        s += 0.03 if c["depth_band"] in ("B3", "B4") else 0.0
        return s

    def is_dup(c):
        if c["dup_group"] and c["dup_group"] in used_dup:
            return True
        u = norm_url(c["image_url"])
        if u and u in used_url:
            return True
        sig = (c["bytes"], c["notes_short"][:40])
        if c["bytes"] and sig in used_sig:
            return True
        return False

    while pool and len(picked) < n:
        avail = [c for c in pool if not is_dup(c)]
        if not avail:
            avail = pool
        best = max(avail, key=lambda c: (score(c), -_rank(c["image_id"])))
        picked.append(best)
        pool.remove(best)
        if best["dup_group"]:
            used_dup.add(best["dup_group"])
        u = norm_url(best["image_url"])
        if u:
            used_url.add(u)
        if best["bytes"]:
            used_sig.add((best["bytes"], best["notes_short"][:40]))
        for d in DIM_WEIGHT:
            seen[d][best[d]] = seen[d].get(best[d], 0) + 1
    return picked


def _rank(image_id):
    # deterministic, stable numeric rank from the hex id for tie-breaking
    return int(image_id[:8], 16) if re.fullmatch(r"[0-9a-fA-F]{8,}", image_id[:8]) else 0


def dist(picked, dim):
    from collections import Counter
    return dict(sorted(Counter(c[dim] for c in picked).items(), key=lambda kv: -kv[1]))


def main():
    cands = load()
    print(f"Candidate images on disk: {len(cands)}")
    print(f"join coverage (all): {dist(cands, 'joined_via')}")
    picked = select(cands)

    cols = ["image_id", "source_file", "scene_type", "depth_band", "locality",
            "source", "quality", "night", "year", "auth", "joined_via",
            "image_url", "ref_url", "notes_short"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)

    print(f"\nWrote {OUT_CSV}  ({len(picked)} images)\n")
    for dim in ("scene_type", "depth_band", "source", "quality", "night", "year"):
        print(f"{dim:11s}: {dist(picked, dim)}")
    print(f"distinct localities: {len({c['locality'] for c in picked})}")
    print("\n#   image_id      scene        band  src     q/night        locality")
    for i, c in enumerate(picked, 1):
        qn = ("Q" if c["quality"] == "concern" else "-") + ("N" if c["night"] == "likely_night" else "-")
        print(f"{i:<3} {c['image_id']:<13} {c['scene_type']:<12} {c['depth_band']:<5} "
              f"{c['source']:<7} {qn:<3} {c['year']:<8} {c['locality']}")


if __name__ == "__main__":
    main()
