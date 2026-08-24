"""
FloodSaathi v4 full-run report.
Reads data/extractions_full_v4.jsonl and data/extraction_failures_v4.jsonl.
"""

import json, pathlib, collections, statistics, re

ROOT = pathlib.Path(__file__).parent.parent
DATA = ROOT / "data" / "extractions_full_v4.jsonl"
FAIL = ROOT / "data" / "extraction_failures_v4.jsonl"

records = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
failures = [json.loads(l) for l in FAIL.read_text(encoding="utf-8").splitlines() if l.strip()] if FAIL.exists() else []

def all_objects():
    for r in records:
        yield from r.get("extraction", {}).get("objects", [])

def sep(title):
    print(f"\n{'='*72}")
    print(f"  {title}")
    print(f"{'='*72}")

print(f"\nRecords: {len(records)} success, {len(failures)} failures")
total_objects = sum(len(r.get("extraction", {}).get("objects", [])) for r in records)
print(f"Total objects: {total_objects}")

# ── CATEGORY FREQUENCY ────────────────────────────────────────────────────────
sep("CATEGORY FREQUENCY (with cumulative %)")
cat_counts = collections.Counter(o["category"] for o in all_objects())
running = 0
total = sum(cat_counts.values())
for cat, cnt in cat_counts.most_common():
    running += cnt
    print(f"  {cat:<20} {cnt:>5}  {cnt/total*100:5.1f}%  cumulative {running/total*100:5.1f}%")

# ── LANDMARK VOCABULARY PER CATEGORY ─────────────────────────────────────────
sep("LANDMARK VOCABULARY PER CATEGORY — all distinct strings verbatim")
by_cat = collections.defaultdict(list)
for o in all_objects():
    lm = o.get("waterline_landmark")
    if lm:
        by_cat[o["category"]].append(lm)
for cat in sorted(by_cat):
    unique = sorted(set(by_cat[cat]))
    total_lm = len(by_cat[cat])
    print(f"\n  {cat}: {len(unique)} unique strings ({total_lm} total landmarks)")
    counts = collections.Counter(by_cat[cat])
    for s in sorted(counts, key=lambda x: -counts[x]):
        print(f"    {counts[s]:>3}x  {s!r}")

# ── INFRA_SUBTYPE DISTRIBUTION ────────────────────────────────────────────────
sep("INFRA_SUBTYPE DISTRIBUTION (infrastructure objects only)")
infra_objs = [o for o in all_objects() if o.get("category") == "infrastructure"]
st_counts = collections.Counter(o.get("infra_subtype", "MISSING") for o in infra_objs)
print(f"  Total infrastructure objects: {len(infra_objs)}")
for st, cnt in st_counts.most_common():
    # show landmark strings used for this subtype
    lms = [o.get("waterline_landmark") for o in infra_objs
           if o.get("infra_subtype") == st and o.get("waterline_landmark")]
    unique_lms = sorted(set(lms))
    lm_str = ", ".join(f"{s!r}" for s in unique_lms) if unique_lms else "—"
    print(f"  {st:<20} {cnt:>4}   landmarks: {lm_str}")

# ── DATUM_FLAG ────────────────────────────────────────────────────────────────
sep("DATUM_FLAG distribution")
df_counts = collections.Counter(o.get("datum_flag", "MISSING") for o in all_objects())
total_df = sum(df_counts.values())
for flag, cnt in df_counts.most_common():
    print(f"  {flag:<20} {cnt:>5}  {cnt/total_df*100:5.1f}%")

# ── GROUNDING_STATE ───────────────────────────────────────────────────────────
sep("GROUNDING_STATE distribution")
gs_counts = collections.Counter(o.get("grounding_state", "MISSING") for o in all_objects())
total_gs = sum(gs_counts.values())
for state, cnt in gs_counts.most_common():
    print(f"  {state:<25} {cnt:>5}  {cnt/total_gs*100:5.1f}%")
no_ev = sum(1 for o in all_objects()
            if (o.get("grounding_basis") or "").strip().lower() == "no evidence visible")
print(f"\n  grounding_basis='no evidence visible': {no_ev}")

# ── FLOW_DISTURBANCE ──────────────────────────────────────────────────────────
sep("FLOW_DISTURBANCE distribution")
fd_counts = collections.Counter(o.get("flow_disturbance", "MISSING") for o in all_objects())
total_fd = sum(fd_counts.values())
for fd, cnt in fd_counts.most_common():
    print(f"  {fd:<20} {cnt:>5}  {cnt/total_fd*100:5.1f}%")

# ── BAND DISTRIBUTION ─────────────────────────────────────────────────────────
sep("ORDINAL_BAND_GUESS distribution")
band_counts = collections.Counter(
    r.get("extraction", {}).get("scene", {}).get("ordinal_band_guess", "MISSING")
    for r in records
)
for band, cnt in sorted(band_counts.items()):
    print(f"  {band:<10} {cnt:>5}  {cnt/len(records)*100:5.1f}%")

# ── TEMPLATE-FILLING COUNT ────────────────────────────────────────────────────
sep("TEMPLATE-FILLING (quality_issues flags)")
template_count = sum(
    1 for r in records
    if any("template_filling" in qi for qi in r.get("quality_issues", []))
)
enum_leak_count = sum(
    1 for r in records
    if any("ENUM LEAK" in qi for qi in r.get("quality_issues", []))
)
bare_base_count = sum(
    1 for r in records
    if any("bare 'base' landmark" in qi for qi in r.get("quality_issues", []))
)
infra_no_subtype = sum(
    1 for r in records
    if any("infrastructure without infra_subtype" in qi for qi in r.get("quality_issues", []))
)
print(f"  template_filling (identical grounding_basis across objects): {template_count}")
print(f"  ENUM LEAK (grounding_state out-of-enum):                    {enum_leak_count}")
print(f"  bare 'base' landmark on infrastructure:                     {bare_base_count}")
print(f"  infrastructure without infra_subtype:                       {infra_no_subtype}")

# ── QUALITY_ISSUES SUMMARY ────────────────────────────────────────────────────
sep("QUALITY_ISSUES summary (all flagged records)")
all_qi = []
for r in records:
    all_qi.extend(r.get("quality_issues", []))
qi_counts = collections.Counter(all_qi)
records_with_issues = sum(1 for r in records if r.get("quality_issues"))
print(f"  Records with any quality issue: {records_with_issues}/{len(records)}")
print(f"  Total issue flags: {len(all_qi)}")
for qi, cnt in qi_counts.most_common():
    print(f"    {cnt:>4}x  {qi}")

# ── SCENE fields ──────────────────────────────────────────────────────────────
sep("SCENE — scene_type, water_state, camera_datum, weather, viewpoint")
for field in ["scene_type", "water_state", "camera_datum", "weather", "viewpoint"]:
    counts = collections.Counter(
        r.get("extraction", {}).get("scene", {}).get(field, "MISSING")
        for r in records
    )
    parts = "  ".join(f"{v}:{c}" for v, c in counts.most_common())
    print(f"  {field}: {parts}")

# ── ELAPSED TIME ──────────────────────────────────────────────────────────────
sep("ELAPSED TIME")
times = [(r.get("elapsed_s", 0), r["source_file"]) for r in records]
vals = [t for t, _ in times]
print(f"  mean={statistics.mean(vals):.0f}s  median={statistics.median(vals):.0f}s  "
      f"min={min(vals):.0f}s  max={max(vals):.0f}s")
print(f"  slowest 5:")
for t, f in sorted(times, key=lambda x: -x[0])[:5]:
    print(f"    {t:.0f}s  {f}")

# ── FAILURES ──────────────────────────────────────────────────────────────────
sep("FAILURES")
reason_counts = collections.Counter(f.get("reason", "unknown") for f in failures)
print(f"  Total failures: {len(failures)}")
for reason, cnt in reason_counts.most_common():
    print(f"    {reason}: {cnt}")
fmt_counts = collections.Counter(
    f.get("detail", "").split("not_an_image:")[-1].split(":")[0]
    if "not_an_image:" in f.get("detail", "") else "other"
    for f in failures if f.get("reason") == "preprocess"
)
if fmt_counts:
    print(f"  Quarantine real_format breakdown:")
    for fmt, cnt in fmt_counts.most_common():
        print(f"    {fmt}: {cnt}")

# ── GEOGRAPHY ─────────────────────────────────────────────────────────────────
sep("GEOGRAPHY — appears_indian")
ai_counts = collections.Counter(
    r.get("extraction", {}).get("geography", {}).get("appears_indian", "MISSING")
    for r in records
)
for val, cnt in ai_counts.most_common():
    print(f"  {val}: {cnt}")
no_files = [r["source_file"] for r in records
            if r.get("extraction", {}).get("geography", {}).get("appears_indian") == "no"]
if no_files:
    print(f"  NON-INDIAN ({len(no_files)}):")
    for f in no_files:
        print(f"    · {f}")

print("\n")
