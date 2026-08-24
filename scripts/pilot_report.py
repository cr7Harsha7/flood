"""
FloodSaathi pilot comparison report: v2 (qwen) vs v3
Reads data/extractions_pilot30_qwen.jsonl and data/extractions_pilot30_v3.jsonl
"""

import json, pathlib, collections, statistics

ROOT = pathlib.Path(__file__).parent.parent

V2_PATH = ROOT / "data" / "extractions_pilot30_qwen.jsonl"
V3_PATH = ROOT / "data" / "extractions_pilot30_v3.jsonl"
V2_FAIL = ROOT / "data" / "extraction_failures_qwen.jsonl"
V3_FAIL = ROOT / "data" / "extraction_failures_v3.jsonl"


def load(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_fail(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def all_objects(records):
    for r in records:
        yield from r.get("extraction", {}).get("objects", [])


def sep(title=""):
    if title:
        print(f"\n{'='*72}")
        print(f"  {title}")
        print(f"{'='*72}")
    else:
        print(f"\n{'-'*72}")


# ── load ──────────────────────────────────────────────────────────────────────
v2 = load(V2_PATH)
v3 = load(V3_PATH)
v2f = load_fail(V2_FAIL)
v3f = load_fail(V3_FAIL)

print(f"\nLoaded: v2={len(v2)} records ({V2_PATH.name}), v3={len(v3)} records ({V3_PATH.name})")
print(f"Failures: v2={len(v2f)}, v3={len(v3f)}")

# ── a) LANDMARK DIVERSITY ─────────────────────────────────────────────────────
sep("a) LANDMARK DIVERSITY — unique waterline_landmark strings per category")

for label, records in [("v2", v2), ("v3", v3)]:
    by_cat = collections.defaultdict(list)
    for o in all_objects(records):
        lm = o.get("waterline_landmark")
        if lm:
            by_cat[o["category"]].append(lm)
    print(f"\n  [{label}]")
    for cat in sorted(by_cat):
        unique = sorted(set(by_cat[cat]))
        print(f"    {cat}: {len(unique)} unique (from {len(by_cat[cat])} total)")
        for s in unique:
            print(f"      · {s!r}")

# ── b) QUALITY ISSUES — generic-phrase flags ───────────────────────────────────
sep("b) QUALITY ISSUES — generic-phrase flags")

for label, records in [("v2", v2), ("v3", v3)]:
    flagged = 0
    phrase_counts = collections.Counter()
    for r in records:
        qi = r.get("quality_issues", [])
        if qi:
            flagged += 1
            for issue in qi:
                # extract the phrase between single quotes if present
                import re
                m = re.search(r"generic landmark '([^']+)'", issue)
                if m:
                    phrase_counts[m.group(1)] += 1
                else:
                    phrase_counts[issue] += 1
    print(f"\n  [{label}] records with generic-phrase flags: {flagged}/{len(records)}")
    for phrase, cnt in phrase_counts.most_common():
        print(f"    {cnt}x  {phrase!r}")

# ── c) NULL-ENUM COUNT ────────────────────────────────────────────────────────
sep("c) NULL-ENUM COUNT (fields that were null when they should be an enum value)")

ENUM_FIELDS = [
    "class_confidence", "region_in_image", "submergence_state",
    "grounding_state", "landmark_visibility", "datum_flag",
    "flow_disturbance", "age_band", "posture", "distance_band",
]

for label, records in [("v2", v2), ("v3", v3)]:
    null_counts = collections.Counter()
    total_objects = 0
    for o in all_objects(records):
        total_objects += 1
        for f in ENUM_FIELDS:
            if f in o and o[f] is None:
                null_counts[f] += 1
    total_nulls = sum(null_counts.values())
    print(f"\n  [{label}] total null-enum violations: {total_nulls} across {total_objects} objects")
    for f, cnt in null_counts.most_common():
        print(f"    {f}: {cnt}")

# ── d) OBJECTS PER IMAGE ──────────────────────────────────────────────────────
sep("d) OBJECTS LISTED PER IMAGE — mean/min/max and crowd_overflow rate")

for label, records in [("v2", v2), ("v3", v3)]:
    counts = [len(r.get("extraction", {}).get("objects", [])) for r in records]
    overflow = sum(
        1 for r in records
        if r.get("extraction", {}).get("crowd_overflow", {}).get("truncated", False)
    )
    if counts:
        print(f"\n  [{label}] n={len(counts)}  mean={statistics.mean(counts):.1f}  "
              f"min={min(counts)}  max={max(counts)}  "
              f"crowd_overflow_rate={overflow}/{len(records)}")
    else:
        print(f"\n  [{label}] no records")

# ── e) GROUNDING_STATE + grounding_basis "no evidence visible" ───────────────
sep("e) GROUNDING_STATE distribution and 'no evidence visible' grounding_basis count")

for label, records in [("v2", v2), ("v3", v3)]:
    gs_counts = collections.Counter()
    no_evidence = 0
    total_objects = 0
    for o in all_objects(records):
        total_objects += 1
        gs_counts[o.get("grounding_state", "MISSING")] += 1
        gb = (o.get("grounding_basis") or "").strip().lower()
        if gb == "no evidence visible":
            no_evidence += 1
    print(f"\n  [{label}] grounding_state ({total_objects} objects):")
    for state, cnt in gs_counts.most_common():
        print(f"    {state}: {cnt}")
    print(f"    grounding_basis='no evidence visible': {no_evidence}")

# ── f) DATUM_FLAG DISTRIBUTION ────────────────────────────────────────────────
sep("f) DATUM_FLAG distribution — on_road vs raised surfaces")

for label, records in [("v2", v2), ("v3", v3)]:
    df_counts = collections.Counter()
    for o in all_objects(records):
        df_counts[o.get("datum_flag", "MISSING")] += 1
    total = sum(df_counts.values())
    print(f"\n  [{label}] ({total} objects):")
    for flag, cnt in df_counts.most_common():
        print(f"    {flag}: {cnt}")

# ── g) GEOGRAPHY appears_indian ───────────────────────────────────────────────
sep("g) GEOGRAPHY — appears_indian counts; flag any 'no' records")

for label, records in [("v2", v2), ("v3", v3)]:
    ai_counts = collections.Counter()
    no_records = []
    for r in records:
        val = r.get("extraction", {}).get("geography", {}).get("appears_indian", "MISSING")
        ai_counts[val] += 1
        if val == "no":
            no_records.append(r["source_file"])
    print(f"\n  [{label}]:")
    for val, cnt in ai_counts.most_common():
        print(f"    {val}: {cnt}")
    if no_records:
        print(f"    NON-INDIAN FILES:")
        for f in no_records:
            print(f"      · {f}")

# ── h) SCENE fields ───────────────────────────────────────────────────────────
sep("h) SCENE — ordinal_band_guess, scene_type, camera_datum, water_state, night count")

SCENE_FIELDS = ["ordinal_band_guess", "scene_type", "camera_datum", "water_state", "weather"]

for label, records in [("v2", v2), ("v3", v3)]:
    print(f"\n  [{label}]:")
    for field in SCENE_FIELDS:
        counts = collections.Counter()
        for r in records:
            val = r.get("extraction", {}).get("scene", {}).get(field, "MISSING")
            counts[val] += 1
        items = "  ".join(f"{v}:{c}" for v, c in counts.most_common())
        print(f"    {field}: {items}")
    night = sum(
        1 for r in records
        if r.get("extraction", {}).get("scene", {}).get("weather") == "night"
    )
    print(f"    night images: {night}")

# ── i) ELAPSED TIME ───────────────────────────────────────────────────────────
sep("i) ELAPSED TIME — mean, max, slowest images")

for label, records in [("v2", v2), ("v3", v3)]:
    times = [(r.get("elapsed_s", 0), r["source_file"]) for r in records]
    if not times:
        print(f"\n  [{label}] no records")
        continue
    vals = [t for t, _ in times]
    print(f"\n  [{label}] mean={statistics.mean(vals):.0f}s  max={max(vals):.0f}s")
    slowest = sorted(times, key=lambda x: -x[0])[:5]
    print(f"    slowest 5:")
    for t, f in slowest:
        print(f"      {t:.0f}s  {f}")

# ── j) FAILURES ───────────────────────────────────────────────────────────────
sep("j) FAILURES — count by reason and real_format of quarantined files")

for label, failures, records in [("v2", v2f, v2), ("v3", v3f, v3)]:
    reason_counts = collections.Counter(f.get("reason", "unknown") for f in failures)
    fmt_counts = collections.Counter(
        r.get("real_format", "unknown") for r in records
    )
    print(f"\n  [{label}] total failures: {len(failures)}")
    for reason, cnt in reason_counts.most_common():
        print(f"    {reason}: {cnt}")
    print(f"  [{label}] real_format of processed records:")
    for fmt, cnt in fmt_counts.most_common():
        print(f"    {fmt}: {cnt}")
    if failures:
        qfmt = collections.Counter(
            f.get("detail", "").split(":")[1] if "not_an_image:" in f.get("detail", "") else "other"
            for f in failures if f.get("reason") == "preprocess"
        )
        if qfmt:
            print(f"  [{label}] quarantine real_format breakdown:")
            for fmt, cnt in qfmt.most_common():
                print(f"    {fmt}: {cnt}")

print("\n")
