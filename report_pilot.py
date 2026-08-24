"""
Pilot inventory report (9 sections) over data/extractions_pilot30.jsonl.
Inventory only: no KG, no depth annotation. Reads the successful extractions,
the failures log, and the soft-warning sidecar.
"""
import sys, json
from pathlib import Path
from collections import Counter, defaultdict

HERE     = Path(__file__).resolve().parent
OUT_MAIN = HERE / "extractions_pilot30.jsonl"
OUT_FAIL = HERE / "extraction_failures.jsonl"
OUT_WARN = HERE / "extraction_warnings.jsonl"
REPORT_TXT = HERE / "pilot_report.txt"

try:
    sys.stdout.reconfigure(encoding="utf-8")   # keep verbatim/Kannada strings intact
except Exception:
    pass

_tee = open(REPORT_TXT, "w", encoding="utf-8")
_orig_print = print
def print(*a, **k):          # noqa: A001  (tee stdout -> file too)
    _orig_print(*a, **k)
    k.pop("flush", None)
    _orig_print(*a, **k, file=_tee)


def load_jsonl(p):
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def h(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def counter_table(counter, label="value", indent="  "):
    total = sum(counter.values())
    for k, v in counter.most_common():
        pct = f"{100*v/total:4.1f}%" if total else "  -  "
        print(f"{indent}{v:4d}  {pct}  {k}")


def obj_class_key(o):
    """Class label for grouping: category, plus class_specific when present."""
    cat = o.get("category", "?")
    cs = o.get("class_specific")
    return f"{cat}" if not cs else f"{cat}:{cs}"


def main():
    recs = load_jsonl(OUT_MAIN)
    fails = load_jsonl(OUT_FAIL)
    warns = load_jsonl(OUT_WARN)

    exts = [r["extraction"] for r in recs]
    all_objs = [(r["image_id"], o) for r in recs for o in r["extraction"].get("objects", [])]

    models = sorted({r.get("extraction_model") for r in recs})
    h(f"PILOT REPORT  —  {len(recs)} extracted OK, {len(fails)} failed  |  model(s): {models}")
    print(f"total object instances: {len(all_objs)}   "
          f"avg objects/image: {len(all_objs)/len(recs):.1f}" if recs else "no records")
    if not recs:
        print("\nNo successful extractions yet. Run run_extraction_pilot.py first.")
        if fails:
            print(f"{len(fails)} failures logged in {OUT_FAIL.name}:")
            for f in fails:
                print(f"  {f.get('image_id')}: {f.get('reason')}")
        return

    # ---- 1. Object frequency ------------------------------------------------
    h("1. OBJECT FREQUENCY  (category, then class_specific), desc")
    print("category:")
    counter_table(Counter(o.get("category", "?") for _, o in all_objs))
    print("\nclass_specific (non-null only):")
    cs = Counter(f"{o.get('category','?')} / {o['class_specific']}"
                 for _, o in all_objs if o.get("class_specific"))
    if cs:
        counter_table(cs)
    else:
        print("  (no class_specific IDs emitted)")
    n_cs = sum(1 for _, o in all_objs if o.get("class_specific"))
    print(f"\nclass_specific achieved: {n_cs}/{len(all_objs)} objects "
          f"({100*n_cs/max(1,len(all_objs)):.0f}%)")

    # ---- 2. KG-relevant distribution ---------------------------------------
    h("2. KG-RELEVANT: submergence_state=partially_submerged AND usable_as_reference=true")
    kg = [(i, o) for (i, o) in all_objs
          if o.get("submergence_state") == "partially_submerged"
          and o.get("usable_as_reference") is True]
    print(f"{len(kg)} qualifying object instances "
          f"({100*len(kg)/max(1,len(all_objs)):.0f}% of all objects)\n")
    print("category:")
    counter_table(Counter(o.get("category", "?") for _, o in kg))
    print("\nclass_specific (non-null only):")
    kgcs = Counter(f"{o.get('category','?')} / {o['class_specific']}"
                   for _, o in kg if o.get("class_specific"))
    counter_table(kgcs) if kgcs else print("  (none)")

    # ---- 3. Waterline landmarks (VERBATIM) ---------------------------------
    h("3. waterline_landmark strings — VERBATIM, grouped by class, with counts")
    by_class = defaultdict(Counter)
    for _, o in all_objs:
        wl = o.get("waterline_landmark")
        if wl is not None and str(wl).strip() != "":
            by_class[obj_class_key(o)][wl] += 1
    if not by_class:
        print("  (no waterline_landmark strings emitted)")
    for cls in sorted(by_class):
        print(f"\n[{cls}]")
        for s, c in by_class[cls].most_common():
            print(f"  {c:3d}  | {s!r}")

    # ---- 4. datum_flag distribution ----------------------------------------
    h("4. datum_flag distribution")
    counter_table(Counter(o.get("datum_flag", "?") for _, o in all_objs))

    # ---- 5. grounding_state + floating_evidence ----------------------------
    h("5. grounding_state distribution + floating_evidence cues")
    print("grounding_state:")
    counter_table(Counter(o.get("grounding_state", "?") for _, o in all_objs))
    print("\nfloating_evidence cues observed (non-null):")
    fe = Counter(o["floating_evidence"] for _, o in all_objs if o.get("floating_evidence"))
    counter_table(fe) if fe else print("  (none observed)")

    # ---- 6. scene ----------------------------------------------------------
    h("6. SCENE: band guess / scene_type / quality / night")
    print("ordinal_band_guess:")
    counter_table(Counter(e.get("scene", {}).get("ordinal_band_guess", "?") for e in exts))
    print("\nscene_type:")
    counter_table(Counter(e.get("scene", {}).get("scene_type", "?") for e in exts))
    print("\nimage_quality:")
    counter_table(Counter(e.get("scene", {}).get("image_quality", "?") for e in exts))
    print("\nquality_issues (flattened):")
    qi = Counter(v for e in exts for v in e.get("scene", {}).get("quality_issues", []) or [])
    counter_table(qi) if qi else print("  (none)")
    print("\nweather:")
    wc = Counter(e.get("scene", {}).get("weather", "?") for e in exts)
    counter_table(wc)
    print(f"\nNIGHT images (weather=='night'): {wc.get('night', 0)}")
    print("\nviewpoint:")
    counter_table(Counter(e.get("scene", {}).get("viewpoint", "?") for e in exts))
    print("\nwater_state / water_appearance / wetline_type:")
    counter_table(Counter(e.get("scene", {}).get("water_state", "?") for e in exts), indent="  [state] ")
    counter_table(Counter(e.get("scene", {}).get("water_appearance", "?") for e in exts), indent="  [appear] ")
    counter_table(Counter(e.get("scene", {}).get("wetline_type", "?") for e in exts), indent="  [wetline] ")

    # ---- 7. usable_for_depth -----------------------------------------------
    h("7. usable_for_depth split + unusable reasons")
    counter_table(Counter(str(e.get("usable_for_depth")) for e in exts))
    reasons = Counter(e.get("unusable_reason") for e in exts
                      if e.get("usable_for_depth") is False and e.get("unusable_reason"))
    print("\ntop unusable_reason (verbatim):")
    counter_table(reasons) if reasons else print("  (none / null)")

    # ---- 8. class_confidence -----------------------------------------------
    h("8. class_confidence distribution + specificity achievability")
    counter_table(Counter(o.get("class_confidence", "?") for _, o in all_objs))
    print("\nclass_specific achieved, by category:")
    per_cat = defaultdict(lambda: [0, 0])   # cat -> [with_specific, total]
    for _, o in all_objs:
        cat = o.get("category", "?")
        per_cat[cat][1] += 1
        if o.get("class_specific"):
            per_cat[cat][0] += 1
    for cat, (w, t) in sorted(per_cat.items(), key=lambda kv: -kv[1][1]):
        print(f"  {cat:16s} {w:3d}/{t:<3d}  ({100*w/max(1,t):3.0f}% specific)")

    # ---- 9. odd / hedging responses ----------------------------------------
    h("9. Responses that guess/hedge oddly (rule-based flags)")
    warn_by_id = {w["image_id"]: w["warnings"] for w in warns}
    flags = defaultdict(list)
    for r in recs:
        iid, e = r["image_id"], r["extraction"]
        objs = e.get("objects", [])
        if e.get("is_flood_scene") and not objs:
            flags[iid].append("flood scene but 0 objects listed")
        if e.get("flood_confidence") == "low" and e.get("usable_for_depth") is True:
            flags[iid].append("flood_confidence=low yet usable_for_depth=true")
        if not e.get("scene", {}).get("band_guess_basis"):
            flags[iid].append("empty band_guess_basis")
        for k, o in enumerate(objs):
            cs, cc = o.get("class_specific"), o.get("class_confidence")
            if cs and cc == "low":
                flags[iid].append(f"obj[{k}] {o.get('category')}: class_specific set but confidence=low (rule 1)")
            if o.get("grounding_state") not in (None, "grounded") and o.get("usable_as_reference") is True:
                flags[iid].append(f"obj[{k}] {o.get('category')}: grounding={o.get('grounding_state')} but usable_as_reference=true (rule 6)")
            if o.get("waterline_landmark") and o.get("submergence_state") in ("dry", "fully_submerged"):
                flags[iid].append(f"obj[{k}] {o.get('category')}: waterline_landmark set but submergence={o.get('submergence_state')}")
            if o.get("floating_evidence") and o.get("grounding_state") == "grounded" and not str(o.get("floating_evidence")).startswith("pinned"):
                flags[iid].append(f"obj[{k}] {o.get('category')}: grounded but floating_evidence not 'pinned:' ({o.get('floating_evidence')})")
    if not flags and not warn_by_id:
        print("  none flagged.")
    for iid in sorted(set(flags) | set(warn_by_id)):
        print(f"\n  {iid}:")
        for f in flags.get(iid, []):
            print(f"      - {f}")
        for w in warn_by_id.get(iid, []):
            print(f"      - schema-warn: {w}")

    # ---- failures ----------------------------------------------------------
    if fails:
        h("FAILURES (logged, not retried)")
        for f in fails:
            print(f"  {f.get('image_id')}: {f.get('reason')}  {f.get('detail','')}"[:110])


if __name__ == "__main__":
    main()
