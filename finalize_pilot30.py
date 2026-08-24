"""
Finalize the 30-image pilot by VISUAL selection from the contact sheets.
Keyed on the stable tile index (idx) shown on each contact-sheet tile; resolved
to image_id/source_file via contact_index.csv. Each pick carries the human
rationale (scene / depth / lighting / quality / viewpoint / notable objects) so
the 'spanning' intent is auditable. This intentionally overrides the earlier
metadata-only selection, because metadata is absent for ~88% of the corpus.
"""
import csv
from pathlib import Path

HERE   = Path(__file__).resolve().parent
IDXMAP = Path(r"C:\Users\arjun\AppData\Local\Temp\claude\E--Flood-data\c1d15382-24e5-4c3b-be38-e1b8bc2633a2\scratchpad\contact_index.csv")
OUT    = HERE / "pilot30_selection.csv"

# idx -> (sel_scene, sel_depth, sel_lighting, sel_quality, sel_viewpoint, note)
PICKS = {
    23:  ("underpass",   "deep",       "day",     "good",     "ground",   "underpass mouth, red/white poles, deep brown water"),
    60:  ("underpass",   "deep",       "lowlight","good",     "ground",   "dark tunnel, lone scooter"),
    100: ("underpass",   "mid_deep",   "day",     "good",     "ground",   "underpass, red car + scooters"),
    11:  ("arterial",    "mid",        "day",     "good",     "ground",   "open road, signboard (curated B3)"),
    6:   ("arterial",    "mid",        "day",     "good",     "ground",   "traffic in brown water"),
    37:  ("arterial",    "deep",       "day",     "good",     "ground",   "truck+bus+auto jam, possible animal"),
    30:  ("arterial",    "mid",        "day",     "good",     "dashcam",  "dashcam wake/spray (curated B3)"),
    71:  ("arterial",    "mid",        "day",     "good",     "dashcam",  "bonnet POV over flooded road"),
    1:   ("open_parking","mid",        "day",     "good",     "aerial",   "oblique aerial, cars in flooded lot"),
    222: ("arterial",    "mid",        "day",     "good",     "elevated", "elevated ORR long stretch, buses/cars"),
    16:  ("residential", "mid",        "day",     "good",     "ground",   "leafy lane, two-wheelers"),
    63:  ("residential", "mid",        "day",     "good",     "ground",   "narrow lane, people + two-wheelers"),
    99:  ("residential", "mid",        "day",     "good",     "ground",   "person wading past apartments"),
    91:  ("market",      "mid",        "day",     "good",     "ground",   "shopfronts, potted plants (informal objs), scooters"),
    53:  ("market",      "mid",        "day",     "good",     "ground",   "cart pushed through water, shops"),
    86:  ("waterbody",   "shallow_mid","sunny",   "good",     "ground",   "lake overflow, blue sky, cars on causeway"),
    238: ("waterbody",   "unclear",    "day",     "good",     "ground",   "green canal/drain overflow"),
    54:  ("waterbody",   "unclear",    "day",     "good",     "ground",   "storm drain gushing"),
    40:  ("residential", "very_deep",  "day",     "good",     "ground",   "car submerged to roof"),
    67:  ("arterial",    "very_deep",  "day",     "good",     "ground",   "submerged red car + rescue boat"),
    304: ("residential", "very_deep",  "day",     "good",     "ground",   "submerged red car + rescuers wading"),
    155: ("open_parking","deep",       "day",     "good",     "aerial",   "aerial car park, dozens of cars in water"),
    232: ("residential", "very_deep",  "day",     "good",     "ground",   "half-submerged car + boat"),
    35:  ("arterial",    "deep",       "day",     "good",     "ground",   "green tractor trolley rescue"),
    82:  ("arterial",    "mid",        "day",     "poor",     "screenshot","low-res TV news still, chyron overlay"),
    21:  ("open_area",   "unclear",    "day",     "good",     "ground",   "white FLOATING object vs wall - grounding test"),
    106: ("rescue_camp", "deep",       "night",   "lowlight", "ground",   "night rescue, lights, debris pile, crowd"),
    247: ("arterial",    "flowing",    "night",   "lowlight", "ground",   "night, spotlight on rushing water, rescue"),
    189: ("arterial",    "shallow",    "raining", "good",     "ground",   "cyclist under umbrella in rain"),
    12:  ("graphic",     "n_a",        "day",     "screenshot","graphic","newspaper BBMP infographic - is_flood_scene edge"),
}


def main():
    by_idx = {}
    with open(IDXMAP, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_idx[int(r["idx"])] = r

    missing = [i for i in PICKS if i not in by_idx]
    assert not missing, f"idx not found in index map: {missing}"
    assert len(PICKS) == 30, f"expected 30 picks, got {len(PICKS)}"

    rows = []
    for idx in PICKS:
        scene, depth, light, qual, view, note = PICKS[idx]
        m = by_idx[idx]
        rows.append({
            "idx": idx,
            "image_id": m["image_id"],
            "source_file": m["source_file"],
            "sel_scene": scene, "sel_depth": depth, "sel_lighting": light,
            "sel_quality": qual, "sel_viewpoint": view, "sel_note": note,
        })
    rows.sort(key=lambda r: r["idx"])

    cols = ["idx", "image_id", "source_file", "sel_scene", "sel_depth",
            "sel_lighting", "sel_quality", "sel_viewpoint", "sel_note"]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    print(f"Wrote {OUT}  ({len(rows)} images)\n")
    for dim in ("sel_scene", "sel_depth", "sel_lighting", "sel_quality", "sel_viewpoint"):
        print(f"{dim:13s}: {dict(Counter(r[dim] for r in rows).most_common())}")
    print("\nidx  image_id      file                 scene         depth        light     view")
    for r in rows:
        print(f"{r['idx']:<4} {r['image_id']:<13} {r['source_file']:<20} "
              f"{r['sel_scene']:<13} {r['sel_depth']:<11} {r['sel_lighting']:<8} {r['sel_viewpoint']}")


if __name__ == "__main__":
    main()
