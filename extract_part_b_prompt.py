"""
Slice the Part B SYSTEM prompt out of docs/flood_object_db_prompt.md.txt VERBATIM.

We take the text strictly between the line 'SYSTEM:' (in Part B) and the line
'USER (per image):'. No paraphrasing, no reformatting -- the extraction runner
loads this file byte-for-byte as the system prompt so the pilot uses the exact
instrument specified in the doc.
"""
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "flood_object_db_prompt.md.txt"
OUT = Path(__file__).resolve().parent / "part_b_system_prompt.txt"


def main():
    text = DOC.read_text(encoding="utf-8")

    # Anchor on the Part B header so we never accidentally grab a 'SYSTEM:'
    # that might appear elsewhere.
    partb = text.index("PART B")
    sys_start = text.index("SYSTEM:", partb) + len("SYSTEM:")
    user_start = text.index("USER (per image):", sys_start)

    system_prompt = text[sys_start:user_start].strip("\n")

    OUT.write_text(system_prompt, encoding="utf-8")

    print(f"Wrote {OUT}")
    print(f"chars={len(system_prompt)}  lines={system_prompt.count(chr(10)) + 1}")
    print("----- FIRST 3 LINES -----")
    print("\n".join(system_prompt.splitlines()[:3]))
    print("----- LAST 3 LINES -----")
    print("\n".join(system_prompt.splitlines()[-3:]))
    # sanity: the JSON skeleton and key honesty rules must be present
    for needle in ('"is_flood_scene"', "waterline_landmark", "datum_flag",
                   "GROUNDING CHECK", "Output strict JSON only"):
        assert needle in system_prompt, f"MISSING: {needle}"
    print("sanity: all required anchors present OK")


if __name__ == "__main__":
    main()
