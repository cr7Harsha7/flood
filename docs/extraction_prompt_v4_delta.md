# Extraction prompt v4 — delta from v3
# Driven by the 29-image v3 pilot (177 objects).
#
# WHAT v3 GOT RIGHT (keep unchanged):
#   - class-conditional landmark vocabulary WORKED for vehicles and humans
#     (car: 3 strings, human: 5, two_wheeler: 3, three_wheeler: 2)
#   - zero null enums, zero generic-phrase flags
#   - datum_flag firing: on_footpath 24, on_plinth 1 (13% non-road)
#   - flow_disturbance firing: bow_wave 74/177 (42%)
#   - geography check: 28 yes / 1 unclear
#   - timing fixed by the resize: 256s -> 23s mean
#
# THREE PROBLEMS v4 FIXES:
#   P1  grounding_state="on_vehicle" appeared 7x — NOT in the v3 enum.
#       All 7 were people seated on an inflatable rescue raft. The model was
#       right that this is a distinct state; the enum was missing it.
#       FIX: add "on_floating_object" to the enum.
#   P2  infrastructure returned "base" 25/25 times. But the notes show the
#       model knew what it was seeing: bollards, pillars, barriers, plinths,
#       poles, walls, signposts, buildings, a stone wall. The single generic
#       string destroyed the deep-water reference ladder.
#       FIX: add required infra_subtype field + per-subtype landmark vocab.
#   P3  template-filling: 3 of 28 multi-object images had ALL grounding_basis
#       strings identical; several more had only 2 distinct for 6-8 objects.
#       FIX: explicit per-object independence rule.

================================================================================
REPLACE the infrastructure line in CLASS-CONDITIONAL LANDMARK VOCABULARY with:
================================================================================

- **infrastructure**: FIRST set infra_subtype, THEN name a landmark belonging
  to that subtype. "base" alone is not acceptable for any subtype except
  where nothing more specific is visible.
    * kerb        -> kerb top / kerb face midpoint / kerb base
    * median      -> median top / median kerb face / median base
    * plinth      -> plinth top / plinth step edge / plinth base
    * steps       -> Nth step edge from bottom (state N) / step nosing / base
    * wall,
      compound_wall -> Nth brick course from ground (state N) / plaster line /
                     coping top / wall base
    * pole,
      signpost    -> pole base / pole collar / mount bracket / sign bottom edge
    * bollard     -> bollard base / bollard mid-band / bollard top
    * barrier     -> barrier base / barrier mid-rail / barrier top
    * pillar      -> pillar base / pillar plinth top / pillar mid-shaft
    * building    -> threshold / doorstep / door base / window sill /
                     shutter base / plinth top
    * railing     -> railing base / lower rail / mid rail
    * drain_cover -> cover level / kerb inlet top

  Brick courses and step edges are the highest-precision references available
  (a brick course with mortar is roughly a fixed unit, and steps have a
  standard riser), so when a wall or stair is visible, count units rather than
  describing position vaguely.

  For non-infrastructure categories set infra_subtype to "not_applicable".

================================================================================
ADD to the HONESTY RULES (renumber as needed):
================================================================================

12. **Judge each object independently.** (P3) Every object gets its own
    grounding_basis describing what you see for THAT object — its own wheels,
    its own attitude, its own surroundings. Do not repeat one sentence across
    multiple objects. If two objects genuinely have the same evidence, say so
    in different words referencing each object's own position in the frame
    ("front car, wheels visible against kerb line" vs "car behind it, roofline
    aligned with the row, wheels hidden by the first car"). Identical
    grounding_basis strings across several objects means the objects were not
    actually examined.

13. **People on boats and rafts.** (P1) When a person is seated in or on a
    boat, raft, tyre tube or other floating object, set grounding_state to
    "on_floating_object", not "grounded" and not "on_vehicle". Such a person
    is NOT a depth reference: set usable_as_reference to false. The presence
    of a rescue boat is itself strong evidence of deep water — note it in
    notes.

================================================================================
ADD to the OUTPUT SCHEMA object block (between class_specific and
class_confidence):
================================================================================

      "infra_subtype": "kerb|median|plinth|steps|wall|compound_wall|pole|signpost|bollard|barrier|pillar|building|railing|drain_cover|other|not_applicable",

AND update grounding_state enum to:

      "grounding_state": "grounded|floating|on_floating_object|fallen_over|drifting_displaced|unclear",

================================================================================
COLLECTION GAP (not a prompt change — act on this separately)
================================================================================

All 29 pilot images came back B2 or B3. No B0, no B1, no B4.
The corpus currently has no shallow scenes and no deep/dangerous scenes.
Before annotation, rebalance harvesting toward:
  - deep water: rescue-boat scenes, submerged-vehicle scenes, underpasses
  - shallow: early-onset waterlogging, receding-water scenes
Search by scene and event terms only, never by object names.
