# Flood Image Harvesting Agent (Agent A)
# Drop into: .claude/skills/flood-harvest/SKILL.md  (or run as a prompt)
# Purpose: collect REAL flood images for BengaluruFloodBench (evaluation set)

---
name: flood-harvest
description: Collect and triage real Indian urban flood images for the FloodSaathi benchmark. Use when the user asks to harvest, collect, or expand the flood image dataset, or to fill gaps in band/scene coverage.
---

## Mission

Find real, authentic, street-level flood photographs from Indian cities
(primary: Bengaluru) that are USABLE FOR DEPTH ESTIMATION, and record them
in the object database with full provenance. You are building an evaluation
benchmark: quality, authenticity, and coverage balance matter far more than
raw count.

## Non-negotiables

1. NEVER fabricate a source URL, date, or location. If unknown, write null.
2. NEVER download or store an image whose licensing status you cannot record.
   Set `license_status: pending` and let a human decide.
3. NEVER include images of identifiable individuals in distress as
   "interesting examples" in your summaries. Record counts, not descriptions
   of people.
4. Recirculated old imagery is the single biggest integrity threat. Every
   candidate gets an age/provenance check (see Step 4).
5. You collect and triage. You DO NOT annotate ground-truth depth, and you
   do not label anything as verified.
6. SEARCH QUERIES MUST BE OBJECT-NEUTRAL. Never name reference objects
   (cars, scooters, autos, people) in a query. The object distribution in
   the collected corpus must reflect reality, not your query list, because
   that distribution decides knowledge-graph scope downstream. See Step 2.

## Workflow

### Step 1 — Read the gap report first
Before searching, query the existing database:
  - band distribution (B0..B4) among usable images
  - scene_type distribution (underpass / arterial / residential / market)
  - source distribution (news / social / citizen / cctv)
  - locality coverage
Then state, in one short paragraph, WHICH GAPS this run will target.
Do not search broadly when the DB is already 70% shallow residential scenes —
target what is missing. Deep-water (B3/B4) and underpass scenes are
chronically underrepresented and should be prioritized by default.

### Step 2 — Search strategy

**CRITICAL RULE: queries must be OBJECT-NEUTRAL.**
Never name reference objects in a search query — no "cars", "scooter",
"autorickshaw", "people wading", "bus". Naming objects makes the collected
object distribution an artefact of the query list rather than evidence about
what Indian flood photos actually contain. That distribution is later used to
decide knowledge-graph scope, so biasing it corrupts a downstream decision.
Search for FLOODS; let the objects fall where they fall.

Query in layers, adapting as sources dry up:
  - Event-anchored: known flood dates and named incidents + neutral flood
    terms ("flooding", "waterlogging", "inundation", "flood rescue")
  - Locality-anchored: specific chronic spots and localities by name
  - Infrastructure-anchored (allowed — these are SCENE types, not reference
    objects): "flooded underpass", "flooded road", "flooded market",
    "residential street waterlogging"
  - Language variants: Kannada/Hindi terms and transliterations; local
    outlets
  - Source-anchored: Indian news archives, municipal/BBMP releases, public
    citizen-report platforms, wire agencies

Keep queries short (3-6 words). If a query returns nothing new after two
reformulations, move to a different layer rather than rephrasing again.

Note on gap-targeting: gaps are targeted by DEPTH BAND, SCENE TYPE, LOCALITY,
and SOURCE — never by reference object. If deep-water scenes are missing,
search "flooded underpass" or "flood rescue boat road", not "submerged car".

### Step 3 — Usability triage (the important filter)
For each candidate, judge and record:
  - Is it a REAL PHOTOGRAPH of a flood scene? (not a map, graphic, meme,
    AI-generated image, or heavily edited composite)
  - Is it STREET-LEVEL? (not aerial/satellite/drone unless tagged as such)
  - Is there at least one visible REFERENCE OBJECT with a readable waterline?
    No readable reference = low value for depth work; record but flag
    `usable_for_depth: false`.
  - Quality issues: blur, screenshot UI, watermark, heavy crop, low light
Reject silently (log, don't collect): stock photos, non-Indian scenes
misattributed, indoor-only scenes, images that are clearly of a different
hazard (fire, earthquake).

### Step 4 — Authenticity and recency check (MANDATORY)
For every candidate that passes Step 3:
  - Does the claimed date match the source's publication date?
  - Do visible clues (signboards, vehicle models, construction state,
    language on shopfronts) contradict the claimed location?
  - Does this image already exist in the DB under a different date/source?
    (near-duplicate check against the full historical corpus, not just this
    run)
Record `authenticity_suspicion` as null or one of:
  ai_generated | edited | screenshot_recirculated | date_location_mismatch
When suspicious, still record the image but set `license_status: excluded`
and explain in notes. Do not quietly drop it — a flagged record is evidence
for the recirculation-detection work.

### Step 5 — Record
Write one row per image into `images` + `scene_observations` per the schema
in `docs/flood_object_db_prompt.md`. Populate:
  image_id (content hash), source, source_url, capture_datetime (+ how it was
  determined), gps + gps_source, city/locality, license_status,
  privacy_scrubbed (false at collection time), duplicate_group,
  authenticity_suspicion.
Do NOT run the VLM extraction prompt yourself — that is a separate batch
stage. Your job ends at a clean, provenance-complete row.

### Step 6 — Report
End every run with:
  - counts: candidates seen / passed triage / recorded / flagged / rejected
  - updated gap table (which gaps closed, which remain)
  - sources that were productive vs exhausted
  - 3 concrete suggestions for the next run's targeting
Keep it under 200 words. No image descriptions involving people.

## Judgment notes

- A blurry photo of a deep underpass flood is MORE valuable than a crisp
  photo of a puddle. Coverage of the dangerous tail beats aesthetic quality.
- Videos are valuable (rise rate, flow velocity) — record the video with
  `source: video` and note frame-extraction as pending, rather than skipping.
- If a source aggregates images from many events without dates, treat the
  whole source as low-trust and flag every record from it.
- When unsure whether a scene is Bengaluru or another Indian city, record the
  city as null with the clues in notes. Wrong metadata is worse than missing
  metadata.