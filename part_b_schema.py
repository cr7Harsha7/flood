"""
Part B schema constants + a structural validator, shared by the runner and the
report. Hard errors mean the record can't be aggregated (not JSON / missing
core structure) -> goes to failures. Soft warnings mean the record is usable
but deviates from the enum spec -> kept, surfaced in the report.
"""

SCENE_ENUMS = {
    "scene_type": {"residential_street", "arterial_road", "underpass", "market",
                   "open_area", "waterbody_overflow", "indoor", "other"},
    "water_state": {"still", "flowing_slow", "flowing_fast", "unclear"},
    "water_appearance": {"clear", "turbid_brown", "sewage_dark", "unclear"},
    "weather": {"raining", "overcast", "sunny", "night", "unclear"},
    "viewpoint": {"ground_level", "elevated_window", "vehicle_dashcam",
                  "aerial_drone", "cctv"},
    "image_quality": {"good", "usable", "poor"},
    "wetline_type": {"current_water", "mud_mark_above_water", "wicking_on_fabric",
                     "wet_road_no_standing_water", "unclear"},
    "ordinal_band_guess": {"B0", "B1", "B2", "B3", "B4", "unclear"},
}
QUALITY_ISSUES = {"blur", "rain_streaks", "low_light", "compression",
                  "watermark", "screenshot_ui", "heavy_crop"}
FLOOD_CONF = {"high", "medium", "low"}

OBJ_ENUMS = {
    "category": {"two_wheeler", "three_wheeler", "car", "bus_truck", "human",
                 "infrastructure", "informal_object", "animal"},
    "class_confidence": {"high", "medium", "low"},
    "submergence_state": {"dry", "partially_submerged", "fully_submerged", "not_in_water"},
    "grounding_state": {"grounded", "floating", "fallen_over", "drifting_displaced", "unclear"},
    "landmark_visibility": {"clear", "partially_occluded", "inferred"},
    "datum_flag": {"on_road", "on_footpath", "on_plinth", "on_vehicle", "unclear"},
    "age_band": {"child", "teen", "adult", "unclear"},
    "posture": {"standing", "walking", "crouching", "sitting", "on_vehicle", "unclear"},
    "distance_band": {"near", "mid", "far"},
}

TOP_REQUIRED = ["is_flood_scene", "flood_confidence", "scene", "objects",
                "usable_for_depth", "unusable_reason", "geolocation_clues"]


def validate(rec):
    """Return (hard_errors, soft_warnings)."""
    hard, soft = [], []
    if not isinstance(rec, dict):
        return ["top-level is not a JSON object"], soft

    for k in ("is_flood_scene", "scene", "objects", "usable_for_depth"):
        if k not in rec:
            hard.append(f"missing core key: {k}")
    if not isinstance(rec.get("scene"), dict):
        hard.append("scene is not an object")
    if not isinstance(rec.get("objects"), list):
        hard.append("objects is not a list")
    if hard:
        return hard, soft

    # soft: top-level completeness / types
    for k in TOP_REQUIRED:
        if k not in rec:
            soft.append(f"missing key: {k}")
    if not isinstance(rec.get("is_flood_scene"), bool):
        soft.append("is_flood_scene not bool")
    if not isinstance(rec.get("usable_for_depth"), bool):
        soft.append("usable_for_depth not bool")
    if rec.get("flood_confidence") not in FLOOD_CONF:
        soft.append(f"flood_confidence bad: {rec.get('flood_confidence')!r}")
    if not isinstance(rec.get("geolocation_clues", []), list):
        soft.append("geolocation_clues not a list")

    scene = rec["scene"]
    for field, allowed in SCENE_ENUMS.items():
        if field in scene and scene[field] not in allowed:
            soft.append(f"scene.{field} bad: {scene[field]!r}")
        if field not in scene:
            soft.append(f"scene missing: {field}")
    qi = scene.get("quality_issues", [])
    if isinstance(qi, list):
        for v in qi:
            if v not in QUALITY_ISSUES:
                soft.append(f"scene.quality_issues bad value: {v!r}")
    else:
        soft.append("scene.quality_issues not a list")

    for i, obj in enumerate(rec["objects"]):
        if not isinstance(obj, dict):
            soft.append(f"objects[{i}] not an object")
            continue
        for field, allowed in OBJ_ENUMS.items():
            if field in obj and obj[field] not in allowed:
                soft.append(f"objects[{i}].{field} bad: {obj[field]!r}")
        for req in ("category", "submergence_state", "grounding_state",
                    "datum_flag", "usable_as_reference"):
            if req not in obj:
                soft.append(f"objects[{i}] missing: {req}")
    return hard, soft
