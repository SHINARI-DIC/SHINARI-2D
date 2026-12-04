"""Classify persisted setting changes separately from reproducible caches.

The original fingerprint remains the exact save snapshot.  Only comparison for
the close warning ignores transient presentation choices and cache availability;
neither project serialization nor result-generation ownership is changed.
"""

from __future__ import annotations

import json


_PRESENTATION_KEYS = frozenset({
    "draw_style", "overlay_interpolation", "overlay_follow_deformation",
    "overlay_colormap", "overlay_field", "subset_pins", "subset_active_pin",
    "display_view",
})
_CACHE_KEYS = frozenset({
    "tfilter_count", "temporal_integration_count", "has_reference_frame",
})


def project_setting_changes(saved: str | None, current: str | None) -> set[str]:
    """Return user-relevant categories; unknown comparisons remain protected."""
    if saved is None or current is None:
        return {"unknown"}
    if saved == current:
        return set()
    try:
        before, after = json.loads(saved), json.loads(current)
        if not isinstance(before, dict) or not isinstance(after, dict):
            return {"unknown"}
        old_preset, new_preset = before.get("preset"), after.get("preset")
        if not isinstance(old_preset, dict) or not isinstance(new_preset, dict):
            return {"unknown"}
    except (TypeError, ValueError):
        return {"unknown"}

    categories: set[str] = set()
    for key in (before.keys() | after.keys()) - _CACHE_KEYS - {"preset"}:
        if before.get(key) != after.get(key):
            categories.add("source" if key in {"source_path", "source_mode"}
                           else "settings")
    for key in (old_preset.keys() | new_preset.keys()) - _PRESENTATION_KEYS:
        if old_preset.get(key) == new_preset.get(key):
            continue
        if key == "fps":
            categories.add("fps")
        elif key == "scale_mm_per_px":
            categories.add("scale")
        elif key == "source_file_order":
            categories.add("source")
        elif key.startswith("correction_"):
            categories.add("correction")
        elif key.startswith("tf_"):
            categories.add("temporal_filter")
        elif key == "confidence_temporal_integration":
            categories.add("temporal_integration")
        elif key.startswith("incompressibility_") or key in {
            "strain_measure", "post_analysis_strain_params",
        }:
            categories.add("strain")
        else:
            categories.add("settings")
    return categories
