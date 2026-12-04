"""Close-warning comparison preserves explicit edits and ignores cache churn."""

import json

import pytest

from src.gui.project_changes import project_setting_changes


def fingerprint(preset=None, **metadata):
    return json.dumps({"preset": preset or {}, **metadata})


@pytest.mark.parametrize("key,value,category", [
    ("fps", 1000, "fps"),
    ("scale_mm_per_px", 0.25, "scale"),
    ("source_file_order", "lexicographic", "source"),
    ("correction_threshold", 2.5, "correction"),
    ("strain_measure", "green_lagrange", "strain"),
    ("post_analysis_strain_params", {"strain_window": 7}, "strain"),
    ("tf_ma_window", 9, "temporal_filter"),
    ("confidence_temporal_integration", {"parameters": {"enabled": True}},
     "temporal_integration"),
    ("future_setting", True, "settings"),
])
def test_explicit_setting_edits_are_classified(key, value, category):
    assert project_setting_changes(fingerprint(), fingerprint({key: value})) == {
        category}


def test_cache_rebuild_and_presentation_do_not_erase_explicit_edits():
    before = fingerprint({"fps": 1000}, tfilter_count=None,
                         temporal_integration_count=None, has_reference_frame=False)
    after = fingerprint({"fps": 500, "overlay_field": "eyy",
                         "overlay_colormap": "viridis", "draw_style": "cells",
                         "subset_pins": [[0, 0], [1, 2]], "subset_active_pin": 1,
                         "display_view": {"frame": 6}},
                        tfilter_count=3000, temporal_integration_count=3000,
                        has_reference_frame=True)
    assert project_setting_changes(before, after) == {"fps"}


def test_relinked_source_is_reported_even_with_identical_results_and_settings():
    assert project_setting_changes(
        fingerprint(source_path="old"), fingerprint(source_path="new"),
    ) == {"source"}


@pytest.mark.parametrize("bad", [None, "invalid", "[]", '{"preset": null}'])
def test_unreadable_baseline_never_silently_means_saved(bad):
    assert project_setting_changes(bad, fingerprint()) == {"unknown"}


def test_returning_to_saved_values_is_clean():
    snapshot = fingerprint({"correction_threshold": 2.0, "fps": 1000})
    assert project_setting_changes(snapshot, snapshot) == set()
