"""Checks that decide whether a re-selected input is the source of restored results."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core import source_relink
from src.core.io_handler import ImageLoader
from src.core.reference_builder import ReferenceFrameConfig, build_reference_from_config
from src.core.source_relink import (
    MATCH,
    MISMATCH,
    UNVERIFIED,
    expectation_from_state,
    open_relink_loader,
    reference_config_from_preset,
    relink_mismatch_message,
    relink_unverified_question,
    verify_relinked_source,
)

SHAPE = (40, 56)
NATIVE_RECORD = {
    "schema": "shinari/intensity-conversion/2",
    "analysis_input_mode": "native",
    "source_dtype": "float32",
}


def _frames(count: int, seed: int, dtype=np.float32, shape=SHAPE):
    rng = np.random.default_rng(seed)
    if dtype == np.uint16:
        return [rng.integers(0, 4096, shape, dtype=np.uint16) for _ in range(count)]
    if dtype == np.uint8:
        return [rng.integers(0, 256, shape, dtype=np.uint8) for _ in range(count)]
    return [rng.uniform(100.0, 4000.0, shape).astype(dtype) for _ in range(count)]


def _write_folder(folder: Path, frames, *, start_index: int = 0) -> Path:
    folder.mkdir(parents=True)
    for offset, frame in enumerate(frames):
        assert cv2.imwrite(str(folder / f"img_{start_index + offset:04d}.tif"), frame)
    return folder


def _expectation(folder: Path, preset=None, *, results: int, first_rel: int = 1,
                 reference: str = "native", config=None):
    """Describe results analysed from ``folder`` with the product's readers."""
    preset = dict(preset if preset is not None else {"input_intensity_conversion": NATIVE_RECORD})
    loader = ImageLoader(str(folder))
    try:
        if config is not None and config.enabled:
            native = build_reference_from_config(loader, config, input_mode="native")
        elif reference == "native":
            native = loader.get_analysis_frame(0, mode="native")
        else:
            native = loader.first_frame()
        display = (loader.display_image(native, mode="native")
                   if reference == "native" else None)
    finally:
        loader.close()
    return expectation_from_state(
        preset=preset, source_path=str(folder), source_mode="folder",
        folder_order="natural", result_count=results,
        results_first_rel_idx=first_rel,
        analysis_reference=np.array(native, copy=True),
        analysis_reference_display=None if display is None else np.array(display, copy=True),
    )


def _verify(path: Path, exp):
    loader = open_relink_loader(path, exp)
    try:
        return verify_relinked_source(loader, exp)
    finally:
        loader.close()


def test_moved_float32_folder_matches(tmp_path):
    original = _write_folder(tmp_path / "processed", _frames(6, 1))
    exp = _expectation(original, results=5)
    moved = tmp_path / "elsewhere" / "processed_renamed"
    moved.parent.mkdir()
    shutil.move(str(original), str(moved))

    check = _verify(moved, exp)

    assert check.status == MATCH, check
    assert check.accepted
    assert check.detail["extra_frames"] == 0


def test_more_frames_than_needed_match_and_report_the_extra(tmp_path):
    frames = _frames(8, 2)
    original = _write_folder(tmp_path / "a", frames[:6])
    exp = _expectation(original, results=5)
    longer = _write_folder(tmp_path / "b", frames)

    check = _verify(longer, exp)

    assert check.status == MATCH
    assert check.detail["extra_frames"] == 2


def test_averaged_reference_is_rebuilt_from_the_selection(tmp_path):
    original = _write_folder(tmp_path / "a", _frames(6, 3))
    preset = {
        "input_intensity_conversion": NATIVE_RECORD,
        "ref_custom_enabled": True, "ref_source_mode": "same",
        "ref_start": 0, "ref_end": 3, "ref_step": 1,
    }
    config = reference_config_from_preset(preset)
    exp = _expectation(original, preset, results=6, first_rel=0, config=config)
    moved = tmp_path / "b"
    shutil.move(str(original), str(moved))

    assert _verify(moved, exp).status == MATCH


def test_old_project_with_only_the_display_reference_matches(tmp_path):
    original = _write_folder(tmp_path / "a", _frames(4, 4))
    # Saved before original-value analysis: no conversion record, 8-bit reference.
    exp = _expectation(original, {}, results=3, reference="display")
    assert exp.analysis_input_mode == "legacy_uint8"
    assert exp.reference.dtype == np.uint8
    moved = tmp_path / "b"
    shutil.move(str(original), str(moved))

    assert _verify(moved, exp).status == MATCH


def test_missing_first_frame_is_a_count_mismatch(tmp_path):
    frames = _frames(6, 5)
    original = _write_folder(tmp_path / "a", frames)
    exp = _expectation(original, results=5)
    shorter = _write_folder(tmp_path / "b", frames[1:], start_index=1)

    check = _verify(shorter, exp)

    assert (check.status, check.reason) == (MISMATCH, "count")
    message = relink_mismatch_message(check, exp)
    assert "5" in message and "6" in message
    assert len(message.splitlines()) == 2


def test_one_frame_shift_with_the_same_count_is_a_content_mismatch(tmp_path):
    frames = _frames(7, 6)
    original = _write_folder(tmp_path / "a", frames[:6])
    exp = _expectation(original, results=5)
    shifted = _write_folder(tmp_path / "b", frames[1:7])

    check = _verify(shifted, exp)

    assert (check.status, check.reason) == (MISMATCH, "content")
    assert len(relink_mismatch_message(check, exp).splitlines()) == 2


def test_uniformly_rescaled_folder_is_a_content_mismatch(tmp_path):
    # a * I + b gives the same 8-bit display copy (its range follows the
    # image), so the display fallback must not accept it.
    frames = _frames(6, 6)
    original = _write_folder(tmp_path / "a", frames)
    exp = _expectation(original, results=5)
    rescaled = _write_folder(tmp_path / "b", [np.float32(1.5) * f + np.float32(3) for f in frames])

    check = _verify(rescaled, exp)

    assert (check.status, check.reason) == (MISMATCH, "content")


def test_changed_name_order_is_a_content_mismatch(tmp_path):
    frames = _frames(6, 7)
    original = _write_folder(tmp_path / "a", frames)
    exp = _expectation(original, results=5)
    reordered = tmp_path / "b"
    reordered.mkdir()
    # Same files, but the first name in numeric order now holds the last frame.
    for index, frame in enumerate(frames):
        assert cv2.imwrite(str(reordered / f"img_{(5 - index):04d}.tif"), frame)

    check = _verify(reordered, exp)

    assert (check.status, check.reason) == (MISMATCH, "content")


def test_different_image_size_is_rejected(tmp_path):
    original = _write_folder(tmp_path / "a", _frames(6, 8))
    exp = _expectation(original, results=5)
    other = _write_folder(tmp_path / "b", _frames(6, 8, shape=(40, 60)))

    check = _verify(other, exp)

    assert (check.status, check.reason) == (MISMATCH, "size")
    message = relink_mismatch_message(check, exp)
    assert "60×40" in message and "56×40" in message


def test_raw_uint16_folder_with_the_same_names_is_a_type_mismatch(tmp_path):
    original = _write_folder(tmp_path / "processed", _frames(6, 9))
    exp = _expectation(original, results=5)
    raw = _write_folder(tmp_path / "raw", _frames(6, 9, dtype=np.uint16))

    check = _verify(raw, exp)

    assert (check.status, check.reason) == (MISMATCH, "dtype")
    message = relink_mismatch_message(check, exp)
    assert "uint16" in message and "float32" in message


def test_a_file_cannot_replace_a_folder(tmp_path):
    original = _write_folder(tmp_path / "a", _frames(6, 10))
    exp = _expectation(original, results=5)
    stack = tmp_path / "stack.tif"
    assert cv2.imwritemulti(str(stack), _frames(6, 10))

    check = _verify(stack, exp)

    assert (check.status, check.reason) == (MISMATCH, "mode")
    assert exp.source_kind == "folder"
    assert "フォルダ" in relink_mismatch_message(check, exp)


@pytest.mark.parametrize("preset, reason", [
    ({"imaging": {"enabled": True}}, "preprocessed"),
    ({"preprocess_static_layer": True}, "preprocessed"),
    ({"ref_custom_enabled": True, "ref_source_mode": "folder",
      "ref_source_path": "C:/elsewhere/ref", "ref_start": 0, "ref_end": 2}, "separate_reference"),
])
def test_content_that_cannot_be_rebuilt_is_left_to_the_user(tmp_path, preset, reason):
    original = _write_folder(tmp_path / "a", _frames(6, 11))
    exp = _expectation(original, {"input_intensity_conversion": NATIVE_RECORD, **preset},
                       results=5)
    moved = tmp_path / "b"
    shutil.move(str(original), str(moved))

    check = _verify(moved, exp)

    assert (check.status, check.reason) == (UNVERIFIED, reason)
    question = relink_unverified_question(check)
    assert len(question.splitlines()) == 2 and question.endswith("？")


def test_unverified_inputs_still_need_the_count_size_and_type(tmp_path):
    original = _write_folder(tmp_path / "a", _frames(6, 12))
    exp = _expectation(original, {"input_intensity_conversion": NATIVE_RECORD,
                                  "imaging": {"enabled": True}}, results=5)
    raw = _write_folder(tmp_path / "raw", _frames(6, 12, dtype=np.uint16))

    assert _verify(raw, exp).reason == "dtype"


def test_missing_reference_and_long_average_are_unverified(tmp_path, monkeypatch):
    original = _write_folder(tmp_path / "a", _frames(6, 13))
    exp = _expectation(original, results=5)
    no_reference = expectation_from_state(
        preset={"input_intensity_conversion": NATIVE_RECORD},
        source_path=str(original), source_mode="folder", folder_order="natural",
        result_count=5, results_first_rel_idx=1,
        analysis_reference=None, analysis_reference_display=None,
    )
    assert _verify(original, no_reference).reason == "no_reference"

    preset = {"input_intensity_conversion": NATIVE_RECORD, "ref_custom_enabled": True,
              "ref_source_mode": "same", "ref_start": 0, "ref_end": -1, "ref_step": 1}
    exp = _expectation(original, preset, results=6, first_rel=0,
                       config=reference_config_from_preset(preset))
    assert _verify(original, exp).status == MATCH
    monkeypatch.setattr(source_relink, "MAX_REFERENCE_REBUILD_FRAMES", 5)
    assert _verify(original, exp).reason == "long_reference"


def test_nonfinite_pixels_match_by_their_replaced_values_or_display_copy(tmp_path):
    frames = _frames(6, 14)
    frames[0][3, 4] = np.nan
    frames[0][5, 6] = np.inf
    original = _write_folder(tmp_path / "a", frames)
    exp = _expectation(original, results=5)
    assert np.isfinite(exp.reference).all()
    assert _verify(original, exp).status == MATCH

    # A reference whose NaN was replaced differently still has the same
    # 8-bit display copy, so the input is accepted by that exact copy.
    reference = np.array(exp.reference, copy=True)
    reference[3, 4] += 1.0
    older = expectation_from_state(
        preset={"input_intensity_conversion": NATIVE_RECORD},
        source_path=str(original), source_mode="folder", folder_order="natural",
        result_count=5, results_first_rel_idx=1,
        analysis_reference=reference,
        analysis_reference_display=exp.reference_display,
    )
    assert _verify(original, older).status == MATCH


def test_saved_frame_range_and_order_are_used(tmp_path):
    frames = _frames(10, 15)
    original = _write_folder(tmp_path / "a", frames)
    preset = {"input_intensity_conversion": NATIVE_RECORD,
              "frame_start": 2, "frame_end": 8, "frame_step": 2}
    loader = ImageLoader(str(original), start=2, end=8, step=2)
    native = loader.get_analysis_frame(0, mode="native")
    display = loader.display_image(native, mode="native")
    loader.close()
    exp = expectation_from_state(
        preset=preset, source_path=str(original), source_mode="", folder_order="natural",
        result_count=2, results_first_rel_idx=1,
        analysis_reference=native, analysis_reference_display=display,
    )
    assert (exp.frame_start, exp.frame_end, exp.frame_step) == (2, 8, 2)
    assert exp.needed_frames == 3
    assert exp.source_mode == "folder"   # inferred from the recorded path
    moved = tmp_path / "b"
    shutil.move(str(original), str(moved))

    relinked = open_relink_loader(moved, exp)
    try:
        assert (relinked.start, relinked.end, relinked.step) == (2, 8, 2)
        assert verify_relinked_source(relinked, exp).status == MATCH
    finally:
        relinked.close()


def test_reference_settings_follow_the_gui_restore_rules():
    assert not reference_config_from_preset({}).enabled
    assert not reference_config_from_preset({"ref_custom_enabled": False}).enabled
    same = reference_config_from_preset({
        "ref_custom_enabled": True, "ref_source_mode": "same",
        "ref_source_path": "C:/unused", "ref_start": 4, "ref_end": -1, "ref_step": 2,
    })
    assert (same.source_path, same.ref_start, same.ref_end, same.ref_step) == (None, 4, None, 2)
    legacy = reference_config_from_preset({
        "ref_avg_enabled": True, "ref_avg_n_frames": 5, "ref_avg_start_offset": 1,
        "frame_start": 10, "frame_step": 2,
    })
    assert legacy == ReferenceFrameConfig(
        enabled=True, use_range=True, ref_start=12, ref_end=22, ref_step=2)


def test_every_mismatch_message_has_two_lines():
    exp = expectation_from_state(
        preset={}, source_path="C:/data/rec.avi", source_mode="video",
        folder_order="natural", result_count=1, results_first_rel_idx=1,
        analysis_reference=None, analysis_reference_display=None,
    )
    assert exp.source_kind == "file"
    details = {
        "count": {"frames": 1, "needed": 2},
        "size": {"shape": (1, 2), "expected_shape": (3, 4)},
        "dtype": {"dtype": "uint16", "expected_dtype": "float32"},
    }
    for reason in ("mode", "count", "size", "dtype", "content", "unreadable"):
        check = source_relink.RelinkCheck(MISMATCH, reason, details.get(reason, {}))
        assert len(relink_mismatch_message(check, exp).splitlines()) == 2, reason
    assert "動画" in relink_mismatch_message(
        source_relink.RelinkCheck(MISMATCH, "mode"), exp)


def test_first_conversion_record_requires_a_high_bit_input(tmp_path):
    original = _write_folder(tmp_path / "a", _frames(4, 16))
    record = {"schema": "shinari/intensity-conversion/1",
              "lower_intensity": 0.0, "upper_intensity": 1.0}
    exp = _expectation(original, {"input_intensity_conversion": record},
                       results=3, reference="display")
    assert exp.high_bit_source and exp.source_dtype is None
    assert _verify(original, exp).status == MATCH
    eight_bit = _write_folder(tmp_path / "b", _frames(4, 16, dtype=np.uint8))

    assert _verify(eight_bit, exp).reason == "dtype"
