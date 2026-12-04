"""Retire sequential peak fitting while preserving stored provenance."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from src.core import dic_engine
from src.core.dic_engine import (
    DICEngine, DICParameters, OpenCVBackend, RetiredDICMethodError,
    validate_active_dic_method,
)


@pytest.mark.parametrize("subpixel", [None, "parabola", "gaussian"])
def test_historical_sequential_peak_parameters_still_round_trip(subpixel):
    values = {"update_reference": True}
    if subpixel is not None:
        values["subpixel_method"] = subpixel
    original = DICParameters(**values)
    saved = asdict(original)
    restored = DICParameters(**saved)
    assert asdict(restored) == saved
    assert restored.update_reference is True
    assert restored.adaptive_reference is False
    assert restored.subpixel_method == (subpixel or "parabola")


@pytest.mark.parametrize("factory", [DICEngine, OpenCVBackend])
@pytest.mark.parametrize("subpixel", [None, "parabola", "gaussian"])
@pytest.mark.parametrize("global_motion", [False, True])
@pytest.mark.parametrize("intensity_mode", ["legacy_8bit", "native"])
def test_retired_reference_combination_fails_before_solver_setup(
    monkeypatch, factory, subpixel, global_motion, intensity_mode,
):
    def unexpected(*args, **kwargs):
        pytest.fail("retired reference tracking must fail before solver setup")

    monkeypatch.setattr(dic_engine, "GlobalMotionTracker", unexpected)
    monkeypatch.setattr(OpenCVBackend, "_tplmatch_one", staticmethod(unexpected))
    monkeypatch.setattr(OpenCVBackend, "_reference_peak_maps", staticmethod(unexpected))
    values = {"update_reference": True, "global_motion_comp": global_motion,
              "extra": {"intensity_mode": intensity_mode}}
    if subpixel is not None:
        values["subpixel_method"] = subpixel
    params = DICParameters(**values)
    saved = asdict(params)
    with pytest.raises(RetiredDICMethodError) as caught:
        factory(params)
    assert caught.value.reason == "sequential_peak_fit"
    assert asdict(params) == saved


@pytest.mark.parametrize("method", ["parabola", "gaussian", "icgn"])
@pytest.mark.parametrize("reference", ["fixed", "adaptive", "both_flags"])
def test_fixed_and_adaptive_methods_are_not_retired(method, reference):
    params = DICParameters(subpixel_method=method,
        update_reference=reference == "both_flags",
        adaptive_reference=reference in ("adaptive", "both_flags"))
    saved = asdict(params)
    validate_active_dic_method(params)
    assert asdict(params) == saved
    if reference == "both_flags":
        assert params.adaptive_reference and not params.update_reference
        # The validator must also respect adaptive precedence on live objects.
        params.update_reference = True
        validate_active_dic_method(params)
        assert params.update_reference and params.adaptive_reference


@pytest.mark.parametrize("fallback", ["nan", "parabola"])
def test_sequential_icgn_is_not_retired(fallback):
    params = DICParameters(update_reference=True, subpixel_method="icgn",
                           icgn_fallback=fallback)
    saved = asdict(params)
    validate_active_dic_method(params)
    assert asdict(params) == saved


@pytest.mark.parametrize("subpixel", ["parabola", "gaussian", "icgn"])
def test_mudic_sequential_tracking_is_not_retired(subpixel):
    params = DICParameters(method="muDIC", update_reference=True,
                           subpixel_method=subpixel)
    validate_active_dic_method(params)
    assert params.method == "muDIC" and params.update_reference


@pytest.mark.parametrize("subpixel", ["parabola", "gaussian"])
def test_live_params_cannot_bypass_sequential_peak_retirement(subpixel, monkeypatch):
    image = np.random.default_rng(20261023).integers(0, 256, (48, 48), dtype=np.uint8)
    params = DICParameters(subset_size=9, step_size=10, search_range=3, n_workers=1)
    engine = DICEngine(params)
    try:
        engine.set_reference_image(image, (10, 10, 28, 28))
        params.subpixel_method = subpixel
        params.update_reference = True
        with pytest.raises(RetiredDICMethodError) as caught:
            engine.process_frame(image)
        assert caught.value.reason == "sequential_peak_fit"
    finally:
        engine.close()


def test_lk_retirement_and_legacy_exception_construction_keep_their_reason():
    assert RetiredDICMethodError().reason == "optical_flow"
    assert str(RetiredDICMethodError("legacy message")) == "legacy message"
    with pytest.raises(RetiredDICMethodError) as caught:
        validate_active_dic_method(DICParameters(method="OpticalFlow"))
    assert caught.value.reason == "optical_flow"


def test_unknown_method_remains_an_ordinary_invalid_setting():
    params = DICParameters()
    params.method = "unknown"
    with pytest.raises(ValueError) as caught:
        validate_active_dic_method(params)
    assert not isinstance(caught.value, RetiredDICMethodError)


def test_icgn_parabola_fallback_uses_self_correlation_difference(monkeypatch):
    calls = []
    image = np.random.default_rng(20261024).integers(0, 256, (48, 48)).astype(np.float32)
    marker = object()
    monkeypatch.setattr(OpenCVBackend, "_icgn_precompute", staticmethod(lambda *args: None))
    monkeypatch.setattr(OpenCVBackend, "_icgn_refine", staticmethod(
        lambda *args: (0., 0., 0., 0., 0., 0., 0., False)))
    def maps(template, reference, tx, ty):
        calls.append(("maps", tx, ty))
        return marker
    def corrected(template, current, cx, cy, method, self_maps):
        assert self_maps is marker
        calls.append(("difference", method, cx, cy))
        return .125, -.25
    monkeypatch.setattr(OpenCVBackend, "_reference_peak_maps", staticmethod(maps))
    monkeypatch.setattr(OpenCVBackend, "_reference_corrected_offset", staticmethod(corrected))
    result = OpenCVBackend._tplmatch_one(
        0, 24., 24., 24., 24., image, image, 4, 9, 3, *image.shape,
        "icgn", image, (20, .01, .5, "bspline5", "parabola"),
        correct_reference_bias=True,
    )
    assert calls == [("maps", 24, 24), ("difference", "parabola", 24, 24)]
    np.testing.assert_array_equal(result[1:3], [.125, -.25])
