"""A tracked point cannot leave its grid neighbours because another pattern scored higher.

Real matching on synthetic speckle exercises the adaptive review: a copy of a
point's own template appears within its search window while the same material
stays measurable, or stops being measurable for longer than the failure budget.
Correct large motion and strong smooth deformation must pass untouched. A
provider stub covers the state handed to the GPU, which holds no decision.
"""
from __future__ import annotations

import copy
import math

import cv2
import numpy as np
import pytest

from src.core.dic_engine import (
    DICEngine, DICParameters, OpenCVBackend, _neighbour_median_steps,
)
from src.gpu_worker.shinari_gpu_zncc import stateful_protocol as protocol

SUBSET = 21
STEP = 22
HALF = SUBSET // 2
ROI = (110, 80, 110, 88)    # 5 columns and 4 rows; subsets do not overlap.
RIVAL_DY = -40              # Above the grid, so only the watched point sees it.


def _speckle(shape=(240, 340), seed=7):
    noise = np.random.default_rng(seed).normal(0.0, 1.0, shape).astype(np.float32)
    blurred = cv2.GaussianBlur(noise, (0, 0), 1.5)
    return (128.0 + 30.0 * blurred / blurred.std()).astype(np.float32)


def _params(**overrides):
    values = dict(
        method="TplMatch", subset_size=SUBSET, step_size=STEP, search_range=50,
        adaptive_reference=True, subpixel_method="icgn", icgn_interp="bspline5",
        n_workers=1, extra={"intensity_mode": "native"},
    )
    values.update(overrides)
    return DICParameters(**values)


def _engine(reference, **overrides):
    engine = DICEngine(_params(**overrides))
    engine.set_reference_image(reference, ROI)
    return engine


def _watched(backend):
    """A top-row point with five neighbours, away from the grid corners."""
    rows, cols = backend._grid_shape
    assert rows >= 3 and cols >= 3
    index = cols // 2
    x, y = backend._poi0[index]
    return index, int(round(x)), int(round(y))


def _with_rival(reference, x, y, *, blind=False, damage=0.45):
    """Paste the point's own patch inside its search window and spoil the original."""
    image = reference.copy()
    patch = reference[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1]
    image[y + RIVAL_DY - HALF:y + RIVAL_DY + HALF + 1, x - HALF:x + HALF + 1] = patch
    noise = np.random.default_rng(x + y).normal(0.0, float(patch.std()), patch.shape)
    weight = 1.0 if blind else damage
    image[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1] = (
        patch.mean() + (1.0 - weight) * (patch - patch.mean()) + weight * noise)
    return image.astype(np.float32)


def test_without_the_review_the_rival_captures_the_point(monkeypatch):
    """Guards the scenario itself: the rival must really win the correlation."""
    reference = _speckle()
    engine = _engine(reference)
    backend = engine._backend
    monkeypatch.setattr(backend, "_tracking_jump_limit", lambda: math.inf)
    index, x, y = _watched(backend)
    result = engine.process_frame(_with_rival(reference, x, y))
    assert result.displacements.reshape(-1, 2)[index, 1] == pytest.approx(RIVAL_DY, abs=1.0)
    engine.close()


def test_rival_is_refused_and_the_same_material_is_measured():
    reference = _speckle()
    engine = _engine(reference)
    backend = engine._backend
    index, x, y = _watched(backend)
    template = backend._a_tmpl[index].copy()
    for _ in range(4):
        result = engine.process_frame(_with_rival(reference, x, y))
        point = result.displacements.reshape(-1, 2)[index]
        assert np.all(np.abs(point) < 1.0)
        assert result.correlation.ravel()[index] < 1.0
    np.testing.assert_array_equal(backend._a_tmpl[index], template)
    assert engine._backend.execution_record["tracking_review"] == {"rematched": 4, "held": 0}
    engine.close()


def test_point_is_held_while_blind_and_recovers_after_the_failure_budget():
    reference = _speckle()
    engine = _engine(reference)
    backend = engine._backend
    index, x, y = _watched(backend)
    blind_frames = int(backend.params.adaptive_max_fail) + 3
    for _ in range(blind_frames):
        result = engine.process_frame(_with_rival(reference, x, y, blind=True))
        assert np.all(np.isnan(result.displacements.reshape(-1, 2)[index]))
        assert result.correlation.ravel()[index] == 0.0
    assert not backend._a_lost[index]
    assert backend._a_fail[index] == 0
    recovered = engine.process_frame(reference)
    np.testing.assert_allclose(
        recovered.displacements.reshape(-1, 2)[index], (0.0, 0.0), atol=0.01)
    assert recovered.correlation.ravel()[index] > 0.99
    assert backend.execution_record["tracking_review"]["held"] == blind_frames
    engine.close()


def test_held_search_follows_the_neighbours():
    """The material keeps moving while it cannot be measured."""
    reference = _speckle((240, 420))
    engine = _engine(reference)
    backend = engine._backend
    index, x, y = _watched(backend)
    shift = 0
    for shift in range(3, 19, 3):
        blinded = _with_rival(reference, x, y, blind=True)
        frame = np.roll(blinded, shift, axis=1)
        result = engine.process_frame(frame)
        assert np.all(np.isnan(result.displacements.reshape(-1, 2)[index]))
    assert backend._a_pos[index, 0] == pytest.approx(x + shift, abs=0.2)
    recovered = engine.process_frame(np.roll(reference, shift, axis=1))
    np.testing.assert_allclose(
        recovered.displacements.reshape(-1, 2)[index], (shift, 0.0), atol=0.05)
    engine.close()


def test_large_true_translation_accumulates_past_the_search_range():
    """The search range limits one step, never the accumulated displacement."""
    wide = _speckle((240, 900))
    roi = (640, 80, 110, 88)
    engine = DICEngine(_params(search_range=30))
    engine.set_reference_image(wide, roi)
    step = -12
    for frame_index in range(1, 41):
        result = engine.process_frame(np.roll(wide, step * frame_index, axis=1))
    assert step * 40 == -480
    np.testing.assert_allclose(result.displacements[..., 0], -480.0, atol=0.02)
    np.testing.assert_allclose(result.displacements[..., 1], 0.0, atol=0.02)
    assert "tracking_review" not in engine._backend.execution_record
    engine.close()


@pytest.mark.parametrize("matrix", [
    pytest.param(lambda k: cv2.getRotationMatrix2D((165.0, 124.0), 2.0 * k, 1.0), id="rotation"),
    pytest.param(lambda k: np.float32([[1.0 + 0.04 * k, 0.0, -6.6 * k], [0.0, 1.0, 0.0]]), id="stretch"),
])
def test_smooth_deformation_is_not_reviewed(matrix):
    reference = _speckle()
    engine = _engine(reference)
    for k in range(1, 8):
        frame = cv2.warpAffine(reference, np.float32(matrix(k)),
                               (reference.shape[1], reference.shape[0]),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        result = engine.process_frame(frame)
        assert np.all(np.isfinite(result.displacements))
    assert "tracking_review" not in engine._backend.execution_record
    engine.close()


def test_sudden_crack_is_measured_on_both_sides():
    """Regions that move apart agree within themselves, so neither side is held."""
    reference = _speckle()
    engine = _engine(reference)
    backend = engine._backend
    rows, cols = backend._grid_shape
    x_right = backend._poi0[:cols, 0]
    crack = int(round((x_right[2] + x_right[3]) / 2))
    opened = reference.copy()
    opened[:, crack:] = np.roll(reference, 30, axis=1)[:, crack:]
    result = engine.process_frame(opened)
    expected = np.where(backend._poi0[:, 0] > crack, 30.0, 0.0)
    np.testing.assert_allclose(result.displacements.reshape(-1, 2)[:, 0], expected, atol=0.02)
    assert "tracking_review" not in backend.execution_record
    engine.close()


def test_one_row_of_points_has_no_support_and_stays_unjudged():
    reference = _speckle()
    roi = (110, 80, 110, SUBSET)
    engine = DICEngine(_params())
    engine.set_reference_image(reference, roi)
    backend = engine._backend
    assert backend._grid_shape[0] == 1
    index = backend._grid_shape[1] // 2
    x, y = (int(round(v)) for v in backend._poi0[index])
    result = engine.process_frame(_with_rival(reference, x, y))
    assert result.displacements.reshape(-1, 2)[index, 1] == pytest.approx(RIVAL_DY, abs=1.0)
    assert "tracking_review" not in backend.execution_record
    engine.close()


def test_neighbour_median_excludes_the_point_and_needs_three_neighbours():
    steps = np.zeros((6, 2))
    steps[1] = (50.0, -50.0)
    medians = _neighbour_median_steps(steps, (2, 3))
    np.testing.assert_array_equal(medians[1], (0.0, 0.0))
    np.testing.assert_array_equal(medians[0], (0.0, 0.0))

    sparse = np.full((9, 2), np.nan)
    sparse[0] = sparse[1] = (1.0, 2.0)
    medians = _neighbour_median_steps(sparse, (3, 3))
    assert np.all(np.isnan(medians))
    sparse[3] = (1.0, 2.0)
    medians = _neighbour_median_steps(sparse, (3, 3))
    np.testing.assert_array_equal(medians[4], (1.0, 2.0))


def test_sequential_reference_loses_a_jumping_point_for_good():
    """Its reference is the whole previous image, so nothing can be returned to."""
    reference = _speckle()
    engine = DICEngine(_params(adaptive_reference=False, update_reference=True,
                               icgn_fallback="nan"))
    engine.set_reference_image(reference, ROI)
    backend = engine._backend
    index, x, y = _watched(backend)
    jumped = engine.process_frame(_with_rival(reference, x, y))
    assert np.all(np.isnan(jumped.displacements.reshape(-1, 2)[index]))
    others = np.delete(jumped.displacements.reshape(-1, 2), index, axis=0)
    assert np.all(np.isfinite(others))
    later = engine.process_frame(reference)
    assert np.all(np.isnan(later.displacements.reshape(-1, 2)[index]))
    assert backend._sequential_lost[index]
    assert backend.execution_record["tracking_review"]["held"] == 1
    engine.close()


class _JumpProvider:
    """Reports a chosen candidate per point, like a stateful GPU worker."""

    supports_icgn = True
    supports_stateful = True

    def initialize(self, reference, centers, params, *, stateful_state):
        self.n = len(centers)
        self.subset = params.subset_size
        self.state = copy.deepcopy(stateful_state)
        self.step = np.zeros((self.n, 2))

    def match_stateful(self, current, *, state, frame_index, state_epoch):
        protocol.validate_state_arrays(state, self.n, self.subset)
        self.seen_centres = state["search_centers"].copy()
        rows = np.zeros((self.n, 14), np.float64)
        rows[:, 0] = np.arange(self.n)
        rows[:, 1] = 1.0
        rows[:, 2:4] = state["search_centers"] + self.step
        rows[:, 4:6] = 0.95
        return rows

    def update_stateful(self, *, state, frame_index, from_epoch, to_epoch):
        protocol.validate_state_arrays(state, self.n, self.subset)
        self.state = copy.deepcopy(state)

    def close(self):
        pass


def test_gpu_state_keeps_the_template_and_follows_the_neighbours():
    reference = _speckle()
    provider = _JumpProvider()
    engine = DICEngine(_params(), zncc_provider=provider)
    engine.set_reference_image(reference, ROI)
    backend = engine._backend
    index, x, y = _watched(backend)
    start = backend._a_pos.copy()
    provider.step[:] = (1.5, -0.5)
    provider.step[index] = (0.0, -40.0)
    blinded = _with_rival(reference, x, y, blind=True)

    result = engine.process_frame(blinded)

    assert np.all(np.isnan(result.displacements.reshape(-1, 2)[index]))
    assert provider.state["update_mask"][index] == 0
    assert provider.state["template_epochs"][index] == 0
    assert provider.state["active"][index] == 1
    assert backend._a_fail[index] == 0
    np.testing.assert_allclose(backend._a_pos[index], start[index] + (1.5, -0.5))
    np.testing.assert_allclose(provider.state["reference_centers"][index], backend._a_pos[index])

    provider.step[index] = (1.5, -0.5)
    engine.process_frame(blinded)
    np.testing.assert_allclose(provider.seen_centres[index], start[index] + (1.5, -0.5))
    engine.close()


@pytest.mark.parametrize("subset,step,limit", [
    (41, 15, 15.0),     # A common setting: the grid spacing decides.
    (21, 30, 10.0),     # A sparse grid: half the subset decides.
    (21, 2, 2.0),       # A dense grid: the grid spacing decides.
])
def test_limit_is_the_smaller_of_spacing_and_half_subset(subset, step, limit):
    backend = OpenCVBackend(_params(subset_size=subset, step_size=step))
    assert backend._tracking_jump_limit() == limit
    backend.close()


@pytest.mark.parametrize("subpixel", ["icgn", "parabola", "gaussian"])
def test_cropped_match_equals_a_whole_frame_match(subpixel):
    """The crop saves the frame filter without changing the measurement."""
    from src.core.dic_engine import _match_adaptive_point

    reference = _speckle()
    engine = _engine(reference, subpixel_method=subpixel)
    backend = engine._backend
    frame = np.float32(cv2.warpAffine(
        reference, np.float32([[1.0, 0.0, 1.3], [0.0, 1.0, -0.7]]),
        (reference.shape[1], reference.shape[0]), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101))
    index, _, _ = _watched(backend)
    centres = np.asarray(backend._a_pos, dtype=np.float64) + (1.0, -1.0)
    current = backend.prepare_matching_frame(frame)
    whole = _match_adaptive_point(index, backend._adaptive_match_context(
        current, HALF, SUBSET, centres, 8))[1]
    cropped = backend._match_adaptive_nearby(index, current, HALF, centres, 8)
    np.testing.assert_allclose(cropped[:2], whole[:2], atol=2e-5)
    np.testing.assert_allclose(cropped[2:], whole[2:], atol=2e-5)
    engine.close()


def test_cropped_match_at_the_image_corner_keeps_image_coordinates():
    reference = _speckle()
    engine = DICEngine(_params(step_size=14))
    engine.set_reference_image(reference, (2, 2, 60, 60))
    backend = engine._backend
    current = backend.prepare_matching_frame(reference)
    centres = np.asarray(backend._a_pos, dtype=np.float64)
    match = backend._match_adaptive_nearby(0, current, HALF, centres, 6)
    np.testing.assert_allclose(match[:2], centres[0], atol=1e-4)
    assert match[2] > 0.999
    engine.close()


def test_cpu_results_pass_through_unchanged_when_nothing_disagrees(monkeypatch):
    reference = _speckle()
    engine = _engine(reference)
    backend = engine._backend

    def forbidden(*args, **kwargs):
        raise AssertionError("the neighbour stack is not needed for a quiet frame")

    monkeypatch.setattr("src.core.dic_engine._neighbour_median_steps", forbidden)
    original = OpenCVBackend._adaptive_match_context
    calls = []

    def counted(self, *args, **kwargs):
        calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_adaptive_match_context", counted)
    result = engine.process_frame(np.roll(reference, 2, axis=1))
    np.testing.assert_allclose(result.displacements[..., 0], 2.0, atol=0.02)
    assert len(calls) == 1
    engine.close()


@pytest.mark.parametrize("meta", [
    pytest.param({"tracking_review": {"rematched": 3, "held": 2}}, id="cpu"),
    pytest.param({"provider_record": {"tracking_review": {"rematched": 3, "held": 2}}}, id="gpu"),
])
def test_completion_notice_reports_the_stopped_jumps(meta):
    from src.gui.app_window import _tracking_review_notice
    assert _tracking_review_notice(meta) == (
        "周囲の点と食い違う飛びを止めました（照合し直し3回、欠測2回）。")


def test_completion_notice_stays_silent_without_a_review():
    from src.gui.app_window import _tracking_review_notice
    assert _tracking_review_notice({"provider_record": {"status": "ready"}}) == ""
    assert _tracking_review_notice({}) == ""
