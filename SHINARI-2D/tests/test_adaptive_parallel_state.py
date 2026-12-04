"""Adaptive point parallelism must not mix per-template tracking state."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.core.dic_engine import DICEngine, DICParameters


def _frames():
    rng = np.random.default_rng(2026102101)
    reference = cv2.GaussianBlur(
        rng.normal(size=(180, 180)).astype(np.float32), (0, 0), 1.2,
    )
    reference = (120. + reference * (20. / reference.std())).astype(np.float32)
    # Actual pixel decorrelation, without stubbing the matcher or its scores:
    # expected ZNCC is about 0.64, between the existing acceptance and update
    # thresholds. This exercises reference replacement and cache invalidation.
    changed = (reference + rng.normal(0., 24., reference.shape)).astype(np.float32)
    moved = cv2.warpAffine(
        changed, np.float32([[1., 0., .25], [0., 1., -.125]]),
        reference.shape[::-1], flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return reference, (changed, changed, moved, moved)


@pytest.mark.parametrize("method", ["parabola", "gaussian", "icgn"])
def test_parallel_adaptive_matching_preserves_private_template_and_tracking_state(method):
    """Compare one and two workers, not the unknown deformation of noisy images."""
    reference, frames = _frames()
    engines = [
        DICEngine(DICParameters(
            subset_size=31, step_size=17, search_range=10,
            adaptive_reference=True, subpixel_method=method,
            icgn_interp="bspline5", icgn_fallback="nan", n_workers=workers,
            extra={"intensity_mode": "native"},
        ))
        for workers in (1, 2)
    ]
    try:
        for engine in engines:
            engine.set_reference_image(reference, (30, 30, 121, 121))
        serial, parallel = (engine._backend for engine in engines)
        assert len(serial._poi0) == len(parallel._poi0) == 36
        total_updates = 0
        for image in frames:
            previous_templates = [
                list(engine._backend._a_tmpl) for engine in engines]
            results = [engine.process_frame(image) for engine in engines]
            # Worker selection and pool construction occur lazily on the
            # first match, not when the reference image is registered.
            assert serial._n_workers == 1 and serial._pool is None
            assert parallel._n_workers == 2 and parallel._pool is not None
            assert parallel._pool._max_workers == 2
            np.testing.assert_array_equal(
                results[0].displacements, results[1].displacements)
            np.testing.assert_array_equal(
                results[0].correlation, results[1].correlation)
            for name in ("_a_pos", "_a_template_offset", "_a_fail", "_a_lost"):
                np.testing.assert_array_equal(getattr(serial, name), getattr(parallel, name))
            update_masks = [
                np.array([old is not current for old, current in zip(
                    previous, engine._backend._a_tmpl)])
                for previous, engine in zip(previous_templates, engines)
            ]
            np.testing.assert_array_equal(*update_masks)
            total_updates += int(update_masks[0].sum())
            for serial_template, parallel_template in zip(serial._a_tmpl, parallel._a_tmpl):
                np.testing.assert_array_equal(serial_template, parallel_template)
            # Self-correlation maps must belong to distinct material points.
            # Adaptive peak fits retain the established zero-position
            # correction; successful IC-GN has no three-point self maps.
            for backend in (serial, parallel):
                cache = backend._a_peak_self
                if method == "icgn":
                    assert cache is None
                else:
                    active = [entry for entry in cache if entry is not None]
                    assert len(active) == 36
                    assert len({id(entry) for entry in active}) == 36
            if method != "icgn":
                for left, right in zip(serial._a_peak_self, parallel._a_peak_self):
                    np.testing.assert_array_equal(left, right)
        assert total_updates > 0, "The test must exercise actual template replacement"
    finally:
        for engine in engines:
            engine.close()
