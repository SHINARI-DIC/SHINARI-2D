"""Check that this process's SciPy samplers equal the GPU reproduction.

The CUDA IC-GN kernels reproduce ``remap_emulation`` (NumPy only), which
reproduces, bit for bit on the verified builds:

* ``scipy.ndimage.spline_filter(img64, order=N, mode="mirror")`` and
  ``map_coordinates(coeffs, (y, x), order=N, mode="mirror", prefilter=False)``
  for ``N = 3`` (bspline3) and ``N = 5`` (bspline5).

The product's own SciPy may be a different build than the one the
reproduction was verified against, so :func:`probe_sampling_truth` compares
them on a fixed deterministic population and reports, per sampler, whether
the CPU truth of this process equals the reproduction.  The GPU IC-GN path
is allowed only for samplers that match.  The probe never
raises; failures are reported as ``False`` / ``None`` with counts and error
text in ``details``.  The result is computed once per process.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any

import numpy as np


__all__ = [
    "PROBE_POINTS",
    "PROBE_SEED",
    "PROBE_SHAPE",
    "SamplingTruth",
    "probe_population",
    "probe_sampling_truth",
    "reset_sampling_probe_cache",
]

#: Seed of the probe image and coordinates.
PROBE_SEED = 20261006
#: Probe image shape ``(H, W)``.
PROBE_SHAPE = (61, 97)
#: Number of probe coordinates.
PROBE_POINTS = 8192


@dataclass(frozen=True)
class SamplingTruth:
    """Which samplers of this process equal the GPU reproduction bit for bit."""

    bspline3: bool
    bspline5: bool
    scipy_version: str
    details: dict = field(default_factory=dict)

    def supports(self, interpolation: str) -> bool:
        """Return whether the IC-GN interpolation may run on the GPU."""
        if interpolation == "bspline3":
            return self.bspline3 is True
        if interpolation == "bspline5":
            return self.bspline5 is True
        return False

    def summary(self) -> str:
        """Return a one-line description for logs and error messages."""
        return f"scipy {self.scipy_version or 'missing'}: bspline3={self.bspline3}, bspline5={self.bspline5}"


def probe_population() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the deterministic probe ``(image32, x, y)``.

    ``image32`` is float32 ``PROBE_SHAPE`` uniform in [0, 255); ``x`` in
    [-3, W+2] and ``y`` in [-3, H+2] are float64 ``(PROBE_POINTS,)``.  The
    first 10 % are exact fixed-point rounding ties ``k + m/64`` (odd ``m``)
    on both axes, the next 10 % are integers on both axes.
    """
    rng = np.random.default_rng(PROBE_SEED)
    h, w = PROBE_SHAPE
    image = rng.uniform(0.0, 255.0, PROBE_SHAPE).astype(np.float32)
    n = PROBE_POINTS
    x = rng.uniform(-3.0, w + 2.0, n)
    y = rng.uniform(-3.0, h + 2.0, n)
    k = n // 10
    x[:k] = np.floor(x[:k]) + (2 * rng.integers(0, 32, k) + 1) / 64.0
    y[:k] = np.floor(y[:k]) + (2 * rng.integers(0, 32, k) + 1) / 64.0
    x[k:2 * k] = np.rint(x[k:2 * k])
    y[k:2 * k] = np.rint(y[k:2 * k])
    return image, x, y


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _mismatch_count(actual: Any, expected: np.ndarray, view: type) -> int:
    """Count bitwise differences; a dtype or shape difference counts all points."""
    actual = np.asarray(actual)
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        return max(int(expected.size), 1)
    a = np.ascontiguousarray(actual).view(view)
    b = np.ascontiguousarray(expected).view(view)
    return int(np.count_nonzero(a != b))






#: B-spline samplers probed against SciPy: name -> spline order.
_BSPLINE_ORDERS = {"bspline3": 3, "bspline5": 5}


def _probe_bspline(name: str, image, x, y, details: dict) -> bool:
    """Compare one B-spline order of SciPy with its reproduction, bit for bit."""
    from scipy import ndimage

    from src.gpu_worker.shinari_gpu_zncc import remap_emulation as emu

    order = _BSPLINE_ORDERS[name]
    image64 = np.ascontiguousarray(image, dtype=np.float64)
    cpu_coeffs = np.asarray(
        ndimage.spline_filter(image64, order=order, mode="mirror")
    )
    coeffs = getattr(emu, f"{name}_prefilter")(image64)
    prefilter = _mismatch_count(cpu_coeffs, coeffs, np.uint64)
    details[f"{name}_prefilter_mismatches"] = prefilter
    h, w = image.shape
    inside = (x >= 0.0) & (x <= w - 1.0) & (y >= 0.0) & (y <= h - 1.0)
    xs = np.ascontiguousarray(x[inside])
    ys = np.ascontiguousarray(y[inside])
    details[f"{name}_points"] = int(xs.size)
    cpu = ndimage.map_coordinates(
        np.ascontiguousarray(cpu_coeffs, dtype=np.float64), (ys, xs),
        order=order, mode="mirror", prefilter=False,
    )
    want = getattr(emu, f"{name}_sample")(coeffs, xs, ys)
    samples = _mismatch_count(cpu, want, np.uint64)
    details[f"{name}_sample_mismatches"] = samples
    return bool(prefilter == 0 and samples == 0 and xs.size > 0)


def _probe_scipy(image, x, y, details: dict, errors: dict) -> tuple[bool, bool, str]:
    try:
        import scipy
    except Exception as exc:
        errors["scipy"] = _error_text(exc)
        return False, False, ""
    version = str(getattr(scipy, "__version__", ""))
    results = {}
    for name in _BSPLINE_ORDERS:
        try:
            results[name] = _probe_bspline(name, image, x, y, details)
        except Exception as exc:
            errors[name] = _error_text(exc)
            results[name] = False
    return results["bspline3"], results["bspline5"], version


@functools.lru_cache(maxsize=1)
def probe_sampling_truth() -> SamplingTruth:
    """Probe this process's samplers once and return the cached result.

    Never raises.  ``probe_sampling_truth.cache_clear()`` (or
    :func:`reset_sampling_probe_cache`) forces a new probe.
    """
    errors: dict[str, str] = {}
    details: dict[str, Any] = {
        "seed": PROBE_SEED,
        "image_shape": list(PROBE_SHAPE),
        "points": PROBE_POINTS,
        "errors": errors,
    }
    try:
        image, x, y = probe_population()
    except Exception as exc:  # pragma: no cover - NumPy failure
        errors["population"] = _error_text(exc)
        return SamplingTruth(bspline3=False, bspline5=False, scipy_version="", details=details)
    try:
        bspline3, bspline5, scipy_version = _probe_scipy(image, x, y, details, errors)
    except Exception as exc:  # pragma: no cover - defensive
        errors["scipy_probe"] = _error_text(exc)
        bspline3, bspline5, scipy_version = False, False, ""
    return SamplingTruth(
        bspline3=bool(bspline3),
        scipy_version=scipy_version,
        details=details,
        bspline5=bool(bspline5),
    )


_CACHED_PROBE = probe_sampling_truth


def reset_sampling_probe_cache() -> None:
    """Forget the cached probe result (tests, or after changing library settings)."""
    _CACHED_PROBE.cache_clear()
