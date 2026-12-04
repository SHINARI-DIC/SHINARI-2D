"""Same-centre progressive subset matching for the OpenCV DIC backend.

Matching proceeds from larger to smaller subsets at fixed reference centres.
The engine uses the requested target subset to define the result grid. Larger
intermediate templates may extend beyond the region of interest (ROI), which
selects grid points. Templates and their full search regions must remain inside
the image; an out-of-bounds search is rejected rather than clipped.

With the incremental initial guess (``fixed_reference_carryover``), the engine
runs the chain around each point's predicted displacement: the capture range
is then centred on that prediction rounded to whole pixels
(``predicted_displacement_xy``). With IC-GN every point runs the chain in
every image, and every stage matches the reference template warped by the
first-order displacement gradients of the point's prediction
(``template_gradient``); with the parabola or Gaussian peak fit only the
points that would be searched again run the chain, with the plain template.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


PROGRESSIVE_SUBSET_EXTRA_KEY = "progressive_subset"
_SUPPORTED_CONFIG_KEYS = frozenset({
    "enabled",
    "start_subset_size",
    "subset_step",
    "refine_search_radii",
})

SubpixelOffset = Callable[[np.ndarray, int, int, str], Tuple[float, float]]


def _plain_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


class ProgressiveRadiusError(ValueError):
    """The largest local search radius exceeds ``search_range``.

    The two values sit in different panels, so the progressive panel cannot
    check them; ``src.gui.user_errors`` names both instead of the generic
    settings message. It stays a ValueError for existing callers.
    """


@dataclass(frozen=True)
class ProgressiveSubsetConfig:
    """Settings for reducing subset size at fixed reference centres.

    Sizes, size steps, and search radii are in pixels. The target subset size
    comes from ``DICParameters.subset_size``; ``validate_for`` checks these
    settings against that size and the allowed displacement range.
    """

    enabled: bool = False
    start_subset_size: int = 33
    subset_step: int = 4
    refine_search_radii: Tuple[int, ...] = (4, 8, 12)

    @classmethod
    def from_value(cls, value: Any) -> "ProgressiveSubsetConfig":
        """Read a config instance or mapping, or use defaults for ``None``."""
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError(
                f"{PROGRESSIVE_SUBSET_EXTRA_KEY} must be a mapping"
            )
        enabled = value.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("progressive_subset.enabled must be bool")
        if not enabled:
            # Preserve valid settings while disabled, so re-enabling restores
            # them. Unknown keys are ignored; invalid fields use defaults.
            defaults = cls(enabled=False)
            try:
                start = _plain_int(
                    value.get("start_subset_size", defaults.start_subset_size),
                    "progressive_subset.start_subset_size",
                )
                if start <= 0 or start % 2 == 0:
                    start = defaults.start_subset_size
            except (TypeError, ValueError):
                start = defaults.start_subset_size
            try:
                step = _plain_int(
                    value.get("subset_step", defaults.subset_step),
                    "progressive_subset.subset_step",
                )
                if step <= 0 or step % 2 != 0:
                    step = defaults.subset_step
            except (TypeError, ValueError):
                step = defaults.subset_step
            try:
                radii_value = value.get(
                    "refine_search_radii", defaults.refine_search_radii
                )
                if isinstance(radii_value, (str, bytes)):
                    raise ValueError
                radii = tuple(
                    _plain_int(
                        item,
                        "progressive_subset.refine_search_radii item",
                    )
                    for item in radii_value
                )
                if (not radii
                        or any(radius <= 0 for radius in radii)
                        or any(right <= left for left, right in zip(
                            radii, radii[1:]
                        ))):
                    radii = defaults.refine_search_radii
            except (TypeError, ValueError):
                radii = defaults.refine_search_radii
            return cls(
                enabled=False,
                start_subset_size=start,
                subset_step=step,
                refine_search_radii=radii,
            )
        unknown = set(value) - _SUPPORTED_CONFIG_KEYS
        if unknown:
            names = ", ".join(sorted(str(item) for item in unknown))
            raise ValueError(
                f"unknown {PROGRESSIVE_SUBSET_EXTRA_KEY} keys: {names}"
            )

        radii_value = value.get("refine_search_radii", (4, 8, 12))
        if isinstance(radii_value, (str, bytes)):
            raise ValueError(
                "progressive_subset.refine_search_radii must be a sequence"
            )
        try:
            radii = tuple(
                _plain_int(item, "progressive_subset.refine_search_radii item")
                for item in radii_value
            )
        except TypeError as exc:
            raise ValueError(
                "progressive_subset.refine_search_radii must be a sequence"
            ) from exc
        return cls(
            enabled=True,
            start_subset_size=_plain_int(
                value.get("start_subset_size", 33),
                "progressive_subset.start_subset_size",
            ),
            subset_step=_plain_int(
                value.get("subset_step", 4),
                "progressive_subset.subset_step",
            ),
            refine_search_radii=radii,
        )

    def subset_sequence(self, target_subset_size: int) -> Tuple[int, ...]:
        """Return subset side lengths in pixels, ending at the target size.

        When enabled with default sizes, target 15 gives ``(33, 29, 25, 21, 17, 15)``.
        Disabled settings return only the target size.
        """
        target = _plain_int(target_subset_size, "target subset_size")
        if not self.enabled:
            return (target,)
        if target <= 0 or target % 2 == 0:
            raise ValueError("target subset_size must be a positive odd integer")
        start = _plain_int(
            self.start_subset_size, "progressive_subset.start_subset_size"
        )
        step = _plain_int(self.subset_step, "progressive_subset.subset_step")
        if start <= target or start % 2 == 0:
            raise ValueError(
                "progressive_subset.start_subset_size must be odd and larger "
                "than target subset_size"
            )
        if step <= 0 or step % 2 != 0:
            raise ValueError(
                "progressive_subset.subset_step must be a positive even integer"
            )

        sequence = [start]
        current = start
        while current - step > target:
            current -= step
            sequence.append(current)
        sequence.append(target)
        return tuple(sequence)

    def validate_for(
        self, target_subset_size: int, capture_radius: int
    ) -> "ProgressiveSubsetConfig":
        """Return self, raising ``ValueError`` for invalid enabled settings."""
        if not self.enabled:
            return self
        self.subset_sequence(target_subset_size)
        capture = _plain_int(capture_radius, "search_range")
        if capture <= 0:
            raise ValueError("search_range must be positive")
        radii = tuple(
            _plain_int(item, "progressive_subset.refine_search_radii item")
            for item in self.refine_search_radii
        )
        if not radii or any(radius <= 0 for radius in radii):
            raise ValueError(
                "progressive_subset.refine_search_radii must contain positive integers"
            )
        if any(right <= left for left, right in zip(radii, radii[1:])):
            raise ValueError(
                "progressive_subset.refine_search_radii must be strictly increasing"
            )
        if radii[-1] > capture:
            raise ProgressiveRadiusError(
                "largest progressive refinement radius must not exceed search_range"
            )
        return self

    def to_extra_value(self) -> dict[str, Any]:
        """Return the JSON-compatible value stored below ``DICParameters.extra``."""
        return {
            "enabled": bool(self.enabled),
            "start_subset_size": int(self.start_subset_size),
            "subset_step": int(self.subset_step),
            "refine_search_radii": [int(v) for v in self.refine_search_radii],
        }


def progressive_subset_config_from_params(params: Any) -> ProgressiveSubsetConfig:
    """Read and validate subset sizes and search radii from DIC parameters."""
    extra = getattr(params, "extra", None) or {}
    config = ProgressiveSubsetConfig.from_value(
        extra.get(PROGRESSIVE_SUBSET_EXTRA_KEY)
    )
    return config.validate_for(
        int(getattr(params, "subset_size")), int(getattr(params, "search_range"))
    )


def validate_progressive_parameters(params: Any) -> ProgressiveSubsetConfig:
    """Check the method, reference-update, and strain-source restrictions.

    The incremental initial guess (``fixed_reference_carryover``) keeps the
    reference fixed and is allowed; it runs on the GPU as well when the PC's
    GPU check covers the combination (gpu_execution.gpu_capability_key).
    """
    config = progressive_subset_config_from_params(params)
    if not config.enabled:
        return config

    incompatible = []
    if str(getattr(params, "method", "")) != "TplMatch":
        incompatible.append("method must be TplMatch")
    if bool(getattr(params, "update_reference", False)):
        incompatible.append("update_reference must be disabled")
    if bool(getattr(params, "adaptive_reference", False)):
        incompatible.append("adaptive_reference must be disabled")
    if bool(getattr(params, "global_motion_comp", False)):
        incompatible.append("global_motion_comp must be disabled")
    subpixel_method = str(getattr(params, "subpixel_method", ""))
    if subpixel_method not in {"parabola", "gaussian", "icgn"}:
        incompatible.append(
            "subpixel_method must be parabola, gaussian, or icgn"
        )
    if (
        subpixel_method == "icgn"
        and str(getattr(params, "strain_source", "grid")) != "grid"
    ):
        # Progressive inverse compositional Gauss-Newton (IC-GN) refines
        # displacement only. Points can finish at different subset sizes;
        # strain is computed from the displacement grid, not affine gradients.
        incompatible.append(
            "strain_source must be grid with progressive IC-GN"
        )
    if incompatible:
        raise ValueError(
            "progressive subset matching is unsupported for this configuration: "
            + "; ".join(incompatible)
        )
    return config


@dataclass(frozen=True)
class SeededSubsetMatch:
    """One search result with displacement ``(x, y)`` and radius in pixels.

    ``correlation`` stores the retained OpenCV normalized correlation peak,
    or NaN if none is retained. ``success`` records passed matching checks,
    not an accuracy bound; ``status`` identifies the outcome or failed check.
    """

    success: bool
    status: str
    displacement_xy: Optional[Tuple[float, float]] = None
    correlation: float = float("nan")
    search_radius: int = 0


@dataclass(frozen=True)
class ExpandedSubsetMatch:
    """Final search result and the radii attempted, in pixels."""

    match: SeededSubsetMatch
    attempted_radii: Tuple[int, ...]

    @property
    def boundary_expansion_count(self) -> int:
        return max(0, len(self.attempted_radii) - 1)


@dataclass(frozen=True)
class ProgressivePointMatch:
    """Last accepted displacement and progress through the subset sequence.

    ``success`` means the final target subset was reached. Subset sizes and
    radii are in pixels; displacement and correlation follow ``SeededSubsetMatch``.
    """

    success: bool
    status: str
    displacement_xy: Optional[Tuple[float, float]] = None
    correlation: float = float("nan")
    # Side length of the subset that supplied the retained displacement.
    # None means no subset succeeded; the engine then tries the target subset
    # directly. Later failure retains the last accepted larger-subset result.
    selected_subset_size: Optional[int] = None
    completed_subsets: Tuple[int, ...] = ()
    attempted_refine_radii: Tuple[Tuple[int, ...], ...] = ()
    boundary_expansion_count: int = 0


def template_warp_inverse(
    template_gradient: Sequence[float],
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Return ``A^-1`` for a warped template, or None when it stays unwarped.

    ``template_gradient`` is ``(du/dx, du/dy, dv/dx, dv/dy)`` and
    ``A = I + grad u`` maps an offset from the reference centre to the current
    image. None for exactly zero gradients (A = I), a non-finite value, or
    ``det A <= 0``, which no deformation that keeps the orientation produces.
    A length other than four raises ``ValueError``.
    """
    if len(template_gradient) != 4:
        raise ValueError("template_gradient must be (du/dx, du/dy, dv/dx, dv/dy)")
    ux, uy, vx, vy = (float(value) for value in template_gradient)
    if not all(math.isfinite(value) for value in (ux, uy, vx, vy)):
        return None
    if ux == 0.0 and uy == 0.0 and vx == 0.0 and vy == 0.0:
        return None
    a11, a12, a21, a22 = 1.0 + ux, uy, vx, 1.0 + vy
    det = a11 * a22 - a12 * a21
    if not det > 0.0:
        return None
    return ((a22 / det, -a12 / det), (-a21 / det, a11 / det))


def warped_reference_template(
    reference: np.ndarray,
    reference_center_xy: Tuple[int, int],
    subset_size: int,
    inverse: Tuple[Tuple[float, float], Tuple[float, float]],
) -> Optional[np.ndarray]:
    """Return the reference subset warped by ``inverse`` (= A^-1), or None.

    Pixel (row r, column c) of the float32 ``subset_size`` square holds the
    reference value at ``centre + A^-1 d`` with ``d = (c - half, r - half)``:
    the subset as it appears in the current image after the affine
    deformation A, so that a translation-only search can follow it. The
    centre stays at the integer reference centre, so displacements keep their
    meaning. OpenCV's cubic kernel interpolates (cv2.warpAffine,
    INTER_CUBIC, 4x4 pixels without a prefilter, exact at whole pixels):
    Keys' cubic convolution with a = -0.75 (Keys, 1981,
    https://doi.org/10.1109/TASSP.1981.1163711). cv2.warpAffine rounds each
    sampling position to 1/32 px and sums in float32; the GPU worker evaluates
    the same kernel at unrounded float64 positions, so its templates differ
    from these by that rounding.
    None when that footprint, with the kernel's support and one more pixel,
    leaves the image; the caller then matches the unwarped subset.
    """
    ref = np.asarray(reference)
    ss = int(subset_size)
    half = ss // 2
    cx, cy = int(reference_center_xy[0]), int(reference_center_xy[1])
    (b11, b12), (b21, b22) = inverse
    reach_x = (abs(b11) + abs(b12)) * half
    reach_y = (abs(b21) + abs(b22)) * half
    height, width = ref.shape
    x0 = int(math.floor(cx - reach_x)) - 2
    x1 = int(math.floor(cx + reach_x)) + 3
    y0 = int(math.floor(cy - reach_y)) - 2
    y1 = int(math.floor(cy + reach_y)) + 3
    if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height:
        return None
    patch = np.ascontiguousarray(ref[y0:y1 + 1, x0:x1 + 1], dtype=np.float32)
    matrix = np.array([[b11, b12, cx - x0 - (b11 + b12) * half],
                       [b21, b22, cy - y0 - (b21 + b22) * half]], dtype=np.float64)
    return cv2.warpAffine(patch, matrix, (ss, ss),
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def match_seeded_subset(
    reference: np.ndarray,
    current: np.ndarray,
    reference_center_xy: Sequence[float],
    seed_displacement_xy: Sequence[float],
    *,
    subset_size: int,
    search_radius: int,
    capture_radius: int,
    subpixel_method: str,
    subpixel_offset: SubpixelOffset,
    capture_origin_xy: Sequence[int] = (0, 0),
    template_gradient: Optional[Sequence[float]] = None,
) -> SeededSubsetMatch:
    """Match one subset around a displacement seed using OpenCV correlation.

    Images must be equally shaped 2D arrays of the same uint8 or float32 dtype.
    The reference center must lie on integer pixels (tolerance 1e-6 px).
    Coordinates and displacements are ``(x, y)`` in pixels. ``subset_size``
    is an odd side length. ``search_radius`` is the half-width of the square
    range of candidate subset centres. The range is centred on the reference
    centre plus the seed, rounded to integer pixels. ``capture_radius`` bounds
    displacement from ``capture_origin_xy`` (whole pixels; by default the
    reference centre itself) along each axis.
    Out-of-bounds searches and peaks on the search boundary return a failed
    result. Noninteger size, radius or origin arguments raise ``ValueError``.
    The callback receives the correlation surface, peak x/y indices, and method
    name, and returns subpixel offsets ``(dx, dy)``.

    ``template_gradient`` (du/dx, du/dy, dv/dx, dv/dy) correlates the
    reference template warped by these displacement gradients
    (template_warp_inverse, warped_reference_template) instead of the plain
    one; the search window, its centre, the bounds checks and the peak fit
    are unchanged. None, zero gradients, an orientation-reversing or
    non-finite warp, or a warped footprint outside the image keep the plain
    template. A flat plain subset (standard deviation at most 1e-12) fails as
    ``reference_subset_is_flat`` before any warp, as without the gradients.
    """
    ref = np.asarray(reference)
    cur = np.asarray(current)
    if ref.ndim != 2 or cur.ndim != 2 or ref.shape != cur.shape:
        return SeededSubsetMatch(False, "image_shape_mismatch")
    if (len(reference_center_xy) != 2 or len(seed_displacement_xy) != 2
            or len(capture_origin_xy) != 2):
        return SeededSubsetMatch(False, "invalid_center_or_seed")

    ss = _plain_int(subset_size, "subset_size")
    radius = _plain_int(search_radius, "search_radius")
    capture = _plain_int(capture_radius, "capture_radius")
    origin_x = _plain_int(capture_origin_xy[0], "capture origin x")
    origin_y = _plain_int(capture_origin_xy[1], "capture origin y")
    if ss <= 0 or ss % 2 == 0 or radius <= 0 or capture <= 0:
        return SeededSubsetMatch(False, "invalid_match_geometry")

    center_x = float(reference_center_xy[0])
    center_y = float(reference_center_xy[1])
    seed_x = float(seed_displacement_xy[0])
    seed_y = float(seed_displacement_xy[1])
    if not all(math.isfinite(v) for v in (center_x, center_y, seed_x, seed_y)):
        return SeededSubsetMatch(False, "nonfinite_center_or_seed")
    cx, cy = int(round(center_x)), int(round(center_y))
    if abs(center_x - cx) > 1.0e-6 or abs(center_y - cy) > 1.0e-6:
        return SeededSubsetMatch(False, "noninteger_reference_center")

    search_cx = int(round(cx + seed_x))
    search_cy = int(round(cy + seed_y))
    effective_seed_x = search_cx - cx
    effective_seed_y = search_cy - cy
    if (
        (effective_seed_x - origin_x) - radius < -capture
        or (effective_seed_x - origin_x) + radius > capture
        or (effective_seed_y - origin_y) - radius < -capture
        or (effective_seed_y - origin_y) + radius > capture
    ):
        return SeededSubsetMatch(
            False, "local_search_exceeds_capture_bounds", search_radius=radius
        )

    half = ss // 2
    height, width = ref.shape
    ref_left, ref_top = cx - half, cy - half
    ref_right, ref_bottom = cx + half + 1, cy + half + 1
    left = search_cx - half - radius
    top = search_cy - half - radius
    right = search_cx + half + radius + 1
    bottom = search_cy + half + radius + 1
    if (
        ref_left < 0
        or ref_top < 0
        or ref_right > width
        or ref_bottom > height
        or left < 0
        or top < 0
        or right > width
        or bottom > height
    ):
        return SeededSubsetMatch(
            False, "full_search_domain_outside_image", search_radius=radius
        )

    template = np.ascontiguousarray(
        ref[ref_top:ref_bottom, ref_left:ref_right]
    )
    # Flatness is judged on the plain subset, before any warp: interpolating a
    # constant subset (a saturated 255, say) leaves float32 rounding noise
    # (std of the order of 1e-5) that the threshold would take for texture.
    if float(np.std(template, dtype=np.float64)) <= 1.0e-12:
        return SeededSubsetMatch(
            False, "reference_subset_is_flat", search_radius=radius
        )
    warped = None
    if template_gradient is not None:
        inverse = template_warp_inverse(template_gradient)
        if inverse is not None:
            warped = warped_reference_template(ref, (cx, cy), ss, inverse)
    if warped is None:
        search = np.ascontiguousarray(cur[top:bottom, left:right])
    else:
        # The warp samples a slightly different footprint; check it as well.
        if float(np.std(warped, dtype=np.float64)) <= 1.0e-12:
            return SeededSubsetMatch(
                False, "reference_subset_is_flat", search_radius=radius
            )
        template = warped
        # The warped template is float32; matchTemplate needs one depth.
        search = np.ascontiguousarray(cur[top:bottom, left:right], dtype=np.float32)
    try:
        surface = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    except cv2.error:
        return SeededSubsetMatch(False, "match_template_failed", search_radius=radius)
    expected = 2 * radius + 1
    if surface.shape != (expected, expected) or not np.any(np.isfinite(surface)):
        return SeededSubsetMatch(
            False, "invalid_correlation_surface", search_radius=radius
        )

    finite_surface = np.where(np.isfinite(surface), surface, -np.inf)
    flat_index = int(np.argmax(finite_surface))
    peak_y, peak_x = np.unravel_index(flat_index, surface.shape)
    score = float(surface[peak_y, peak_x])
    if not math.isfinite(score):
        return SeededSubsetMatch(
            False, "nonfinite_correlation_peak", search_radius=radius
        )
    if peak_x in (0, 2 * radius) or peak_y in (0, 2 * radius):
        return SeededSubsetMatch(
            False,
            "best_peak_on_search_boundary",
            correlation=score,
            search_radius=radius,
        )

    dx_sub, dy_sub = subpixel_offset(
        surface, int(peak_x), int(peak_y), subpixel_method
    )
    dx = float(left + int(peak_x) + half - cx) + float(dx_sub)
    dy = float(top + int(peak_y) + half - cy) + float(dy_sub)
    if not math.isfinite(dx) or not math.isfinite(dy):
        return SeededSubsetMatch(
            False, "nonfinite_subpixel_peak", search_radius=radius
        )
    if (abs(dx - origin_x) > capture + 1.0e-6
            or abs(dy - origin_y) > capture + 1.0e-6):
        return SeededSubsetMatch(
            False, "subpixel_peak_exceeds_capture_bounds", search_radius=radius
        )
    return SeededSubsetMatch(
        True,
        "ok",
        displacement_xy=(dx, dy),
        correlation=score,
        search_radius=radius,
    )


def match_seeded_subset_with_expansion(
    reference: np.ndarray,
    current: np.ndarray,
    reference_center_xy: Sequence[float],
    seed_displacement_xy: Sequence[float],
    *,
    subset_size: int,
    search_radii: Sequence[int],
    capture_radius: int,
    subpixel_method: str,
    subpixel_offset: SubpixelOffset,
    capture_origin_xy: Sequence[int] = (0, 0),
    template_gradient: Optional[Sequence[float]] = None,
) -> ExpandedSubsetMatch:
    """Try radii in order, expanding only when the peak lies on the boundary.

    ``template_gradient`` is passed to every attempt (match_seeded_subset).
    """
    attempted = []
    last = SeededSubsetMatch(False, "no_search_radius_attempted")
    # Only a warped template passes the keyword, so other calls stay as they were.
    warp = {} if template_gradient is None else {"template_gradient": template_gradient}
    for value in search_radii:
        radius = _plain_int(value, "search radius")
        attempted.append(radius)
        last = match_seeded_subset(
            reference,
            current,
            reference_center_xy,
            seed_displacement_xy,
            subset_size=subset_size,
            search_radius=radius,
            capture_radius=capture_radius,
            subpixel_method=subpixel_method,
            subpixel_offset=subpixel_offset,
            capture_origin_xy=capture_origin_xy,
            **warp,
        )
        if last.success or last.status != "best_peak_on_search_boundary":
            break
    return ExpandedSubsetMatch(last, tuple(attempted))


def match_progressive_point(
    reference: np.ndarray,
    current: np.ndarray,
    reference_center_xy: Sequence[float],
    *,
    subset_sequence: Sequence[int],
    capture_radius: int,
    refine_search_radii: Sequence[int],
    subpixel_method: str,
    subpixel_offset: SubpixelOffset,
    predicted_displacement_xy: Optional[Sequence[float]] = None,
    template_gradient: Optional[Sequence[float]] = None,
) -> ProgressivePointMatch:
    """Follow a descending subset-size sequence at one reference coordinate.

    The first subset searches the full capture range; each subsequent subset
    uses the preceding displacement as its seed. The final size is the target.
    On failure, return the last accepted result, or no displacement if the
    first subset failed. This function does not perform the engine's fallback.

    Without ``predicted_displacement_xy`` the capture range is centred on the
    reference coordinate. A prediction ``(x, y)`` in pixels seeds the first
    subset and centres the capture range of every stage on the reference
    coordinate plus the prediction, rounded to whole pixels; ``(0, 0)`` gives
    the same result as None. Returned displacements stay relative to the
    reference coordinate.

    ``template_gradient`` (du/dx, du/dy, dv/dx, dv/dy) warps the reference
    template of every stage, including the attempts with an expanded radius,
    by these gradients before the translation-only search
    (match_seeded_subset); None matches the plain templates.
    """
    sequence = tuple(_plain_int(value, "subset sequence item")
                     for value in subset_sequence)
    if not sequence:
        return ProgressivePointMatch(False, "empty_subset_sequence")
    # Only a warped template passes the keyword, so other calls stay as they were.
    warp = {} if template_gradient is None else {"template_gradient": template_gradient}

    first_seed: Tuple[float, float] = (0.0, 0.0)
    origin: Tuple[int, int] = (0, 0)
    if predicted_displacement_xy is not None:
        if len(predicted_displacement_xy) != 2:
            return ProgressivePointMatch(False, "invalid_prediction")
        predicted_x = float(predicted_displacement_xy[0])
        predicted_y = float(predicted_displacement_xy[1])
        if not (math.isfinite(predicted_x) and math.isfinite(predicted_y)):
            return ProgressivePointMatch(False, "nonfinite_prediction")
        first_seed = (predicted_x, predicted_y)
        if len(reference_center_xy) == 2:
            center_x = float(reference_center_xy[0])
            center_y = float(reference_center_xy[1])
            if math.isfinite(center_x) and math.isfinite(center_y):
                # The same rounding as the search centre of match_seeded_subset,
                # so the first stage searches exactly the capture range.
                cx, cy = int(round(center_x)), int(round(center_y))
                origin = (int(round(cx + predicted_x)) - cx,
                          int(round(cy + predicted_y)) - cy)
        # Otherwise match_seeded_subset reports the invalid centre.

    first = match_seeded_subset(
        reference,
        current,
        reference_center_xy,
        first_seed,
        subset_size=sequence[0],
        search_radius=int(capture_radius),
        capture_radius=int(capture_radius),
        subpixel_method=subpixel_method,
        subpixel_offset=subpixel_offset,
        capture_origin_xy=origin,
        **warp,
    )
    if not first.success or first.displacement_xy is None:
        return ProgressivePointMatch(
            False,
            f"subset_{sequence[0]}:{first.status}",
        )

    seed = first.displacement_xy
    last_success = first
    completed = [sequence[0]]
    all_attempts = []
    expansion_count = 0
    for subset in sequence[1:]:
        expanded = match_seeded_subset_with_expansion(
            reference,
            current,
            reference_center_xy,
            seed,
            subset_size=subset,
            search_radii=refine_search_radii,
            capture_radius=capture_radius,
            subpixel_method=subpixel_method,
            subpixel_offset=subpixel_offset,
            capture_origin_xy=origin,
            **warp,
        )
        all_attempts.append(expanded.attempted_radii)
        expansion_count += expanded.boundary_expansion_count
        candidate = expanded.match
        if not candidate.success or candidate.displacement_xy is None:
            return ProgressivePointMatch(
                False,
                f"subset_{subset}:{candidate.status}",
                displacement_xy=seed,
                correlation=float(last_success.correlation),
                selected_subset_size=int(completed[-1]),
                completed_subsets=tuple(completed),
                attempted_refine_radii=tuple(all_attempts),
                boundary_expansion_count=expansion_count,
            )
        completed.append(subset)
        seed = candidate.displacement_xy
        last_success = candidate

    return ProgressivePointMatch(
        True,
        "ok",
        displacement_xy=seed,
        correlation=float(last_success.correlation),
        selected_subset_size=int(completed[-1]),
        completed_subsets=tuple(completed),
        attempted_refine_radii=tuple(all_attempts),
        boundary_expansion_count=expansion_count,
    )
