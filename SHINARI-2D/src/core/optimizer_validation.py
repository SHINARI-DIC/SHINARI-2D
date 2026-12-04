"""Deterministic, image-based calibration cases for DIC optimisation.

The generators deform an input reference image using an analytic displacement
field.  The resulting synthetic pairs allow comparison with known displacement
and strain; interpolation and image quantisation still affect their intensities.
Assessing measurement errors on synthetic images with known analytic
deformations adapts the idea of Bornert et al. (2009),
https://doi.org/10.1007/s11340-008-9204-7 (independent implementation).

Coordinates follow :class:`~src.core.dic_engine.DICResult`: ``x`` increases to
the right, ``y`` downwards, and ``u``/``v`` are displacements in pixels from a
reference point ``p`` to its deformed location ``q = p + (u(p), v(p))``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
from scipy.ndimage import fourier_shift, map_coordinates


ROI = Tuple[int, int, int, int]
Pair = Tuple[float, float]


@dataclass(frozen=True)
class DisplacementTruth:
    """Analytic translation plus a smooth two-dimensional sinusoidal field.

    With ``px = 2*pi*(x-origin_x)/period_x`` and likewise for ``py``::

        u = offset_x + amplitude_x * sin(px) * cos(py)
        v = offset_y + amplitude_y * cos(px) * sin(py)

    Coordinates, offsets, amplitudes, and periods are in pixels.  Setting both
    amplitudes to zero gives a uniform translation.
    """

    offset: Pair
    amplitude: Pair
    origin: Pair
    period: Pair

    def displacement(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return analytic ``(u, v)`` at reference coordinates ``(x, y)``."""
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        )
        px, py = self._phase(x_arr, y_arr)
        u = self.offset[0] + self.amplitude[0] * np.sin(px) * np.cos(py)
        v = self.offset[1] + self.amplitude[1] * np.cos(px) * np.sin(py)
        return u, v

    def gradients(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``du/dx, du/dy, dv/dx, dv/dy`` at reference coordinates."""
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        )
        px, py = self._phase(x_arr, y_arr)
        kx = 2.0 * np.pi / self.period[0]
        ky = 2.0 * np.pi / self.period[1]
        sx, cx = np.sin(px), np.cos(px)
        sy, cy = np.sin(py), np.cos(py)
        du_dx = self.amplitude[0] * kx * cx * cy
        du_dy = -self.amplitude[0] * ky * sx * sy
        dv_dx = -self.amplitude[1] * kx * sx * sy
        dv_dy = self.amplitude[1] * ky * cx * cy
        return du_dx, du_dy, dv_dx, dv_dy

    def engineering_strain(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return analytic small-strain ``(exx, eyy, exy)`` truth (``exy`` is tensor shear)."""
        du_dx, du_dy, dv_dx, dv_dy = self.gradients(x, y)
        return du_dx, dv_dy, 0.5 * (du_dy + dv_dx)

    def _phase(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return (
            2.0 * np.pi * (x - self.origin[0]) / self.period[0],
            2.0 * np.pi * (y - self.origin[1]) / self.period[1],
        )


@dataclass(frozen=True)
class LocalContactTruth:
    """Analytic, local contact-like displacement and strain field.

    With ``X = x - center_x``, ``Y = y - center_y`` and radius ``r``::

        E = exp(-(X**2 + Y**2) / (2*r**2))
        A = peak_strain * r
        u = A * (X/r) * E
        v = -A * E

    The horizontal normal strain at the contact centre is exactly
    ``du/dx = peak_strain``.  The Gaussian envelope makes the field local while
    retaining closed-form displacement gradients and small-strain components.
    Coordinates and radius are in pixels.  This is a synthetic field, not a
    contact-mechanics solution.
    """

    center: Pair
    radius: float
    peak_strain: float

    @property
    def offset(self) -> Pair:
        """Zero far-field translation, used as the inverse-warp initial guess."""
        return (0.0, 0.0)

    def displacement(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return analytic ``(u, v)`` at reference coordinates ``(x, y)``."""
        xx, yy, envelope = self._local_coordinates(x, y)
        amplitude = self.peak_strain * self.radius
        u = amplitude * (xx / self.radius) * envelope
        v = -amplitude * envelope
        return u, v

    def gradients(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return exact ``du/dx, du/dy, dv/dx, dv/dy`` gradients."""
        xx, yy, envelope = self._local_coordinates(x, y)
        inv_r = 1.0 / self.radius
        xr = xx * inv_r
        yr = yy * inv_r
        strain = self.peak_strain
        du_dx = strain * envelope * (1.0 - xr * xr)
        du_dy = -strain * envelope * xr * yr
        dv_dx = strain * envelope * xr
        dv_dy = strain * envelope * yr
        return du_dx, du_dy, dv_dx, dv_dy

    def engineering_strain(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return analytic small-strain ``(exx, eyy, exy)`` truth (``exy`` is tensor shear)."""
        du_dx, du_dy, dv_dx, dv_dy = self.gradients(x, y)
        return du_dx, dv_dy, 0.5 * (du_dy + dv_dx)

    def _local_coordinates(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        )
        xx = x_arr - self.center[0]
        yy = y_arr - self.center[1]
        radius_sq = self.radius * self.radius
        envelope = np.exp(-(xx * xx + yy * yy) / (2.0 * radius_sq))
        return xx, yy, envelope


# ``LocalContactTruth.peak_strain`` is the signed centre ``exx``.
AnalyticTruth = Union[DisplacementTruth, LocalContactTruth]


@dataclass(frozen=True)
class CalibrationCase:
    """Image pair, analytic displacement field, and evaluation region.

    ``roi`` is ``(x, y, width, height)`` in pixels.  Strain uses the small-strain
    tensor, with ``exy = (du/dy + dv/dx) / 2``.
    """

    name: str
    reference: np.ndarray
    deformed: np.ndarray
    roi: ROI
    truth: AnalyticTruth
    signal_fraction: float = 0.0

    def displacement_at(
        self, ref_x: np.ndarray, ref_y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self.truth.displacement(ref_x, ref_y)

    def strain_at(
        self, ref_x: np.ndarray, ref_y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.truth.engineering_strain(ref_x, ref_y)

    def evaluation_mask(self, ref_x: np.ndarray, ref_y: np.ndarray) -> np.ndarray:
        """Return points carrying enough declared strain signal to evaluate.

        Cases with ``signal_fraction <= 0`` retain every point.  Local
        cases compare the Frobenius norm of the analytic small-strain tensor
        against ``abs(peak_strain) * signal_fraction``.  Tensor shear is counted
        twice because ``exy`` is tensor shear rather than engineering ``gamma``.
        """
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(ref_x, dtype=np.float64),
            np.asarray(ref_y, dtype=np.float64),
        )
        if self.signal_fraction <= 0.0:
            return np.ones(x_arr.shape, dtype=bool)
        exx, eyy, exy = self.strain_at(x_arr, y_arr)
        magnitude = np.sqrt(exx * exx + eyy * eyy + 2.0 * exy * exy)
        peak_strain = abs(float(getattr(self.truth, "peak_strain", float("nan"))))
        if not np.isfinite(peak_strain) or peak_strain <= 0.0:
            raise ValueError(
                "finite non-zero truth.peak_strain is required when signal_fraction is non-zero"
            )
        return np.isfinite(magnitude) & (
            magnitude >= peak_strain * self.signal_fraction
        )


def make_translation_case(
    reference: np.ndarray,
    roi: Optional[ROI] = None,
    shift: Pair = (0.37, -0.43),
) -> CalibrationCase:
    """Create a uniform-translation case using a Fourier shift.

    ``shift`` is ``(dx, dy)`` in pixels.  Reflection padding places the periodic
    Fourier boundary outside the original image.  The output retains the input
    dtype; integer intensities are rounded and clipped to that dtype's range.
    """
    ref = _validate_reference(reference)
    valid_roi = _normalise_roi(roi, ref.shape[:2])
    dx, dy = _finite_pair("shift", shift)
    pad = max(16, int(np.ceil(max(abs(dx), abs(dy)))) + 8)
    shifted = _fourier_translate(ref, dx=dx, dy=dy, pad=pad)
    truth = DisplacementTruth(
        offset=(dx, dy), amplitude=(0.0, 0.0),
        origin=(float(valid_roi[0]), float(valid_roi[1])), period=(1.0, 1.0),
    )
    return CalibrationCase("translation", ref.copy(), shifted, valid_roi, truth)


def make_sinusoidal_case(
    reference: np.ndarray,
    roi: Optional[ROI] = None,
    offset: Pair = (0.23, -0.19),
    amplitude: Pair = (0.55, 0.45),
    period: Optional[Pair] = None,
    interpolation_order: int = 5,
) -> CalibrationCase:
    """Create a smooth non-uniform case with analytic displacement and strain.

    Deformed pixels are generated by solving the inverse material mapping
    ``q = p + d(p)`` with Newton iterations, then sampling the reference at
    ``p`` using a spline of ``interpolation_order`` (1 to 5, default 5).
    Displacement is defined at the reference coordinate ``p``, so sampling
    directly at ``q-d(q)`` would use a different deformation mapping.
    """
    ref = _validate_reference(reference)
    valid_roi = _normalise_roi(roi, ref.shape[:2])
    off = _finite_pair("offset", offset)
    amp = _finite_pair("amplitude", amplitude)
    if period is None:
        per = (float(max(valid_roi[2], 8)), float(max(valid_roi[3], 8)))
    else:
        per = _finite_pair("period", period)
    if per[0] <= 0.0 or per[1] <= 0.0:
        raise ValueError("period values must be positive")
    order = int(interpolation_order)
    if order != interpolation_order or not 1 <= order <= 5:
        raise ValueError("interpolation_order must be an integer from 1 to 5")

    truth = DisplacementTruth(
        offset=off,
        amplitude=amp,
        origin=(float(valid_roi[0]), float(valid_roi[1])),
        period=per,
    )
    _check_invertible(truth)
    deformed = _warp_material_field(ref, truth, interpolation_order=order)
    return CalibrationCase("sinusoidal", ref.copy(), deformed, valid_roi, truth)


def make_local_contact_case(
    reference: np.ndarray,
    roi: Optional[ROI] = None,
    center: Optional[Pair] = None,
    radius: float = 20.0,
    peak_strain: float = 0.01,
    signal_fraction: float = 0.05,
    interpolation_order: int = 5,
    name: Optional[str] = None,
) -> CalibrationCase:
    """Create a local contact-like known-displacement calibration case.

    ``radius`` is the Gaussian scale in pixels.  ``peak_strain`` is the exact
    centre value of ``exx`` (a signed dimensionless strain), while the peak
    centre displacement magnitude is ``abs(peak_strain * radius)``.  If
    ``center`` is omitted, the geometric centre of the ROI's pixel centres is
    used.  This synthetic field is defined by :class:`LocalContactTruth`.

    Only points whose analytic small-strain tensor magnitude is at least
    ``signal_fraction * abs(peak_strain)`` are selected by
    :meth:`CalibrationCase.evaluation_mask`.  A fraction of zero selects all
    points; the result evaluator restricts finite coordinates to the ROI.
    """
    ref = _validate_reference(reference)
    valid_roi = _normalise_roi(roi, ref.shape[:2])
    x0, y0, width, height = valid_roi
    if center is None:
        centre = (
            float(x0) + 0.5 * float(width - 1),
            float(y0) + 0.5 * float(height - 1),
        )
    else:
        centre = _finite_pair("center", center)
    if not (
        x0 <= centre[0] < x0 + width
        and y0 <= centre[1] < y0 + height
    ):
        raise ValueError("center must lie inside roi")

    radius_px = float(radius)
    if not np.isfinite(radius_px) or radius_px <= 0.0:
        raise ValueError("radius must be finite and positive")
    centre_strain = float(peak_strain)
    if not np.isfinite(centre_strain) or centre_strain == 0.0:
        raise ValueError("peak_strain must be finite and non-zero")
    fraction = float(signal_fraction)
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("signal_fraction must be finite and between 0 and 1")
    order = int(interpolation_order)
    if order != interpolation_order or not 1 <= order <= 5:
        raise ValueError("interpolation_order must be an integer from 1 to 5")

    truth = LocalContactTruth(
        center=centre,
        radius=radius_px,
        peak_strain=centre_strain,
    )
    _check_local_invertible(truth)
    deformed = _warp_material_field(ref, truth, interpolation_order=order)
    case_name = name or f"local_contact_r{radius_px:g}"
    return CalibrationCase(
        case_name,
        ref.copy(),
        deformed,
        valid_roi,
        truth,
        signal_fraction=fraction,
    )


def add_independent_gaussian_noise(
    case: CalibrationCase,
    sigma: float,
    *,
    seed: int,
    name: Optional[str] = None,
    reference_seed: Optional[int] = None,
    shared_colour_noise: bool = False,
) -> CalibrationCase:
    """Return a deterministic noise variant of a calibration case.

    Add zero-mean Gaussian samples to the deformed image, with standard
    deviation ``sigma`` in image-intensity units and the supplied random seed.
    By default the reference is unchanged, so any noise already in the
    reference is warped into the deformed image and stays common to both.
    ``reference_seed`` also adds an independent sample, drawn from that seed,
    to the reference, as a camera adds new noise to every exposure.  It must
    differ from ``seed``.  With ``shared_colour_noise`` one sample per pixel is
    added to all BGR channels, so product grayscale conversion (weights summing
    to one) keeps the standard deviation ``sigma``; independent channel samples
    shrink it to about 0.67 ``sigma``.  BGRA alpha is unchanged.  Integer
    output is rounded and clipped, which can change the final noise
    distribution.
    """
    std = float(sigma)
    if not np.isfinite(std) or std < 0.0:
        raise ValueError("sigma must be finite and non-negative")
    seed_value = int(seed)
    reference_seed_value = None if reference_seed is None else int(reference_seed)
    if reference_seed_value is not None and reference_seed_value == seed_value:
        raise ValueError("reference_seed must differ from seed")
    noisy = _with_gaussian_noise(
        case.deformed, std, seed_value, shared_colour_noise=shared_colour_noise)
    reference = (
        np.asarray(case.reference).copy()
        if reference_seed_value is None
        else _with_gaussian_noise(
            case.reference, std, reference_seed_value,
            shared_colour_noise=shared_colour_noise)
    )
    return CalibrationCase(
        name or f"{case.name}_noisy",
        reference,
        noisy,
        case.roi,
        case.truth,
        signal_fraction=case.signal_fraction,
    )


def _with_gaussian_noise(
    image: np.ndarray,
    std: float,
    seed: int,
    *,
    shared_colour_noise: bool,
) -> np.ndarray:
    """Return ``image`` plus seeded Gaussian noise in its own dtype."""
    target = np.asarray(image)
    noisy = target.astype(np.float64, copy=True)
    if std > 0.0:
        rng = np.random.default_rng(seed)
        colour = noisy.ndim == 3 and noisy.shape[2] in (3, 4)
        if colour and shared_colour_noise:
            sample = rng.normal(0.0, std, noisy.shape[:2])
            noisy[..., :3] += sample[..., None]
        elif noisy.ndim == 3 and noisy.shape[2] == 4:
            noisy[..., :3] += rng.normal(0.0, std, noisy[..., :3].shape)
        else:
            noisy += rng.normal(0.0, std, noisy.shape)
    return _restore_dtype(noisy, target.dtype)


def _validate_reference(reference: np.ndarray) -> np.ndarray:
    ref = np.asarray(reference)
    if ref.ndim not in (2, 3) or (
        ref.ndim == 3 and ref.shape[2] not in (3, 4)
    ):
        raise ValueError(
            "reference must be grayscale, BGR, or BGRA"
        )
    if ref.shape[0] < 2 or ref.shape[1] < 2:
        raise ValueError("reference image must be at least 2x2 pixels")
    if not np.issubdtype(ref.dtype, np.number) or np.issubdtype(ref.dtype, np.complexfloating):
        raise TypeError("reference must have a real numeric dtype")
    if not np.all(np.isfinite(ref)):
        raise ValueError("reference contains non-finite values")
    return ref


def _normalise_roi(roi: Optional[ROI], shape: Tuple[int, int]) -> ROI:
    height, width = shape
    if roi is None:
        return (0, 0, width, height)
    if len(roi) != 4:
        raise ValueError("roi must be (x, y, width, height)")
    vals = tuple(int(value) for value in roi)
    if any(float(value) != integer for value, integer in zip(roi, vals)):
        raise ValueError("roi values must be integers")
    x, y, roi_width, roi_height = vals
    if x < 0 or y < 0 or roi_width <= 0 or roi_height <= 0:
        raise ValueError("roi must have a non-negative origin and positive size")
    if x + roi_width > width or y + roi_height > height:
        raise ValueError("roi extends outside the reference image")
    return vals


def _finite_pair(name: str, values: Pair) -> Pair:
    if len(values) != 2:
        raise ValueError(f"{name} must contain two values")
    pair = (float(values[0]), float(values[1]))
    if not np.all(np.isfinite(pair)):
        raise ValueError(f"{name} values must be finite")
    return pair


def _restore_dtype(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        values = np.clip(np.rint(values), info.min, info.max)
    return values.astype(dtype, copy=False)


def _fourier_translate(image: np.ndarray, dx: float, dy: float, pad: int) -> np.ndarray:
    pad_spec = ((pad, pad), (pad, pad))
    if image.ndim == 3:
        pad_spec += ((0, 0),)
    padded = np.pad(image.astype(np.float64), pad_spec, mode="reflect")
    out = np.empty_like(padded)
    channels = (None,) if image.ndim == 2 else range(image.shape[2])
    for channel in channels:
        plane = padded if channel is None else padded[..., channel]
        shifted_spectrum = fourier_shift(np.fft.fftn(plane), shift=(dy, dx))
        shifted = np.fft.ifftn(shifted_spectrum).real
        if channel is None:
            out[...] = shifted
        else:
            out[..., channel] = shifted
    cropped = out[pad:pad + image.shape[0], pad:pad + image.shape[1]]
    return _restore_dtype(cropped, image.dtype)


def _check_invertible(truth: DisplacementTruth) -> None:
    # Sample one phase cycle independently of the image-pixel spacing.
    # This finite grid checks determinant values, not every position in the field.
    phase = np.linspace(0.0, 1.0, 129, endpoint=False)
    xs = truth.origin[0] + truth.period[0] * phase
    ys = truth.origin[1] + truth.period[1] * phase
    xx, yy = np.meshgrid(xs, ys)
    du_dx, du_dy, dv_dx, dv_dy = truth.gradients(xx, yy)
    determinant = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx
    if not np.all(np.isfinite(determinant)) or float(np.min(determinant)) <= 0.05:
        raise ValueError(
            "displacement field failed the sampled Jacobian determinant check")


def _check_local_invertible(truth: LocalContactTruth) -> None:
    # Sample +/-6 Gaussian scales independently of image size, including the
    # centre.  The finite grid does not prove invertibility between samples.
    local = np.linspace(-6.0, 6.0, 193)
    xx, yy = np.meshgrid(
        truth.center[0] + truth.radius * local,
        truth.center[1] + truth.radius * local,
    )
    du_dx, du_dy, dv_dx, dv_dy = truth.gradients(xx, yy)
    determinant = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx
    if not np.all(np.isfinite(determinant)) or float(np.min(determinant)) <= 0.05:
        raise ValueError(
            "displacement field failed the sampled Jacobian determinant check")


def _inverse_material_coordinates(
    truth: AnalyticTruth, shape: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    height, width = shape
    qx, qy = np.meshgrid(
        np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
    )
    # Start Newton iteration by subtracting the uniform translation component.
    px = qx - truth.offset[0]
    py = qy - truth.offset[1]
    converged = np.zeros(shape, dtype=bool)
    for _ in range(15):
        u, v = truth.displacement(px, py)
        du_dx, du_dy, dv_dx, dv_dy = truth.gradients(px, py)
        rx = px + u - qx
        ry = py + v - qy
        j11, j12 = 1.0 + du_dx, du_dy
        j21, j22 = dv_dx, 1.0 + dv_dy
        determinant = j11 * j22 - j12 * j21
        if not np.all(np.isfinite(determinant)) or np.any(np.abs(determinant) < 1e-12):
            raise RuntimeError("inverse displacement Jacobian became singular")
        step_x = (j22 * rx - j12 * ry) / determinant
        step_y = (-j21 * rx + j11 * ry) / determinant
        px -= step_x
        py -= step_y
        converged = np.maximum(np.abs(step_x), np.abs(step_y)) < 1e-10
        if bool(np.all(converged)):
            break
    if not bool(np.all(converged)):
        raise RuntimeError("inverse displacement mapping did not converge")
    return px, py


def _warp_material_field(
    image: np.ndarray,
    truth: AnalyticTruth,
    *,
    interpolation_order: int = 5,
) -> np.ndarray:
    px, py = _inverse_material_coordinates(truth, image.shape[:2])
    coordinates = np.stack((py, px), axis=0)
    if image.ndim == 2:
        warped = map_coordinates(
            image.astype(np.float64), coordinates, order=interpolation_order,
            mode="reflect", prefilter=True,
        )
    else:
        warped = np.empty(image.shape, dtype=np.float64)
        for channel in range(image.shape[2]):
            warped[..., channel] = map_coordinates(
                image[..., channel].astype(np.float64), coordinates,
                order=interpolation_order,
                mode="reflect", prefilter=True,
            )
    return _restore_dtype(warped, image.dtype)


__all__ = [
    "AnalyticTruth",
    "CalibrationCase",
    "DisplacementTruth",
    "LocalContactTruth",
    "add_independent_gaussian_noise",
    "make_local_contact_case",
    "make_sinusoidal_case",
    "make_translation_case",
]
