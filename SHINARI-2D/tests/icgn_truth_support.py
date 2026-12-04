"""Exact-truth speckle image pairs for subpixel and IC-GN accuracy audits.

Both images of a pair are samples of one continuous speckle field
``F(x, y)``.  Neither image is made by interpolating or warping the other,
so the displacement between them is known exactly and does not depend on
any interpolation scheme under test.  Only NumPy is used.

Coordinates
    ``x`` is the column and ``y`` the row coordinate in pixels.  Pixel
    ``(i, j)`` (row ``i``, column ``j``) is centred at ``(x, y) = (j, i)``,
    as for the subset centres and ``u`` (columns) / ``v`` (rows) of
    ``src.core.dic_engine``.

Speckle field
    ``F(x, y) = sum_k a_k exp(-((x - x_k)^2 + (y - y_k)^2) / (2 s_k^2))``
    with K isotropic Gaussians.  The centres are uniform over the image
    extended by ``margin`` pixels on every side, so the texture is
    statistically uniform up to and past the border; the standard deviations
    ``s_k`` are uniform in ``sigma_range`` (default 1.2-2.5 px, FWHM
    2.8-5.9 px) and the amplitudes ``a_k`` uniform in ``amplitude_range``.
    ``K = round(density * extended area)``.  A term is dropped where its
    exponent exceeds ``CUTOFF_EXPONENT`` = 18 (r > 6 s_k); the neglected
    tail is below exp(-18) = 1.5e-8 of ``a_k``, far below one grey level.
    The cutoff is part of the definition, so F is one fixed function that is
    evaluated exactly (to float64 rounding) at any real coordinates.  Each
    term's spectrum is ``exp(-s_k^2 |k|^2 / 2)``; at the Nyquist frequency of
    one axis (pi rad/px) it is at most exp(-1.2^2 pi^2 / 2) = 8.2e-4 of its
    zero-frequency value, so aliasing of the sampled images is small but not
    zero.

Deformation (``TruthCase``)
    A material point at reference position ``X`` moves to
    ``x = X + d(X)``.  The truth displacement is affine about a centre ``c``:
    ``d(X) = t + G (X - c)`` with ``G = [[du/dx, du/dy], [dv/dx, dv/dy]]``.
    The current scene is ``F(phi^-1(x))`` with
    ``phi^-1(x) = c + (I + G)^-1 (x - c - t)``; a pure translation uses
    ``phi^-1(x) = x - t`` exactly.  Hence ``I_ref(i, j) = F(j, i)`` and,
    for a translation ``(u, v)``, ``I_cur(i, j) = F(j - u, i - v)``.  The
    truth function returned by ``TruthImageGenerator.pair`` evaluates
    ``d`` at reference coordinates, e.g. at the reference subset centres.

Pixel integration (``supersample``)
    The camera is approximated by averaging the scene over an ``n x n``
    grid of sub-cell centres inside each pixel, offsets
    ``(m + 0.5) / n - 0.5`` for ``m = 0..n-1`` along each axis (n = 3:
    -1/3, 0, +1/3), i.e. the midpoint rule for the unit pixel box.  The
    sub-samples are taken in current-image coordinates (``x + offset``) and
    then mapped by ``phi^-1``.  For a translation this filter is
    shift-invariant, so the displacement truth stays exact.  For the affine
    case the box seen in reference coordinates is distorted by ``(I+G)^-1``
    (strain of order 0.4 %), a centred symmetric change of blur that
    introduces no displacement offset.  ``supersample=1`` is point sampling.

Quantization
    ``grey = offset + gain * F_pixel`` with ``offset = 20`` and
    ``gain = 215 / max(F_pixel of the noise-free reference image)``, so the
    reference spans 20..235.  The same ``offset`` and ``gain`` are applied
    to every current image of the generator.  Optional noise is added in
    grey levels, then ``np.rint`` (round half to even) and
    ``np.clip(.., 0, 255)`` produce ``uint8``.

Noise
    ``noise_sigma`` (grey levels, default 0) adds independent Gaussian noise
    to the reference and current image.  ``SeedSequence(noise_seed)`` is
    spawned into two streams, the first for the reference and the second for
    the current image, so a given ``noise_seed`` always gives the same
    reference noise.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

DEFAULT_SEED = 20261006
DEFAULT_SHAPE = (512, 512)
DEFAULT_DENSITY = 0.03            # Gaussian centres per square pixel
DEFAULT_SIGMA_RANGE = (1.2, 2.5)  # standard deviation [px]
DEFAULT_AMPLITUDE_RANGE = (0.4, 1.0)
DEFAULT_MARGIN = 32.0             # centre domain extension beyond the image [px]
DEFAULT_SUPERSAMPLE = 3
CUTOFF_EXPONENT = 18.0            # drop a term where r^2 / (2 s^2) > 18 (r > 6 s)
GREY_OFFSET = 20.0
GREY_SPAN = 215.0
_TILE = 16.0                      # evaluation tile [px]; does not change the result

DisplacementFunction = Callable[[Any, Any], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True, eq=False)
class SpeckleField:
    """Sum of truncated isotropic Gaussians; call it with real coordinates."""

    centre_x: np.ndarray
    centre_y: np.ndarray
    sigma: np.ndarray
    amplitude: np.ndarray
    domain: tuple[float, float, float, float]  # x_min, x_max, y_min, y_max of the centres
    _inv_two_sigma2: np.ndarray = field(init=False, repr=False)
    reach: float = field(init=False)

    def __post_init__(self) -> None:
        arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in
                  (self.centre_x, self.centre_y, self.sigma, self.amplitude)]
        if len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 1:
            raise ValueError("speckle parameters must be 1-D arrays of one length")
        if arrays[0].size == 0 or not np.all(arrays[2] > 0):
            raise ValueError("speckle field needs at least one positive-width term")
        for name, value in zip(("centre_x", "centre_y", "sigma", "amplitude"), arrays):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        inv = 1.0 / (2.0 * arrays[2] * arrays[2])
        inv.setflags(write=False)
        object.__setattr__(self, "_inv_two_sigma2", inv)
        object.__setattr__(
            self, "reach", float(np.sqrt(2.0 * CUTOFF_EXPONENT) * arrays[2].max()))

    @property
    def size(self) -> int:
        return int(self.centre_x.size)

    def covers(self, x: Any, y: Any) -> bool:
        """True if every point is at least ``reach`` inside the centre domain.

        Such points receive contributions from the full, statistically
        uniform set of terms (no texture fade towards the domain edge).
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        x0, x1, y0, y1 = self.domain
        return bool(
            x.size == 0 or (
                x.min() >= x0 + self.reach and x.max() <= x1 - self.reach
                and y.min() >= y0 + self.reach and y.max() <= y1 - self.reach))

    def __call__(self, x: Any, y: Any) -> np.ndarray:
        """Evaluate F at broadcastable coordinate arrays (float64 result)."""
        xa, ya = np.broadcast_arrays(np.asarray(x, dtype=np.float64),
                                     np.asarray(y, dtype=np.float64))
        shape = xa.shape
        xf = xa.ravel()
        yf = ya.ravel()
        out = np.zeros(xf.size, dtype=np.float64)
        if xf.size == 0:
            return out.reshape(shape)
        if not (np.all(np.isfinite(xf)) and np.all(np.isfinite(yf))):
            raise ValueError("speckle field coordinates must be finite")
        # Group points by square tiles and evaluate each tile against the
        # terms that can reach it.  Each point sums exactly the terms within
        # their own cutoff, whatever tile it falls in.
        tx = np.floor(xf / _TILE).astype(np.int64)
        ty = np.floor(yf / _TILE).astype(np.int64)
        tx -= tx.min()
        ty -= ty.min()
        key = ty * (int(tx.max()) + 1) + tx
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        bounds = np.concatenate((
            [0], np.flatnonzero(sorted_key[1:] != sorted_key[:-1]) + 1,
            [sorted_key.size]))
        gx, gy, reach = self.centre_x, self.centre_y, self.reach
        for start, stop in zip(bounds[:-1], bounds[1:]):
            idx = order[start:stop]
            px = xf[idx]
            py = yf[idx]
            sel = np.flatnonzero(
                (gx >= px.min() - reach) & (gx <= px.max() + reach)
                & (gy >= py.min() - reach) & (gy <= py.max() + reach))
            if sel.size == 0:
                continue
            dx = px[:, None] - gx[sel]
            dy = py[:, None] - gy[sel]
            exponent = (dx * dx + dy * dy) * self._inv_two_sigma2[sel]
            terms = np.where(exponent <= CUTOFF_EXPONENT, np.exp(-exponent), 0.0)
            out[idx] = (terms * self.amplitude[sel]).sum(axis=1)
        return out.reshape(shape)


def make_speckle_field(
    shape: tuple[int, int] = DEFAULT_SHAPE,
    *,
    seed: int = DEFAULT_SEED,
    density: float = DEFAULT_DENSITY,
    sigma_range: tuple[float, float] = DEFAULT_SIGMA_RANGE,
    amplitude_range: tuple[float, float] = DEFAULT_AMPLITUDE_RANGE,
    margin: float = DEFAULT_MARGIN,
) -> SpeckleField:
    """Draw a random field for an image of ``shape = (rows, cols)``.

    ``numpy.random.default_rng(seed)`` draws, in this order, the centre x,
    centre y, standard deviation and amplitude arrays (``uniform`` each).
    """
    rows, cols = (int(shape[0]), int(shape[1]))
    if rows < 1 or cols < 1 or density <= 0 or margin < 0:
        raise ValueError("invalid speckle field geometry")
    x0, x1 = -float(margin), cols - 1.0 + float(margin)
    y0, y1 = -float(margin), rows - 1.0 + float(margin)
    count = max(1, int(round(float(density) * (x1 - x0) * (y1 - y0))))
    rng = np.random.default_rng(seed)
    centre_x = rng.uniform(x0, x1, count)
    centre_y = rng.uniform(y0, y1, count)
    sigma = rng.uniform(float(sigma_range[0]), float(sigma_range[1]), count)
    amplitude = rng.uniform(float(amplitude_range[0]), float(amplitude_range[1]), count)
    return SpeckleField(centre_x, centre_y, sigma, amplitude, (x0, x1, y0, y1))


def pixel_offsets(supersample: int) -> np.ndarray:
    """Sub-cell centre offsets ``(m + 0.5) / n - 0.5`` inside one pixel."""
    n = int(supersample)
    if n < 1:
        raise ValueError("supersample must be >= 1")
    return (np.arange(n, dtype=np.float64) + 0.5) / n - 0.5


def _identity_map(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x, y


def render(
    speckle: SpeckleField,
    inverse_map: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    shape: tuple[int, int],
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> np.ndarray:
    """Pixel image (float64) of the scene ``F(inverse_map(x, y))``.

    Each pixel is the mean over the ``supersample**2`` sub-cell centres
    ``(j + ox, i + oy)``; see the module docstring.
    """
    rows, cols = (int(shape[0]), int(shape[1]))
    offsets = pixel_offsets(supersample)
    oy, ox = np.meshgrid(offsets, offsets, indexing="ij")
    xs = np.arange(cols, dtype=np.float64)[None, None, :] + ox.reshape(-1, 1, 1)
    ys = np.arange(rows, dtype=np.float64)[None, :, None] + oy.reshape(-1, 1, 1)
    xs, ys = np.broadcast_arrays(xs, ys)
    sx, sy = inverse_map(xs, ys)
    if not speckle.covers(sx, sy):
        raise ValueError(
            "image samples come within the cutoff reach of the speckle domain "
            "edge; increase the field margin")
    return speckle(sx, sy).mean(axis=0)


def _fraction_label(value: float) -> str:
    frac = Fraction(value).limit_denominator(64)
    if float(frac) != value:
        return f"{value:g}"
    return str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"


@dataclass(frozen=True)
class TruthCase:
    """Known deformation ``d(X) = t + G (X - c)`` of the reference scene."""

    name: str
    label: str
    translation: tuple[float, float]
    gradient: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))
    centre: tuple[float, float] = (0.0, 0.0)

    @classmethod
    def make_translation(cls, u: float, v: float) -> "TruthCase":
        return cls(
            name=f"translation_u{u:.3f}_v{v:.3f}",
            label=f"T({_fraction_label(u)}, {_fraction_label(v)})",
            translation=(float(u), float(v)),
        )

    @property
    def kind(self) -> str:
        return "affine" if any(g != 0.0 for row in self.gradient for g in row) else "translation"

    def displacement(self, x_ref: Any, y_ref: Any) -> tuple[np.ndarray, np.ndarray]:
        """Truth ``(u, v)`` at reference coordinates (broadcast float64 arrays)."""
        xr, yr = np.broadcast_arrays(np.asarray(x_ref, dtype=np.float64),
                                     np.asarray(y_ref, dtype=np.float64))
        (a, b), (c, d) = self.gradient
        tu, tv = self.translation
        if self.kind == "translation":
            return np.full(xr.shape, tu), np.full(yr.shape, tv)
        dx = xr - self.centre[0]
        dy = yr - self.centre[1]
        return tu + a * dx + b * dy, tv + c * dx + d * dy

    def inverse_map(self, x_cur: Any, y_cur: Any) -> tuple[np.ndarray, np.ndarray]:
        """Reference coordinates ``phi^-1(x)`` of current-image coordinates."""
        x = np.asarray(x_cur, dtype=np.float64)
        y = np.asarray(y_cur, dtype=np.float64)
        tu, tv = self.translation
        if self.kind == "translation":
            return x - tu, y - tv
        (a, b), (c, d) = self.gradient
        m00, m01, m10, m11 = 1.0 + a, b, c, 1.0 + d
        det = m00 * m11 - m01 * m10
        if not det > 0.0:
            raise ValueError("affine map must preserve orientation")
        rx = x - self.centre[0] - tu
        ry = y - self.centre[1] - tv
        return (self.centre[0] + (m11 * rx - m01 * ry) / det,
                self.centre[1] + (-m10 * rx + m00 * ry) / det)

    def as_dict(self) -> dict[str, Any]:
        (a, b), (c, d) = self.gradient
        return {
            "name": self.name,
            "label": self.label,
            "kind": self.kind,
            "translation_uv_px": list(self.translation),
            "gradient": {"du_dx": a, "du_dy": b, "dv_dx": c, "dv_dy": d},
            "centre_xy_px": list(self.centre),
            "definition": "d(X) = t + G (X - c) at reference coordinates X",
        }


TRANSLATION_PHASES = (0.0, 0.125, 0.25, 0.375, 0.5)
AFFINE_GRADIENT = ((0.004, 0.002), (0.0, -0.003))   # [[du/dx, du/dy], [dv/dx, dv/dy]]
AFFINE_TRANSLATION = (0.3, 0.2)


def standard_cases(shape: tuple[int, int] = DEFAULT_SHAPE) -> list[TruthCase]:
    """Five same-phase translations, (1/4, 0), (0, 1/4) and the affine case.

    The affine centre is the image centre ``((cols-1)/2, (rows-1)/2)``, so
    ``AFFINE_TRANSLATION`` is the displacement there.
    """
    rows, cols = (int(shape[0]), int(shape[1]))
    cases = [TruthCase.make_translation(p, p) for p in TRANSLATION_PHASES]
    cases.append(TruthCase.make_translation(0.25, 0.0))
    cases.append(TruthCase.make_translation(0.0, 0.25))
    (a, b), (c, d) = AFFINE_GRADIENT
    cases.append(TruthCase(
        name="affine",
        label=(f"affine du/dx={a:g} du/dy={b:g} dv/dx={c:g} dv/dy={d:g} "
               f"t=({AFFINE_TRANSLATION[0]:g}, {AFFINE_TRANSLATION[1]:g})"),
        translation=AFFINE_TRANSLATION,
        gradient=AFFINE_GRADIENT,
        centre=((cols - 1) / 2.0, (rows - 1) / 2.0),
    ))
    return cases


@dataclass(frozen=True)
class IntensityScaling:
    """Linear grey mapping ``offset + gain * F`` followed by rint and clip."""

    offset: float
    gain: float

    def to_uint8(self, values: np.ndarray, noise: np.ndarray | None = None) -> np.ndarray:
        grey = self.offset + self.gain * np.asarray(values, dtype=np.float64)
        if noise is not None:
            grey = grey + noise
        return np.clip(np.rint(grey), 0.0, 255.0).astype(np.uint8)


class TruthImageGenerator:
    """One speckle field, its reference image and current images per case."""

    def __init__(
        self,
        shape: tuple[int, int] = DEFAULT_SHAPE,
        *,
        seed: int = DEFAULT_SEED,
        supersample: int = DEFAULT_SUPERSAMPLE,
        density: float = DEFAULT_DENSITY,
        sigma_range: tuple[float, float] = DEFAULT_SIGMA_RANGE,
        amplitude_range: tuple[float, float] = DEFAULT_AMPLITUDE_RANGE,
        margin: float = DEFAULT_MARGIN,
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self.seed = int(seed)
        self.supersample = int(supersample)
        self.density = float(density)
        self.sigma_range = (float(sigma_range[0]), float(sigma_range[1]))
        self.amplitude_range = (float(amplitude_range[0]), float(amplitude_range[1]))
        self.margin = float(margin)
        self.field = make_speckle_field(
            self.shape, seed=self.seed, density=self.density,
            sigma_range=self.sigma_range, amplitude_range=self.amplitude_range,
            margin=self.margin)
        self.reference_float = render(self.field, _identity_map, self.shape, self.supersample)
        self.reference_float.setflags(write=False)
        peak = float(self.reference_float.max())
        if not peak > 0.0:
            raise ValueError("reference field has no positive intensity")
        self.scaling = IntensityScaling(offset=GREY_OFFSET, gain=GREY_SPAN / peak)

    def current_float(self, case: TruthCase) -> np.ndarray:
        """Noise-free current pixel image (float64, before grey scaling)."""
        return render(self.field, case.inverse_map, self.shape, self.supersample)

    def _noise(self, noise_sigma: float, noise_seed: int | None):
        if float(noise_sigma) == 0.0:
            return None, None
        if float(noise_sigma) < 0.0:
            raise ValueError("noise_sigma must be >= 0")
        if noise_seed is None:
            raise ValueError("noise_seed is required when noise_sigma > 0")
        ref_seq, cur_seq = np.random.SeedSequence(int(noise_seed)).spawn(2)
        sigma = float(noise_sigma)
        return (np.random.default_rng(ref_seq).normal(0.0, sigma, self.shape),
                np.random.default_rng(cur_seq).normal(0.0, sigma, self.shape))

    def pair(
        self,
        case: TruthCase,
        *,
        noise_sigma: float = 0.0,
        noise_seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, DisplacementFunction]:
        """Return ``(reference_uint8, current_uint8, truth_displacement)``.

        ``truth_displacement(x_ref, y_ref) -> (u, v)`` is ``case.displacement``.
        """
        ref_noise, cur_noise = self._noise(noise_sigma, noise_seed)
        reference = self.scaling.to_uint8(self.reference_float, ref_noise)
        current = self.scaling.to_uint8(self.current_float(case), cur_noise)
        return reference, current, case.displacement

    def describe(self) -> dict[str, Any]:
        return {
            "field": "sum of truncated isotropic Gaussians (tests/icgn_truth_support.py)",
            "shape_rows_cols": list(self.shape),
            "seed": self.seed,
            "terms": self.field.size,
            "density_per_px2": self.density,
            "sigma_range_px": list(self.sigma_range),
            "amplitude_range": list(self.amplitude_range),
            "centre_domain_margin_px": self.margin,
            "cutoff_exponent": CUTOFF_EXPONENT,
            "supersample_per_axis": self.supersample,
            "pixel_offsets_px": pixel_offsets(self.supersample).tolist(),
            "grey_offset": self.scaling.offset,
            "grey_gain": self.scaling.gain,
            "quantization": "uint8(clip(rint(offset + gain * F_pixel + noise), 0, 255))",
        }


def generate_pair(
    case: TruthCase,
    *,
    shape: tuple[int, int] = DEFAULT_SHAPE,
    seed: int = DEFAULT_SEED,
    supersample: int = DEFAULT_SUPERSAMPLE,
    noise_sigma: float = 0.0,
    noise_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, DisplacementFunction]:
    """Convenience wrapper: ``TruthImageGenerator(...).pair(case, ...)``."""
    generator = TruthImageGenerator(shape, seed=seed, supersample=supersample)
    return generator.pair(case, noise_sigma=noise_sigma, noise_seed=noise_seed)
