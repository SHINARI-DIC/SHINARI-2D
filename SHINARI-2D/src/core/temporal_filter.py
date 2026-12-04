"""Temporal filtering of displacement and strain time series.

Selected filters run along axis 0 in this order: linear detrending, Hampel-style
spike replacement, median, moving average, high-pass, then low-pass. Volumes have
shape (frames, grid rows, grid columns); each grid point is processed separately.

The screens no longer offer detrending or high-pass filtering: they erase
constant and linearly growing displacement, which is accumulated deformation.
apply_temporal_filter skips both when recompute_strain_from_displacement=True.

The sequence API leaves input results unchanged. It filters displacement and
either filters strain independently or rebuilds strain from filtered displacement
or stored local gradients. Correlation is unchanged. See apply_temporal_filter
for coordinate updates, processing labels, and the conditions that skip filtering.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

from .dic_engine import (
    DICResult,
    inplane_jacobian_from_gradients,
    result_reference_grid_spacing,
    strain_fields_and_jacobian_from_displacement,
    strain_tensor_from_gradients,
)

logger = logging.getLogger(__name__)


# ============================================================
# Parameters
# ============================================================

@dataclass
class TemporalFilterParameters:
    """Temporal-filter settings.

    ``enabled=False`` bypasses the pipeline. Each ``*_on`` flag selects a stage;
    window sizes count temporal samples. ``butter_order`` is the single-pass
    design order, while the GUI uses its default value.
    """

    enabled: bool = False

    # --- Pre-processing ---
    detrend_on: bool = False
    """Removes the linear trend via ``scipy.signal.detrend(axis=0)``.
    Not set by the screens; skipped when strain is rebuilt consistently
    from displacement.
    """

    hampel_on: bool = False
    hampel_window: int = 7
    """Hampel-style spike filter using rolling medians; see :func:`_hampel_3d`.
    ``hampel_window`` is the window size (pts, odd recommended; if even, +1 is applied).
    A window longer than the series is reduced to the largest usable odd size.
    """
    hampel_n_sigma: float = 3.0
    """Multiplier of the local scale estimate; default 3.0."""

    median_on: bool = False
    median_window: int = 5
    """Median window (pts, odd recommended; capped to the usable series length)."""

    # --- Frequency filters ---
    moving_avg_on: bool = False
    moving_avg_window: int = 5
    """Moving-average window size (pts)."""

    highpass_on: bool = False
    highpass_hz: float = 1.0
    """Single-pass Butterworth high-pass cutoff frequency [Hz].
    Not set by the screens; skipped when strain is rebuilt consistently
    from displacement.
    """

    lowpass_on: bool = False
    lowpass_hz: float = 100.0
    """Single-pass Butterworth low-pass cutoff frequency [Hz]."""

    butter_order: int = 4
    """Single-pass Butterworth order; forward-backward filtering doubles it."""

    def has_active_filter(self) -> bool:
        """Return whether any filter is active.

        If all are OFF, filter application can be skipped and the original DICResult
        returned as-is.
        """
        return any([
            self.detrend_on, self.hampel_on, self.median_on,
            self.moving_avg_on, self.highpass_on, self.lowpass_on,
        ])

    def cache_key(self) -> Tuple:
        """Hash key for cache invalidation."""
        return (
            self.enabled,
            self.detrend_on,
            self.hampel_on, self.hampel_window, self.hampel_n_sigma,
            self.median_on, self.median_window,
            self.moving_avg_on, self.moving_avg_window,
            self.highpass_on, self.highpass_hz,
            self.lowpass_on, self.lowpass_hz,
            self.butter_order,
        )


# ============================================================
# Internal: sequential filter pipeline for a single 3D array (T, H, W)
# ============================================================

def _apply_filters_to_volume(
    arr: np.ndarray,
    params: TemporalFilterParameters,
    fps: float,
    guard_dc: bool = False,
) -> np.ndarray:
    """Filter a (frames, grid rows, grid columns) array along time.

    Non-finite samples are temporarily filled by linear interpolation; gaps at
    either end use the nearest finite value. Entirely missing series use zero
    internally. Original non-finite positions are restored as NaN afterward.
    Fewer than three frames are returned unchanged.

    ``guard_dc=True`` skips detrending and high-pass filtering to retain the
    constant and linear displacement components. apply_temporal_filter passes
    True in displacement-consistent mode; apply_to_1d_series forwards its own
    guard_dc argument. The default is False.
    """
    out = arr.astype(np.float64, copy=True)

    # Interpolate missing values for filtering, then restore their positions as NaN.
    nan_mask = ~np.isfinite(out)
    if nan_mask.any():
        flat = out.reshape(out.shape[0], -1)
        flat_mask = nan_mask.reshape(nan_mask.shape[0], -1)
        time_index = np.arange(out.shape[0], dtype=np.float64)
        for column in range(flat.shape[1]):
            missing = flat_mask[:, column]
            if not missing.any():
                continue
            valid = ~missing
            if valid.any():
                flat[missing, column] = np.interp(
                    time_index[missing], time_index[valid], flat[valid, column]
                )
            else:
                flat[:, column] = 0.0
        out = flat.reshape(out.shape)

    T = out.shape[0]
    if T < 3:
        # This pipeline skips sequences with fewer than three frames.
        return arr

    # 1. Remove the linear trend unless constant/trend components are protected.
    if params.detrend_on and not guard_dc:
        try:
            out = signal.detrend(out, axis=0, type="linear")
        except Exception as exc:
            logger.warning("Detrend スキップ: %s", exc)

    # 2. Hampel-style spike detection and median replacement
    if params.hampel_on:
        out = _hampel_3d(out, params.hampel_window, params.hampel_n_sigma)

    # 3. Median
    if params.median_on:
        win = _bounded_odd_window(params.median_window, T)
        if win >= 3:
            try:
                out = median_filter(out, size=(win, 1, 1), mode="nearest")
            except Exception as exc:
                logger.warning("Median スキップ: %s", exc)

    # 4. Moving average. Even windows have a half-frame center offset toward
    # earlier samples with SciPy origin=0; preserve the requested window width.
    if params.moving_avg_on:
        win = max(2, int(params.moving_avg_window))
        win = min(win, T)
        try:
            out = uniform_filter1d(out, size=win, axis=0, mode="nearest")
        except Exception as exc:
            logger.warning("MovingAvg スキップ: %s", exc)

    # 5. High-pass filtering, unless constant/trend components are protected.
    if params.highpass_on and fps and fps > 0 and not guard_dc:
        out = _butter_filtfilt(out, params.highpass_hz, fps,
                               btype="high", order=params.butter_order)

    # 6. Lowpass (Butterworth filtfilt, axis=0)
    if params.lowpass_on and fps and fps > 0:
        out = _butter_filtfilt(out, params.lowpass_hz, fps,
                               btype="low", order=params.butter_order)

    # Restore NaN
    if nan_mask.any():
        out = np.where(nan_mask, np.nan, out)

    return out.astype(arr.dtype, copy=False)


def _odd_window(w: int) -> int:
    """Round an even window size up to odd (for the median filter)."""
    w = max(3, int(w))
    return w if w % 2 == 1 else w + 1


def _bounded_odd_window(w: int, length: int) -> int:
    """Return an odd filter window that fits the available time series."""
    length = max(0, int(length))
    if length < 3:
        return 0
    max_odd = length if length % 2 == 1 else length - 1
    return min(_odd_window(w), max_odd)


NYQUIST_CLAMP_RATIO = 0.99
"""A Butterworth cutoff is limited to this fraction of the Nyquist frequency."""


def effective_cutoff_hz(cutoff_hz: float, fs: float) -> float:
    """Return the cutoff actually used for sampling frequency ``fs``.

    ``scipy.signal.butter`` rejects a normalized cutoff of 1 or more, so a cutoff
    above ``NYQUIST_CLAMP_RATIO`` of the Nyquist frequency is lowered to that
    value. Non-positive inputs are returned unchanged (the stage is skipped).
    """
    nyq = 0.5 * float(fs)
    fc = float(cutoff_hz)
    if fc <= 0 or nyq <= 0:
        return fc
    return min(fc, nyq * NYQUIST_CLAMP_RATIO)


def clamped_frequency_cutoffs(
    params: "TemporalFilterParameters", fps: Optional[float],
) -> List[Dict[str, Any]]:
    """List the active Highpass/Lowpass cutoffs that are lowered near Nyquist.

    Each entry has ``filter`` (``"highpass"`` or ``"lowpass"``),
    ``requested_hz``, ``used_hz`` and ``nyquist_hz``. The list is empty when no
    cutoff is changed, including when ``fps`` is unset and the frequency
    filters are skipped. The values match what :func:`_butter_filtfilt` uses.
    """
    fs = float(fps) if fps and fps > 0 else 0.0
    if not params.enabled or fs <= 0:
        return []
    out: List[Dict[str, Any]] = []
    for name, active, cutoff in (
        ("highpass", params.highpass_on, params.highpass_hz),
        ("lowpass", params.lowpass_on, params.lowpass_hz),
    ):
        if not active or float(cutoff) <= 0:
            continue
        used = effective_cutoff_hz(cutoff, fs)
        if used < float(cutoff):
            out.append({
                "filter": name,
                "requested_hz": float(cutoff),
                "used_hz": float(used),
                "nyquist_hz": 0.5 * fs,
            })
    return out


def _butter_filtfilt(
    arr: np.ndarray, cutoff_hz: float, fs: float, btype: str, order: int,
) -> np.ndarray:
    """Apply a Butterworth filter forward and backward along axis 0.

    The single-pass design cutoff is limited to 99% of fs/2. The two passes give
    zero-phase filtering with twice the design order; the combined amplitude
    response is squared. Finite-series edge effects remain possible.
    """
    nyq = 0.5 * fs
    fc = float(cutoff_hz)
    if fc <= 0 or nyq <= 0:
        return arr
    fc = effective_cutoff_hz(fc, fs)
    try:
        sos = signal.butter(order, fc / nyq, btype=btype, output="sos")
        # Limit the extension length to one less than the available frame count.
        default_pad = 3 * (2 * len(sos) + 1)
        padlen = min(default_pad, max(0, int(arr.shape[0]) - 1))
        return signal.sosfiltfilt(sos, arr, axis=0, padlen=padlen)
    except Exception as exc:
        logger.warning("Butterworth %s スキップ (fc=%g, fs=%g): %s",
                       btype, fc, fs, exc)
        return arr


def _hampel_3d(
    arr: np.ndarray, window: int, n_sigma: float,
) -> np.ndarray:
    """Replace spikes using two successive rolling-median operations.

    With nearest-value padding, compute::

        med = median_filter(arr, size=(W, 1, 1))
        scale = 1.4826 * median_filter(abs(arr - med), size=(W, 1, 1))

    Values farther than ``n_sigma * scale`` from ``med`` are replaced by ``med``.
    Near-zero scale uses a floating-point tolerance instead of that threshold.
    The factor 1.4826 comes from the normal-distribution scaling of median
    absolute deviation (MAD). Here residuals use each sample's rolling median,
    so this is a Hampel-style approximation rather than a MAD recomputed about
    one common median within every window.

    References: Hampel-type identification, Hampel (1974),
    https://doi.org/10.1080/01621459.1974.10482962 (idea adapted); the factor
    1.4826, Rousseeuw & Croux (1993),
    https://doi.org/10.1080/01621459.1993.10476408.
    """
    T = arr.shape[0]
    win = _bounded_odd_window(window, T)
    if win < 3:
        return arr
    try:
        med = median_filter(arr, size=(win, 1, 1), mode="nearest")
        mad = median_filter(np.abs(arr - med), size=(win, 1, 1), mode="nearest")
        sigma = 1.4826 * mad
        threshold = float(n_sigma) * sigma
        deviation = np.abs(arr - med)
        # Near-zero estimated scale uses a magnitude-relative rounding tolerance.
        tol = np.finfo(np.asarray(arr).dtype).eps * np.maximum(1.0, np.abs(med))
        outlier = np.where(
            sigma > 1e-12, deviation > threshold, deviation > tol
        )
        out = np.where(outlier, med, arr)
        return out
    except Exception as exc:
        logger.warning("Hampel スキップ: %s", exc)
        return arr


# ============================================================
# Public API
# ============================================================

def apply_to_1d_series(
    series: np.ndarray,
    params: TemporalFilterParameters,
    fps: Optional[float] = None,
    guard_dc: bool = False,
) -> np.ndarray:
    """Filter one time series, for example a selected subset's preview.

    ``series`` is flattened and converted to float64. ``fps`` is the sampling
    frequency in Hz; frequency-filter stages are skipped when it is absent
    or non-positive. The returned array has the flattened input length. Disabled
    or inactive settings return a copy; fewer than three samples stay unchanged.
    ``guard_dc=True`` skips detrending and high-pass filtering to retain constant
    and linear components; its default False preserves independent filtering.
    """
    arr = np.asarray(series, dtype=np.float64).ravel()
    if not params.enabled or not params.has_active_filter():
        return arr.copy()
    # Reshape into a (T, 1, 1) volume, run through the existing pipeline, then flatten back
    vol = arr.reshape(-1, 1, 1)
    filtered = _apply_filters_to_volume(
        vol, params, float(fps or 0.0), guard_dc=bool(guard_dc))
    return np.asarray(filtered).ravel()


def apply_temporal_filter(
    results: List[DICResult],
    params: TemporalFilterParameters,
    fps: Optional[float] = None,
    recompute_strain_from_displacement: bool = False,
    step_size: float = 1.0,
    displacement_smoothing_sigma: float = 0.0,
    strain_window: int = 1,
    disp_reg_lambda: float = 0.0,
    measure: str = "engineering",
) -> List[DICResult]:
    """Filter displacement and strain at each grid point over time.

    Parameters
    ----------
    results : List[DICResult]
        Results with matching grid shapes and corresponding grid points. Empty
        sequences and sequences shorter than three frames are returned unchanged.
    params : TemporalFilterParameters
        Selected filter stages. Disabled or inactive settings return the input.
    fps : float or None
        Sampling frequency of this result sequence [Hz]. If absent or non-positive,
        requested frequency-filter stages are skipped and a warning is logged.
        A protected high-pass stage does not request a sampling frequency.
    recompute_strain_from_displacement : bool
        False filters displacement and strain independently and leaves grid
        coordinates unchanged. True rebuilds strain and the in-plane deformation
        determinant: grid-based strain uses filtered displacement; strain from
        stored IC-GN local gradients uses those gradients filtered separately.
        The latter path requires complete, consistently marked gradient fields.
        True also updates tracked grid coordinates using the displacement change.
        It skips detrending and high-pass filtering for both displacement and
        local gradients, logging one warning if either is selected. If no
        other stage can run, it returns the input list itself.
    step_size : float
        Reference-grid spacing [image pixels] for grid-based differentiation.
        Use the spacing from the source analysis. muDIC results use their stored
        reference coordinates to determine spacing, with this value as fallback.
    displacement_smoothing_sigma : float
        Gaussian standard deviation [grid cells] before grid-based differentiation.
    strain_window : int
        Spatial differentiation window width [grid points]. Values of 1 or less
        use finite differences; odd values of 3 or more use local plane fits.
    disp_reg_lambda : float
        Displacement regularization strength before grid-based differentiation;
        zero disables it. These three spatial settings do not alter stored
        IC-GN local gradients.
    measure : str
        Strain measure used when rebuilding strain; it must match the intended
        analysis measure. Ignored when strain is filtered independently.

    Returns
    -------
    List[DICResult]
        New result objects when filtering proceeds; input arrays are not modified.
        Correlation is preserved. Backend labels gain ``+tfilter`` or
        ``+tfilter(disp)``. Independent strain filtering clears local-gradient and
        deformation-determinant metadata; rebuilding computes matching metadata.

    Notes
    -----
    The filter order is defined in the module description. Detrending and
    high-pass filtering remove constant or slowly varying deformation components.
    Filtering can change genuine temporal variations as well as noise.
    """
    if not results:
        return results
    if not params.enabled or not params.has_active_filter():
        return results
    guard_dc = bool(recompute_strain_from_displacement)
    if guard_dc and (params.detrend_on or params.highpass_on):
        logger.warning(
            "変位ベース整合フィルタ: Detrend/Highpass は変位に適用しません（累積変形＝信号を消すため）。strain も変位由来なので影響しません。"
        )
    if len(results) < 3:
        logger.info("時間方向フィルタ: フレーム数 %d は短すぎるためスキップ。",
                    len(results))
        return results

    highpass_runs = params.highpass_on and not guard_dc
    frequency_requested = highpass_runs or params.lowpass_on
    if frequency_requested and not (fps and fps > 0):
        logger.warning(
            "時間方向フィルタ: fps 未指定のため Highpass/Lowpass はスキップされる。"
        )
    fps_eff = float(fps) if fps and fps > 0 else 0.0

    # Determine whether any unprotected stage can run with this sampling rate.
    has_effective_consistency_filter = any((
        params.detrend_on and not guard_dc,
        params.hampel_on,
        params.median_on,
        params.moving_avg_on,
        highpass_runs and fps_eff > 0,
        params.lowpass_on and fps_eff > 0,
    ))
    if not has_effective_consistency_filter:
        if frequency_requested and fps_eff <= 0:
            logger.warning(
                "変位ベース整合フィルタ: サンプリング周波数が無効なため、"
                "周波数フィルタを適用せず元の結果を返します。"
            )
        return results

    postprocess_requested = (float(displacement_smoothing_sigma) > 0.0
                            or int(strain_window) >= 3 or float(disp_reg_lambda) > 0.0)
    affine_flags = [bool(getattr(r, "strain_from_affine", False))
                    and not (postprocess_requested
                             and str(r.backend or "").lower().startswith("mudic"))
                    for r in results]
    affine_mode = recompute_strain_from_displacement and any(affine_flags)
    affine_filtered = None
    if affine_mode:
        affine_names = (
            "affine_dudx", "affine_dudy", "affine_dvdx", "affine_dvdy")
        if not all(affine_flags) or any(
            getattr(r, name, None) is None
            for r in results for name in affine_names
        ):
            raise ValueError(
                "局所変形勾配由来のひずみ情報が時系列内で欠落または混在しています"
            )
        # Filter stored local gradients to retain the original strain source.
        affine_filtered = tuple(
            _apply_filters_to_volume(
                np.stack([getattr(r, name) for r in results], axis=0),
                params, fps_eff, guard_dc=guard_dc,
            )
            for name in affine_names
        )

    # Displacement volume (T, H, W). Displacement is always a filter target.
    u_vol = np.stack([r.displacements[..., 0] for r in results], axis=0)
    v_vol = np.stack([r.displacements[..., 1] for r in results], axis=0)

    logger.info(
        "時間方向フィルタ適用: %d frames, shape=(%d, %d), fps=%g, filters=%s, "
        "disp_consistent=%s",
        len(results), u_vol.shape[1], u_vol.shape[2], fps_eff,
        _active_filter_summary(params), recompute_strain_from_displacement,
    )

    # Preserve accumulated deformation when rebuilding strain consistently.
    u_f = _apply_filters_to_volume(u_vol, params, fps_eff,
                                   guard_dc=guard_dc)
    v_f = _apply_filters_to_volume(v_vol, params, fps_eff,
                                   guard_dc=guard_dc)

    if recompute_strain_from_displacement:
        # Rebuild strain from filtered displacement or filtered local gradients.
        fallback_step = float(step_size) if step_size and step_size > 0 else 1.0
        out: List[DICResult] = []
        for i, r in enumerate(results):
            uf = u_f[i]
            vf = v_f[i]
            # The caller supplies the strain measure for reconstruction.
            if affine_filtered is not None:
                gradients_f = tuple(a[i] for a in affine_filtered)
                exx_f2, eyy_f2, exy_f2 = strain_tensor_from_gradients(
                    *gradients_f, measure=measure)
                jacobian_f2 = inplane_jacobian_from_gradients(*gradients_f)
            else:
                step = result_reference_grid_spacing(r, fallback_step)
                exx_f2, eyy_f2, exy_f2, jacobian_f2 = (
                    strain_fields_and_jacobian_from_displacement(
                    uf, vf, step,
                    measure=measure,
                    displacement_smoothing_sigma=displacement_smoothing_sigma,
                    strain_window=strain_window,
                    disp_reg_lambda=disp_reg_lambda,
                    reference_x=(r.ref_x if str(r.backend or "").lower().startswith("mudic") else None),
                    reference_y=(r.ref_y if str(r.backend or "").lower().startswith("mudic") else None),
                    )
                )
            # Keep the tracked position consistent with the filtered displacement too: grid_new = grid - u_in + u_f
            u_in = np.asarray(r.displacements[..., 0], dtype=np.float64)
            v_in = np.asarray(r.displacements[..., 1], dtype=np.float64)
            gx_candidate = (np.asarray(r.grid_x, dtype=np.float64)
                            - np.where(np.isfinite(u_in), u_in, 0.0) + uf)
            gy_candidate = (np.asarray(r.grid_y, dtype=np.float64)
                            - np.where(np.isfinite(v_in), v_in, 0.0) + vf)
            # A rejected point has no tracked destination. Preserve its last
            # known centre instead of turning grid/ref coordinates into NaN.
            gx_new = np.where(np.isfinite(uf), gx_candidate, r.grid_x)
            gy_new = np.where(np.isfinite(vf), gy_candidate, r.grid_y)
            new_r = dataclasses.replace(
                r,
                displacements=np.stack([uf, vf], axis=-1),
                exx=exx_f2.astype(r.exx.dtype, copy=False),
                eyy=eyy_f2.astype(r.eyy.dtype, copy=False),
                exy=exy_f2.astype(r.exy.dtype, copy=False),
                grid_x=gx_new.astype(r.grid_x.dtype, copy=False),
                grid_y=gy_new.astype(r.grid_y.dtype, copy=False),
                backend=(r.backend or "") + "+tfilter(disp)",
                rematch_evidence=None,
                affine_dudx=(affine_filtered[0][i]
                             if affine_filtered is not None else None),
                affine_dudy=(affine_filtered[1][i]
                             if affine_filtered is not None else None),
                affine_dvdx=(affine_filtered[2][i]
                             if affine_filtered is not None else None),
                affine_dvdy=(affine_filtered[3][i]
                             if affine_filtered is not None else None),
                strain_from_affine=affine_filtered is not None,
                inplane_jacobian=jacobian_f2,
            )
            out.append(new_r)
        return out

    # Default mode: filter strain independently of displacement.
    exx_f = _apply_filters_to_volume(
        np.stack([r.exx for r in results], axis=0), params, fps_eff)
    eyy_f = _apply_filters_to_volume(
        np.stack([r.eyy for r in results], axis=0), params, fps_eff)
    exy_f = _apply_filters_to_volume(
        np.stack([r.exy for r in results], axis=0), params, fps_eff)

    out: List[DICResult] = []
    for i, r in enumerate(results):
        disp = np.stack([u_f[i], v_f[i]], axis=-1)
        new_r = dataclasses.replace(
            r,
            displacements=disp,
            exx=exx_f[i],
            eyy=eyy_f[i],
            exy=exy_f[i],
            backend=(r.backend or "") + "+tfilter",
            rematch_evidence=None,
            affine_dudx=None,
            affine_dudy=None,
            affine_dvdx=None,
            affine_dvdy=None,
            strain_from_affine=False,
            inplane_jacobian=None,
        )
        out.append(new_r)
    return out


def _active_filter_summary(p: TemporalFilterParameters) -> str:
    """Return a summary string of active filters, for logging."""
    parts = []
    if p.detrend_on:
        parts.append("detrend")
    if p.hampel_on:
        parts.append(f"hampel(w={p.hampel_window},k={p.hampel_n_sigma})")
    if p.median_on:
        parts.append(f"median(w={p.median_window})")
    if p.moving_avg_on:
        parts.append(f"MA(w={p.moving_avg_window})")
    if p.highpass_on:
        parts.append(f"HP({p.highpass_hz}Hz)")
    if p.lowpass_on:
        parts.append(f"LP({p.lowpass_hz}Hz)")
    return ",".join(parts) if parts else "none"
