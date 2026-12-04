"""CuPy CUDA matcher for fixed-reference zero-mean normalized cross-correlation."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from .capability import probe_cuda
from .contracts import CompactZNCCResult, ZNCCGeometry
from .errors import (
    CUDAUnavailableError,
    UnsupportedWorkloadError,
    ZNCCCapacityError,
    ZNCCExecutionError,
    ZNCCInitializationError,
)
from .reference import (
    matchable_mask_and_bounds,
    rounded_centers,
    verify_ambiguous_with_opencv,
)


@dataclass(frozen=True)
class FusedZNCCOptions:
    """Configure CUDA launches and optional OpenCV recomputation.

    The low-texture threshold and the correlation thresholds are dimensionless;
    no threshold depends on the intensity scale of the input. Flat reference
    subsets return a score of 1; this score does not establish a uniquely
    identifiable displacement.
    """

    device_index: int = 0
    threads_per_block: int = 256
    verify_ambiguous_with_opencv: bool = False
    track_outside_max: bool = False
    # A window whose variance is at most this fraction of its sum of squares is re-evaluated in double precision (stable_corr).
    min_window_variance_fraction: float = 1.0e-4
    # Peak-score cutoff for the low-variance candidate scan; the windows it looks for are already re-evaluated by stable_corr.
    min_safe_peak_correlation: float = 0.5
    # Best/second-best score-gap threshold for optional OpenCV recomputation.
    ambiguity_tolerance: float = 5.0e-4
    # Near-zero threshold for the absolute values in the five-point cross.
    cross_verification_threshold: float = 1.0e-3
    # Recompute at most max(64, ceil(valid_subset_count * fraction)) subsets.
    max_cpu_verification_fraction: float = 0.10
    cpu_verifier_workers: int = 8
    # Reference subsets prepared per GPU batch during initialization.
    template_prepare_chunk: int = 4096
    # Horizontally adjacent candidates evaluated per CUDA thread. Zero selects
    # the width from the response size and threads per block. The width only
    # changes the shared-memory load schedule, not the per-candidate arithmetic.
    tile_width: int = 0
    # Auto retains shared memory where it fits. Global uses bounded patch
    # workspace with the identical per-candidate arithmetic and reductions.
    patch_storage: str = "auto"
    patch_workspace_bytes: int = 64 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.threads_per_block not in (128, 256, 512, 1024):
            raise ValueError("threads_per_block must be 128, 256, 512, or 1024")
        if not isinstance(self.track_outside_max, bool):
            raise ValueError("track_outside_max must be a bool")
        if not isinstance(self.verify_ambiguous_with_opencv, bool):
            raise ValueError("verify_ambiguous_with_opencv must be a bool")
        if not (0.0 <= self.min_window_variance_fraction < 1.0):
            raise ValueError("min_window_variance_fraction must be within [0, 1)")
        if not (-1.0 <= self.min_safe_peak_correlation <= 1.0):
            raise ValueError("min_safe_peak_correlation must be within [-1, 1]")
        if not np.isfinite(self.ambiguity_tolerance) or self.ambiguity_tolerance < 0:
            raise ValueError("ambiguity_tolerance must be finite and non-negative")
        if (
            not np.isfinite(self.cross_verification_threshold)
            or self.cross_verification_threshold < 0
        ):
            raise ValueError(
                "cross_verification_threshold must be finite and non-negative"
            )
        if not 0.0 <= self.max_cpu_verification_fraction <= 1.0:
            raise ValueError("max_cpu_verification_fraction must be within [0, 1]")
        if self.cpu_verifier_workers < 1:
            raise ValueError("cpu_verifier_workers must be positive")
        if self.template_prepare_chunk < 1:
            raise ValueError("template_prepare_chunk must be positive")
        if self.patch_storage not in ("auto", "shared", "global"):
            raise ValueError("patch_storage must be auto, shared, or global")
        if type(self.patch_workspace_bytes) is not int or self.patch_workspace_bytes < 1:
            raise ValueError("patch_workspace_bytes must be a positive integer")
        if (
            isinstance(self.tile_width, bool)
            or not isinstance(self.tile_width, int)
            or self.tile_width < 0
            or self.tile_width > 16
        ):
            raise ValueError("tile_width must be 0 (automatic) or within [1, 16]")


MIN_QUALIFIED_AMBIGUITY_TOLERANCE = 5.0e-4
MIN_QUALIFIED_CROSS_VERIFICATION_THRESHOLD = 1.0e-3


def is_fused_configuration_qualified(
    geometry: ZNCCGeometry,
    input_dtype: object,
    threads_per_block: int,
    ambiguity_tolerance: float = MIN_QUALIFIED_AMBIGUITY_TOLERANCE,
    cross_verification_threshold: float = (
        MIN_QUALIFIED_CROSS_VERIFICATION_THRESHOLD
    ),
) -> bool:
    """Check the input dtype, the thread count and the CPU-verifier threshold bounds."""
    try:
        dtype_name = np.dtype(input_dtype).name
    except Exception:
        return False
    if (
        not np.isfinite(cross_verification_threshold)
        or cross_verification_threshold
        < MIN_QUALIFIED_CROSS_VERIFICATION_THRESHOLD
    ):
        return False
    if (
        not np.isfinite(ambiguity_tolerance)
        or ambiguity_tolerance < MIN_QUALIFIED_AMBIGUITY_TOLERANCE
    ):
        return False
    return dtype_name == "float32" and int(threads_per_block) == 512


def window_is_low_texture(variance, sum_sq, fraction=1.0e-4):
    """Return the kernel's low-texture decision for one window (float32 arithmetic)."""
    v = np.float32(variance)
    return bool(v > np.float32(0.0) and v < np.float32(fraction) * np.float32(sum_sq))


def _require_cupy() -> Any:
    try:
        import cupy
    except Exception as exc:  # pragma: no cover - exercised on CPU-only installs
        raise CUDAUnavailableError(f"CuPy import failed: {exc}") from exc
    return cupy


def _tile_width(geometry: ZNCCGeometry, threads_per_block: int) -> int:
    """Return the automatic number of adjacent candidates per thread.

    Wide responses (at least eight candidates per thread) use eight so that
    one loaded patch segment and template value serve eight candidates;
    small responses use four to keep enough tiles for the block's threads.
    Measured on an RTX 4080 SUPER with 2048-square images: 17/50 kernels ran
    about 2.0x faster with eight, 21/12 kernels 1.1-1.6x faster with four.
    """
    candidates = geometry.response_size ** 2
    width = 8 if candidates >= 8 * int(threads_per_block) else 4
    return max(1, min(width, geometry.response_size))


def _kernel_source(
    geometry: ZNCCGeometry,
    *,
    tile_width: int,
    track_top_two: bool,
    min_window_variance_fraction: float,
    unroll_corr_at: bool,
    min_safe_peak_correlation: float,
    track_outside_max: bool = False,
    patch_storage: str = "shared",
) -> str:
    """Return the CUDA source for one block per subset.

    Each thread evaluates ``tile_width`` horizontally adjacent candidates per
    tile so that one shared-memory row segment and one template value serve
    several candidates. The arithmetic per candidate (subtract the patch
    offset, add, fmaf, fmaf, then the shared epilogue) is the same sequence as
    the scalar ``corr_at``; peaks, scores and five-point crosses are therefore
    bit-identical to a scalar evaluation. Equal scores select the smallest
    row-major index regardless of the tile schedule.
    """
    ss = geometry.subset_size
    p = geometry.patch_size
    m = geometry.response_size
    npx = ss * ss
    tx = int(tile_width)
    if tx < 1:
        raise ValueError("tile_width must be positive")
    if patch_storage not in ("shared", "global"):
        raise ValueError("kernel patch storage must be shared or global")
    outside_scan = """
    // Preserve the winning score while the same scratch array reduces the
    // maximum outside the selected peak's Chebyshev radius-three square.
    const float winning_score = shared_value[0];
    const int winning_index = shared_index[0];
    const int winning_x = winning_index % RESPONSE;
    const int winning_y = winning_index / RESPONSE;
    __syncthreads();
    float outside_value = -__int_as_float(0x7f800000);
    for (int candidate = tid; candidate < RESPONSE * RESPONSE;
         candidate += (int)blockDim.x) {
        const int px = candidate % RESPONSE;
        const int py = candidate / RESPONSE;
        if (px < b[0] || px >= b[1] || py < b[2] || py >= b[3]) continue;
        if (abs(px - winning_x) <= 3 && abs(py - winning_y) <= 3) continue;
        const float value = corr_at<false>(
            shared_patch, shared_template, inv_norm, tsum, patch_offset,
            candidate, nullptr);
        outside_value = fmaxf(outside_value, value);
    }
    shared_value[tid] = outside_value;
    __syncthreads();
    for (int stride = (int)blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            shared_value[tid] = fmaxf(shared_value[tid], shared_value[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) {
        outside_max[subset] = shared_value[0];
        shared_value[0] = winning_score;
    }
    __syncthreads();
""" if track_outside_max else ""
    source = f"""
#define SS {ss}
#define PATCH {p}
#define RESPONSE {m}
#define NPIX {npx}
#define TX {tx}
#define SEG (SS + TX - 1)
#define TILES_X ((RESPONSE + TX - 1) / TX)
#define TRACK_TOP_TWO {1 if track_top_two else 0}
#define MIN_WINDOW_VARIANCE_FRACTION {min_window_variance_fraction:.9e}f
#define MIN_SAFE_PEAK_CORRELATION {min_safe_peak_correlation:.9e}f

typedef float current_scalar_t;

// A low-variance window can lose all meaningful digits in float32
// sum(q*q)-sum(q)^2/N, even after the search-patch common mean is removed.
// Re-evaluate only those windows on CUDA, with a per-window anchor and double
// accumulators. The ordinary float32 route below retains its operation order.
__device__ __forceinline__ float stable_corr(
    const float* patch, const float* tmpl, const int candidate)
{{
    const int px = candidate % RESPONSE;
    const int py = candidate / RESPONSE;
    const double anchor = (double)patch[py * PATCH + px];
    double sum = 0.0, sq = 0.0, raw_sq = 0.0;
    double tsum = 0.0, tsq = 0.0, dot = 0.0;
    for (int yy = 0; yy < SS; ++yy) {{
        for (int xx = 0; xx < SS; ++xx) {{
            const double raw = (double)patch[(py + yy) * PATCH + px + xx];
            const double q = raw - anchor;
            const double t = (double)tmpl[yy * SS + xx];
            sum += q; sq += q * q; raw_sq += raw * raw;
            tsum += t; tsq += t * t; dot += q * t;
        }}
    }}
    const double tvar = tsq - tsum * tsum / (double)NPIX;
    if (tvar <= 0.0) return 1.0f;
    const double variance = sq - sum * sum / (double)NPIX;
    // OpenCV CCOEFF_NORMED defines a near-constant moving window as zero.
    const double floor = fmin(0.5, 10.0 * 1.1920928955078125e-7 * raw_sq);
    if (!(variance > floor)) return 0.0f;
    const double numerator = dot - sum * tsum / (double)NPIX;
    const double value = numerator / sqrt(variance * tvar);
    return isfinite(value) ? (float)fmax(-1.0, fmin(1.0, value)) : 0.0f;
}}

__device__ __forceinline__ bool needs_stable_corr(float sum, float sq)
{{
    // Include zero/negative rounded variance: those can hide a real texture.
    return isfinite(sq) && sq > 0.0f
        && sq - sum * sum / (float)NPIX <= MIN_WINDOW_VARIANCE_FRACTION * sq;
}}

// Shared epilogue: identical expression text for the scalar and tiled paths.
template <bool CHECK_LOW_VARIANCE>
__device__ __forceinline__ float finish_corr(
    float sum, float sum_sq, float numerator,
    const float template_inv_norm, const float template_sum,
    int* __restrict__ low_variance_detected)
{{
    numerator -= (sum / (float)NPIX) * template_sum;
    const float raw_variance = sum_sq - sum * sum / (float)NPIX;
    const float variance = raw_variance > 0.0f ? raw_variance : 0.0f;
    if (variance <= 0.0f) return 0.0f;
    if (CHECK_LOW_VARIANCE
        && variance < MIN_WINDOW_VARIANCE_FRACTION * sum_sq)
        *low_variance_detected = 1;
    // The template norm is fixed for the complete session. Its reciprocal
    // is prepared once with CuPy, so each candidate only needs a
    // reciprocal square root for the moving-window variance.
    float value = numerator * template_inv_norm * rsqrtf(variance);
    value = value < -1.0f ? -1.0f : (value > 1.0f ? 1.0f : value);
    return value == value ? value : 0.0f;
}}

template <bool CHECK_LOW_VARIANCE>
__device__ __forceinline__ float corr_at(
    const float* __restrict__ patch,
    const float* __restrict__ tmpl,
    const float template_inv_norm,
    const float template_sum,
    const float offset,
    const int candidate,
    int* __restrict__ low_variance_detected)
{{
    if (template_inv_norm <= 0.0f) return 1.0f;
    const int px = candidate % RESPONSE;
    const int py = candidate / RESPONSE;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    float numerator = 0.0f;
    {"#pragma unroll" if unroll_corr_at else ""}
    for (int yy = 0; yy < SS; ++yy) {{
        {"#pragma unroll" if unroll_corr_at else ""}
        for (int xx = 0; xx < SS; ++xx) {{
            const int k = yy * SS + xx;
            const float q = patch[(py + yy) * PATCH + (px + xx)] - offset;
            sum += q;
            sum_sq = fmaf(q, q, sum_sq);
            numerator = fmaf(q, tmpl[k], numerator);
        }}
    }}
    if (needs_stable_corr(sum, sum_sq))
        return stable_corr(patch, tmpl, candidate);
    return finish_corr<CHECK_LOW_VARIANCE>(
        sum, sum_sq, numerator, template_inv_norm, template_sum,
        low_variance_detected);
}}

__device__ __forceinline__ bool candidate_better(
    const float value, const int index,
    const float other_value, const int other_index)
{{
    return value > other_value || (value == other_value && index < other_index);
}}

#if TRACK_TOP_TWO
__device__ __forceinline__ void offer_top_two(
    const float value, const int index,
    float* best_value, int* best_index,
    float* second_value, int* second_index)
{{
    if (index == 2147483647) return;
    if (index == *best_index) {{
        if (value > *best_value) *best_value = value;
        return;
    }}
    if (index == *second_index) {{
        if (value > *second_value) *second_value = value;
        return;
    }}
    if (candidate_better(value, index, *best_value, *best_index)) {{
        *second_value = *best_value;
        *second_index = *best_index;
        *best_value = value;
        *best_index = index;
    }} else if (candidate_better(value, index, *second_value, *second_index)) {{
        *second_value = value;
        *second_index = index;
    }}
}}
#endif

extern "C" __global__ void fused_zncc(
    const current_scalar_t* __restrict__ current,
    const int height,
    const int width,
    const int* __restrict__ patch_x0,
    const int* __restrict__ patch_y0,
    const int* __restrict__ bounds,
    const float* __restrict__ templates,
    const float* __restrict__ template_inv_norm,
    const float* __restrict__ template_sum,
    int* __restrict__ peak_x,
    int* __restrict__ peak_y,
    float* __restrict__ score,
    float* __restrict__ cross,
    {"float* __restrict__ peak_margin," if track_top_two else ""}
    {"float* __restrict__ outside_max," if track_outside_max else ""}
    int* __restrict__ low_variance_detected)
{{
    const int subset = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    extern __shared__ unsigned char raw_shared[];
    float* shared_patch = reinterpret_cast<float*>(raw_shared);
    float* shared_template = shared_patch + PATCH * PATCH;
    float* shared_value = shared_template + NPIX;
    int* shared_index = reinterpret_cast<int*>(shared_value + blockDim.x);
#if TRACK_TOP_TWO
    float* shared_second_value = reinterpret_cast<float*>(shared_index + blockDim.x);
    int* shared_second_index = reinterpret_cast<int*>(
        shared_second_value + blockDim.x);
    int* shared_any_low_variance = shared_second_index + blockDim.x;
#else
    int* shared_any_low_variance = shared_index + blockDim.x;
#endif
    int* shared_selected_low_variance = shared_any_low_variance + 1;

    const int origin_x = patch_x0[subset];
    const int origin_y = patch_y0[subset];
    for (int k = tid; k < PATCH * PATCH; k += (int)blockDim.x) {{
        const int lx = k % PATCH;
        const int ly = k / PATCH;
        const int gx = origin_x + lx;
        const int gy = origin_y + ly;
        shared_patch[k] = (gx >= 0 && gx < width && gy >= 0 && gy < height)
            ? (float)current[gy * width + gx] : 0.0f;
    }}
    const float* source_template = templates + (size_t)subset * NPIX;
    for (int k = tid; k < NPIX; k += (int)blockDim.x)
        shared_template[k] = source_template[k];
    if (tid == 0) {{
        *shared_any_low_variance = 0;
        *shared_selected_low_variance = 0;
    }}
    __syncthreads();

    // Subtract one common mean of the in-image part of the search patch from all
    // candidates to reduce the intensity offset in sums of squares. Pixels outside
    // the image are zero and are not counted. All candidates use the same offset;
    // their individual means are accounted for in the epilogue.
    float patch_offset = 0.0f;
    float thread_patch_sum = 0.0f;
    for (int k = tid; k < PATCH * PATCH; k += (int)blockDim.x)
        thread_patch_sum += shared_patch[k];
    shared_value[tid] = thread_patch_sum;
    __syncthreads();
    for (int stride = (int)blockDim.x / 2; stride > 0; stride >>= 1) {{
        if (tid < stride)
            shared_value[tid] += shared_value[tid + stride];
        __syncthreads();
    }}
    const int valid_x0 = origin_x > 0 ? origin_x : 0;
    const int valid_x1 = (origin_x + PATCH) < width ? (origin_x + PATCH) : width;
    const int valid_y0 = origin_y > 0 ? origin_y : 0;
    const int valid_y1 = (origin_y + PATCH) < height ? (origin_y + PATCH) : height;
    const int valid_count = (valid_x1 - valid_x0) * (valid_y1 - valid_y0);
    patch_offset = (valid_x1 > valid_x0 && valid_y1 > valid_y0)
        ? shared_value[0] / (float)valid_count : 0.0f;
    // All threads must read the mean before shared_value is reused.
    __syncthreads();

    const int* b = bounds + subset * 4;
    const float inv_norm = template_inv_norm[subset];
    const float tsum = template_sum[subset];
    float best_value = -3.402823466e+38F;
    int best_index = 2147483647;
#if TRACK_TOP_TWO
    float second_value = -3.402823466e+38F;
    int second_index = 2147483647;
#endif
    // Each thread evaluates TX horizontally adjacent candidates per tile so
    // that one shared-memory row segment and one template value serve TX
    // candidates. The arithmetic per candidate (subtract, add, fmaf, fmaf,
    // epilogue) is the same sequence as corr_at, so every score is
    // bit-identical to the scalar evaluation.
    for (int tile = tid; tile < TILES_X * RESPONSE; tile += (int)blockDim.x) {{
        const int px0 = (tile % TILES_X) * TX;
        const int py = tile / TILES_X;
        if (py < b[2] || py >= b[3]) continue;
        if (px0 + TX - 1 < b[0] || px0 >= b[1]) continue;
        float sum[TX];
        float sum_sq[TX];
        float numerator[TX];
        #pragma unroll
        for (int j = 0; j < TX; ++j) {{
            sum[j] = 0.0f; sum_sq[j] = 0.0f; numerator[j] = 0.0f;
        }}
        if (inv_norm > 0.0f) {{
            for (int yy = 0; yy < SS; ++yy) {{
                const float* row = shared_patch + (py + yy) * PATCH + px0;
                float seg[SEG];
                #pragma unroll
                for (int s = 0; s < SEG; ++s)
                    seg[s] = (px0 + s < PATCH) ? row[s] - patch_offset : 0.0f;
                const float* trow = shared_template + yy * SS;
                #pragma unroll
                for (int xx = 0; xx < SS; ++xx) {{
                    const float t = trow[xx];
                    #pragma unroll
                    for (int j = 0; j < TX; ++j) {{
                        const float q = seg[xx + j];
                        sum[j] += q;
                        sum_sq[j] = fmaf(q, q, sum_sq[j]);
                        numerator[j] = fmaf(q, t, numerator[j]);
                    }}
                }}
            }}
        }}
        #pragma unroll
        for (int j = 0; j < TX; ++j) {{
            const int px = px0 + j;
            if (px < b[0] || px >= b[1]) continue;
            const float value = (inv_norm <= 0.0f)
                ? 1.0f
                : needs_stable_corr(sum[j], sum_sq[j])
                ? stable_corr(shared_patch, shared_template, py * RESPONSE + px)
                : finish_corr<false>(sum[j], sum_sq[j], numerator[j],
                                     inv_norm, tsum, nullptr);
            const int candidate = py * RESPONSE + px;
#if TRACK_TOP_TWO
            offer_top_two(value, candidate, &best_value, &best_index,
                          &second_value, &second_index);
#else
            if (candidate_better(value, candidate, best_value, best_index)) {{
                best_value = value;
                best_index = candidate;
            }}
#endif
        }}
    }}
    shared_value[tid] = best_value;
    shared_index[tid] = best_index;
#if TRACK_TOP_TWO
    shared_second_value[tid] = second_value;
    shared_second_index[tid] = second_index;
#endif
    __syncthreads();

    for (int stride = (int)blockDim.x / 2; stride > 0; stride >>= 1) {{
        if (tid < stride) {{
#if TRACK_TOP_TWO
            offer_top_two(
                shared_value[tid + stride], shared_index[tid + stride],
                &shared_value[tid], &shared_index[tid],
                &shared_second_value[tid], &shared_second_index[tid]);
            offer_top_two(
                shared_second_value[tid + stride], shared_second_index[tid + stride],
                &shared_value[tid], &shared_index[tid],
                &shared_second_value[tid], &shared_second_index[tid]);
#else
            if (candidate_better(
                    shared_value[tid + stride], shared_index[tid + stride],
                    shared_value[tid], shared_index[tid])) {{
                shared_value[tid] = shared_value[tid + stride];
                shared_index[tid] = shared_index[tid + stride];
            }}
#endif
        }}
        __syncthreads();
    }}

    // When the best score is below the configured threshold, scan candidates
    // for the low-variance flag; windows at or below the variance fraction use stable_corr,
    // which does not set it. The peak and its four neighbors are checked separately below.
    if (shared_value[0] < MIN_SAFE_PEAK_CORRELATION) {{
        int thread_any_low_variance = 0;
        for (int candidate = tid; candidate < RESPONSE * RESPONSE;
             candidate += (int)blockDim.x) {{
            const int px = candidate % RESPONSE;
            const int py = candidate / RESPONSE;
            if (px < b[0] || px >= b[1] || py < b[2] || py >= b[3]) continue;
            corr_at<true>(shared_patch, shared_template, template_inv_norm[subset],
                          template_sum[subset], patch_offset, candidate,
                          &thread_any_low_variance);
            if (thread_any_low_variance) break;
        }}
        if (thread_any_low_variance)
            atomicExch(shared_any_low_variance, 1);
    }}
    __syncthreads();

    {outside_scan}
    if (tid == 0) {{
        const int index = shared_index[0];
        const int px = index % RESPONSE;
        const int py = index / RESPONSE;
        peak_x[subset] = px;
        peak_y[subset] = py;
        score[subset] = shared_value[0];
#if TRACK_TOP_TWO
        peak_margin[subset] = shared_second_index[0] == 2147483647
            ? 3.402823466e+38F
            : shared_value[0] - shared_second_value[0];
#endif
        const int xm = (px - 1) > b[0] ? (px - 1) : b[0];
        const int xp = (px + 1) < (b[1] - 1) ? (px + 1) : (b[1] - 1);
        const int ym = (py - 1) > b[2] ? (py - 1) : b[2];
        const int yp = (py + 1) < (b[3] - 1) ? (py + 1) : (b[3] - 1);
        float* out = cross + subset * 5;
        out[0] = corr_at<true>(
            shared_patch, shared_template, template_inv_norm[subset],
            template_sum[subset], patch_offset, index, shared_selected_low_variance);
        out[1] = corr_at<true>(shared_patch, shared_template, template_inv_norm[subset],
                         template_sum[subset], patch_offset, py * RESPONSE + xm,
                         shared_selected_low_variance);
        out[2] = corr_at<true>(shared_patch, shared_template, template_inv_norm[subset],
                         template_sum[subset], patch_offset, py * RESPONSE + xp,
                         shared_selected_low_variance);
        out[3] = corr_at<true>(shared_patch, shared_template, template_inv_norm[subset],
                         template_sum[subset], patch_offset, ym * RESPONSE + px,
                         shared_selected_low_variance);
        out[4] = corr_at<true>(shared_patch, shared_template, template_inv_norm[subset],
                         template_sum[subset], patch_offset, yp * RESPONSE + px,
                         shared_selected_low_variance);
        if (*shared_selected_low_variance
            || (*shared_any_low_variance
                && out[0] < MIN_SAFE_PEAK_CORRELATION))
            atomicExch(low_variance_detected, 1);
    }}
}}
"""
    if patch_storage == "global":
        # Only storage/addressing changes. In particular the patch sum uses
        # the original thread-strided loop and binary reduction; correlation,
        # peak ties, crosses and low-texture decisions retain their source.
        changes = (
            ("    int* __restrict__ low_variance_detected)\n{\n    const int subset = (int)blockIdx.x;",
             "    int* __restrict__ low_variance_detected,\n"
             "    float* __restrict__ patch_workspace, const int subset_base)\n{\n"
             "    const int subset = subset_base + (int)blockIdx.x;"),
            ("    float* shared_patch = reinterpret_cast<float*>(raw_shared);\n"
             "    float* shared_template = shared_patch + PATCH * PATCH;\n"
             "    float* shared_value = shared_template + NPIX;",
             "    float* shared_patch = patch_workspace + (size_t)blockIdx.x * PATCH * PATCH;\n"
             "    const float* shared_template = templates + (size_t)subset * NPIX;\n"
             "    float* shared_value = reinterpret_cast<float*>(raw_shared);"),
            ("    const float* source_template = templates + (size_t)subset * NPIX;\n"
             "    for (int k = tid; k < NPIX; k += (int)blockDim.x)\n"
             "        shared_template[k] = source_template[k];\n", ""),
        )
        for old, new in changes:
            if source.count(old) != 1:
                raise AssertionError("global patch source layout changed")
            source = source.replace(old, new)
    return source


def validate_constant_template_statistics(templates: np.ndarray) -> None:
    """Reject CPU roundoff-dependent constant-reference response maps.

    Only reference statistics run on the CPU, never current-image correlation.
    Some exact float32 constants produce positive OpenCV template variance from
    reduction roundoff. Their normalized responses then amplify CCORR rounding
    noise, which the CUDA correlator does not reproduce. Do not call them flat
    and silently return all ones. Nonfinite templates retain their zero policy.
    """
    values = np.asarray(templates)
    if values.ndim != 3 or values.dtype != np.float32:
        raise ValueError("float32 template batch required")
    low, high = values.min(axis=(1, 2)), values.max(axis=(1, 2))
    constant = np.flatnonzero(np.isfinite(low) & (low == high))
    if len(constant):
        import cv2
        for index in constant:
            _, std = cv2.meanStdDev(np.ascontiguousarray(values[index]))
            variance = float(std[0, 0]) ** 2
            if variance >= np.finfo(np.float64).eps:
                raise UnsupportedWorkloadError(
                    "constant reference has roundoff-dependent OpenCV variance",
                    code="constant_template_roundoff", detail={
                        "template_index": int(index), "template_variance": variance,
                        "template_shape": list(values.shape[1:]),
                        "cpu_reference_statistics_only": True})


def _score_kernel_source(geometry: ZNCCGeometry, **options) -> str:
    """Reuse matching's exact patch loading, mean reduction and corr_at code."""
    source = _kernel_source(geometry, **options)
    prefix, marker, _ = source.partition("    float best_value = -3.402823466e+38F;")
    if not marker:
        raise AssertionError("score source layout changed")
    prefix = prefix.replace('void fused_zncc(', 'void fused_score_at(')
    return prefix + """
    if (tid == 0) {
        const int px = peak_x[subset];
        const int py = peak_y[subset];
        score[subset] = __int_as_float(0x7fffffff);
        if (px >= b[0] && px < b[1] && py >= b[2] && py < b[3]) {
            score[subset] = corr_at<true>(shared_patch, shared_template,
                inv_norm, tsum, patch_offset, py * RESPONSE + px,
                shared_selected_low_variance);
            if (*shared_selected_low_variance)
                atomicExch(low_variance_detected, 1);
        }
    }
}
"""


def structural_nonfinite_mask(kinds: np.ndarray, subset_size: int) -> np.ndarray:
    """Only missing-value kinds enter this CPU preprocessing boundary.

    0=finite, 1=NaN, 2=+Inf, 3=-Inf. No real intensity or template is accepted.
    The dummy CCORR follows the installed OpenCV/IPP propagation structure;
    the prefix mask follows CCOEFF_NORMED's integral-image normalization.
    Actual correlation values and peak selection remain CUDA operations.
    """
    if (not isinstance(kinds, np.ndarray) or kinds.dtype != np.uint8
            or kinds.ndim != 2 or np.any(kinds > 3)):
        raise ValueError("expected only uint8 nonfinite-kind codes")
    ss = int(subset_size)
    shape = (kinds.shape[0] - ss + 1, kinds.shape[1] - ss + 1)
    if ss < 1 or min(shape) < 1:
        raise ValueError("invalid structural-mask geometry")
    if not np.any(kinds):
        return np.zeros(shape, dtype=np.uint8)
    if np.all(kinds):
        return np.ones(shape, dtype=np.uint8)
    import cv2
    dummy = np.ones(kinds.shape, dtype=np.float32)
    dummy[kinds == 1], dummy[kinds == 2], dummy[kinds == 3] = np.nan, np.inf, -np.inf
    dummy_template = np.ones((ss, ss), dtype=np.float32)
    propagation = cv2.matchTemplate(dummy, dummy_template, cv2.TM_CCORR)
    prefix = np.maximum.accumulate(np.maximum.accumulate(kinds != 0, axis=0), axis=1)
    return np.asarray(~np.isfinite(propagation) | prefix[ss-1:, ss-1:], dtype=np.uint8)


def _nonfinite_kernel_source(source: str) -> str:
    """Dedicated masked route; all-finite generated CUDA text is unchanged."""
    replacements = (
        ("    int* __restrict__ low_variance_detected,\n    float*",
         "    int* __restrict__ low_variance_detected,\n"
         "    const unsigned char* response_zero_mask, const int* finite_counts,\n    float*"),
        ("    const int tid = (int)threadIdx.x;",
         "    const int tid = (int)threadIdx.x;\n"
         "    const unsigned char* subset_mask = response_zero_mask + (size_t)blockIdx.x * RESPONSE * RESPONSE;"),
        ("    const float* __restrict__ patch,\n", "    const float* __restrict__ patch,\n    const unsigned char* response_mask,\n"),
        ("    if (template_inv_norm <= 0.0f) return 1.0f;",
         "    if (template_inv_norm <= 0.0f) return 1.0f;\n    if (response_mask[candidate]) return 0.0f;"),
        ("        thread_patch_sum += shared_patch[k];",
         "        if (isfinite(shared_patch[k])) thread_patch_sum += shared_patch[k];"),
        ("    patch_offset = (valid_x1 > valid_x0 && valid_y1 > valid_y0)\n"
         "        ? shared_value[0] / (float)valid_count : 0.0f;",
         "    patch_offset = finite_counts[blockIdx.x] > 0\n"
         "        ? shared_value[0] / (float)finite_counts[blockIdx.x] : 0.0f;"),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise AssertionError("nonfinite CUDA source layout changed")
        source = source.replace(old, new)
    source = source.replace("corr_at<true>(shared_patch,", "corr_at<true>(shared_patch, subset_mask,")
    source = source.replace("corr_at<false>(shared_patch,", "corr_at<false>(shared_patch, subset_mask,")
    source = source.replace("            shared_patch, shared_template,",
                            "            shared_patch, subset_mask, shared_template,")
    # The tiled search duplicates the scalar epilogue; preserve its arithmetic
    # and apply the same structural zero before the existing tie comparison.
    source = source.replace("            const float value = (inv_norm <= 0.0f)",
                            "            float value = (inv_norm <= 0.0f)")
    source = source.replace("            const int candidate = py * RESPONSE + px;\n",
        "            const int candidate = py * RESPONSE + px;\n"
        "            if (inv_norm > 0.0f && subset_mask[candidate]) value = 0.0f;\n")
    return source


class CupyFusedZNCCMatcher:
    """Match each subset using one CUDA thread block.

    Each block uses shared patch/template storage or bounded device-global
    patch workspace with the persistent template, and returns the peak and
    its five-point correlation neighborhood without
    a full response map. Each thread evaluates ``tile_width`` adjacent
    candidates per tile (automatic unless set in the options); the tile
    schedule does not change the per-candidate arithmetic, so results are
    independent of it. Equal scores select the smallest row-major index.
    Use as a context manager or call ``close()`` to release session resources.
    """

    def __init__(
        self,
        reference: np.ndarray,
        centers: np.ndarray,
        geometry: ZNCCGeometry,
        *,
        options: FusedZNCCOptions | None = None,
    ) -> None:
        """Initialize a matcher for a 2D float32 reference image.

        ``centers`` contains finite reference ``(x, y)`` coordinates with shape
        ``(N, 2)``; centers are rounded to pixels for subset extraction.
        The reference and centers are copied. CUDA availability and shared-memory
        size are checked. If any subsets are valid,
        initialization also launches one subset.
        """
        self.cp = _require_cupy()
        self.options = options or FusedZNCCOptions()
        self._match_lock = threading.Lock()
        report = probe_cuda(self.options.device_index)
        if not report.available:
            raise CUDAUnavailableError(f"{report.reason_code}: {report.detail}")
        source_reference = np.asarray(reference)
        if source_reference.ndim != 2:
            raise ValueError("reference must be a 2D grayscale array")
        if source_reference.dtype != np.float32:
            raise ValueError("reference dtype must be float32")
        self.input_dtype = source_reference.dtype
        self.reference_cpu = (
            np.array(source_reference, copy=True, order="C")
            if self.options.verify_ambiguous_with_opencv
            else None
        )
        self.reference = np.array(source_reference, dtype=np.float32, copy=True, order="C")
        self.centers = np.array(centers, dtype=np.float64, copy=True, order="C")
        if self.centers.ndim != 2 or self.centers.shape[1] != 2:
            raise ValueError("centers must have shape (N, 2)")
        if not np.all(np.isfinite(self.centers)):
            raise ValueError("centers must be finite")
        self.reference.flags.writeable = False
        if self.reference_cpu is not None:
            self.reference_cpu.flags.writeable = False
        self.centers.flags.writeable = False
        self.geometry = geometry
        self.valid, self.response_bounds = matchable_mask_and_bounds(
            self.reference.shape, self.centers, geometry
        )
        self.valid_indices = np.flatnonzero(self.valid).astype(np.int64)
        self.cx, self.cy = rounded_centers(self.centers)
        self.n_valid = int(self.valid_indices.size)
        self.device = self.cp.cuda.Device(self.options.device_index)
        self.memory_pool = self.cp.cuda.MemoryPool()
        self._closed = False
        self._verification_executor = None

        reduction_bytes_per_thread = (
            16 if self.options.verify_ambiguous_with_opencv else 8
        )
        shared_bytes = (
            (geometry.patch_size ** 2 + geometry.subset_size ** 2) * 4
            + self.options.threads_per_block * reduction_bytes_per_thread
            + 8
        )
        max_shared = int(self.device.attributes.get("MaxSharedMemoryPerBlockOptin", 0))
        self.patch_storage = (
            "global" if self.options.patch_storage == "global"
            or (self.options.patch_storage == "auto" and shared_bytes > max_shared)
            else "shared"
        )
        self._patch_workspace = None
        self._score_kernel = None
        self._nonfinite_kernels = {}
        self._nonfinite_geometry = None
        self.last_nonfinite_preprocessing = {"method": "none", "affected_subsets": 0,
            "masked_response_cells": 0, "cpu_real_image_correlation": False}
        self.last_score_kernel_ms = 0.0
        if self.patch_storage == "global":
            shared_bytes = self.options.threads_per_block * reduction_bytes_per_thread + 8
        if shared_bytes > max_shared:
            raise ZNCCCapacityError(
                "fused CUDA shared-memory requirement exceeds this GPU: "
                f"required={shared_bytes}, available={max_shared}"
            )
        self.shared_bytes = shared_bytes

        try:
            with self.device, self.cp.cuda.using_allocator(self.memory_pool.malloc):
                ref_gpu = self.cp.asarray(self.reference)
                idx = self.valid_indices
                half = geometry.half
                sr = geometry.search_range
                self.patch_x0 = self.cp.asarray(self.cx[idx] - half - sr, dtype=self.cp.int32)
                self.patch_y0 = self.cp.asarray(self.cy[idx] - half - sr, dtype=self.cp.int32)
                self.bounds_gpu = self.cp.asarray(
                    self.response_bounds[idx], dtype=self.cp.int32
                )
                self.templates = self.cp.empty(
                    (self.n_valid, geometry.subset_size, geometry.subset_size),
                    dtype=self.cp.float32,
                )
                self.template_norm = self.cp.empty(self.n_valid, dtype=self.cp.float32)
                self.template_sum = self.cp.empty(self.n_valid, dtype=self.cp.float32)
                axis = self.cp.arange(geometry.subset_size, dtype=self.cp.int32)
                for c0 in range(0, self.n_valid, self.options.template_prepare_chunk):
                    c1 = min(c0 + self.options.template_prepare_chunk, self.n_valid)
                    global_idx = idx[c0:c1]
                    bx = self.cp.asarray(self.cx[global_idx] - half, dtype=self.cp.int32)
                    by = self.cp.asarray(self.cy[global_idx] - half, dtype=self.cp.int32)
                    tmpl = ref_gpu[
                        by[:, None, None] + axis[None, :, None],
                        bx[:, None, None] + axis[None, None, :],
                    ]
                    zm = tmpl - tmpl.mean(axis=(1, 2), keepdims=True)
                    self.templates[c0:c1] = zm
                    self.template_norm[c0:c1] = self.cp.sqrt(
                        (zm * zm).sum(axis=(1, 2))
                    )
                    self.template_sum[c0:c1] = zm.sum(axis=(1, 2))
                    constant = self.cp.isfinite(tmpl).all(axis=(1, 2)) & (
                        tmpl.max(axis=(1, 2)) == tmpl.min(axis=(1, 2)))
                    if bool(constant.any()):
                        validate_constant_template_statistics(tmpl[constant].get())
                    self.template_norm[c0:c1][constant] = self.cp.float32(0.)
                    self.template_sum[c0:c1][constant] = self.cp.float32(0.)
                self.template_inv_norm = self.cp.zeros_like(self.template_norm)
                # A nonfinite template produces zero OpenCV ZNCC scores, not
                # the all-one response of a finite constant template.
                self.template_inv_norm[~self.cp.isfinite(self.template_norm)] = self.cp.nan
                positive_norm = self.cp.isfinite(self.template_norm) & (self.template_norm > 0)
                self.template_inv_norm[positive_norm] = (
                    self.cp.float32(1.0) / self.template_norm[positive_norm]
                )
                h, w = self.reference.shape
                self.current_gpu = self.cp.empty(
                    (h, w),
                    dtype=self.cp.float32,
                )
                self.out_peak_x = self.cp.empty(self.n_valid, dtype=self.cp.int32)
                self.out_peak_y = self.cp.empty(self.n_valid, dtype=self.cp.int32)
                self.out_score = self.cp.empty(self.n_valid, dtype=self.cp.float32)
                self.out_cross = self.cp.empty((self.n_valid, 5), dtype=self.cp.float32)
                self.out_peak_margin = (
                    self.cp.empty(self.n_valid, dtype=self.cp.float32)
                    if self.options.verify_ambiguous_with_opencv
                    else None
                )
                self.out_outside_max = (
                    self.cp.empty(self.n_valid, dtype=self.cp.float32)
                    if self.options.track_outside_max else None
                )
                self.low_variance_detected = self.cp.zeros(1, dtype=self.cp.int32)
                self.tile_width = (
                    int(self.options.tile_width)
                    if self.options.tile_width
                    else _tile_width(geometry, self.options.threads_per_block)
                )
                self.kernel = self.cp.RawKernel(
                    _kernel_source(
                        geometry,
                        tile_width=self.tile_width,
                        track_top_two=self.options.verify_ambiguous_with_opencv,
                        track_outside_max=self.options.track_outside_max,
                        min_window_variance_fraction=self.options.min_window_variance_fraction,
                        unroll_corr_at=geometry.subset_size <= 21,
                        patch_storage=self.patch_storage,
                        min_safe_peak_correlation=(
                            self.options.min_safe_peak_correlation
                        ),
                    ),
                    "fused_zncc", options=("--std=c++11",)
                )
                self.kernel.compile()
                self.kernel.max_dynamic_shared_size_bytes = self.shared_bytes
                # A real one-subset launch is part of preflight.  Shared-memory
                # arithmetic alone cannot detect register-limited launch
                # failures for every generated geometry/thread combination.
                if self.n_valid:
                    self.current_gpu.set(self.reference)
                    self.low_variance_detected.fill(0)
                    self._launch_kernel(1, h, w)
                    self.cp.cuda.get_current_stream().synchronize()
                if self.options.verify_ambiguous_with_opencv:
                    self._verification_executor = ThreadPoolExecutor(
                        max_workers=self.options.cpu_verifier_workers,
                        thread_name_prefix="shinari-zncc-verify",
                    )
                del ref_gpu
        except (ValueError, UnsupportedWorkloadError, CUDAUnavailableError):
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise ZNCCInitializationError(
                f"fused CUDA initialization failed: {exc}"
            ) from exc

    def close(self) -> None:
        """Wait for matching to finish, stop verifier workers, and release buffers."""
        with self._match_lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if getattr(self, "_closed", True):
            return
        executor = getattr(self, "_verification_executor", None)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
            self._verification_executor = None
        for name in (
            "patch_x0", "patch_y0", "bounds_gpu", "templates", "template_norm",
            "template_inv_norm", "template_sum", "current_gpu", "out_peak_x", "out_peak_y",
            "out_score", "out_cross", "low_variance_detected", "kernel",
            "out_peak_margin", "out_outside_max",
            "_patch_workspace",
            "_score_kernel",
            "_nonfinite_kernels", "_nonfinite_geometry",
        ):
            if hasattr(self, name):
                setattr(self, name, None)
        try:
            with self.device:
                self.memory_pool.free_all_blocks()
        except Exception:
            logging.getLogger(__name__).debug("GPU memory pool cleanup failed", exc_info=True)
        self._closed = True

    def __enter__(self) -> "CupyFusedZNCCMatcher":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def match(self, current: np.ndarray, *, return_maps: bool = False) -> CompactZNCCResult:
        """Return integer peaks and neighboring scores for a matching image.

        ``current`` must have the reference image's shape and
        dtype. Results retain input-center order, with invalid rows marked by
        ``valid=False``. Optional OpenCV checks can replace selected results.
        Concurrent calls and ``return_maps=True`` are not supported.
        """
        if not self._match_lock.acquire(blocking=False):
            raise ZNCCExecutionError(
                "concurrent match calls on one fused CUDA session are forbidden"
            )
        try:
            return self._match_locked(current, return_maps=return_maps)
        finally:
            self._match_lock.release()

    def match_seeded(
        self, current: np.ndarray, seed_xy: np.ndarray, active: np.ndarray,
        *, full_domain: bool = True,
    ) -> CompactZNCCResult:
        """Run CUDA ZNCC around independently rounded displacement seeds.

        Reference templates remain fixed. Only active, in-bounds templates are
        launched, so a discarded point cannot trip the frame texture guard.
        ``full_domain=False`` clips each shifted search at the image edges.
        Response indices and bounds remain relative to the nominal seeded
        search: index ``search_range`` is the rounded seeded center. Consumers
        must use that search center, separately from the reference center,
        when distinguishing image edges from configured search boundaries.
        """
        return self._seeded_call(current, seed_xy, active, full_domain=full_domain)

    def score_seeded_positions(
        self, current: np.ndarray, seed_xy: np.ndarray,
        response_xy: np.ndarray, active: np.ndarray, *, full_domain: bool = False,
    ) -> np.ndarray:
        """Evaluate one integer response cell per logical point on CUDA.

        Coordinates have shape (N, 2), in the SAME nominal search-response
        coordinates as match_seeded. Patch-mean reduction, template fields and
        correlation arithmetic are identical to matching. Inactive, unmatchable
        or out-of-response cells return NaN. No peak selection or CPU matching.
        """
        cells = np.asarray(response_xy)
        if cells.shape != (len(self.centers), 2) or cells.dtype.kind not in "iu":
            raise ValueError("response_xy must be an integer (N, 2) array")
        if np.any(cells < np.iinfo(np.int32).min) or np.any(cells > np.iinfo(np.int32).max):
            raise ValueError("response coordinates exceed int32")
        return self._seeded_call(current, seed_xy, active, full_domain=full_domain,
                                 score_positions=np.array(cells, dtype=np.int32, copy=True))

    def _seeded_call(self, current, seed_xy, active, *, full_domain, score_positions=None):
        if self.options.verify_ambiguous_with_opencv:
            raise UnsupportedWorkloadError("seeded searches require fast CUDA mode")
        seeds = np.asarray(seed_xy, dtype=np.float64)
        requested = np.asarray(active, dtype=bool)
        n = len(self.centers)
        if seeds.shape != (n, 2) or requested.shape != (n,):
            raise ValueError("seed/active shapes must match the reference centers")
        if not np.all(np.isfinite(seeds[requested])):
            raise ValueError("active seeds must be finite")
        if not self._match_lock.acquire(blocking=False):
            raise ZNCCExecutionError("concurrent seeded match calls are forbidden")
        names = ("valid", "valid_indices", "n_valid", "response_bounds",
                 "patch_x0", "patch_y0", "bounds_gpu", "templates",
                 "template_inv_norm", "template_sum", "out_peak_x",
                 "out_peak_y", "out_score", "out_cross", "out_outside_max")
        saved = {name: getattr(self, name) for name in names}
        try:
            centers = np.column_stack((self.cx, self.cy))
            shift = (np.rint(centers + np.where(requested[:, None], seeds, 0)) - centers).astype(np.int64)
            half, radius = self.geometry.half, self.geometry.search_range
            x0 = self.cx + shift[:, 0] - half - radius
            y0 = self.cy + shift[:, 1] - half - radius
            valid = saved["valid"] & requested
            bounds = saved["response_bounds"].copy()
            if full_domain:
                height, width = self.reference.shape
                valid &= ((x0 >= 0) & (y0 >= 0)
                          & (x0 + self.geometry.patch_size <= width)
                          & (y0 + self.geometry.patch_size <= height))
                bounds[:] = (0, self.geometry.response_size, 0, self.geometry.response_size)
            else:
                # Reference-template validity is independent of the shifted
                # search center. Keep every fully visible candidate, even if
                # the search center itself lies outside the visible domain.
                height, width = self.reference.shape
                size, m = self.geometry.subset_size, self.geometry.response_size
                bounds[:, 0] = np.clip(-x0, 0, m)
                bounds[:, 1] = np.clip(width - size + 1 - x0, 0, m)
                bounds[:, 2] = np.clip(-y0, 0, m)
                bounds[:, 3] = np.clip(height - size + 1 - y0, 0, m)
                valid &= ((bounds[:, 1] > bounds[:, 0])
                          & (bounds[:, 3] > bounds[:, 2]))
            idx = np.flatnonzero(valid).astype(np.int64)
            # Original valid_indices indexes the persistent template arrays.
            local = np.searchsorted(saved["valid_indices"], idx)
            bounds[~valid] = 0
            self.valid, self.valid_indices, self.n_valid = valid, idx, len(idx)
            self.response_bounds = bounds
            with self.device, self.cp.cuda.using_allocator(self.memory_pool.malloc):
                self.patch_x0 = self.cp.asarray(x0[idx], dtype=self.cp.int32)
                self.patch_y0 = self.cp.asarray(y0[idx], dtype=self.cp.int32)
                self.bounds_gpu = self.cp.asarray(bounds[idx], dtype=self.cp.int32)
                gather = self.cp.asarray(local)
                for name in ("templates", "template_inv_norm", "template_sum"):
                    setattr(self, name, saved[name][gather])
                self.out_peak_x = self.cp.empty(len(idx), dtype=self.cp.int32)
                self.out_peak_y = self.cp.empty(len(idx), dtype=self.cp.int32)
                self.out_score = self.cp.empty(len(idx), dtype=self.cp.float32)
                self.out_cross = self.cp.empty((len(idx), 5), dtype=self.cp.float32)
                self.out_outside_max = (self.cp.empty(len(idx), dtype=self.cp.float32)
                                        if self.options.track_outside_max else None)
                if score_positions is not None:
                    return self._score_positions_locked(current, score_positions)
                return self._match_locked(current)
        finally:
            for name, value in saved.items():
                setattr(self, name, value)
            self._match_lock.release()

    def _validate_nonfinite_patches(self, image):
        """Prepare only kind codes; retain real pixels unchanged for CUDA."""
        self._nonfinite_geometry = None
        self.last_nonfinite_preprocessing = {"method": "none", "affected_subsets": 0,
            "masked_response_cells": 0, "cpu_real_image_correlation": False}
        if np.isfinite(image).all() or not self.n_valid:
            return
        h, w = image.shape
        patch = self.geometry.patch_size
        xs, ys = self.patch_x0.get(), self.patch_y0.get()
        mixed = 0
        for x, y in zip(xs, ys):
            x, y = int(x), int(y)
            finite = np.isfinite(image[max(y, 0):min(y + patch, h),
                                       max(x, 0):min(x + patch, w)])
            if finite.any() and not finite.all():
                mixed += 1
        if mixed:
            import cv2
            kinds = np.zeros(image.shape, dtype=np.uint8)
            kinds[np.isnan(image)] = 1
            kinds[np.isposinf(image)] = 2
            kinds[np.isneginf(image)] = 3
            self._nonfinite_geometry = (kinds, xs, ys)
            self.last_nonfinite_preprocessing.update(method="dummy_nonfinite_propagation",
                affected_subsets=mixed, opencv_version=cv2.__version__,
                ipp_enabled=bool(cv2.ipp.useIPP()), input="nonfinite_kind_codes_only")

    def _score_positions_locked(self, current, cells):
        if self._closed:
            raise RuntimeError("matcher is closed")
        image = np.asarray(current)
        if image.shape != self.reference.shape or image.dtype != self.input_dtype:
            raise ValueError("current must match reference shape and dtype")
        self._validate_nonfinite_patches(image)
        output = np.full(len(self.centers), np.nan, dtype=np.float32)
        self.last_score_kernel_ms = 0.0
        if not self.n_valid:
            return output
        cp = self.cp
        with self.device, cp.cuda.using_allocator(self.memory_pool.malloc):
            if self._score_kernel is None:
                self._score_kernel = cp.RawKernel(_score_kernel_source(
                    self.geometry, tile_width=self.tile_width,
                    track_top_two=self.options.verify_ambiguous_with_opencv,
                    track_outside_max=self.options.track_outside_max,
                    min_window_variance_fraction=self.options.min_window_variance_fraction,
                    min_safe_peak_correlation=self.options.min_safe_peak_correlation,
                    unroll_corr_at=self.geometry.subset_size <= 21,
                    patch_storage=self.patch_storage), "fused_score_at", options=("--std=c++11",))
                self._score_kernel.compile()
                self._score_kernel.max_dynamic_shared_size_bytes = self.shared_bytes
            self.current_gpu.set(np.ascontiguousarray(image))
            self.out_peak_x = cp.asarray(cells[self.valid_indices, 0])
            self.out_peak_y = cp.asarray(cells[self.valid_indices, 1])
            self.low_variance_detected.fill(0)
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            self._launch_kernel(self.n_valid, *image.shape, kernel=self._score_kernel)
            end.record()
            end.synchronize()
            self.last_score_kernel_ms = float(cp.cuda.get_elapsed_time(start, end))
            if self._nonfinite_geometry is not None:
                self.last_score_kernel_ms = self._nonfinite_kernel_ms
            if int(self.low_variance_detected.get()[0]):
                raise UnsupportedWorkloadError("requested CUDA correlation has low texture",
                                               code="low_texture_frame", detail={})
            output[self.valid_indices] = self.out_score.get()
        return output

    def _match_locked(
        self, current: np.ndarray, *, return_maps: bool = False
    ) -> CompactZNCCResult:
        if self._closed:
            raise RuntimeError("matcher is closed")
        if return_maps:
            raise ValueError("Response maps are not available from the GPU matcher")
        source_current = np.asarray(current)
        if source_current.ndim != 2 or source_current.shape != self.reference.shape:
            raise ValueError("current must match the 2D reference shape")
        if source_current.dtype != self.input_dtype:
            raise ValueError("current dtype must match reference dtype")
        cur = np.array(source_current, dtype=np.float32, copy=True, order="C")
        self._validate_nonfinite_patches(cur)
        n = len(self.centers)
        outside_max = np.full(n, np.nan, dtype=np.float32) if self.options.track_outside_max else None
        peak_x = np.full(n, -1, dtype=np.int32)
        peak_y = np.full(n, -1, dtype=np.int32)
        score = np.full(n, np.nan, dtype=np.float32)
        cross = np.full((n, 5), np.nan, dtype=np.float32)
        try:
            with self.device, self.cp.cuda.using_allocator(self.memory_pool.malloc):
                self.current_gpu.set(cur)
                self.low_variance_detected.fill(0)
                start = self.cp.cuda.Event()
                end = self.cp.cuda.Event()
                start.record()
                if self.n_valid:
                    self._launch_kernel(self.n_valid, cur.shape[0], cur.shape[1])
                end.record()
                end.synchronize()
                kernel_ms = float(self.cp.cuda.get_elapsed_time(start, end))
                if self._nonfinite_geometry is not None:
                    kernel_ms = self._nonfinite_kernel_ms
                if int(self.low_variance_detected.get()[0]):
                    raise UnsupportedWorkloadError(
                        "current frame failed the CUDA texture-variation checks "
                        f"(peak-correlation threshold "
                        f"{self.options.min_safe_peak_correlation:g}); discard this GPU attempt "
                        "and restart the complete job on CPU",
                        code="low_texture_frame", detail={},
                    )
                idx = self.valid_indices
                if self.n_valid:
                    if outside_max is not None:
                        outside_max[idx] = self.out_outside_max.get()
                    local_peak_x = self.out_peak_x.get()
                    local_peak_y = self.out_peak_y.get()
                    local_score = self.out_score.get()
                    local_cross = self.out_cross.get()
                    peak_x[idx] = local_peak_x
                    peak_y[idx] = local_peak_y
                    score[idx] = local_score
                    cross[idx] = local_cross
                verified = 0
                if self.options.verify_ambiguous_with_opencv:
                    assert self.out_peak_margin is not None
                    assert self.reference_cpu is not None
                    if self.n_valid:
                        peak_margin = self.out_peak_margin.get()
                        verify_mask = (
                            peak_margin <= float(self.options.ambiguity_tolerance)
                        )
                        if self.options.cross_verification_threshold > 0:
                            verify_mask |= np.any(
                                np.abs(local_cross)
                                <= float(self.options.cross_verification_threshold),
                                axis=1,
                            )
                        ambiguous = idx[verify_mask]
                    else:
                        ambiguous = np.empty(0, dtype=np.int64)
                    verification_limit = max(
                        64,
                        int(np.ceil(
                            self.n_valid
                            * self.options.max_cpu_verification_fraction
                        )),
                    )
                    if ambiguous.size > verification_limit:
                        raise UnsupportedWorkloadError(
                            "fused GPU result exceeds the OpenCV recomputation limit: "
                            f"{ambiguous.size}/{self.n_valid} subsets require recomputation; "
                            "discard this GPU attempt and restart "
                            "the complete job on CPU"
                        )
                    verified = verify_ambiguous_with_opencv(
                        self.reference_cpu,
                        source_current,
                        self.centers,
                        self.geometry,
                        ambiguous,
                        peak_x,
                        peak_y,
                        score,
                        cross,
                        executor=self._verification_executor,
                    )
                    if outside_max is not None:
                        outside_max[ambiguous] = np.inf
                allocated = int(self.memory_pool.used_bytes())
            return CompactZNCCResult(
                peak_x=peak_x,
                peak_y=peak_y,
                score=score,
                cross=cross,
                valid=self.valid.copy(),
                actual_device=(
                    f"cuda:{self.options.device_index}+opencv-cpu"
                    if verified
                    else f"cuda:{self.options.device_index}"
                ),
                chunk_size=self.n_valid or 1,
                kernel_ms=kernel_ms,
                max_allocated_bytes=allocated,
                response_bounds=self.response_bounds.copy(),
                outside_max=outside_max,
                algorithm=(
                    f"cupy-fused-{'global' if self._nonfinite_geometry is not None else self.patch_storage}+opencv-ambiguity-verifier"
                    if self.options.verify_ambiguous_with_opencv
                    else f"cupy-fused-{'global' if self._nonfinite_geometry is not None else self.patch_storage}"
                ),
                cpu_verified_subsets=verified,
                ambiguity_tolerance=(
                    float(self.options.ambiguity_tolerance)
                    if self.options.verify_ambiguous_with_opencv
                    else 0.0
                ),
                cross_verification_threshold=(
                    float(self.options.cross_verification_threshold)
                    if self.options.verify_ambiguous_with_opencv
                    else 0.0
                ),
                cpu_verifier_workers=(
                    int(self.options.cpu_verifier_workers)
                    if self.options.verify_ambiguous_with_opencv
                    else 0
                ),
            )
        except (ValueError, UnsupportedWorkloadError):
            raise
        except Exception as exc:
            raise ZNCCExecutionError(f"fused CUDA match failed: {exc}") from exc

    def _launch_nonfinite_kernel(self, blocks, height, width, *, score):
        cp = self.cp
        self._nonfinite_kernel_ms = 0.0
        self.last_nonfinite_preprocessing["cpu_preprocessing_ms"] = 0.0
        reduction_bytes = self.options.threads_per_block * (
            16 if self.options.verify_ambiguous_with_opencv else 8) + 8
        if score not in self._nonfinite_kernels:
            source_fn = _score_kernel_source if score else _kernel_source
            source = source_fn(self.geometry, tile_width=self.tile_width,
                track_top_two=self.options.verify_ambiguous_with_opencv,
                track_outside_max=self.options.track_outside_max,
                min_window_variance_fraction=self.options.min_window_variance_fraction,
                min_safe_peak_correlation=self.options.min_safe_peak_correlation,
                unroll_corr_at=self.geometry.subset_size <= 21, patch_storage="global")
            name = "fused_score_at" if score else "fused_zncc"
            kernel = cp.RawKernel(_nonfinite_kernel_source(source), name, options=("--std=c++11",))
            kernel.compile()
            kernel.max_dynamic_shared_size_bytes = reduction_bytes
            self._nonfinite_kernels[score] = kernel
        kernel = self._nonfinite_kernels[score]
        patch, response, ss = self.geometry.patch_size, self.geometry.response_size, self.geometry.subset_size
        # Mask and patch storage share the existing workspace budget. At least
        # one row is necessary; no N-by-response-by-response map is retained.
        row_bytes = patch * patch * 4 + response * response + 4
        batch = min(int(blocks), max(1, self.options.patch_workspace_bytes // row_bytes))
        if batch < 1:
            return
        if self._patch_workspace is None or self._patch_workspace.shape[0] < batch:
            self._patch_workspace = cp.empty((batch, patch * patch), dtype=cp.float32)
        kinds, xs, ys = self._nonfinite_geometry
        base = (self.current_gpu, np.int32(height), np.int32(width),
                self.patch_x0, self.patch_y0, self.bounds_gpu, self.templates,
                self.template_inv_norm, self.template_sum, self.out_peak_x,
                self.out_peak_y, self.out_score, self.out_cross)
        if self.options.verify_ambiguous_with_opencv:
            base += (self.out_peak_margin,)
        if self.options.track_outside_max:
            base += (self.out_outside_max,)
        base += (self.low_variance_detected,)
        for first in range(0, int(blocks), batch):
            started = time.perf_counter()
            count = min(batch, int(blocks)-first)
            masks = np.zeros((count, response, response), dtype=np.uint8)
            finite_counts = np.empty(count, dtype=np.int32)
            for row in range(count):
                x, y = int(xs[first+row]), int(ys[first+row])
                x0, y0, x1, y1 = max(0,x), max(0,y), min(width,x+patch), min(height,y+patch)
                codes = kinds[y0:y1, x0:x1]
                zero = structural_nonfinite_mask(codes, ss)
                ox, oy = x0-x, y0-y
                masks[row,oy:oy+zero.shape[0],ox:ox+zero.shape[1]] = zero
                finite_counts[row] = np.count_nonzero(codes == 0)
            self.last_nonfinite_preprocessing["masked_response_cells"] += int(np.count_nonzero(masks))
            self.last_nonfinite_preprocessing["cpu_preprocessing_ms"] += (time.perf_counter()-started)*1000
            gpu_masks, gpu_counts = cp.asarray(masks), cp.asarray(finite_counts)
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            kernel((count,), (self.options.threads_per_block,),
                base + (gpu_masks, gpu_counts, self._patch_workspace, np.int32(first)),
                shared_mem=reduction_bytes)
            # Complete this bounded chunk before the host mask storage can be
            # reused; this also prevents in-flight masks accumulating by frame.
            end.record()
            end.synchronize()
            self._nonfinite_kernel_ms += float(cp.cuda.get_elapsed_time(start,end))

    def _launch_kernel(self, blocks: int, height: int, width: int, *, kernel=None) -> None:
        if self._nonfinite_geometry is not None:
            return self._launch_nonfinite_kernel(blocks, height, width, score=kernel is not None)
        kernel = self.kernel if kernel is None else kernel
        arguments = (
            self.current_gpu,
            np.int32(height), np.int32(width),
            self.patch_x0, self.patch_y0, self.bounds_gpu,
            self.templates, self.template_inv_norm, self.template_sum,
            self.out_peak_x, self.out_peak_y,
            self.out_score, self.out_cross,
        )
        if self.options.verify_ambiguous_with_opencv:
            assert self.out_peak_margin is not None
            arguments += (self.out_peak_margin,)
        if self.options.track_outside_max:
            assert self.out_outside_max is not None
            arguments += (self.out_outside_max,)
        arguments += (self.low_variance_detected,)
        if self.patch_storage == "shared":
            kernel((int(blocks),), (self.options.threads_per_block,),
                        arguments, shared_mem=self.shared_bytes)
            return
        pixels = self.geometry.patch_size ** 2
        batch = min(int(blocks), max(1, self.options.patch_workspace_bytes // (4 * pixels)))
        if batch < 1:
            return
        if self._patch_workspace is None or self._patch_workspace.shape[0] < batch:
            self._patch_workspace = self.cp.empty((batch, pixels), dtype=self.cp.float32)
        for first in range(0, int(blocks), batch):
            count = min(batch, int(blocks) - first)
            kernel((count,), (self.options.threads_per_block,),
                        arguments + (self._patch_workspace, np.int32(first)),
                        shared_mem=self.shared_bytes)
