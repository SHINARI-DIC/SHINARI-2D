"""CuPy backend for fixed-reference IC-GN (affine and quadratic shape functions).

This is the GPU implementation of ``icgn_reference.refine_batch``: the same
arithmetic (float64 solver, float64 image samples that reproduce SciPy B-spline sampling), the same status codes, and the same final resample for the ZNCC acceptance test.
The fold test that follows it (``icgn_reference.mark_folded``, worker 0.14.5)
runs after the refinement kernel, which it leaves unchanged: one determinant
per affine warp on the host, and a small kernel
(``icgn_min_jacobian_quadratic``) for the subset pixels of a quadratic warp.
``icgn_reference.run_fixed_reference_icgn`` supplies the first pass and the
neighbour-seeded retry; this module only refines batches of subsets.
The quadratic shape function has its own kernels
(``icgn_prepare_reference_quadratic``, ``icgn_refine_quadratic``) that share
the samplers; the affine kernel texts are kept unchanged, so the affine GPU
results stay those of worker 0.12.0.

Layout: one CUDA block per subset (128 threads by default; 64-128 threads
measured fastest on an RTX 4080 SUPER).  Block reductions sum in a fixed tree
order, so results are deterministic for a given threads_per_block but can
differ at the float64 round-off level between thread counts.  The reference invariants (zero-mean
subset intensities, gradients, inverse Hessians) are computed once per
session on the device from the float64 reference image.  Each refinement
launch processes the requested rows with the subset's samples kept in shared
memory; iterations run inside the kernel.  No CPU fallback exists here.
"""

# Provenance: the samplers in ``_SAMPLERS`` and the B-spline prefilter kernel
# in ``_PREFILTER_SOURCE`` below re-implement, in CUDA, the arithmetic of
#   * SciPy scipy/ndimage/src/ni_splines.c and ni_interpolation.c (cubic and
#     quintic B-spline prefilters, interpolation weights and mirror boundary).
# They follow those sources operation by operation, in the order that
# remap_emulation documents. THIRD_PARTY_LICENSES.md reproduces the copyright
# notice and license terms of SciPy.
# Method: recursive B-spline prefilter, Unser, Aldroubi & Eden (1991),
# https://doi.org/10.1109/34.75515.

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .errors import CUDAUnavailableError, ZNCCCapacityError, ZNCCExecutionError, ZNCCInitializationError
from .icgn_reference import (
    ICGNSettings,
    INTERPOLATIONS,
    QUADRATIC_SOLVER_ORDER,
    ReferencePrecomp,
    RefineResult,
    SHAPES,
    STATUS_ACCEPTED_CONVERGED,
    STATUS_ACCEPTED_MAX_ITER,
    STATUS_CURRENT_NONFINITE_OR_FLAT,
    STATUS_LOW_ZNCC,
    STATUS_REFERENCE_OUT_OF_BOUNDS,
    STATUS_REFERENCE_SINGULAR,
    STATUS_RUNNING,
    STATUS_SEED_INVALID,
    STATUS_UPDATE_SINGULAR_OR_NONFINITE,
    STATUS_WARP_OUT_OF_BOUNDS,
    mark_folded,
    p_width,
    reference_edges,
    subset_offsets,
)


def _require_cupy() -> Any:
    try:
        import cupy
    except Exception as exc:  # pragma: no cover - CPU-only installs
        raise CUDAUnavailableError(f"CuPy import failed: {exc}") from exc
    return cupy


_STATUS_DEFINES = f"""
#define STATUS_ACCEPTED_CONVERGED {STATUS_ACCEPTED_CONVERGED}
#define STATUS_ACCEPTED_MAX_ITER {STATUS_ACCEPTED_MAX_ITER}
#define STATUS_REFERENCE_OUT_OF_BOUNDS {STATUS_REFERENCE_OUT_OF_BOUNDS}
#define STATUS_REFERENCE_SINGULAR {STATUS_REFERENCE_SINGULAR}
#define STATUS_SEED_INVALID {STATUS_SEED_INVALID}
#define STATUS_WARP_OUT_OF_BOUNDS {STATUS_WARP_OUT_OF_BOUNDS}
#define STATUS_CURRENT_NONFINITE_OR_FLAT {STATUS_CURRENT_NONFINITE_OR_FLAT}
#define STATUS_UPDATE_SINGULAR_OR_NONFINITE {STATUS_UPDATE_SINGULAR_OR_NONFINITE}
#define STATUS_LOW_ZNCC {STATUS_LOW_ZNCC}
#define STATUS_RUNNING {STATUS_RUNNING}
"""


def _reference_kernel_source() -> str:
    """One thread per subset: subset intensities, gradients, inverse Hessian.

    Mirrors ``icgn_reference.prepare_reference`` (float64): central
    differences on all subset pixels, reading the pixel just outside the
    subset at its edge, and a zero derivative across a side whose bit is set
    in ``edges`` (1 left, 2 right, 4 top, 8 bottom: the subset touches the
    image border there); zero-mean intensities, 6x6 Hessian of the
    steepest-descent images and its Gauss-Jordan inverse with partial
    pivoting and the same singularity rules.
    """
    return _STATUS_DEFINES + r"""
extern "C" __global__ void icgn_prepare_reference(
    const double* __restrict__ reference,
    const int height,
    const int width,
    const int subset_count,
    const int* __restrict__ center_x,
    const int* __restrict__ center_y,
    const unsigned char* __restrict__ edges,
    const int half,
    const int pixels,
    double* __restrict__ ref_zero_mean,
    double* __restrict__ ref_gx,
    double* __restrict__ ref_gy,
    double* __restrict__ ref_norm,
    double* __restrict__ hessian_inverse,
    unsigned char* __restrict__ reference_status)
{
    const int subset = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (subset >= subset_count) return;
    const int cx = center_x[subset];
    const int cy = center_y[subset];
    const int side = 2 * half + 1;  // subset width
    const unsigned char edge = edges[subset];
    ref_norm[subset] = 0.0;
    if (cx - half < 0 || cx + half >= width || cy - half < 0 || cy + half >= height) {
        reference_status[subset] = STATUS_REFERENCE_OUT_OF_BOUNDS;
        return;
    }
    double sum = 0.0;
    int finite = 1;
    for (int k = 0; k < pixels; ++k) {
        const int ex = k % side - half;   // xi
        const int ey = k / side - half;   // eta
        const int x = cx + ex;
        const int y = cy + ey;
        const double f = reference[y * width + x];
        const double gx = ((ex == -half && (edge & 1)) || (ex == half && (edge & 2))) ? 0.0
            : 0.5 * (reference[y * width + x + 1] - reference[y * width + x - 1]);
        const double gy = ((ey == -half && (edge & 4)) || (ey == half && (edge & 8))) ? 0.0
            : 0.5 * (reference[(y + 1) * width + x] - reference[(y - 1) * width + x]);
        ref_zero_mean[(size_t)subset * pixels + k] = f;
        ref_gx[(size_t)subset * pixels + k] = gx;
        ref_gy[(size_t)subset * pixels + k] = gy;
        sum += f;
        finite &= (isfinite(f) && isfinite(gx) && isfinite(gy)) ? 1 : 0;
    }
    if (!finite || !isfinite(sum)) {
        reference_status[subset] = STATUS_REFERENCE_SINGULAR;
        return;
    }
    const double mean = sum / (double)pixels;
    double norm_square = 0.0;
    for (int k = 0; k < pixels; ++k) {
        const size_t offset = (size_t)subset * pixels + k;
        const double value = ref_zero_mean[offset] - mean;
        ref_zero_mean[offset] = value;
        norm_square += value * value;
    }
    const double norm = norm_square > 0.0 ? sqrt(norm_square) : 0.0;
    ref_norm[subset] = norm;

    double augmented[6][12];
    double max_hessian = 0.0;
    for (int row = 0; row < 6; ++row) {
        for (int col = 0; col < 6; ++col) {
            double value = 0.0;
            for (int k = 0; k < pixels; ++k) {
                const size_t offset = (size_t)subset * pixels + k;
                const double xx = (double)(k % side - half);
                const double yy = (double)(k / side - half);
                const double gx = ref_gx[offset];
                const double gy = ref_gy[offset];
                const double left = row == 0 ? gx : row == 1 ? gx * xx : row == 2 ? gx * yy
                                  : row == 3 ? gy : row == 4 ? gy * xx : gy * yy;
                const double right = col == 0 ? gx : col == 1 ? gx * xx : col == 2 ? gx * yy
                                   : col == 3 ? gy : col == 4 ? gy * xx : gy * yy;
                value += left * right;
            }
            augmented[row][col] = value;
            const double magnitude = fabs(value);
            if (magnitude > max_hessian) max_hessian = magnitude;
        }
        for (int col = 0; col < 6; ++col)
            augmented[row][6 + col] = row == col ? 1.0 : 0.0;
    }
    if (!isfinite(max_hessian) || augmented[0][0] < 1.0e-6 || augmented[3][3] < 1.0e-6
        || !isfinite(norm) || norm < 1.0e-6) {
        reference_status[subset] = STATUS_REFERENCE_SINGULAR;
        return;
    }
    for (int col = 0; col < 6; ++col) {
        int pivot_row = col;
        double pivot_magnitude = fabs(augmented[col][col]);
        for (int row = col + 1; row < 6; ++row) {
            const double candidate = fabs(augmented[row][col]);
            if (candidate > pivot_magnitude) {
                pivot_magnitude = candidate;
                pivot_row = row;
            }
        }
        if (!isfinite(pivot_magnitude) || pivot_magnitude == 0.0) {
            reference_status[subset] = STATUS_REFERENCE_SINGULAR;
            return;
        }
        if (pivot_row != col) {
            for (int j = 0; j < 12; ++j) {
                const double temporary = augmented[col][j];
                augmented[col][j] = augmented[pivot_row][j];
                augmented[pivot_row][j] = temporary;
            }
        }
        const double pivot = augmented[col][col];
        for (int j = 0; j < 12; ++j)
            augmented[col][j] /= pivot;
        for (int row = 0; row < 6; ++row) {
            if (row == col) continue;
            const double factor = augmented[row][col];
            for (int j = 0; j < 12; ++j)
                augmented[row][j] -= factor * augmented[col][j];
        }
    }
    for (int row = 0; row < 6; ++row) {
        for (int col = 0; col < 6; ++col) {
            const double value = augmented[row][6 + col];
            if (!isfinite(value)) {
                reference_status[subset] = STATUS_REFERENCE_SINGULAR;
                return;
            }
            hessian_inverse[(size_t)subset * 36 + row * 6 + col] = value;
        }
    }
    reference_status[subset] = STATUS_RUNNING;
}
"""


_SAMPLERS = {
    "bspline3": r"""
__device__ __forceinline__ double bspline_mirror_coordinate(double c, const int n)
{
    if (n <= 1) return 0.0;
    const double sz2 = (double)(2 * n - 2);
    if (c < 0.0) {
        c = __dadd_rn(__dmul_rn(sz2, trunc(__ddiv_rn(-c, sz2))), c);
        c = (c <= (double)(1 - n)) ? __dadd_rn(c, sz2) : -c;
    } else if (c > (double)(n - 1)) {
        c = __dsub_rn(c, __dmul_rn(sz2, trunc(__ddiv_rn(c, sz2))));
        if (c >= (double)n) c = __dsub_rn(sz2, c);
    }
    return c;
}

__device__ __forceinline__ int bspline_mirror_index(int k, const int n)
{
    if (n <= 1) return 0;
    const int s2 = 2 * n - 2;
    if (k < 0) {
        k = s2 * ((-k) / s2) + k;
        k = (k <= 1 - n) ? k + s2 : -k;
    } else if (k >= n) {
        k = k - s2 * (k / s2);
        if (k >= n) k = s2 - k;
    }
    return k;
}

__device__ __forceinline__ void bspline_axis(
    const double coordinate, const int n, int* idx, double* w)
{
    const double c = bspline_mirror_coordinate(coordinate, n);
    const double fl = floor(c);
    const int start = (int)fl - 1;
    const double t = __dsub_rn(c, fl);
    const double u = __dsub_rn(1.0, t);
    const double w1 = __ddiv_rn(__dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(t, t),
        __dsub_rn(t, 2.0)), 3.0), 4.0), 6.0);
    const double w2 = __ddiv_rn(__dadd_rn(__dmul_rn(__dmul_rn(__dmul_rn(u, u),
        __dsub_rn(u, 2.0)), 3.0), 4.0), 6.0);
    const double w0 = __ddiv_rn(__dmul_rn(__dmul_rn(u, u), u), 6.0);
    double w3 = __dsub_rn(1.0, w0);
    w3 = __dsub_rn(w3, w1);
    w3 = __dsub_rn(w3, w2);
    w[0] = w0;
    w[1] = w1;
    w[2] = w2;
    w[3] = w3;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        idx[j] = bspline_mirror_index(start + j, n);
}

__device__ __forceinline__ double sample_frame(
    const float* __restrict__ image, const double* __restrict__ coeffs,
    const int height, const int width, const double x, const double y)
{
    int kx[4];
    int ky[4];
    double wx[4];
    double wy[4];
    bspline_axis(x, width, kx, wx);
    bspline_axis(y, height, ky, wy);
    double acc = 0.0;
    #pragma unroll
    for (int jy = 0; jy < 4; ++jy) {
        const double* row = coeffs + (size_t)ky[jy] * width;
        #pragma unroll
        for (int jx = 0; jx < 4; ++jx)
            acc = __dadd_rn(acc, __dmul_rn(__dmul_rn(row[kx[jx]], wy[jy]), wx[jx]));
    }
    return acc;
}
""",
    # SciPy map_coordinates(order=5, mode="mirror", prefilter=False) on the
    # float64 B-spline coefficients (bspline5_prefilter): mirror the
    # coordinate, floor, quintic B-spline weights in the written float64 order
    # (remap_emulation.bspline5_sample), per-tap integer mirror, row-major
    # accumulation (coef*wy)*wx from 0 over 6 x 6 taps.  Every operation is a
    # separately rounded IEEE double (no FMA).  The two mirror functions are
    # the ones of the bspline3 sampler, character for character.
    "bspline5": r"""
__device__ __forceinline__ double bspline_mirror_coordinate(double c, const int n)
{
    if (n <= 1) return 0.0;
    const double sz2 = (double)(2 * n - 2);
    if (c < 0.0) {
        c = __dadd_rn(__dmul_rn(sz2, trunc(__ddiv_rn(-c, sz2))), c);
        c = (c <= (double)(1 - n)) ? __dadd_rn(c, sz2) : -c;
    } else if (c > (double)(n - 1)) {
        c = __dsub_rn(c, __dmul_rn(sz2, trunc(__ddiv_rn(c, sz2))));
        if (c >= (double)n) c = __dsub_rn(sz2, c);
    }
    return c;
}

__device__ __forceinline__ int bspline_mirror_index(int k, const int n)
{
    if (n <= 1) return 0;
    const int s2 = 2 * n - 2;
    if (k < 0) {
        k = s2 * ((-k) / s2) + k;
        k = (k <= 1 - n) ? k + s2 : -k;
    } else if (k >= n) {
        k = k - s2 * (k / s2);
        if (k >= n) k = s2 - k;
    }
    return k;
}

__device__ __forceinline__ void bspline5_axis(
    const double coordinate, const int n, int* idx, double* w)
{
    const double c = bspline_mirror_coordinate(coordinate, n);
    const double fl = floor(c);
    const int start = (int)fl - 2;
    const double t = __dsub_rn(c, fl);
    const double u = __dsub_rn(1.0, t);
    const double tt = __dmul_rn(t, t);
    const double a2 = __dsub_rn(0.25, __ddiv_rn(t, 12.0));
    const double b2 = __dsub_rn(__dmul_rn(tt, a2), 0.5);
    const double w2 = __dadd_rn(__dmul_rn(tt, b2), 0.55);
    const double uu = __dmul_rn(u, u);
    const double a3 = __dsub_rn(0.25, __ddiv_rn(u, 12.0));
    const double b3 = __dsub_rn(__dmul_rn(uu, a3), 0.5);
    const double w3 = __dadd_rn(__dmul_rn(uu, b3), 0.55);
    const double t1 = __dadd_rn(t, 1.0);
    const double a1 = __dsub_rn(__ddiv_rn(t1, 24.0), 0.375);
    const double b1 = __dadd_rn(__dmul_rn(t1, a1), 1.25);
    const double c1 = __dsub_rn(__dmul_rn(t1, b1), 1.75);
    const double d1 = __dadd_rn(__dmul_rn(t1, c1), 0.625);
    const double w1 = __dadd_rn(__dmul_rn(t1, d1), 0.425);
    const double u1 = __dadd_rn(u, 1.0);
    const double a4 = __dsub_rn(__ddiv_rn(u1, 24.0), 0.375);
    const double b4 = __dadd_rn(__dmul_rn(u1, a4), 1.25);
    const double c4 = __dsub_rn(__dmul_rn(u1, b4), 1.75);
    const double d4 = __dadd_rn(__dmul_rn(u1, c4), 0.625);
    const double w4 = __dadd_rn(__dmul_rn(u1, d4), 0.425);
    const double w0 = __ddiv_rn(__dmul_rn(__dmul_rn(u, uu), uu), 120.0);
    double w5 = __dsub_rn(1.0, w0);
    w5 = __dsub_rn(w5, w1);
    w5 = __dsub_rn(w5, w2);
    w5 = __dsub_rn(w5, w3);
    w5 = __dsub_rn(w5, w4);
    w[0] = w0;
    w[1] = w1;
    w[2] = w2;
    w[3] = w3;
    w[4] = w4;
    w[5] = w5;
    #pragma unroll
    for (int j = 0; j < 6; ++j)
        idx[j] = bspline_mirror_index(start + j, n);
}

__device__ __forceinline__ double sample_frame(
    const float* __restrict__ image, const double* __restrict__ coeffs,
    const int height, const int width, const double x, const double y)
{
    int kx[6];
    int ky[6];
    double wx[6];
    double wy[6];
    bspline5_axis(x, width, kx, wx);
    bspline5_axis(y, height, ky, wy);
    double acc = 0.0;
    #pragma unroll
    for (int jy = 0; jy < 6; ++jy) {
        const double* row = coeffs + (size_t)ky[jy] * width;
        #pragma unroll
        for (int jx = 0; jx < 6; ++jx)
            acc = __dadd_rn(acc, __dmul_rn(__dmul_rn(row[kx[jx]], wy[jy]), wx[jx]));
    }
    return acc;
}
""",
}




# SciPy spline_filter(order=3, mode="mirror") on one set of lines: thread per
# line, elements along the line are ``lines`` apart (column layout).  ``gain``,
# ``zn1`` (= pow(z, n-1)), ``causal_denominator`` (= 1 - zn1*zn1) and
# ``anticausal_denominator`` (= z*z - 1) are computed on the host in float64
# exactly as remap_emulation.bspline3_prefilter does; every device operation
# is a separately rounded IEEE double (no FMA).
# For bspline5 the same kernel is launched once per pole (see
# _prefilter_bspline5): the first launch of an axis multiplies by the total
# gain, the second by exactly 1.0.
_PREFILTER_SOURCE = r"""
extern "C" __global__ void bspline3_filter_lines(
    const double* __restrict__ input,
    double* __restrict__ output,
    const int n,
    const int lines,
    const double z,
    const double gain,
    const double zn1,
    const double causal_denominator,
    const double anticausal_denominator)
{
    const int line = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (line >= lines) return;
    const size_t stride = (size_t)lines;
    double* c = output + line;
    const double* src = input + line;
    if (n <= 1) {
        for (int i = 0; i < n; ++i) c[(size_t)i * stride] = src[(size_t)i * stride];
        return;
    }
    for (int i = 0; i < n; ++i)
        c[(size_t)i * stride] = __dmul_rn(src[(size_t)i * stride], gain);
    double c0 = __dadd_rn(c[0], __dmul_rn(zn1, c[(size_t)(n - 1) * stride]));
    double zi = z;
    for (int i = 1; i < n - 1; ++i) {
        c0 = __dadd_rn(c0, __dmul_rn(zi, __dadd_rn(c[(size_t)i * stride],
                 __dmul_rn(zn1, c[(size_t)(n - 1 - i) * stride]))));
        zi = __dmul_rn(zi, z);
    }
    c[0] = __ddiv_rn(c0, causal_denominator);
    for (int i = 1; i < n; ++i)
        c[(size_t)i * stride] = __dadd_rn(c[(size_t)i * stride],
                                          __dmul_rn(z, c[(size_t)(i - 1) * stride]));
    c[(size_t)(n - 1) * stride] = __ddiv_rn(
        __dmul_rn(__dadd_rn(__dmul_rn(z, c[(size_t)(n - 2) * stride]),
                            c[(size_t)(n - 1) * stride]), z),
        anticausal_denominator);
    for (int i = n - 2; i >= 0; --i)
        c[(size_t)i * stride] = __dmul_rn(z, __dsub_rn(c[(size_t)(i + 1) * stride],
                                                       c[(size_t)i * stride]));
}
"""




def bspline5_coefficients(cp: Any, prefilter_kernel: Any, source64: Any) -> Any:
    """``scipy.ndimage.spline_filter(order=5, mode="mirror")`` of a float64 image on the GPU.

    ``source64`` is a C-contiguous float64 (H, W) device array (a NaN-free
    image; the callers fill non-finite pixels with the median of the finite
    ones first) and ``prefilter_kernel`` the compiled ``bspline3_filter_lines``
    of ``_PREFILTER_SOURCE``.  Returns a new C-contiguous float64 (H, W) array:
    the coefficients of ``remap_emulation.bspline5_prefilter``, bit for bit.

    Same passes as ``FixedReferenceICGNSession._prefilter_bspline3`` (columns,
    then rows of that result, the second pass on the transposed array).  The
    line kernel filters for one pole per launch; it is launched once per pole
    of ``remap_emulation.BSPLINE5_POLES``, in that order.  The first launch of
    an axis multiplies by the total gain, the second by exactly 1.0, which is
    SciPy's order (gain, pole 0, pole 1).  The IC-GN sessions use it for each
    current frame (_prefilter_bspline5).
    """
    from . import remap_emulation

    poles = tuple(float(z) for z in remap_emulation.BSPLINE5_POLES)
    gain = 1.0
    for z in poles:
        gain *= (1.0 - z) * (1.0 - 1.0 / z)
    height, width = (int(v) for v in source64.shape)
    source = source64
    target = None
    for n, lines in ((height, width), (width, height)):
        block = 128
        grid = (lines + block - 1) // block
        line_gain = gain
        for z in poles:
            zn1 = remap_emulation.integer_power(z, n - 1)
            target = cp.empty((n, lines), dtype=cp.float64)
            prefilter_kernel(
                (grid,), (block,),
                (
                    source, target, np.int32(n), np.int32(lines), np.float64(z),
                    np.float64(line_gain), np.float64(zn1), np.float64(1.0 - zn1 * zn1),
                    np.float64(z * z - 1.0),
                ),
            )
            source = target
            line_gain = 1.0
        source = cp.ascontiguousarray(target.T)
    return source


def _refine_kernel_source(threads: int, interpolation: str, sample_storage: str = "shared") -> str:
    if sample_storage not in ("shared", "global"):
        raise ValueError("sample storage must be shared or global")
    prologue = _STATUS_DEFINES + f"#define THREADS {threads}\n"
    source = prologue + _SAMPLERS[interpolation] + r"""
extern "C" __global__ void icgn_refine(
    const float* __restrict__ current,
    const double* __restrict__ coeffs,
    const int height,
    const int width,
    const int pixels,
    const int half,
    const double* __restrict__ ref_zero_mean,
    const double* __restrict__ ref_gx,
    const double* __restrict__ ref_gy,
    const double* __restrict__ ref_norm,
    const double* __restrict__ hessian_inverse,
    const unsigned char* __restrict__ reference_status,
    const int* __restrict__ rows,
    const double* __restrict__ origin_x,
    const double* __restrict__ origin_y,
    const double* __restrict__ initial_p,
    const unsigned char* __restrict__ seed_valid,
    const int max_iter,
    const double convergence_tolerance,
    const double reject_zncc,
    double* __restrict__ output_p,
    double* __restrict__ output_zncc,
    int* __restrict__ output_iterations,
    unsigned char* __restrict__ output_status,
    unsigned char* __restrict__ output_converged)
{
    const int item = (int)blockIdx.x;
    const int subset = rows[item];
    const int tid = (int)threadIdx.x;
    const int side = 2 * half + 1;
    extern __shared__ unsigned char raw_shared[];
    double* samples = reinterpret_cast<double*>(raw_shared);
    double* reduction = samples + pixels;
    int* bad = reinterpret_cast<int*>(reduction + 7 * THREADS);
    __shared__ double p[6];
    __shared__ double increment[6];
    __shared__ double moving_mean;
    __shared__ double moving_norm;
    __shared__ int iterations;
    __shared__ int active;
    __shared__ int converged;
    __shared__ unsigned char status;

    const double ox = origin_x[item];
    const double oy = origin_y[item];
    const double fnorm = ref_norm[subset];
    const size_t base = (size_t)subset * pixels;

    if (tid == 0) {
        #pragma unroll
        for (int j = 0; j < 6; ++j)
            p[j] = initial_p[item * 6 + j];
        iterations = 0;
        converged = 0;
        status = STATUS_RUNNING;
        if (reference_status[subset] != STATUS_RUNNING) {
            status = reference_status[subset];
            active = 0;
        } else if (!seed_valid[item] || !isfinite(ox) || !isfinite(oy)
                   || !isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2])
                   || !isfinite(p[3]) || !isfinite(p[4]) || !isfinite(p[5])) {
            status = STATUS_SEED_INVALID;
            active = 0;
        } else {
            active = 1;
        }
    }
    __syncthreads();

    for (int iteration = 0; iteration < max_iter; ++iteration) {
        if (!active) break;
        double local_sum = 0.0;
        double local_square = 0.0;
        int local_bad = 0;
        for (int k = tid; k < pixels; k += THREADS) {
            const double xx = (double)(k % side - half);
            const double yy = (double)(k / side - half);
            const double wx = ox + xx + p[0] + p[1] * xx + p[2] * yy;
            const double wy = oy + yy + p[3] + p[4] * xx + p[5] * yy;
            // Only the inner (ss-2)^2 pixels must map inside the image; an
            // outer pixel up to about 1 px outside reads the mirror extension.
            const bool inner = (k % side) > 0 && (k % side) < side - 1
                               && (k / side) > 0 && (k / side) < side - 1;
            double value = 0.0;
            if (!isfinite(wx) || !isfinite(wy)
                || (inner && (wx < 0.0 || wx > (double)(width - 1)
                              || wy < 0.0 || wy > (double)(height - 1)))) {
                local_bad |= 1;
            } else {
                value = sample_frame(current, coeffs, height, width, wx, wy);
                if (!isfinite(value)) local_bad |= 2;
            }
            samples[k] = value;
            local_sum += value;
            local_square += value * value;
        }
        reduction[tid] = local_sum;
        reduction[THREADS + tid] = local_square;
        bad[tid] = local_bad;
        __syncthreads();
        for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                reduction[tid] += reduction[tid + offset];
                reduction[THREADS + tid] += reduction[THREADS + tid + offset];
                bad[tid] |= bad[tid + offset];
            }
            __syncthreads();
        }
        if (tid == 0) {
            iterations = iteration + 1;
            if (bad[0] & 1) {
                status = STATUS_WARP_OUT_OF_BOUNDS;
                active = 0;
            } else if (bad[0] & 2) {
                status = STATUS_CURRENT_NONFINITE_OR_FLAT;
                active = 0;
            } else {
                moving_mean = reduction[0] / (double)pixels;
                // sum((g - mean)^2) evaluated in the second pass below; the
                // closed form is only used to detect a degenerate frame early.
                active = 1;
            }
        }
        __syncthreads();
        if (!active) break;

        // Zero-mean norm computed exactly as the reference: sum((g - mean)^2).
        double local_zm_square = 0.0;
        for (int k = tid; k < pixels; k += THREADS) {
            const double gz = samples[k] - moving_mean;
            local_zm_square += gz * gz;
        }
        reduction[tid] = local_zm_square;
        __syncthreads();
        for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
            if (tid < offset) reduction[tid] += reduction[tid + offset];
            __syncthreads();
        }
        if (tid == 0) {
            moving_norm = reduction[0] > 0.0 ? sqrt(reduction[0]) : 0.0;
            if (!isfinite(moving_norm) || moving_norm < 1.0e-6) {
                status = STATUS_CURRENT_NONFINITE_OR_FLAT;
                active = 0;
            }
        }
        __syncthreads();
        if (!active) break;

        double local_b0 = 0.0, local_b1 = 0.0, local_b2 = 0.0;
        double local_b3 = 0.0, local_b4 = 0.0, local_b5 = 0.0;
        for (int k = tid; k < pixels; k += THREADS) {
            const double fz = ref_zero_mean[base + k];
            const double gz = samples[k] - moving_mean;
            const double err = (fnorm / moving_norm) * gz - fz;
            const double gx = ref_gx[base + k];
            const double gy = ref_gy[base + k];
            const double xx = (double)(k % side - half);
            const double yy = (double)(k / side - half);
            local_b0 += gx * err;
            local_b1 += gx * xx * err;
            local_b2 += gx * yy * err;
            local_b3 += gy * err;
            local_b4 += gy * xx * err;
            local_b5 += gy * yy * err;
        }
        reduction[0 * THREADS + tid] = local_b0;
        reduction[1 * THREADS + tid] = local_b1;
        reduction[2 * THREADS + tid] = local_b2;
        reduction[3 * THREADS + tid] = local_b3;
        reduction[4 * THREADS + tid] = local_b4;
        reduction[5 * THREADS + tid] = local_b5;
        __syncthreads();
        for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                #pragma unroll
                for (int j = 0; j < 6; ++j)
                    reduction[j * THREADS + tid] += reduction[j * THREADS + tid + offset];
            }
            __syncthreads();
        }

        if (tid == 0) {
            const double* inverse = hessian_inverse + (size_t)subset * 36;
            int finite_update = 1;
            #pragma unroll
            for (int row = 0; row < 6; ++row) {
                double value = 0.0;
                #pragma unroll
                for (int col = 0; col < 6; ++col)
                    value += inverse[row * 6 + col] * reduction[col * THREADS];
                increment[row] = value;
                finite_update &= isfinite(value) ? 1 : 0;
            }
            const double a00 = 1.0 + increment[1];
            const double a01 = increment[2];
            const double a10 = increment[4];
            const double a11 = 1.0 + increment[5];
            const double determinant = a00 * a11 - a01 * a10;
            if (!finite_update || !isfinite(determinant) || determinant == 0.0) {
                status = STATUS_UPDATE_SINGULAR_OR_NONFINITE;
                active = 0;
            } else {
                const double inv00 = a11 / determinant;
                const double inv01 = -a01 / determinant;
                const double inv10 = -a10 / determinant;
                const double inv11 = a00 / determinant;
                const double p00 = 1.0 + p[1];
                const double p01 = p[2];
                const double p10 = p[4];
                const double p11 = 1.0 + p[5];
                const double new00 = p00 * inv00 + p01 * inv10;
                const double new01 = p00 * inv01 + p01 * inv11;
                const double new10 = p10 * inv00 + p11 * inv10;
                const double new11 = p10 * inv01 + p11 * inv11;
                const double new_tx = p[0] - new00 * increment[0] - new01 * increment[3];
                const double new_ty = p[3] - new10 * increment[0] - new11 * increment[3];
                const double h = (double)half;
                const double stop_square =
                    increment[0] * increment[0] + increment[3] * increment[3]
                    + h * h * (increment[1] * increment[1] + increment[2] * increment[2]
                               + increment[4] * increment[4] + increment[5] * increment[5]);
                const double stop_mag = sqrt(stop_square);
                if (!isfinite(new_tx) || !isfinite(new_ty) || !isfinite(new00) || !isfinite(new01)
                    || !isfinite(new10) || !isfinite(new11) || !isfinite(stop_mag)) {
                    status = STATUS_UPDATE_SINGULAR_OR_NONFINITE;
                    active = 0;
                } else {
                    p[0] = new_tx;
                    p[1] = new00 - 1.0;
                    p[2] = new01;
                    p[3] = new_ty;
                    p[4] = new10;
                    p[5] = new11 - 1.0;
                    if (stop_mag < convergence_tolerance) {
                        converged = 1;
                        status = STATUS_ACCEPTED_CONVERGED;
                        active = 0;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && status == STATUS_RUNNING)
        status = STATUS_ACCEPTED_MAX_ITER;
    __syncthreads();

    // Final resample at the returned warp (CPU: sample_normalized() after the loop).
    double final_zncc = nan("");
    if (status == STATUS_ACCEPTED_CONVERGED || status == STATUS_ACCEPTED_MAX_ITER) {
        double local_sum = 0.0;
        int local_bad = 0;
        for (int k = tid; k < pixels; k += THREADS) {
            const double xx = (double)(k % side - half);
            const double yy = (double)(k / side - half);
            const double wx = ox + xx + p[0] + p[1] * xx + p[2] * yy;
            const double wy = oy + yy + p[3] + p[4] * xx + p[5] * yy;
            // Only the inner (ss-2)^2 pixels must map inside the image; an
            // outer pixel up to about 1 px outside reads the mirror extension.
            const bool inner = (k % side) > 0 && (k % side) < side - 1
                               && (k / side) > 0 && (k / side) < side - 1;
            double value = 0.0;
            if (!isfinite(wx) || !isfinite(wy)
                || (inner && (wx < 0.0 || wx > (double)(width - 1)
                              || wy < 0.0 || wy > (double)(height - 1)))) {
                local_bad |= 1;
            } else {
                value = sample_frame(current, coeffs, height, width, wx, wy);
                if (!isfinite(value)) local_bad |= 2;
            }
            samples[k] = value;
            local_sum += value;
        }
        reduction[tid] = local_sum;
        bad[tid] = local_bad;
        __syncthreads();
        for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                reduction[tid] += reduction[tid + offset];
                bad[tid] |= bad[tid + offset];
            }
            __syncthreads();
        }
        if (tid == 0) {
            if (bad[0] & 1) status = STATUS_WARP_OUT_OF_BOUNDS;
            else if (bad[0] & 2) status = STATUS_CURRENT_NONFINITE_OR_FLAT;
            moving_mean = reduction[0] / (double)pixels;
        }
        __syncthreads();
        if (status == STATUS_ACCEPTED_CONVERGED || status == STATUS_ACCEPTED_MAX_ITER) {
            double local_zm_square = 0.0;
            for (int k = tid; k < pixels; k += THREADS) {
                const double gz = samples[k] - moving_mean;
                local_zm_square += gz * gz;
            }
            reduction[tid] = local_zm_square;
            __syncthreads();
            for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
                if (tid < offset) reduction[tid] += reduction[tid + offset];
                __syncthreads();
            }
            if (tid == 0) {
                moving_norm = reduction[0] > 0.0 ? sqrt(reduction[0]) : 0.0;
                if (!isfinite(moving_norm) || moving_norm < 1.0e-6)
                    status = STATUS_CURRENT_NONFINITE_OR_FLAT;
            }
            __syncthreads();
            if (status == STATUS_ACCEPTED_CONVERGED || status == STATUS_ACCEPTED_MAX_ITER) {
                double local_diff_square = 0.0;
                for (int k = tid; k < pixels; k += THREADS) {
                    const double fz = ref_zero_mean[base + k];
                    const double gz = samples[k] - moving_mean;
                    const double diff = fz / fnorm - gz / moving_norm;
                    local_diff_square += diff * diff;
                }
                reduction[tid] = local_diff_square;
                __syncthreads();
                for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
                    if (tid < offset) reduction[tid] += reduction[tid + offset];
                    __syncthreads();
                }
                if (tid == 0) {
                    final_zncc = 1.0 - 0.5 * reduction[0];
                    if (!isfinite(final_zncc) || final_zncc < reject_zncc)
                        status = STATUS_LOW_ZNCC;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int j = 0; j < 6; ++j)
            output_p[item * 6 + j] = p[j];
        output_zncc[item] = final_zncc;
        output_iterations[item] = iterations;
        output_converged[item] = (unsigned char)converged;
        output_status[item] = status;
    }
}
"""


    if sample_storage == "global":
        changes = (
            ("    unsigned char* __restrict__ output_converged)\n{\n"
             "    const int item = (int)blockIdx.x;",
             "    unsigned char* __restrict__ output_converged,\n"
             "    double* __restrict__ sample_workspace, const int item_base)\n{\n"
             "    const int item = item_base + (int)blockIdx.x;"),
            ("    double* samples = reinterpret_cast<double*>(raw_shared);\n"
             "    double* reduction = samples + pixels;",
             "    double* samples = sample_workspace + (size_t)blockIdx.x * pixels;\n"
             "    double* reduction = reinterpret_cast<double*>(raw_shared);"),
        )
        for old, new in changes:
            if source.count(old) != 1:
                raise AssertionError("global sample source layout changed")
            source = source.replace(old, new)
    return source


# ----------------------------------------------------------------- quadratic
# The quadratic shape function. These kernels transcribe
# icgn_reference.prepare_reference(shape="quadratic") and
# icgn_reference._refine_batch_quadratic operation by operation: every
# product and sum outside the block reductions is a separately rounded IEEE
# double (__dmul_rn, __dadd_rn, __dsub_rn, __ddiv_rn; no contracted
# multiply-add), in the order the reference writes it. Block reductions sum
# in a fixed tree order, which differs from NumPy's summation only at the
# float64 round-off level. The warp is kept in the solver order (u, du/dx,
# du/dy, d2u/dx2, d2u/dxdy, d2u/dy2, v, ...); the session converts it from
# and to the twelve-column p of icgn_reference.

# Static shared memory of icgn_refine_quadratic (p and increment of twelve
# doubles, the mean, norm and four flags), with alignment, kept free when
# the dynamic size is chosen.
_AFFINE_STATIC_SHARED_BYTES = 128  # 14 doubles, 3 ints and a status byte, aligned.
_QUADRATIC_STATIC_SHARED_BYTES = 256
# Double sums per thread in the reduction buffer: the twelve b sums.
_QUADRATIC_REDUCTION_SLOTS = 12


def _reference_kernel_source_quadratic() -> str:
    """One thread per subset: the quadratic invariants (12x12 inverse Hessian).

    The subset intensities, gradients and zero-mean values are those of
    ``_reference_kernel_source``. The twelve steepest-descent values of a
    pixel are ``gx`` and then ``gy`` times ``(1, xi, eta, xi^2/2, xi*eta,
    eta^2/2)`` with ``xi^2/2 = (0.5 * xi) * xi``; the Hessian sums their
    products over the pixels in order (upper triangle, mirrored); the
    inverse is the partial-pivot Gauss-Jordan elimination of
    ``icgn_reference._gauss_jordan_inverse`` on a 12 x 24 matrix, singular
    when ``H[0][0]`` or ``H[6][6]`` is below 1e-6, a pivot is exactly zero
    or non-finite, or the inverse has a non-finite entry. The inverse is
    written row-major, 144 values per subset.
    """
    return _STATUS_DEFINES + r"""
extern "C" __global__ void icgn_prepare_reference_quadratic(
    const double* __restrict__ reference,
    const int height,
    const int width,
    const int subset_count,
    const int* __restrict__ center_x,
    const int* __restrict__ center_y,
    const unsigned char* __restrict__ edges,
    const int half,
    const int pixels,
    double* __restrict__ ref_zero_mean,
    double* __restrict__ ref_gx,
    double* __restrict__ ref_gy,
    double* __restrict__ ref_norm,
    double* __restrict__ hessian_inverse,
    unsigned char* __restrict__ reference_status)
{
    const int subset = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (subset >= subset_count) return;
    const int cx = center_x[subset];
    const int cy = center_y[subset];
    const int side = 2 * half + 1;  // subset width
    const unsigned char edge = edges[subset];
    ref_norm[subset] = 0.0;
    if (cx - half < 0 || cx + half >= width || cy - half < 0 || cy + half >= height) {
        reference_status[subset] = STATUS_REFERENCE_OUT_OF_BOUNDS;
        return;
    }
    double sum = 0.0;
    int finite = 1;
    for (int k = 0; k < pixels; ++k) {
        const int ex = k % side - half;   // xi
        const int ey = k / side - half;   // eta
        const int x = cx + ex;
        const int y = cy + ey;
        const double f = reference[y * width + x];
        const double gx = ((ex == -half && (edge & 1) != 0) || (ex == half && (edge & 2) != 0)) ? 0.0
            : __dmul_rn(0.5, __dsub_rn(reference[y * width + x + 1], reference[y * width + x - 1]));
        const double gy = ((ey == -half && (edge & 4) != 0) || (ey == half && (edge & 8) != 0)) ? 0.0
            : __dmul_rn(0.5, __dsub_rn(reference[(y + 1) * width + x], reference[(y - 1) * width + x]));
        ref_zero_mean[(size_t)subset * pixels + k] = f;
        ref_gx[(size_t)subset * pixels + k] = gx;
        ref_gy[(size_t)subset * pixels + k] = gy;
        sum = __dadd_rn(sum, f);
        finite &= (isfinite(f) && isfinite(gx) && isfinite(gy)) ? 1 : 0;
    }
    if (finite == 0 || !isfinite(sum)) {
        reference_status[subset] = STATUS_REFERENCE_SINGULAR;
        return;
    }
    const double mean = __ddiv_rn(sum, (double)pixels);
    double norm_square = 0.0;
    for (int k = 0; k < pixels; ++k) {
        const size_t offset = (size_t)subset * pixels + k;
        const double value = __dsub_rn(ref_zero_mean[offset], mean);
        ref_zero_mean[offset] = value;
        norm_square = __dadd_rn(norm_square, __dmul_rn(value, value));
    }
    const double norm = norm_square > 0.0 ? sqrt(norm_square) : 0.0;
    ref_norm[subset] = norm;

    double augmented[12][24];
    #pragma unroll
    for (int row = 0; row < 12; ++row) {
        #pragma unroll
        for (int col = 0; col < 24; ++col)
            augmented[row][col] = (col >= 12 && col - 12 == row) ? 1.0 : 0.0;
    }
    for (int k = 0; k < pixels; ++k) {
        const size_t offset = (size_t)subset * pixels + k;
        const double xi = (double)(k % side - half);
        const double eta = (double)(k / side - half);
        const double xx = __dmul_rn(__dmul_rn(0.5, xi), xi);
        const double xy = __dmul_rn(xi, eta);
        const double yy = __dmul_rn(__dmul_rn(0.5, eta), eta);
        const double gx = ref_gx[offset];
        const double gy = ref_gy[offset];
        double sd[12];
        sd[0] = gx;
        sd[1] = __dmul_rn(gx, xi);
        sd[2] = __dmul_rn(gx, eta);
        sd[3] = __dmul_rn(gx, xx);
        sd[4] = __dmul_rn(gx, xy);
        sd[5] = __dmul_rn(gx, yy);
        sd[6] = gy;
        sd[7] = __dmul_rn(gy, xi);
        sd[8] = __dmul_rn(gy, eta);
        sd[9] = __dmul_rn(gy, xx);
        sd[10] = __dmul_rn(gy, xy);
        sd[11] = __dmul_rn(gy, yy);
        #pragma unroll
        for (int row = 0; row < 12; ++row) {
            #pragma unroll
            for (int col = row; col < 12; ++col)
                augmented[row][col] = __dadd_rn(augmented[row][col], __dmul_rn(sd[row], sd[col]));
        }
    }
    double max_hessian = 0.0;
    #pragma unroll
    for (int row = 0; row < 12; ++row) {
        #pragma unroll
        for (int col = 0; col < 12; ++col) {
            if (col < row) augmented[row][col] = augmented[col][row];
            const double magnitude = fabs(augmented[row][col]);
            if (magnitude > max_hessian || !isfinite(magnitude)) max_hessian = magnitude;
        }
    }
    if (!isfinite(max_hessian) || augmented[0][0] < 1.0e-6 || augmented[6][6] < 1.0e-6
        || !isfinite(norm) || norm < 1.0e-6) {
        reference_status[subset] = STATUS_REFERENCE_SINGULAR;
        return;
    }
    for (int col = 0; col < 12; ++col) {
        int pivot_row = col;
        double pivot_magnitude = fabs(augmented[col][col]);
        for (int row = col + 1; row < 12; ++row) {
            const double candidate = fabs(augmented[row][col]);
            if (candidate > pivot_magnitude) {
                pivot_magnitude = candidate;
                pivot_row = row;
            }
        }
        if (!isfinite(pivot_magnitude) || pivot_magnitude == 0.0) {
            reference_status[subset] = STATUS_REFERENCE_SINGULAR;
            return;
        }
        if (pivot_row != col) {
            for (int j = 0; j < 24; ++j) {
                const double temporary = augmented[col][j];
                augmented[col][j] = augmented[pivot_row][j];
                augmented[pivot_row][j] = temporary;
            }
        }
        const double pivot = augmented[col][col];
        for (int j = 0; j < 24; ++j)
            augmented[col][j] = __ddiv_rn(augmented[col][j], pivot);
        for (int row = 0; row < 12; ++row) {
            if (row == col) continue;
            const double factor = augmented[row][col];
            for (int j = 0; j < 24; ++j)
                augmented[row][j] = __dsub_rn(augmented[row][j], __dmul_rn(factor, augmented[col][j]));
        }
    }
    for (int row = 0; row < 12; ++row) {
        for (int col = 0; col < 12; ++col) {
            const double value = augmented[row][12 + col];
            if (!isfinite(value)) {
                reference_status[subset] = STATUS_REFERENCE_SINGULAR;
                return;
            }
            hessian_inverse[(size_t)subset * 144 + row * 12 + col] = value;
        }
    }
    reference_status[subset] = STATUS_RUNNING;
}
"""


_QUADRATIC_REFINE_BODY = r"""
// Sample position of subset pixel k under the quadratic warp q (solver order):
// x0 + xi + q0 + q1 xi + q2 eta + q3 xi^2/2 + q4 xi eta + q5 eta^2/2 from the
// left (likewise y), with xi^2/2 = (0.5 * xi) * xi.
__device__ __forceinline__ void quadratic_position(
    const double* q, const double ox, const double oy, const int k,
    const int side, const int half, double* wx, double* wy)
{
    const double xi = (double)(k % side - half);
    const double eta = (double)(k / side - half);
    const double xx = __dmul_rn(__dmul_rn(0.5, xi), xi);
    const double xy = __dmul_rn(xi, eta);
    const double yy = __dmul_rn(__dmul_rn(0.5, eta), eta);
    double x = __dadd_rn(ox, xi);
    x = __dadd_rn(x, q[0]);
    x = __dadd_rn(x, __dmul_rn(q[1], xi));
    x = __dadd_rn(x, __dmul_rn(q[2], eta));
    x = __dadd_rn(x, __dmul_rn(q[3], xx));
    x = __dadd_rn(x, __dmul_rn(q[4], xy));
    x = __dadd_rn(x, __dmul_rn(q[5], yy));
    double y = __dadd_rn(oy, eta);
    y = __dadd_rn(y, q[6]);
    y = __dadd_rn(y, __dmul_rn(q[7], xi));
    y = __dadd_rn(y, __dmul_rn(q[8], eta));
    y = __dadd_rn(y, __dmul_rn(q[9], xx));
    y = __dadd_rn(y, __dmul_rn(q[10], xy));
    y = __dadd_rn(y, __dmul_rn(q[11], yy));
    *wx = x;
    *wy = y;
}

extern "C" __global__ void icgn_refine_quadratic(
    const float* __restrict__ current,
    const double* __restrict__ coeffs,
    const int height,
    const int width,
    const int pixels,
    const int half,
    const double* __restrict__ ref_zero_mean,
    const double* __restrict__ ref_gx,
    const double* __restrict__ ref_gy,
    const double* __restrict__ ref_norm,
    const double* __restrict__ hessian_inverse,
    const unsigned char* __restrict__ reference_status,
    const int* __restrict__ rows,
    const double* __restrict__ origin_x,
    const double* __restrict__ origin_y,
    const double* __restrict__ initial_p,
    const unsigned char* __restrict__ seed_valid,
    const int max_iter,
    const double convergence_tolerance,
    const double reject_zncc,
    double* __restrict__ output_p,
    double* __restrict__ output_zncc,
    int* __restrict__ output_iterations,
    unsigned char* __restrict__ output_status,
    unsigned char* __restrict__ output_converged)
{
    const int item = (int)blockIdx.x;
    const int subset = rows[item];
    const int tid = (int)threadIdx.x;
    const int side = 2 * half + 1;
    extern __shared__ unsigned char raw_shared[];
    double* samples = reinterpret_cast<double*>(raw_shared);
    double* reduction = samples + pixels;
    int* bad = reinterpret_cast<int*>(reduction + 12 * THREADS);
    __shared__ double p[12];
    __shared__ double increment[12];
    __shared__ double moving_mean;
    __shared__ double moving_norm;
    __shared__ int iterations;
    __shared__ int active;
    __shared__ int converged;
    __shared__ unsigned char status;

    const double ox = origin_x[item];
    const double oy = origin_y[item];
    const double fnorm = ref_norm[subset];
    const size_t subset_base = (size_t)subset * pixels;

    if (tid == 0) {
        int finite_seed = 1;
        for (int j = 0; j < 12; ++j) {
            p[j] = initial_p[(size_t)item * 12 + j];
            finite_seed &= isfinite(p[j]) ? 1 : 0;
        }
        iterations = 0;
        converged = 0;
        status = STATUS_RUNNING;
        if (reference_status[subset] != STATUS_RUNNING) {
            status = reference_status[subset];
            active = 0;
        } else if (seed_valid[item] == 0 || !isfinite(ox) || !isfinite(oy) || finite_seed == 0) {
            status = STATUS_SEED_INVALID;
            active = 0;
        } else {
            active = 1;
        }
    }
    __syncthreads();

    for (int iteration = 0; iteration < max_iter; ++iteration) {
        if (active == 0) break;
        double local_sum = 0.0;
        int local_bad = 0;
        for (int k = tid; k < pixels; k += THREADS) {
            double wx, wy;
            quadratic_position(p, ox, oy, k, side, half, &wx, &wy);
            // Only the inner (ss-2)^2 pixels must map inside the image; an
            // outer pixel up to about 1 px outside reads the mirror extension.
            const bool inner = (k % side) > 0 && (k % side) < side - 1
                               && (k / side) > 0 && (k / side) < side - 1;
            double value = 0.0;
            if (!isfinite(wx) || !isfinite(wy)
                || (inner && (wx < 0.0 || wx > (double)(width - 1)
                              || wy < 0.0 || wy > (double)(height - 1)))) {
                local_bad |= 1;
            } else {
                value = sample_frame(current, coeffs, height, width, wx, wy);
                if (!isfinite(value)) local_bad |= 2;
            }
            samples[k] = value;
            local_sum = __dadd_rn(local_sum, value);
        }
        reduction[tid] = local_sum;
        bad[tid] = local_bad;
        __syncthreads();
        for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                reduction[tid] = __dadd_rn(reduction[tid], reduction[tid + offset]);
                bad[tid] |= bad[tid + offset];
            }
            __syncthreads();
        }
        if (tid == 0) {
            iterations = iteration + 1;
            if ((bad[0] & 1) != 0) {
                status = STATUS_WARP_OUT_OF_BOUNDS;
                active = 0;
            } else if ((bad[0] & 2) != 0) {
                status = STATUS_CURRENT_NONFINITE_OR_FLAT;
                active = 0;
            } else {
                moving_mean = __ddiv_rn(reduction[0], (double)pixels);
                active = 1;
            }
        }
        __syncthreads();
        if (active == 0) break;

        double local_zm_square = 0.0;
        for (int k = tid; k < pixels; k += THREADS) {
            const double gz = __dsub_rn(samples[k], moving_mean);
            local_zm_square = __dadd_rn(local_zm_square, __dmul_rn(gz, gz));
        }
        reduction[tid] = local_zm_square;
        __syncthreads();
        for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
            if (tid < offset) reduction[tid] = __dadd_rn(reduction[tid], reduction[tid + offset]);
            __syncthreads();
        }
        if (tid == 0) {
            moving_norm = reduction[0] > 0.0 ? sqrt(reduction[0]) : 0.0;
            if (!isfinite(moving_norm) || moving_norm < 1.0e-6) {
                status = STATUS_CURRENT_NONFINITE_OR_FLAT;
                active = 0;
            }
        }
        __syncthreads();
        if (active == 0) break;

        const double ratio = __ddiv_rn(fnorm, moving_norm);
        double local_b[12];
        #pragma unroll
        for (int j = 0; j < 12; ++j)
            local_b[j] = 0.0;
        for (int k = tid; k < pixels; k += THREADS) {
            const double fz = ref_zero_mean[subset_base + k];
            const double gz = __dsub_rn(samples[k], moving_mean);
            const double err = __dsub_rn(__dmul_rn(ratio, gz), fz);
            const double gx = ref_gx[subset_base + k];
            const double gy = ref_gy[subset_base + k];
            const double xi = (double)(k % side - half);
            const double eta = (double)(k / side - half);
            const double xx = __dmul_rn(__dmul_rn(0.5, xi), xi);
            const double xy = __dmul_rn(xi, eta);
            const double yy = __dmul_rn(__dmul_rn(0.5, eta), eta);
            local_b[0] = __dadd_rn(local_b[0], __dmul_rn(gx, err));
            local_b[1] = __dadd_rn(local_b[1], __dmul_rn(__dmul_rn(gx, xi), err));
            local_b[2] = __dadd_rn(local_b[2], __dmul_rn(__dmul_rn(gx, eta), err));
            local_b[3] = __dadd_rn(local_b[3], __dmul_rn(__dmul_rn(gx, xx), err));
            local_b[4] = __dadd_rn(local_b[4], __dmul_rn(__dmul_rn(gx, xy), err));
            local_b[5] = __dadd_rn(local_b[5], __dmul_rn(__dmul_rn(gx, yy), err));
            local_b[6] = __dadd_rn(local_b[6], __dmul_rn(gy, err));
            local_b[7] = __dadd_rn(local_b[7], __dmul_rn(__dmul_rn(gy, xi), err));
            local_b[8] = __dadd_rn(local_b[8], __dmul_rn(__dmul_rn(gy, eta), err));
            local_b[9] = __dadd_rn(local_b[9], __dmul_rn(__dmul_rn(gy, xx), err));
            local_b[10] = __dadd_rn(local_b[10], __dmul_rn(__dmul_rn(gy, xy), err));
            local_b[11] = __dadd_rn(local_b[11], __dmul_rn(__dmul_rn(gy, yy), err));
        }
        #pragma unroll
        for (int j = 0; j < 12; ++j)
            reduction[j * THREADS + tid] = local_b[j];
        __syncthreads();
        for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                #pragma unroll
                for (int j = 0; j < 12; ++j)
                    reduction[j * THREADS + tid] = __dadd_rn(
                        reduction[j * THREADS + tid], reduction[j * THREADS + tid + offset]);
            }
            __syncthreads();
        }

        if (tid == 0) {
            // dq = H^-1 b, each row summed over the columns in order.
            const double* inverse = hessian_inverse + (size_t)subset * 144;
            int singular = 0;
            for (int row = 0; row < 12; ++row) {
                double value = __dmul_rn(inverse[row * 12], reduction[0]);
                for (int col = 1; col < 12; ++col)
                    value = __dadd_rn(value, __dmul_rn(inverse[row * 12 + col], reduction[col * THREADS]));
                increment[row] = value;
                if (!isfinite(value)) singular = 1;
            }
            // 6x6 matrix of the increment (icgn_reference.quadratic_increment_matrix).
            const double du = increment[0], dux = increment[1], duy = increment[2];
            const double duxx = increment[3], duxy = increment[4], duyy = increment[5];
            const double dv = increment[6], dvx = increment[7], dvy = increment[8];
            const double dvxx = increment[9], dvxy = increment[10], dvyy = increment[11];
            const double a = __dadd_rn(1.0, dux);
            const double b = duy;
            const double c = dvx;
            const double d = __dadd_rn(1.0, dvy);
            double augmented[6][12];
            augmented[0][0] = __dadd_rn(__dmul_rn(a, a), __dmul_rn(du, duxx));
            augmented[0][1] = __dadd_rn(__dmul_rn(__dmul_rn(2.0, a), b), __dmul_rn(__dmul_rn(2.0, du), duxy));
            augmented[0][2] = __dadd_rn(__dmul_rn(b, b), __dmul_rn(du, duyy));
            augmented[0][3] = __dmul_rn(__dmul_rn(2.0, du), a);
            augmented[0][4] = __dmul_rn(__dmul_rn(2.0, du), b);
            augmented[0][5] = __dmul_rn(du, du);
            augmented[1][0] = __dadd_rn(__dmul_rn(a, c),
                __dmul_rn(0.5, __dadd_rn(__dmul_rn(du, dvxx), __dmul_rn(dv, duxx))));
            augmented[1][1] = __dadd_rn(__dadd_rn(__dadd_rn(__dmul_rn(a, d), __dmul_rn(b, c)),
                __dmul_rn(du, dvxy)), __dmul_rn(dv, duxy));
            augmented[1][2] = __dadd_rn(__dmul_rn(b, d),
                __dmul_rn(0.5, __dadd_rn(__dmul_rn(du, dvyy), __dmul_rn(dv, duyy))));
            augmented[1][3] = __dadd_rn(__dmul_rn(du, c), __dmul_rn(dv, a));
            augmented[1][4] = __dadd_rn(__dmul_rn(du, d), __dmul_rn(dv, b));
            augmented[1][5] = __dmul_rn(du, dv);
            augmented[2][0] = __dadd_rn(__dmul_rn(c, c), __dmul_rn(dv, dvxx));
            augmented[2][1] = __dadd_rn(__dmul_rn(__dmul_rn(2.0, c), d), __dmul_rn(__dmul_rn(2.0, dv), dvxy));
            augmented[2][2] = __dadd_rn(__dmul_rn(d, d), __dmul_rn(dv, dvyy));
            augmented[2][3] = __dmul_rn(__dmul_rn(2.0, dv), c);
            augmented[2][4] = __dmul_rn(__dmul_rn(2.0, dv), d);
            augmented[2][5] = __dmul_rn(dv, dv);
            augmented[3][0] = __dmul_rn(0.5, duxx);
            augmented[3][1] = duxy;
            augmented[3][2] = __dmul_rn(0.5, duyy);
            augmented[3][3] = a;
            augmented[3][4] = b;
            augmented[3][5] = du;
            augmented[4][0] = __dmul_rn(0.5, dvxx);
            augmented[4][1] = dvxy;
            augmented[4][2] = __dmul_rn(0.5, dvyy);
            augmented[4][3] = c;
            augmented[4][4] = d;
            augmented[4][5] = dv;
            for (int col = 0; col < 5; ++col)
                augmented[5][col] = 0.0;
            augmented[5][5] = 1.0;
            for (int row = 0; row < 6; ++row) {
                for (int col = 0; col < 6; ++col) {
                    if (!isfinite(augmented[row][col])) singular = 1;
                    augmented[row][6 + col] = row == col ? 1.0 : 0.0;
                }
            }
            // Gauss-Jordan with partial pivoting; singular only for an exactly
            // zero or non-finite pivot (as LAPACK in the CPU's np.linalg.inv).
            for (int col = 0; col < 6 && singular == 0; ++col) {
                int pivot_row = col;
                double pivot_magnitude = fabs(augmented[col][col]);
                for (int row = col + 1; row < 6; ++row) {
                    const double candidate = fabs(augmented[row][col]);
                    if (candidate > pivot_magnitude) {
                        pivot_magnitude = candidate;
                        pivot_row = row;
                    }
                }
                if (!isfinite(pivot_magnitude) || pivot_magnitude == 0.0) {
                    singular = 1;
                    break;
                }
                if (pivot_row != col) {
                    for (int j = 0; j < 12; ++j) {
                        const double temporary = augmented[col][j];
                        augmented[col][j] = augmented[pivot_row][j];
                        augmented[pivot_row][j] = temporary;
                    }
                }
                const double pivot = augmented[col][col];
                for (int j = 0; j < 12; ++j)
                    augmented[col][j] = __ddiv_rn(augmented[col][j], pivot);
                for (int row = 0; row < 6; ++row) {
                    if (row == col) continue;
                    const double factor = augmented[row][col];
                    for (int j = 0; j < 12; ++j)
                        augmented[row][j] = __dsub_rn(augmented[row][j], __dmul_rn(factor, augmented[col][j]));
                }
            }
            for (int row = 0; row < 6 && singular == 0; ++row) {
                for (int col = 0; col < 6; ++col) {
                    if (!isfinite(augmented[row][6 + col])) singular = 1;
                }
            }
            if (singular != 0) {
                status = STATUS_UPDATE_SINGULAR_OR_NONFINITE;
                active = 0;
            } else {
                // Rows 3 and 4 of M(p) times the inverse (icgn_reference.compose_quadratic).
                double row3[6];
                double row4[6];
                row3[0] = __dmul_rn(0.5, p[3]);
                row3[1] = p[4];
                row3[2] = __dmul_rn(0.5, p[5]);
                row3[3] = __dadd_rn(1.0, p[1]);
                row3[4] = p[2];
                row3[5] = p[0];
                row4[0] = __dmul_rn(0.5, p[9]);
                row4[1] = p[10];
                row4[2] = __dmul_rn(0.5, p[11]);
                row4[3] = p[7];
                row4[4] = __dadd_rn(1.0, p[8]);
                row4[5] = p[6];
                double c3[6];
                double c4[6];
                for (int j = 0; j < 6; ++j) {
                    double total3 = __dmul_rn(row3[0], augmented[0][6 + j]);
                    double total4 = __dmul_rn(row4[0], augmented[0][6 + j]);
                    for (int k = 1; k < 6; ++k) {
                        total3 = __dadd_rn(total3, __dmul_rn(row3[k], augmented[k][6 + j]));
                        total4 = __dadd_rn(total4, __dmul_rn(row4[k], augmented[k][6 + j]));
                    }
                    c3[j] = total3;
                    c4[j] = total4;
                }
                double next[12];
                next[0] = c3[5];
                next[1] = __dsub_rn(c3[3], 1.0);
                next[2] = c3[4];
                next[3] = __dmul_rn(2.0, c3[0]);
                next[4] = c3[1];
                next[5] = __dmul_rn(2.0, c3[2]);
                next[6] = c4[5];
                next[7] = c4[3];
                next[8] = __dsub_rn(c4[4], 1.0);
                next[9] = __dmul_rn(2.0, c4[0]);
                next[10] = c4[1];
                next[11] = __dmul_rn(2.0, c4[2]);
                // Early-stop norm of the increment at the subset edge, summed in order.
                const double h = (double)half;
                const double h2 = __dmul_rn(h, h);
                const double hh = __dmul_rn(0.5, h2);
                const double t1 = __dmul_rn(h, increment[1]);
                const double t2 = __dmul_rn(h, increment[2]);
                const double t7 = __dmul_rn(h, increment[7]);
                const double t8 = __dmul_rn(h, increment[8]);
                const double t3 = __dmul_rn(hh, increment[3]);
                const double t4 = __dmul_rn(h2, increment[4]);
                const double t5 = __dmul_rn(hh, increment[5]);
                const double t9 = __dmul_rn(hh, increment[9]);
                const double t10 = __dmul_rn(h2, increment[10]);
                const double t11 = __dmul_rn(hh, increment[11]);
                double stop_square = __dadd_rn(__dmul_rn(increment[0], increment[0]),
                                               __dmul_rn(increment[6], increment[6]));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t1, t1));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t2, t2));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t7, t7));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t8, t8));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t3, t3));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t4, t4));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t5, t5));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t9, t9));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t10, t10));
                stop_square = __dadd_rn(stop_square, __dmul_rn(t11, t11));
                const double stop_mag = sqrt(stop_square);
                int finite_next = isfinite(stop_mag) ? 1 : 0;
                for (int j = 0; j < 12; ++j)
                    finite_next &= isfinite(next[j]) ? 1 : 0;
                if (finite_next == 0) {
                    status = STATUS_UPDATE_SINGULAR_OR_NONFINITE;
                    active = 0;
                } else {
                    for (int j = 0; j < 12; ++j)
                        p[j] = next[j];
                    if (stop_mag < convergence_tolerance) {
                        converged = 1;
                        status = STATUS_ACCEPTED_CONVERGED;
                        active = 0;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && status == STATUS_RUNNING)
        status = STATUS_ACCEPTED_MAX_ITER;
    __syncthreads();

    // Final resample at the returned warp (CPU: sample_normalized() after the loop).
    double final_zncc = nan("");
    if (status == STATUS_ACCEPTED_CONVERGED || status == STATUS_ACCEPTED_MAX_ITER) {
        double local_sum = 0.0;
        int local_bad = 0;
        for (int k = tid; k < pixels; k += THREADS) {
            double wx, wy;
            quadratic_position(p, ox, oy, k, side, half, &wx, &wy);
            const bool inner = (k % side) > 0 && (k % side) < side - 1
                               && (k / side) > 0 && (k / side) < side - 1;
            double value = 0.0;
            if (!isfinite(wx) || !isfinite(wy)
                || (inner && (wx < 0.0 || wx > (double)(width - 1)
                              || wy < 0.0 || wy > (double)(height - 1)))) {
                local_bad |= 1;
            } else {
                value = sample_frame(current, coeffs, height, width, wx, wy);
                if (!isfinite(value)) local_bad |= 2;
            }
            samples[k] = value;
            local_sum = __dadd_rn(local_sum, value);
        }
        reduction[tid] = local_sum;
        bad[tid] = local_bad;
        __syncthreads();
        for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                reduction[tid] = __dadd_rn(reduction[tid], reduction[tid + offset]);
                bad[tid] |= bad[tid + offset];
            }
            __syncthreads();
        }
        if (tid == 0) {
            if ((bad[0] & 1) != 0) status = STATUS_WARP_OUT_OF_BOUNDS;
            else if ((bad[0] & 2) != 0) status = STATUS_CURRENT_NONFINITE_OR_FLAT;
            moving_mean = __ddiv_rn(reduction[0], (double)pixels);
        }
        __syncthreads();
        if (status == STATUS_ACCEPTED_CONVERGED || status == STATUS_ACCEPTED_MAX_ITER) {
            double local_zm_square = 0.0;
            for (int k = tid; k < pixels; k += THREADS) {
                const double gz = __dsub_rn(samples[k], moving_mean);
                local_zm_square = __dadd_rn(local_zm_square, __dmul_rn(gz, gz));
            }
            reduction[tid] = local_zm_square;
            __syncthreads();
            for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
                if (tid < offset) reduction[tid] = __dadd_rn(reduction[tid], reduction[tid + offset]);
                __syncthreads();
            }
            if (tid == 0) {
                moving_norm = reduction[0] > 0.0 ? sqrt(reduction[0]) : 0.0;
                if (!isfinite(moving_norm) || moving_norm < 1.0e-6)
                    status = STATUS_CURRENT_NONFINITE_OR_FLAT;
            }
            __syncthreads();
            if (status == STATUS_ACCEPTED_CONVERGED || status == STATUS_ACCEPTED_MAX_ITER) {
                double local_diff_square = 0.0;
                for (int k = tid; k < pixels; k += THREADS) {
                    const double fz = ref_zero_mean[subset_base + k];
                    const double gz = __dsub_rn(samples[k], moving_mean);
                    const double diff = __dsub_rn(__ddiv_rn(fz, fnorm), __ddiv_rn(gz, moving_norm));
                    local_diff_square = __dadd_rn(local_diff_square, __dmul_rn(diff, diff));
                }
                reduction[tid] = local_diff_square;
                __syncthreads();
                for (int offset = THREADS / 2; offset > 0; offset >>= 1) {
                    if (tid < offset) reduction[tid] = __dadd_rn(reduction[tid], reduction[tid + offset]);
                    __syncthreads();
                }
                if (tid == 0) {
                    final_zncc = __dsub_rn(1.0, __dmul_rn(0.5, reduction[0]));
                    if (!isfinite(final_zncc) || final_zncc < reject_zncc)
                        status = STATUS_LOW_ZNCC;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int j = 0; j < 12; ++j)
            output_p[(size_t)item * 12 + j] = p[j];
        output_zncc[item] = final_zncc;
        output_iterations[item] = iterations;
        output_converged[item] = (unsigned char)converged;
        output_status[item] = status;
    }
}
"""


def _refine_kernel_source_quadratic(
    threads: int, interpolation: str, sample_storage: str = "shared",
) -> str:
    """Source of ``icgn_refine_quadratic`` (one block per subset).

    The sampler (``_SAMPLERS``), the status codes, the block layout, the
    shared/global sample storage and its two text replacements are those of
    ``_refine_kernel_source``; the reduction buffer holds the twelve b sums.
    ``initial_p`` and ``output_p`` hold twelve values per row in the solver
    order.
    """
    if sample_storage not in ("shared", "global"):
        raise ValueError("sample storage must be shared or global")
    prologue = _STATUS_DEFINES + f"#define THREADS {threads}\n"
    source = prologue + _SAMPLERS[interpolation] + _QUADRATIC_REFINE_BODY
    if sample_storage == "global":
        changes = (
            ("    unsigned char* __restrict__ output_converged)\n{\n"
             "    const int item = (int)blockIdx.x;",
             "    unsigned char* __restrict__ output_converged,\n"
             "    double* __restrict__ sample_workspace, const int item_base)\n{\n"
             "    const int item = item_base + (int)blockIdx.x;"),
            ("    double* samples = reinterpret_cast<double*>(raw_shared);\n"
             "    double* reduction = samples + pixels;",
             "    double* samples = sample_workspace + (size_t)blockIdx.x * pixels;\n"
             "    double* reduction = reinterpret_cast<double*>(raw_shared);"),
        )
        for old, new in changes:
            if source.count(old) != 1:
                raise AssertionError("global sample source layout changed")
            source = source.replace(old, new)
    return source


# Smallest Jacobian determinant of each refined quadratic warp over the subset
# pixels (worker 0.14.5), the device counterpart of
# icgn_reference.warp_min_jacobian_det: one thread per row, the warp in the
# solver order (u, ux, uy, uxx, uxy, uyy, v, vx, vy, vxx, vxy, vyy), every
# integer offset -half..half, J11 = 1 + ux + uxx xi + uxy eta and the other
# entries summed left to right, det = J11 J22 - J12 J21. The intrinsics keep
# each operation rounded on its own (no fused multiply-add), as NumPy
# evaluates the same expressions. A non-finite determinant gives NaN.
_MIN_JACOBIAN_QUADRATIC_SOURCE = r"""
extern "C" __global__ void icgn_min_jacobian_quadratic(
    const double* __restrict__ warps,
    const int rows,
    const int half,
    double* __restrict__ out)
{
    const int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    const double* w = warps + (size_t)row * 12;
    const double ux = w[1], uy = w[2], uxx = w[3], uxy = w[4], uyy = w[5];
    const double vx = w[7], vy = w[8], vxx = w[9], vxy = w[10], vyy = w[11];
    double low = 0.0;
    int have = 0;
    int finite = 1;
    for (int b = -half; b <= half; ++b) {
        const double eta = (double)b;
        for (int a = -half; a <= half; ++a) {
            const double xi = (double)a;
            const double j11 = __dadd_rn(__dadd_rn(__dadd_rn(1.0, ux), __dmul_rn(uxx, xi)), __dmul_rn(uxy, eta));
            const double j12 = __dadd_rn(__dadd_rn(uy, __dmul_rn(uxy, xi)), __dmul_rn(uyy, eta));
            const double j21 = __dadd_rn(__dadd_rn(vx, __dmul_rn(vxx, xi)), __dmul_rn(vxy, eta));
            const double j22 = __dadd_rn(__dadd_rn(__dadd_rn(1.0, vy), __dmul_rn(vxy, xi)), __dmul_rn(vyy, eta));
            const double det = __dsub_rn(__dmul_rn(j11, j22), __dmul_rn(j12, j21));
            if (!isfinite(det)) {
                finite = 0;
            } else if (have == 0 || det < low) {
                low = det;
                have = 1;
            }
        }
    }
    out[row] = finite ? low : nan("");
}
"""


class FixedReferenceICGNSession:
    """Persistent CUDA session for one fixed reference and centre grid.

    ``refine_batch`` has the signature of ``icgn_reference.refine_batch`` so
    that ``run_fixed_reference_icgn`` can drive either implementation.
    ``precomp`` exposes the host-side status and centre arrays; the large
    per-subset arrays stay on the device (their host fields are ``None``).
    ``settings.shape`` selects the affine kernels or the quadratic ones
    (``icgn_prepare_reference_quadratic``, ``icgn_refine_quadratic``; 144
    inverse-Hessian values per subset, twelve-column warps).
    """

    algorithm = "cupy-rawkernel-fixed-reference-affine-icgn-fp64"
    quadratic_algorithm = "cupy-rawkernel-fixed-reference-quadratic-icgn-fp64"

    def __init__(
        self,
        reference: np.ndarray,
        center_x: np.ndarray,
        center_y: np.ndarray,
        subset_size: int,
        settings: ICGNSettings,
        *,
        device_index: int = 0,
        threads_per_block: int = 128,
        sample_storage: str = "auto",
        sample_workspace_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        if settings.interpolation not in INTERPOLATIONS:
            raise ValueError("unsupported interpolation")
        if settings.interpolation not in _SAMPLERS:
            raise NotImplementedError(
                f"GPU sampler for {settings.interpolation!r} is not available"
            )
        if settings.shape not in SHAPES:
            raise ValueError("unsupported IC-GN shape function")
        if int(threads_per_block) not in (64, 128, 256, 512):
            raise ValueError("threads_per_block must be 64, 128, 256 or 512")
        if sample_storage not in ("auto", "shared", "global"):
            raise ValueError("sample_storage must be auto, shared, or global")
        if type(sample_workspace_bytes) is not int or sample_workspace_bytes < 1:
            raise ValueError("sample_workspace_bytes must be a positive integer")
        ref = np.asarray(reference)
        if ref.ndim != 2 or ref.size == 0:
            raise ValueError("reference must be a non-empty 2D image")
        # Reference validity is per subset in icgn_prepare_reference. A NaN
        # elsewhere in the image must not reject an otherwise usable subset.
        cx = np.asarray(center_x, dtype=np.int64)
        cy = np.asarray(center_y, dtype=np.int64)
        if cx.ndim != 1 or cx.shape != cy.shape or cx.size == 0:
            raise ValueError("centres must be non-empty 1-D arrays of equal length")
        self.settings = settings
        self.shape = settings.shape
        self.width = p_width(settings.shape)
        if self.shape == "quadratic":
            self.algorithm = self.quadratic_algorithm
        self.subset_size = int(subset_size)
        self.half = self.subset_size // 2
        self.threads = int(threads_per_block)
        self.device_index = int(device_index)
        self.image_shape = tuple(int(v) for v in ref.shape)
        self.n = int(cx.size)
        xi, eta = subset_offsets(self.subset_size)
        self.pixels = int(xi.size)
        self.sample_storage = sample_storage
        self.sample_workspace_bytes = sample_workspace_bytes
        self._sample_workspace = None
        self.last_kernel_ms = 0.0
        self._closed = False
        self.cp = _require_cupy()
        try:
            self.device = self.cp.cuda.Device(self.device_index)
            self.memory_pool = self.cp.cuda.MemoryPool()
            with self.device, self.cp.cuda.using_allocator(self.memory_pool.malloc):
                self._initialize(ref, cx, cy)
        except (ValueError, CUDAUnavailableError, NotImplementedError):
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise ZNCCInitializationError(f"CUDA IC-GN initialization failed: {exc}") from exc
        status = self.cp.asnumpy(self.d_status)
        self.precomp = ReferencePrecomp(
            self.subset_size, xi, eta, None, None, None,  # type: ignore[arg-type]
            self.cp.asnumpy(self.d_norm), None, status, cx, cy,  # type: ignore[arg-type]
            self.shape,
        )

    def _initialize(self, reference: np.ndarray, cx: np.ndarray, cy: np.ndarray) -> None:
        cp = self.cp
        height, width = self.image_shape
        started = time.perf_counter()
        quadratic = self.shape == "quadratic"
        ref64 = cp.asarray(np.ascontiguousarray(reference, dtype=np.float64))
        self.d_zero_mean = cp.empty((self.n, self.pixels), dtype=cp.float64)
        self.d_gx = cp.empty((self.n, self.pixels), dtype=cp.float64)
        self.d_gy = cp.empty((self.n, self.pixels), dtype=cp.float64)
        self.d_norm = cp.zeros(self.n, dtype=cp.float64)
        # Row-major inverse Hessians: 36 values (affine) or 144 (quadratic).
        self.d_hinv = cp.zeros((self.n, self.width * self.width), dtype=cp.float64)
        self.d_status = cp.full(self.n, STATUS_REFERENCE_SINGULAR, dtype=cp.uint8)
        d_cx = cp.asarray(cx.astype(np.int32))
        d_cy = cp.asarray(cy.astype(np.int32))
        d_edges = cp.asarray(reference_edges(cx, cy, self.subset_size, height, width))
        if quadratic:
            self.reference_kernel = cp.RawKernel(
                _reference_kernel_source_quadratic(), "icgn_prepare_reference_quadratic",
                options=("--std=c++14",),
            )
        else:
            self.reference_kernel = cp.RawKernel(
                _reference_kernel_source(), "icgn_prepare_reference", options=("--std=c++14",)
            )
        self.reference_kernel.compile()
        block = 128
        grid = (self.n + block - 1) // block
        self.reference_kernel(
            (grid,), (block,),
            (
                ref64, np.int32(height), np.int32(width), np.int32(self.n), d_cx, d_cy, d_edges,
                np.int32(self.half), np.int32(self.pixels),
                self.d_zero_mean, self.d_gx, self.d_gy, self.d_norm, self.d_hinv, self.d_status,
            ),
        )
        self.d_current = cp.empty(self.image_shape, dtype=cp.float32)
        self.d_coeffs = cp.zeros(self.image_shape, dtype=cp.float64)
        self.prefilter_kernel = cp.RawKernel(
            _PREFILTER_SOURCE, "bspline3_filter_lines", options=("--std=c++14",)
        )
        self.prefilter_kernel.compile()
        max_shared = int(self.device.attributes.get("MaxSharedMemoryPerBlockOptin", 0))
        # The fixed shared arrays and flags occupy the same block budget as the
        # dynamically allocated samples and reductions.
        slots = _QUADRATIC_REDUCTION_SLOTS if quadratic else 7
        static_bytes = _QUADRATIC_STATIC_SHARED_BYTES if quadratic else _AFFINE_STATIC_SHARED_BYTES
        self.shared_bytes = self.pixels * 8 + slots * self.threads * 8 + self.threads * 4
        if self.sample_storage == "auto":
            self.sample_storage = ("global" if self.shared_bytes + static_bytes > max_shared
                                   else "shared")
        if self.sample_storage == "global":
            self.shared_bytes = slots * self.threads * 8 + self.threads * 4
        if self.shared_bytes + static_bytes > max_shared:
            raise ZNCCCapacityError(
                f"IC-GN shared memory {self.shared_bytes + static_bytes} exceeds the device limit {max_shared}"
            )
        if quadratic:
            self.refine_kernel = cp.RawKernel(
                _refine_kernel_source_quadratic(
                    self.threads, self.settings.interpolation, self.sample_storage
                ),
                "icgn_refine_quadratic", options=("--std=c++14",),
            )
        else:
            self.refine_kernel = cp.RawKernel(
                _refine_kernel_source(
                    self.threads, self.settings.interpolation, self.sample_storage
                ),
                "icgn_refine", options=("--std=c++14",),
            )
        self.refine_kernel.compile()
        self.refine_kernel.max_dynamic_shared_size_bytes = self.shared_bytes
        # The fold test of a quadratic warp evaluates every subset pixel, so it
        # runs on the device; an affine warp has one determinant (host).
        self.jacobian_kernel = None
        if quadratic:
            self.jacobian_kernel = cp.RawKernel(
                _MIN_JACOBIAN_QUADRATIC_SOURCE, "icgn_min_jacobian_quadratic",
                options=("--std=c++14",),
            )
            self.jacobian_kernel.compile()
        cp.cuda.get_current_stream().synchronize()
        self.reference_prepare_ms = (time.perf_counter() - started) * 1000.0
        del ref64, d_cx, d_cy, d_edges

    # ------------------------------------------------------------- frames
    def prepare_frame(self, current: np.ndarray) -> Any:
        """Upload one current frame; returns an opaque handle for refine_batch."""
        if self._closed:
            raise RuntimeError("IC-GN session is closed")
        image = np.asarray(current)
        if image.shape != self.image_shape:
            raise ValueError("current must match the reference shape")
        self.last_kernel_ms = 0.0
        self.last_prefilter_ms = 0.0
        with self.device, self.cp.cuda.using_allocator(self.memory_pool.malloc):
            self.d_current.set(np.ascontiguousarray(image, dtype=np.float32))
            # Match OpenCVBackend._icgn_prepare_frame exactly: fill only the
            # coefficient input, in float64, with the finite-value median (or
            # zero when no finite pixel exists). The raw current stays intact.
            image64 = np.asarray(image, dtype=np.float64)
            finite = np.isfinite(image64)
            source64 = None
            if not finite.all():
                fill = float(np.median(image64[finite])) if finite.any() else 0.0
                source64 = self.cp.asarray(np.where(finite, image64, fill))
            if self.settings.interpolation == "bspline5":
                self._prefilter_bspline5(source64)
            else:
                self._prefilter_bspline3(source64)
            self.cp.cuda.get_current_stream().synchronize()
        return ("cuda-frame", id(self))

    def _prefilter_bspline3(self, source64=None) -> None:
        """``scipy.ndimage.spline_filter(order=3, mode="mirror")`` on the GPU.

        Lines along axis 0 (columns) are filtered first, then, on that
        result, lines along axis 1 (rows), exactly as
        ``remap_emulation.bspline3_prefilter``; the second pass runs on the
        transposed array so that both passes read coalesced columns.
        """
        import math

        from . import remap_emulation

        cp = self.cp
        z = float(remap_emulation.BSPLINE3_POLE)
        gain = (1.0 - z) * (1.0 - 1.0 / z)
        height, width = self.image_shape
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        source = self.d_current.astype(cp.float64) if source64 is None else source64
        target = None
        for n, lines in ((height, width), (width, height)):
            zn1 = math.pow(z, n - 1)
            target = cp.empty((n, lines), dtype=cp.float64)
            block = 128
            grid = (lines + block - 1) // block
            self.prefilter_kernel(
                (grid,), (block,),
                (
                    source, target, np.int32(n), np.int32(lines), np.float64(z),
                    np.float64(gain), np.float64(zn1), np.float64(1.0 - zn1 * zn1),
                    np.float64(z * z - 1.0),
                ),
            )
            source = cp.ascontiguousarray(target.T)
        self.d_coeffs[...] = source
        end.record()
        end.synchronize()
        self.last_prefilter_ms = float(cp.cuda.get_elapsed_time(start, end))
        del source, target

    def _prefilter_bspline5(self, source64=None) -> None:
        """``scipy.ndimage.spline_filter(order=5, mode="mirror")`` on the GPU.

        The coefficients of the current frame (``source64``, the float64
        median-filled frame, when given) come from bspline5_coefficients.
        """
        cp = self.cp
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        source = self.d_current.astype(cp.float64) if source64 is None else source64
        coefficients = bspline5_coefficients(cp, self.prefilter_kernel, source)
        self.d_coeffs[...] = coefficients
        end.record()
        end.synchronize()
        self.last_prefilter_ms = float(cp.cuda.get_elapsed_time(start, end))
        del source, coefficients


    def refine_batch(
        self,
        prepared: Any,
        image_shape: tuple[int, int],
        settings: ICGNSettings,
        precomp: ReferencePrecomp,
        rows: np.ndarray,
        origin_x: np.ndarray,
        origin_y: np.ndarray,
        initial_p: np.ndarray,
        seed_valid: np.ndarray,
        *,
        backend: str = "cuda",
    ) -> RefineResult:
        """GPU counterpart of ``icgn_reference.refine_batch``.

        It takes the same positional arguments and returns the same result
        fields. A quadratic session takes and returns twelve-column warps
        (the affine six, then the six second derivatives); the kernel works
        in the solver order, converted here by exact column permutations.
        """
        if self._closed:
            raise RuntimeError("IC-GN session is closed")
        if tuple(int(v) for v in image_shape) != self.image_shape:
            raise ValueError("image_shape does not match the session")
        if settings.interpolation != self.settings.interpolation:
            raise ValueError("interpolation changed after session creation")
        if settings.shape != self.shape:
            raise ValueError("IC-GN shape changed after session creation")
        width_p = self.width
        row_idx = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        m = int(row_idx.size)
        if m == 0:
            return RefineResult(
                np.zeros((0, width_p)), np.zeros(0), np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=bool),
            )
        if np.any(row_idx < 0) or np.any(row_idx >= self.n):
            raise ValueError("rows out of range")
        start_p = np.ascontiguousarray(initial_p, dtype=np.float64).reshape(m, width_p)
        if self.shape == "quadratic":
            start_p = np.ascontiguousarray(start_p[:, list(QUADRATIC_SOLVER_ORDER)])
        cp = self.cp
        try:
            with self.device, cp.cuda.using_allocator(self.memory_pool.malloc):
                d_rows = cp.asarray(row_idx.astype(np.int32))
                d_ox = cp.asarray(np.ascontiguousarray(origin_x, dtype=np.float64).reshape(m))
                d_oy = cp.asarray(np.ascontiguousarray(origin_y, dtype=np.float64).reshape(m))
                d_p0 = cp.asarray(start_p)
                d_seed = cp.asarray(np.asarray(seed_valid, dtype=np.uint8).reshape(m))
                d_p = cp.empty((m, width_p), dtype=cp.float64)
                d_zncc = cp.empty(m, dtype=cp.float64)
                d_iter = cp.empty(m, dtype=cp.int32)
                d_status = cp.empty(m, dtype=cp.uint8)
                d_conv = cp.empty(m, dtype=cp.uint8)
                start = cp.cuda.Event()
                end = cp.cuda.Event()
                start.record()
                arguments = (
                        self.d_current, self.d_coeffs,
                        np.int32(self.image_shape[0]), np.int32(self.image_shape[1]),
                        np.int32(self.pixels), np.int32(self.half),
                        self.d_zero_mean, self.d_gx, self.d_gy, self.d_norm, self.d_hinv, self.d_status,
                        d_rows, d_ox, d_oy, d_p0, d_seed,
                        np.int32(settings.max_iter), np.float64(settings.conv_tol),
                        np.float64(settings.reject_zncc),
                        d_p, d_zncc, d_iter, d_status, d_conv,
                )
                # The kernel source does not depend on the subset size, so
                # sessions of other sizes share this CUDA function and its
                # dynamic shared-memory limit; one made later may have lowered
                # it below this session's need. Set it before every launch.
                self.refine_kernel.max_dynamic_shared_size_bytes = self.shared_bytes
                if self.sample_storage == "shared":
                    self.refine_kernel((m,), (self.threads,), arguments, shared_mem=self.shared_bytes)
                else:
                    batch = min(m, max(1, self.sample_workspace_bytes // (8 * self.pixels)))
                    if self._sample_workspace is None or self._sample_workspace.shape[0] < batch:
                        self._sample_workspace = cp.empty((batch, self.pixels), dtype=cp.float64)
                    for first in range(0, m, batch):
                        self.refine_kernel((min(batch, m - first),), (self.threads,),
                            arguments + (self._sample_workspace, np.int32(first)), shared_mem=self.shared_bytes)
                d_det = None
                jacobian_kernel = getattr(self, "jacobian_kernel", None)
                if self.shape == "quadratic":
                    if jacobian_kernel is None:
                        raise RuntimeError("the quadratic fold test kernel is missing")
                    d_det = cp.empty(m, dtype=cp.float64)
                    jacobian_kernel(((m + 127) // 128,), (128,),
                                    (d_p, np.int32(m), np.int32(self.half), d_det))
                end.record()
                end.synchronize()
                self.last_kernel_ms += float(cp.cuda.get_elapsed_time(start, end))
                p_out = cp.asnumpy(d_p)
                if self.shape == "quadratic":
                    p_out = np.ascontiguousarray(p_out[:, list(QUADRATIC_SOLVER_ORDER)])
                status = cp.asnumpy(d_status)
                # The fold test of icgn_reference.refine_batch, after the ZNCC gate.
                mark_folded(status, p_out, self.half,
                            None if d_det is None else cp.asnumpy(d_det))
                result = RefineResult(
                    p=p_out, zncc=cp.asnumpy(d_zncc), iterations=cp.asnumpy(d_iter),
                    status=status, converged=cp.asnumpy(d_conv).astype(bool),
                )
        except ValueError:
            raise
        except Exception as exc:
            raise ZNCCExecutionError(f"CUDA IC-GN refinement failed: {exc}") from exc
        return result

    # ------------------------------------------------------------ cleanup
    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        for name in ("d_zero_mean", "d_gx", "d_gy", "d_norm", "d_hinv", "d_status",
                     "d_current", "d_coeffs", "refine_kernel", "reference_kernel",
                     "prefilter_kernel", "jacobian_kernel", "_sample_workspace"):
            if hasattr(self, name):
                setattr(self, name, None)
        try:
            with self.device:
                self.memory_pool.free_all_blocks()
        except Exception:
            pass
        self._closed = True

    def __enter__(self) -> "FixedReferenceICGNSession":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


__all__ = ["FixedReferenceICGNSession", "bspline5_coefficients"]
