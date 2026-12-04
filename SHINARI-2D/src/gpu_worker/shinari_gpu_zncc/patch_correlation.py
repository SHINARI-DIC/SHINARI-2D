"""Small rectangular correlation maps computed entirely on CUDA.

Used for current-image peak correction, not a CPU correlation fallback. Inputs
are already in the worker's float32 intensity coordinates. CUDA compiles lazily.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from .contracts import ZNCCGeometry
from .fused_backend import _kernel_source, _require_cupy, validate_constant_template_statistics


@lru_cache(maxsize=32)
def _source(ph: int, pw: int, th: int, tw: int) -> str:
    # Reuse the exact float32 subtract/add/fmaf/fmaf/normalization expressions.
    base = _kernel_source(ZNCCGeometry(5, 1), tile_width=1,
        track_top_two=False, min_window_variance_fraction=0.,
        min_safe_peak_correlation=-1., unroll_corr_at=False)
    start = base.index("// A low-variance window")
    end = base.index("__device__ __forceinline__ bool candidate_better")
    corr = base[start:end].replace("yy < SS", "yy < TH").replace("xx < SS", "xx < TW")
    corr = corr.replace("yy * SS + xx", "yy * TW + xx").replace("* PATCH +", "* PATCHW +")
    return f"""
#define TH {th}
#define TW {tw}
#define PATCHH {ph}
#define PATCHW {pw}
#define NPIX (TH * TW)
#define RESPONSE {pw - tw + 1}
#define RESPONSE_H {ph - th + 1}
#define MIN_WINDOW_VARIANCE_FRACTION 1.0e-4f
{corr}
extern "C" __global__ void patch_pairs(
    const float* patches, const float* templates,
    const float* inv_norm, const float* template_sum, float* output)
{{
    const int pair = (int)blockIdx.x, tid = (int)threadIdx.x;
    const float* patch = patches + (size_t)pair * PATCHH * PATCHW;
    const float* tmpl = templates + (size_t)pair * NPIX;
    extern __shared__ float sums[];
    float sum = 0.0f;
    for (int k = tid; k < PATCHH * PATCHW; k += (int)blockDim.x) sum += patch[k];
    sums[tid] = sum;
    __syncthreads();
    for (int stride = (int)blockDim.x / 2; stride; stride >>= 1) {{
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }}
    const float offset = sums[0] / (float)(PATCHH * PATCHW);
    for (int cell = tid; cell < RESPONSE * RESPONSE_H; cell += (int)blockDim.x)
        output[(size_t)pair * RESPONSE * RESPONSE_H + cell] =
            corr_at<false>(patch, tmpl, inv_norm[pair], template_sum[pair], offset, cell, nullptr);
}}
"""


def correlate_patch_pairs(patches: np.ndarray, templates: np.ndarray, *,
                          device_index: int = 0, threads_per_block: int = 512) -> np.ndarray:
    """Return float32 (M, ph-th+1, pw-tw+1) maps in input pair order.

    Rectangular templates are supported, including 1x3/3x1 result maps. Flat
    templates follow the existing fused convention (all scores one). This
    primitive does not select peaks, apply offsets, or change caller state.
    Nonfinite inputs are supported for the small correction maps (at most
    3x3); mixed nonfinite larger search maps require DFT-block compatibility.
    """
    if threads_per_block not in (128, 256, 512, 1024):
        raise ValueError("invalid CUDA thread count")
    for name, array in (("patches", patches), ("templates", templates)):
        if not isinstance(array, np.ndarray) or array.ndim != 3 or array.dtype != np.float32:
            raise ValueError(f"{name} must be a float32 3-D ndarray")
    m, ph, pw = patches.shape
    mt, th, tw = templates.shape
    if m != mt or min(ph, pw, th, tw) < 1 or th > ph or tw > pw:
        raise ValueError("patch/template pair geometry mismatch")
    shape = (m, ph - th + 1, pw - tw + 1)
    if m == 0:
        return np.empty(shape, dtype=np.float32)
    validate_constant_template_statistics(templates)
    # For the correction maps, the template occupies over one quarter of
    # the patch and OpenCV bypasses IPP; its single DFT block propagates a
    # nonfinite pixel to the whole response. Do not generalize this to thin
    # templates or larger responses, whose IPP/DFT blocks can differ.
    if max(shape[1:]) > 3 or min(th, tw) < 3:
        finite = np.isfinite(patches).reshape(m, -1)
        if (finite.any(axis=1) & ~finite.all(axis=1)).any():
            raise ValueError("mixed nonfinite larger patch maps need DFT-block compatibility")
    cp = _require_cupy()
    with cp.cuda.Device(device_index):
        patch = cp.asarray(np.ascontiguousarray(patches))
        raw = cp.asarray(np.ascontiguousarray(templates))
        zm = raw - raw.mean(axis=(1, 2), keepdims=True)
        norm = cp.sqrt((zm * zm).sum(axis=(1, 2)))
        tsum = zm.sum(axis=(1, 2))
        constant = cp.isfinite(raw).all(axis=(1, 2)) & (raw.max(axis=(1, 2)) == raw.min(axis=(1, 2)))
        norm[constant] = cp.float32(0.)
        tsum[constant] = cp.float32(0.)
        inv = cp.zeros_like(norm)
        inv[~cp.isfinite(norm)] = cp.nan
        positive = cp.isfinite(norm) & (norm > 0)
        inv[positive] = cp.float32(1.) / norm[positive]
        result = cp.empty(shape, dtype=cp.float32)
        kernel = cp.RawKernel(_source(ph, pw, th, tw), "patch_pairs", options=("--std=c++11",))
        kernel((m,), (threads_per_block,), (patch, zm, inv, tsum, result),
               shared_mem=threads_per_block * 4)
        return cp.asnumpy(result)
