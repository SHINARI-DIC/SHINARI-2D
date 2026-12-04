"""CPU-only checks of B-spline CUDA kernel-source assembly."""
from __future__ import annotations

import re
import types

import numpy as np
import pytest
from scipy import ndimage

from src.gpu_worker.shinari_gpu_zncc import icgn_backend as backend
from src.gpu_worker.shinari_gpu_zncc import remap_emulation as em
from src.gpu_worker.shinari_gpu_zncc.icgn_reference import INTERPOLATIONS, ICGNSettings


def test_every_interpolation_has_one_sampler():
    assert set(backend._SAMPLERS) == set(INTERPOLATIONS) == {"bspline3", "bspline5"}
    for interp in INTERPOLATIONS:
        source = backend._refine_kernel_source(128, interp)
        assert source.count("double sample_frame(") == 1
        assert "icgn_refine(" in source
        assert "#define THREADS 128" in source




def test_bspline_samplers_use_no_contracted_multiply_add():
    for source in (backend._SAMPLERS["bspline3"], backend._SAMPLERS["bspline5"]):
        assert "__dmul_rn" in source and "__dadd_rn" in source


def test_session_requires_cupy_or_fails_cleanly():
    pytest.importorskip("numpy")
    try:
        import cupy  # noqa: F401
    except Exception:
        image = np.zeros((64, 64), dtype=np.float32)
        with pytest.raises(backend.CUDAUnavailableError):
            backend.FixedReferenceICGNSession(
                image, np.array([32]), np.array([32]), 21, ICGNSettings("bspline5"),
            )
    else:  # pragma: no cover - GPU environments run tests/test_gpu_icgn_cuda.py
        pytest.skip("CuPy present; covered by test_gpu_icgn_cuda.py")


def test_session_rejects_bad_arguments_before_cuda():
    image = np.zeros((64, 64), dtype=np.float32)
    with pytest.raises(ValueError):
        backend.FixedReferenceICGNSession(
            image, np.array([32]), np.array([32]), 21, ICGNSettings("bspline5"), threads_per_block=96,
        )
    with pytest.raises(ValueError):
        backend.FixedReferenceICGNSession(
            image, np.array([32]), np.array([32]), 21, ICGNSettings("nearest"),  # type: ignore[arg-type]
        )


def _bits_differ(actual, expected) -> int:
    a = np.ascontiguousarray(actual)
    b = np.ascontiguousarray(expected)
    assert a.dtype == np.float64 and b.dtype == np.float64 and a.shape == b.shape
    return int(np.count_nonzero(a.view(np.uint64) != b.view(np.uint64)))


def _function_text(source: str, name: str) -> str:
    match = re.search(r"__device__ __forceinline__ [^\n]*\b" + re.escape(name) + r"\(", source)
    begin = match.start()
    depth = 0
    for j in range(source.index("{", begin), len(source)):
        if source[j] == "{":
            depth += 1
        elif source[j] == "}":
            depth -= 1
            if depth == 0:
                return source[begin:j + 1]
    raise AssertionError(name)


def test_bspline5_sampler_source_discipline():
    src5 = backend._SAMPLERS["bspline5"]
    src3 = backend._SAMPLERS["bspline3"]
    full = backend._refine_kernel_source(128, "bspline5")
    assert full.count("double sample_frame(") == 1 and "icgn_refine(" in full
    body = re.sub(r"//.*", "", src5)
    assert "fma" not in src5
    assert "__dmul_rn" in body and "__dadd_rn" in body
    assert re.search(r"[^_\w]\w+\s*\*\s*\w+\s*\+", body) is None, "unfused a*b + c in double code"
    for name in ("bspline_mirror_coordinate", "bspline_mirror_index"):
        assert _function_text(src5, name) == _function_text(src3, name), name
    assert "const int start = (int)fl - 2;" in src5
    assert src5.count("jy < 6") == 1 and src5.count("jx < 6") == 1 and src5.count("j < 6") == 1
    # the solver after the sampler is the same text for both B-spline orders
    solver3 = backend._refine_kernel_source(128, "bspline3").split(src3, 1)[1]
    solver5 = full.split(src5, 1)[1]
    assert solver3 == solver5


def test_bspline5_weight_statements_match_emulation():
    """Evaluate the weight statements of the CUDA text in NumPy, one float64
    operation per ``__dXXX_rn``, and compare with the emulation bit for bit."""
    axis = _function_text(backend._SAMPLERS["bspline5"], "bspline5_axis")
    n = 97
    rng = np.random.default_rng(20261008)
    coordinate = np.concatenate([
        rng.uniform(0.0, n - 1.0, 200_000),
        np.arange(0, n, dtype=np.float64),
        np.nextafter(np.arange(1, n, dtype=np.float64), 0.0),
        np.arange(0, n - 1, dtype=np.float64) + 0.5,
    ])
    env = {
        "__dadd_rn": lambda a, b: a + b, "__dsub_rn": lambda a, b: a - b,
        "__dmul_rn": lambda a, b: a * b, "__ddiv_rn": lambda a, b: a / b,
        "floor": np.floor, "coordinate": coordinate, "n": n,
        "bspline_mirror_coordinate": lambda c, size: em._mirror_coordinate(c, int(size)),
    }
    for raw in axis.splitlines():
        line = raw.strip()
        match = re.fullmatch(r"(?:const\s+)?double\s+(\w+)\s*=\s*(.+);", line) or re.fullmatch(
            r"(w5)\s*=\s*(.+);", line)
        if match:
            env[match.group(1)] = eval(match.group(2), {"__builtins__": {}}, env)
    _idx, weights = em._bspline5_axis(coordinate, n)
    for k in range(6):
        assert f"w[{k}] = w{k};" in axis
        assert _bits_differ(env[f"w{k}"], weights[k]) == 0, k


class _Event:
    def record(self):
        pass

    def synchronize(self):
        pass


def _line_kernel(grid, block, args):
    """NumPy transcription of ``bspline3_filter_lines`` (all lines at once)."""
    src, out, n, lines, z, gain, zn1, causal_den, anticausal_den = args
    n, z, gain, zn1 = int(n), float(z), float(gain), float(zn1)
    assert src.shape == out.shape == (n, int(lines)) and src is not out
    if n <= 1:
        out[...] = src
        return
    out[...] = src * gain
    c0 = out[0] + zn1 * out[n - 1]
    zi = z
    for i in range(1, n - 1):
        c0 = c0 + zi * (out[i] + zn1 * out[n - 1 - i])
        zi = zi * z
    out[0] = c0 / float(causal_den)
    for i in range(1, n):
        out[i] = out[i] + z * out[i - 1]
    out[n - 1] = ((z * out[n - 2] + out[n - 1]) * z) / float(anticausal_den)
    for i in range(n - 2, -1, -1):
        out[i] = z * (out[i + 1] - out[i])


def _host_prefilter(method, image32):
    fake_cp = types.SimpleNamespace(
        float64=np.float64, empty=np.empty, ascontiguousarray=np.ascontiguousarray,
        cuda=types.SimpleNamespace(Event=_Event, get_elapsed_time=lambda a, b: 0.0),
    )
    session = types.SimpleNamespace(
        cp=fake_cp, image_shape=image32.shape,
        d_current=np.ascontiguousarray(image32, dtype=np.float32),
        d_coeffs=np.zeros(image32.shape, dtype=np.float64),
        prefilter_kernel=_line_kernel, last_prefilter_ms=-1.0,
    )
    method(session)
    assert session.last_prefilter_ms == 0.0
    return session.d_coeffs


@pytest.mark.parametrize("shape", [(61, 97), (5, 7), (300, 200), (1, 7), (7, 1), (16, 9)])
def test_bspline_prefilter_host_loops_match_emulation(shape):
    rng = np.random.default_rng(shape[0])
    for image in (rng.uniform(0.0, 255.0, shape).astype(np.float32),
                  (2.6 + 0.4 * rng.random(shape)).astype(np.float32)):
        image64 = image.astype(np.float64)
        got3 = _host_prefilter(backend.FixedReferenceICGNSession._prefilter_bspline3, image)
        assert _bits_differ(got3, em.bspline3_prefilter(image64)) == 0
        got5 = _host_prefilter(backend.FixedReferenceICGNSession._prefilter_bspline5, image)
        assert _bits_differ(got5, em.bspline5_prefilter(image64)) == 0
        assert _bits_differ(got5, ndimage.spline_filter(image64, order=5, mode="mirror")) == 0


# ---------------------------------------------------------------------------
# Affine kernels kept unchanged by the quadratic shape
# ---------------------------------------------------------------------------
import hashlib  # noqa: E402

# SHA-256 of the affine kernel texts of worker 0.12.0 (product 1.21.0, commit
# 06a9e9f9). The quadratic shape added separate kernels; any change to these
# strings could change the affine GPU results (NVRTC code generation), which
# 1.21.0 documents as bit-identical to 1.20.0.
AFFINE_KERNEL_SHA256 = {
    "reference": "6d7ae3a35770a89374514e6c532e9c4646aea0d0c93f4d55c9faeb346b5eebef",
    "prefilter": "303a82bc2ae9a4376b3b183c705810d91d95c368c82c85e7b19eb712b27fbd15",
    "status_defines": "0bf37f65d23dc9cebc5e67ece158a964809a6aec15c303d8e5bbe0e1646c08c8",
    "sampler:bspline3": "267c1c22dfd98af68b39306e36173cd381c92e06d2d2285ded51ce0b604c649d",
    "sampler:bspline5": "ced626fc110bf06cda21de515bf13ece063d50a9aae85c4eadfe0a3c57dc065f",
    "refine:64:bspline3:shared": "71fd592e6e49ed98152015595d402ae59d2930a557d93ac45f4b7fb8d503dea8",
    "refine:64:bspline3:global": "3cbbebb28833e3855ac1a7874139e2d046bccb626446ef3829c8ca41744b9a78",
    "refine:64:bspline5:shared": "73b43f677e13eec4c1e005696b80f96a5cf2a88621c59e633c0f91854d1e1bf2",
    "refine:64:bspline5:global": "2f8cdecbc8638fc4eaff3cf48f7643b1b903135dc7df73f2545931787fcce8b1",
    "refine:128:bspline3:shared": "5bc327043d60abf982410bddab43439b6f0e3b6aded100c9511b497e1494d746",
    "refine:128:bspline3:global": "1e983edbfecccbf82c997a24ddd05b889cf49fe313088d36020bc2df87b82701",
    "refine:128:bspline5:shared": "fd7e1ce3750f603331c33688183817635173e3208de0541e3ce619fd371511ae",
    "refine:128:bspline5:global": "16cf4dae2a6aacb482911a1dcb7d5180ee4cdafa272260262c6af01ecdc399f9",
    "refine:256:bspline3:shared": "4fb734ca1a42e2ac9f897c6650cd83e055d7246ee003c04c475abb83b6db0139",
    "refine:256:bspline3:global": "0f46e81701ca568f3ec2705a3350895d712dcbf1bf32f5bc307eb2d1f46dc53a",
    "refine:256:bspline5:shared": "b9c275dc4c409bfcad078ad5d1f8e4d2ced009c78fc47d5be48387f992043ba8",
    "refine:256:bspline5:global": "198fa00057e33ae702aeeb73c242569eeaf5b08f08f67adbda9dfeedabcdd6eb",
    "refine:512:bspline3:shared": "a949ddb7d05812ca4b12ff3775c6d9b43445528fc06030660a11d3e8bbf6ce41",
    "refine:512:bspline3:global": "f7244c16f4ba620262c7346ebd117f3c7f57251d5f536a35f5d9d7e6692f5c03",
    "refine:512:bspline5:shared": "8f09831184c02124335454109e37e41ec4b83ff5605c682e7f1abab7dda95f55",
    "refine:512:bspline5:global": "a0ab5131e473b261c34cc101f8522f56442b4c869fff9adfd47ea984aef0e828",
}


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_affine_kernel_texts_are_those_of_worker_0_12_0():
    actual = {"reference": _sha256(backend._reference_kernel_source()),
              "prefilter": _sha256(backend._PREFILTER_SOURCE),
              "status_defines": _sha256(backend._STATUS_DEFINES)}
    for interp in ("bspline3", "bspline5"):
        actual["sampler:" + interp] = _sha256(backend._SAMPLERS[interp])
        for threads in (64, 128, 256, 512):
            for storage in ("shared", "global"):
                actual[f"refine:{threads}:{interp}:{storage}"] = _sha256(
                    backend._refine_kernel_source(threads, interp, storage))
    assert actual == AFFINE_KERNEL_SHA256


@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
@pytest.mark.parametrize("storage", ["shared", "global"])
def test_quadratic_refine_source_structure(interp, storage):
    source = backend._refine_kernel_source_quadratic(128, interp, storage)
    assert source.count('extern "C" __global__ void icgn_refine_quadratic(') == 1
    assert "icgn_refine(" not in source.replace("icgn_refine_quadratic(", "")
    assert source.count("double sample_frame(") == 1
    assert source.count(backend._SAMPLERS[interp]) == 1
    assert source.startswith(backend._STATUS_DEFINES + "#define THREADS 128\n")
    assert "reduction + 12 * THREADS" in source and "hessian_inverse + (size_t)subset * 144" in source
    assert "__shared__ double p[12];" in source and "__shared__ double increment[12];" in source
    assert "initial_p[(size_t)item * 12 + j]" in source and "output_p[(size_t)item * 12 + j]" in source
    assert "fma" not in source
    # The solver after the sampler is the same text for both B-spline orders.
    other = "bspline3" if interp == "bspline5" else "bspline5"
    solver = source.split(backend._SAMPLERS[interp], 1)[1]
    assert solver == backend._refine_kernel_source_quadratic(
        128, other, storage).split(backend._SAMPLERS[other], 1)[1]
    if storage == "global":
        assert "double* samples = sample_workspace + (size_t)blockIdx.x * pixels;" in source
        assert "const int item = item_base + (int)blockIdx.x;" in source
    else:
        assert "double* samples = reinterpret_cast<double*>(raw_shared);" in source


def test_quadratic_kernels_use_separately_rounded_double_operations():
    body = re.sub(r"//.*", "", backend._QUADRATIC_REFINE_BODY)
    position = re.search(r"quadratic_position\([^)]*\)\s*\{(.*?)\n\}", body, re.S).group(1)
    # Every floating-point product and sum of the sample position is explicit.
    assert re.search(r"[^_\w](xi|eta|xx|xy|yy|q\[\d+\]|ox|oy)\s*[*+]", position) is None
    assert position.count("__dmul_rn") == 15 and position.count("__dadd_rn") == 14
    reference = backend._reference_kernel_source_quadratic()
    assert reference.count('extern "C" __global__ void icgn_prepare_reference_quadratic(') == 1
    assert "augmented[0][0] < 1.0e-6 || augmented[6][6] < 1.0e-6" in reference
    assert "double augmented[12][24];" in reference
    assert "hessian_inverse[(size_t)subset * 144 + row * 12 + col]" in reference
    assert "fma" not in reference and "fma" not in body
    # The 6x6 increment inverse and the 12x12 Hessian inverse both treat only
    # an exactly zero or non-finite pivot as singular.
    assert body.count("pivot_magnitude == 0.0") == 1 and reference.count("pivot_magnitude == 0.0") == 1


def test_quadratic_shared_memory_sizes():
    assert backend._QUADRATIC_REDUCTION_SLOTS == 12
    assert backend._QUADRATIC_STATIC_SHARED_BYTES == 256


def test_quadratic_session_rejects_bad_shape_before_cuda():
    image = np.zeros((64, 64), dtype=np.float32)
    settings = ICGNSettings("bspline5", shape="quadratic")
    object.__setattr__(settings, "shape", "cubic")
    with pytest.raises(ValueError, match="shape"):
        backend.FixedReferenceICGNSession(image, np.array([32]), np.array([32]), 21, settings)
