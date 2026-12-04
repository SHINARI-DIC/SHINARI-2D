"""The worker's warped-template parts of the GPU progressive carry-over, on the CPU only.

progressive_warp (worker 0.14.0) keeps a copy of the product's
template_warp_inverse and holds the CUDA kernel that warps the reference
templates on the GPU with Keys' cubic kernel (a = -0.75) in float64 at
positions that are not rounded (keys_warp_kernel_source;
the session's TEMPLATE_SOURCE "cuda-keys-f64"), with the kernel's NumPy twin
(kernel_templates, HostTemplateWarp). The unused quintic B-spline kernel
(bspline5_warp_kernel_source, bspline5_kernel_templates) is kept in the
module; no session compiles it. These tests fix

* the copy to the product's function, statement for statement and bit for
  bit, and warp_inverses to it row by row;
* the module to NumPy and the worker's NumPy B-spline reference (no OpenCV,
  no CuPy, no product code) with one kind of line ending, and the OpenCV
  parts of the earlier worker to be gone;
* the kernel text: one Keys kernel for every subset size and interpolation,
  named WARP_KERNEL_NAME, no shared memory, the coordinate statements in the
  documented order of separately rounded double operations (evaluated in
  NumPy, they give bspline5_template_coordinates bit for bit), the NaN of
  np.float32(np.nan) and the rounding to float32; the kept quintic text with
  the same kernel body around the IC-GN sampler;
* the NumPy twin: NaN rows, the Keys reference elsewhere, the interface of
  the CUDA maker, its argument checks, and templates_are_flat; the kept
  quintic twin against its own stage reference.

tests/test_gpu_progressive_warp_keys.py fixes the Keys reference to its
formula, and tests/test_gpu_progressive_warp_cuda.py runs the kernel on a
real GPU and fixes it to the twin bit for bit. No GPU is needed here.
"""
from __future__ import annotations

import ast
import inspect
import math
import re
from pathlib import Path

import numpy as np
import pytest

from src.core import progressive_dic as product
from src.gpu_worker.shinari_gpu_zncc import icgn_backend as backend
from src.gpu_worker.shinari_gpu_zncc import progressive_carryover_backend as pcb
from src.gpu_worker.shinari_gpu_zncc import progressive_warp as pw

MODULE_PATH = Path(pw.__file__)
PRODUCT_PATH = Path(product.__file__)
HEIGHT, WIDTH = 96, 112


def _function_dump(path, name):
    """The AST of a top-level function without its docstring."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            body = list(node.body)
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body = body[1:]
            node.body = body
            return ast.dump(node, include_attributes=False)
    raise AssertionError(f"{name} is not a top-level function of {path.name}")


def _reference(rng, shape=(HEIGHT, WIDTH)):
    """A smooth float32 speckle image (a box blur keeps this file free of SciPy and OpenCV)."""
    noise = rng.uniform(0.0, 255.0, (shape[0] + 4, shape[1] + 4))
    smooth = sum(noise[i:i + shape[0], j:j + shape[1]] for i in range(5) for j in range(5)) / 25.0
    scaled = (smooth - smooth.min()) / (smooth.max() - smooth.min()) * 240.0 + 6.0
    return scaled.astype(np.float32)


def _rotation(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return (c - 1.0, -s, s, c - 1.0)


def _gradient_rows(rng, count):
    """Gradients the chain meets, and the cases that keep the plain template."""
    rows = [tuple(row) for row in rng.normal(0.0, 0.02, (count, 4))]
    rows += [_rotation(float(angle)) for angle in rng.uniform(-180.0, 180.0, count)]
    for sx, sy, angle in zip(rng.uniform(0.6, 1.6, count), rng.uniform(0.6, 1.6, count),
                             rng.uniform(-0.9, 0.9, count)):
        c, s = math.cos(angle), math.sin(angle)
        rows.append((sx * c - 1.0, -sy * s, sx * s, sy * c - 1.0))  # stretch, then rotation
    for g in rng.uniform(-0.8, 0.8, count):
        rows.append((0.0, float(g), 0.0, 0.0))  # shear
        rows.append((0.0, 0.0, float(g), 0.0))
    rows += [
        (0.0, 0.0, 0.0, 0.0), (-0.0, 0.0, -0.0, 0.0),        # A = I: plain
        (1e-300, 0.0, 0.0, 0.0), (5e-324, 0.0, -5e-324, 0.0),  # A rounds to I: warped
        (math.nan, 0.0, 0.0, 0.0), (0.0, math.inf, 0.0, 0.0), (0.0, 0.0, -math.inf, 0.0),
        (-1.0, 0.0, 0.0, 0.0),                                 # det A = 0
        (-2.0, 0.0, 0.0, 0.0), (0.0, 2.0, 2.0, 0.0),           # det A < 0
        (-0.5, 0.0, 0.0, -0.5), (3.0, 0.0, 0.0, 3.0),          # shrink and stretch
        (0.004, -0.001, 0.002, -0.003), _rotation(90.0),       # a small start, a quarter turn
    ]
    return rows


def _bits(value):
    return None if value is None else np.asarray(value, dtype=np.float64).tobytes()


# ------------------------------------------------------------------ the copy

def test_the_copy_is_the_product_function():
    name = "template_warp_inverse"
    assert _function_dump(MODULE_PATH, name) == _function_dump(PRODUCT_PATH, name)


def _one_kind_of_line_ending(source):
    """LF throughout, or CRLF throughout, and no bare CR."""
    bare = source.replace(b"\r\n", b"")
    return b"\r" not in bare and not (b"\r\n" in source and b"\n" in bare)


def test_module_imports_numpy_and_the_bspline_reference_only_and_keeps_one_line_ending():
    source = MODULE_PATH.read_bytes()
    # A checkout holds LF, or CRLF where Git converts line endings; either is
    # fine, but one file must not mix them or hold a bare CR.
    assert _one_kind_of_line_ending(source)
    tree = ast.parse(source.decode("utf-8"))
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                # The worker's NumPy B-spline reference (standard library and NumPy only).
                assert node.level == 1 and node.module == "remap_emulation", ast.dump(node)
                continue
            top.add(node.module.split(".")[0])
    assert top <= {"__future__", "dataclasses", "math", "typing", "numpy"}
    nested = [(ast.unparse(node), node.lineno) for node in ast.walk(tree)
              if isinstance(node, (ast.Import, ast.ImportFrom)) and node not in tree.body]
    # Only the kernel text reads the IC-GN sampler, when it is asked for.
    assert [text for text, _line in nested] == ["from .icgn_backend import _SAMPLERS"]
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "bspline5_warp_kernel_source")
    assert function.lineno < nested[0][1] <= function.end_lineno


def test_the_opencv_parts_of_the_earlier_worker_are_gone():
    for name in ("cv2", "warped_reference_template", "warp_reference_templates", "WarpedTemplates",
                 "template_is_flat", "DEFAULT_CHUNK"):
        assert not hasattr(pw, name), name
    # The docstrings compare the kernel with the product's CPU, which uses
    # cv2.warpAffine; the code itself neither imports OpenCV nor calls it.
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, ast.Import) for alias in node.names}
    imported |= {(node.module or "").split(".")[0] for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom)}
    assert "cv2" not in imported
    assert not any(isinstance(node, ast.Attribute) and node.attr == "warpAffine"
                   for node in ast.walk(tree))
    session = Path(pcb.__file__).read_text(encoding="utf-8")
    for gone in ("ThreadPoolExecutor", "MAX_WARP_THREADS", "_new_warp_executor", "import cv2",
                 '"opencv-host"'):
        assert gone not in session, gone
    assert pcb.TEMPLATE_SOURCE == "cuda-keys-f64"


def test_inverse_is_the_product_inverse_bit_for_bit():
    rows = _gradient_rows(np.random.default_rng(20261112), 40)
    expected = [product.template_warp_inverse(row) for row in rows]
    for row, want in zip(rows, expected):
        assert _bits(pw.template_warp_inverse(row)) == _bits(want), row
        assert _bits(pw.template_warp_inverse(np.asarray(row))) == _bits(want), row
    inverses, warp = pw.warp_inverses(np.asarray(rows, dtype=np.float64))
    assert inverses.dtype == np.float64 and inverses.shape == (len(rows), 2, 2)
    for j, want in enumerate(expected):
        assert bool(warp[j]) == (want is not None), rows[j]
        if want is None:
            assert not inverses[j].any()
        else:
            assert inverses[j].tobytes() == _bits(want), rows[j]
    # Every case is present: warped, and kept plain.
    assert warp.any() and not warp.all()


@pytest.mark.parametrize("bad", [(), (0.0,) * 3, (0.0,) * 5])
def test_inverse_rejects_a_wrong_length_as_the_product_does(bad):
    with pytest.raises(ValueError) as wanted:
        product.template_warp_inverse(bad)
    with pytest.raises(ValueError) as got:
        pw.template_warp_inverse(bad)
    assert str(got.value) == str(wanted.value)


@pytest.mark.parametrize("bad", [np.zeros(4), np.zeros((3, 3)), np.zeros((2, 4, 1))])
def test_warp_inverses_needs_rows_of_four(bad):
    with pytest.raises(ValueError, match="k, 4"):
        pw.warp_inverses(bad)


# ------------------------------------------------------------------ the kernel text

def _kernel_body():
    """The Keys kernel's source, and its text from the __global__ function on."""
    source = pw.keys_warp_kernel_source()
    start = source.index('extern "C" __global__ void ' + pw.WARP_KERNEL_NAME + "(")
    return source, source[start:]


def test_kernel_source_is_one_keys_kernel_without_shared_memory():
    source, body = _kernel_body()
    assert pw.WARP_KERNEL_NAME == "progressive_warp_keys"
    assert source == pw.keys_warp_kernel_source()
    assert source.count('extern "C" __global__ void ' + pw.WARP_KERNEL_NAME + "(") == 1
    assert source.count("__global__") == 1 and source.count("double keys_sample(") == 1
    # One text for every subset size and interpolation: nothing is substituted
    # into it, and it keeps no buffer of a size.
    assert "__shared__" not in source and "#define" not in source and "extern __shared__" not in source
    assert re.search(r"\bfma\b", source) is None
    assert "sample_frame" not in source and "coeffs" not in source
    assert "out[i] = __double2float_rn(keys_sample(image, height, width, x, y));" in body
    assert "const int half = size / 2;" in body
    assert "const int r = i / size;" in body and "const int c = i - r * size;" in body
    assert "const double dx = (double)(c - half);" in body
    assert "const double dy = (double)(r - half);" in body
    assert "for (int i = (int)threadIdx.x; i < pixels; i += (int)blockDim.x)" in body
    assert pw.WARP_KERNEL_THREADS == 128
    # The NaN of a box with a non-finite pixel is NumPy's float32 NaN.
    assert "__int_as_float(0x7fc00000)" in body
    assert int(np.float32(np.nan).view(np.uint32)) == 0x7fc00000
    # Inverses are four float64 per point in the order b11, b12, b21, b22.
    for index, name in enumerate(("b11", "b12", "b21", "b22")):
        offset = f" + {index}" if index else ""
        assert f"const double {name} = inverses[(size_t)point * 4{offset}];" in body


def test_the_quintic_kernel_of_the_first_run_keeps_the_same_body_around_the_icgn_sampler():
    source = pw.bspline5_warp_kernel_source()
    sampler = backend._SAMPLERS["bspline5"]
    assert source.startswith(sampler) and source.count(sampler) == 1
    quintic = source[len(sampler):]
    assert quintic.count('extern "C" __global__ void progressive_warp_bspline5(') == 1
    assert pw.WARP_KERNEL_NAME not in source and source.count("__global__") == 1
    # The Keys kernel is this body with its name, first argument and sampler changed.
    _source, keys = _kernel_body()
    assert keys.strip() == (quintic.strip()
                            .replace("progressive_warp_bspline5(", "progressive_warp_keys(")
                            .replace("const double* __restrict__ coeffs,",
                                     "const double* __restrict__ image,")
                            .replace("sample_frame((const float*)0, coeffs, height, width, x, y)",
                                     "keys_sample(image, height, width, x, y)"))


def test_kernel_doubles_use_only_separately_rounded_operations():
    _source, body = _kernel_body()
    statements = [line.strip() for line in body.splitlines()
                  if re.match(r"\s*const double (x|y) =", line)]
    assert len(statements) == 2
    for statement in statements:
        expression = statement.split("=", 1)[1]
        assert expression.count("__dmul_rn") == 2 and expression.count("__dadd_rn") == 2
        assert "*" not in expression and "+" not in expression and "-" not in expression
    # No other floating-point arithmetic on the doubles of the kernel body.
    for name in ("cx", "cy", "b11", "b12", "b21", "b22", "dx", "dy", "x", "y"):
        assert re.search(rf"\b{name}\s*[*+]|[*+]\s*{name}\b", body) is None, name


def test_kernel_coordinate_statements_are_the_documented_order():
    """Evaluate the kernel's x and y statements in NumPy, one float64 operation per
    __dXXX_rn, and compare with bspline5_template_coordinates bit for bit."""
    _source, body = _kernel_body()
    statements = {}
    for line in body.splitlines():
        match = re.fullmatch(r"\s*const double (x|y) = (.+);", line)
        if match:
            statements[match.group(1)] = match.group(2)
    assert set(statements) == {"x", "y"}
    rng = np.random.default_rng(20261113)
    rows = [row for row in _gradient_rows(rng, 8) if product.template_warp_inverse(row) is not None]
    for size in (5, 17, 33, 41):
        k = 40
        centres = np.column_stack((rng.integers(0, 4000, k), rng.integers(0, 3000, k))).astype(np.int64)
        inverses = np.asarray([product.template_warp_inverse(rows[i])
                               for i in rng.integers(0, len(rows), k)], dtype=np.float64)
        half = size // 2
        offsets = (np.arange(size, dtype=np.int64) - half).astype(np.float64)
        env = {"__dadd_rn": lambda a, b: a + b, "__dmul_rn": lambda a, b: a * b,
               "cx": centres[:, 0].astype(np.float64)[:, None, None],
               "cy": centres[:, 1].astype(np.float64)[:, None, None],
               "b11": inverses[:, 0, 0][:, None, None], "b12": inverses[:, 0, 1][:, None, None],
               "b21": inverses[:, 1, 0][:, None, None], "b22": inverses[:, 1, 1][:, None, None],
               "dx": offsets[None, None, :], "dy": offsets[None, :, None]}
        x = eval(statements["x"], {"__builtins__": {}}, env)
        y = eval(statements["y"], {"__builtins__": {}}, env)
        want_x, want_y = pw.bspline5_template_coordinates(centres, size, inverses)
        assert x.tobytes() == want_x.tobytes() and y.tobytes() == want_y.tobytes(), size


# ------------------------------------------------------------------ the NumPy twin

@pytest.mark.parametrize("kernel", ["keys", "bspline5"])
def test_kernel_templates_are_the_stage_reference_with_nan_rows(kernel):
    """kernel_templates (Keys) and the kept quintic bspline5_kernel_templates."""
    prepare, stage_reference, twin = {
        "keys": (pw.prepare_keys_reference, pw.keys_warp_templates, pw.kernel_templates),
        "bspline5": (pw.prepare_bspline5_reference, pw.bspline5_warp_templates,
                     pw.bspline5_kernel_templates),
    }[kernel]
    rng = np.random.default_rng(20261114)
    reference = _reference(rng)
    reference[rng.integers(0, HEIGHT, 6), rng.integers(0, WIDTH, 6)] = np.nan
    reference[40, 50] = np.inf
    prepared = prepare(reference)
    rows = [row for row in _gradient_rows(rng, 6) if product.template_warp_inverse(row) is not None]
    seen_nan = seen_finite = 0
    for size in (5, 9, 17, 25, 33):
        k = 300
        centres = np.column_stack((rng.integers(0, WIDTH, k), rng.integers(0, HEIGHT, k))).astype(np.int64)
        inverses = np.asarray([product.template_warp_inverse(rows[i])
                               for i in rng.integers(0, len(rows), k)], dtype=np.float64)
        stage = stage_reference(prepared, centres, size, inverses, np.ones(k, dtype=bool))
        inside, boxes = pw.warp_footprints(centres, size, inverses, reference.shape)
        assert np.array_equal(inside, stage.applied)
        bad = pw.boxes_hold_nonfinite(prepared.nonfinite_table, boxes[inside])
        made = twin(prepared, centres[inside], size, inverses[inside], bad)
        assert made.dtype == np.float32 and made.shape == (int(inside.sum()), size, size)
        assert made.tobytes() == stage.templates[inside].tobytes(), size
        assert (made[bad].view(np.uint32) == 0x7fc00000).all()
        assert np.isfinite(made[~bad]).all()
        seen_nan += int(bad.sum())
        seen_finite += int((~bad).sum())
    assert seen_nan > 10 and seen_finite > 500


def test_host_template_warp_has_the_interface_of_the_cuda_maker():
    rng = np.random.default_rng(20261115)
    reference = _reference(rng)
    reference[10, 12] = np.nan
    twin = pw.HostTemplateWarp(reference)
    prepared = pw.prepare_keys_reference(reference)
    assert isinstance(twin.prepared, pw.KeysReference)
    assert twin.prepared.image.tobytes() == prepared.image.tobytes()
    assert np.array_equal(twin.table, pw.nonfinite_integral(reference))
    assert twin.has_nonfinite and twin.shape == reference.shape
    assert not pw.HostTemplateWarp(_reference(rng)).has_nonfinite
    centres = np.asarray([[56, 48], [30, 40]], dtype=np.int64)
    inverses, _warp = pw.warp_inverses(np.asarray([_rotation(20.0), (0.05, 0.0, 0.0, -0.05)]))
    bad = np.asarray([False, True])
    made, kernel_ms = twin.templates(centres, 17, inverses, bad)
    assert kernel_ms == 0.0
    assert made.tobytes() == pw.kernel_templates(prepared, centres, 17, inverses, bad).tobytes()
    for name in ("templates", "close"):
        ours = list(inspect.signature(getattr(pw.HostTemplateWarp, name)).parameters)
        cuda = list(inspect.signature(getattr(pcb.CudaTemplateWarp, name)).parameters)
        assert ours == cuda, name
    # The CUDA maker sets the same attributes.
    init = inspect.getsource(pcb.CudaTemplateWarp.__init__)
    for name in ("self.image =", "self.table =", "self.has_nonfinite =", "self.shape =",
                 "self.closed = False"):
        assert name in init, name
    twin.close()
    assert twin.closed
    with pytest.raises(RuntimeError, match="closed"):
        twin.templates(centres, 17, inverses, bad)


def _twin_arguments():
    prepared = pw.prepare_keys_reference(np.zeros((40, 40), np.float32))
    centres = np.asarray([[20, 20], [21, 19]], dtype=np.int64)
    inverses, _warp = pw.warp_inverses(np.asarray([[0.01, 0.0, 0.0, 0.01], [0.02, 0.0, 0.0, 0.0]]))
    return dict(prepared=prepared, centers=centres, subset_size=9, inverses=inverses,
                nonfinite=np.zeros(2, dtype=bool))


@pytest.mark.parametrize("changes, message", [
    (dict(subset_size=8), "odd"),
    (dict(subset_size=True), "odd"),
    (dict(prepared=np.zeros((40, 40))), "prepare_keys_reference"),
    (dict(centers=np.asarray([[20.0, 20.0], [21.0, 19.0]])), "integer"),
    (dict(inverses=np.zeros((2, 2, 2), np.float32)), "float64"),
    (dict(inverses=np.zeros((3, 2, 2))), "float64"),
    (dict(nonfinite=np.asarray([1, 0])), "boolean"),
    (dict(nonfinite=np.asarray([True])), "boolean"),
])
def test_kernel_templates_rejects_malformed_arguments(changes, message):
    arguments = {**_twin_arguments(), **changes}
    with pytest.raises(ValueError, match=message):
        pw.kernel_templates(arguments["prepared"], arguments["centers"], arguments["subset_size"],
                            arguments["inverses"], arguments["nonfinite"])


def test_empty_kernel_templates():
    arguments = _twin_arguments()
    made = pw.kernel_templates(arguments["prepared"], np.zeros((0, 2), np.int64), 5,
                               np.zeros((0, 2, 2)), np.zeros(0, bool))
    assert made.shape == (0, 5, 5) and made.dtype == np.float32


def test_templates_are_flat_is_the_product_test():
    rng = np.random.default_rng(20261116)
    templates = np.stack([
        np.zeros((9, 9), np.float32), np.full((9, 9), 255.0, np.float32),
        np.full((9, 9), 0.3, np.float32), rng.uniform(0.0, 255.0, (9, 9)).astype(np.float32),
        np.where(np.eye(9, dtype=bool), np.float32(1e-30), np.float32(0.0)),
        np.full((9, 9), np.nan, np.float32),
    ])
    expected = [float(np.std(t, dtype=np.float64)) <= 1.0e-12 for t in templates]
    got = pw.templates_are_flat(templates)
    assert got.dtype == np.bool_ and got.tolist() == expected
    assert expected == [True, True, True, False, True, False]
    assert pw.templates_are_flat(np.zeros((0, 5, 5), np.float32)).shape == (0,)
    with pytest.raises(ValueError, match="k, s, s"):
        pw.templates_are_flat(np.zeros((5, 5), np.float32))
