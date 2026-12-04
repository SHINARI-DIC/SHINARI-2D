"""CPU-only checks that B-spline emulation matches SciPy."""
from __future__ import annotations
import ast
import functools
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy import ndimage
from src.gpu_worker.shinari_gpu_zncc import remap_emulation as emu
MODULE_PATH = Path(emu.__file__)
BSPLINE_TOL = 1e-12
BSPLINE_SHAPES = ((61, 97), (2048, 2048), (1, 7), (7, 1), (2, 5), (3, 3), (1, 1))

def _special_values(n: int, nonfinite: bool = False) -> np.ndarray:
    """Coordinates at and around the image edges (and far outside).

    With ``nonfinite``: NaN, +-inf and +-3e9.
    """
    f32_last = float(np.nextafter(np.float32(n - 1), np.float32(0.0)))
    values = [
        0.0, -0.0, -1e-7, 1e-7, -1.0 / 64, -3.0 / 64, -1.0 / 32, -0.5, -1.0, -2.5, -3.0,
        1.0, 1.5, 2.0 - 1.0 / 64, 2.0 + 1.0 / 64,
        n - 3.0, n - 2.5, n - 2.0, n - 2.0 + 31.0 / 32, n - 1.5,
        n - 1.0 - 1.0 / 64, f32_last, n - 1.0, n - 1.0 + 1e-6, n - 1.0 + 1.0 / 64,
        n - 0.5, float(n), n + 0.5, n + 2.0,
        4.0e4, -4.0e4, 1.0e6, -1.0e6,
    ]
    if nonfinite:
        values += [float("nan"), float("inf"), float("-inf"), 3.0e9, -3.0e9]
    return np.array(values)

def test_module_imports_numpy_and_stdlib_only():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports are not allowed"
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "math", "numpy"}, imported
    assert b"\r" not in MODULE_PATH.read_bytes()

@functools.lru_cache(maxsize=None)
def _bspline_image(h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(h * 10007 + w)
    return rng.random((h, w)) * 255.0


@pytest.mark.parametrize("shape", BSPLINE_SHAPES)
def test_bspline3_prefilter_matches_scipy(shape):
    for img in (_bspline_image(*shape), np.floor(_bspline_image(*shape))):
        expected = ndimage.spline_filter(img, order=3, mode="mirror")
        actual = emu.bspline3_prefilter(img)
        assert actual.dtype == np.float64 and actual.shape == img.shape
        err = float(np.max(np.abs(actual - expected)))
        assert err <= BSPLINE_TOL, f"{shape}: max |diff| {err:.3g}"


def _bspline_coordinates(h: int, w: int, rng: np.random.Generator):
    n = 200_000 if h * w > 100 else 20_000
    x = [rng.uniform(-3.0, w + 2.0, n), rng.uniform(-3.0 * w - 5, 4.0 * w + 5, n // 10)]
    y = [rng.uniform(-3.0, h + 2.0, n), rng.uniform(-3.0 * h - 5, 4.0 * h + 5, n // 10)]
    gx = np.arange(-2 * w - 2, 3 * w + 2, 0.25)
    gy = np.arange(-2 * h - 2, 3 * h + 2, 0.25)
    x += [gx, rng.choice(gx, gy.size)]
    y += [rng.choice(gy, gx.size), gy]
    sx, sy = np.meshgrid(_special_values(w), _special_values(h))
    x.append(sx.ravel())
    y.append(sy.ravel())
    return np.concatenate(x), np.concatenate(y)


@pytest.mark.parametrize("shape", BSPLINE_SHAPES)
def test_bspline3_sample_matches_scipy(shape):
    h, w = shape
    coeffs = ndimage.spline_filter(_bspline_image(h, w), order=3, mode="mirror")
    x, y = _bspline_coordinates(h, w, np.random.default_rng(h + 31 * w))
    expected = ndimage.map_coordinates(coeffs, (y, x), order=3, mode="mirror",
                                       prefilter=False)
    actual = emu.bspline3_sample(coeffs, x, y)
    assert actual.dtype == np.float64 and actual.shape == x.shape
    err = float(np.max(np.abs(actual - expected)))
    assert err <= BSPLINE_TOL, f"{shape}: max |diff| {err:.3g} over {x.size} points"


def test_bspline3_pipeline_matches_scipy():
    img = _bspline_image(61, 97)
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 96.0, 50_000)
    y = rng.uniform(0.0, 60.0, 50_000)
    expected = ndimage.map_coordinates(
        ndimage.spline_filter(img, order=3, mode="mirror"), (y, x), order=3,
        mode="mirror", prefilter=False)
    actual = emu.bspline3_sample(emu.bspline3_prefilter(img), x, y)
    assert float(np.max(np.abs(actual - expected))) <= BSPLINE_TOL


# ---------------------------------------------------------------------------
# SciPy quintic B-spline
# ---------------------------------------------------------------------------

BSPLINE5_SHAPES = BSPLINE_SHAPES + ((800, 1280), (5, 7), (6, 6), (4, 9), (2, 2), (16, 9), (1000, 3))


def _bits_differ(actual, expected) -> int:
    a = np.ascontiguousarray(actual)
    b = np.ascontiguousarray(expected)
    assert a.dtype == np.float64 and b.dtype == np.float64 and a.shape == b.shape
    return int(np.count_nonzero(a.view(np.uint64) != b.view(np.uint64)))


def test_bspline5_constants_are_the_scipy_values():
    z0, z1 = emu.BSPLINE5_POLES
    assert z0.hex() == "-0x1.b8e8be69086f0p-2"
    assert z1.hex() == "-0x1.610b778d2f346p-5"
    gain = 1.0
    for z in emu.BSPLINE5_POLES:
        gain *= (1.0 - z) * (1.0 - 1.0 / z)
    assert gain == 120.0
    assert emu.integer_power(z0, 0) == 1.0
    assert emu.integer_power(z0, 1) == z0
    assert emu.integer_power(z0, 3).hex() == "-0x1.46f83a5285404p-4"
    assert emu.integer_power(z0, 6).hex() == "0x1.a19d253b388b5p-8"
    assert emu.integer_power(z1, 5).hex() == "-0x1.3f3fadcf6a5a0p-23"
    assert emu.integer_power(z0, 2047) == 0.0
    with pytest.raises(ValueError):
        emu.integer_power(z0, -1)


def _bspline5_images(h: int, w: int):
    base = _bspline_image(h, w)
    return (
        base,
        np.floor(base),
        (2.6 + 0.4 * base / 255.0).astype(np.float32).astype(np.float64),
        np.floor(base * 16.0),
    )


@pytest.mark.parametrize("shape", BSPLINE5_SHAPES)
def test_bspline5_prefilter_matches_scipy_bitwise(shape):
    for img in _bspline5_images(*shape):
        expected = ndimage.spline_filter(img, order=5, mode="mirror")
        actual = emu.bspline5_prefilter(img)
        assert _bits_differ(actual, expected) == 0, shape


@pytest.mark.parametrize("shape", BSPLINE5_SHAPES)
def test_bspline5_sample_matches_scipy_bitwise(shape):
    h, w = shape
    coeffs = ndimage.spline_filter(_bspline_image(h, w), order=5, mode="mirror")
    x, y = _bspline_coordinates(h, w, np.random.default_rng(h + 31 * w))
    expected = ndimage.map_coordinates(coeffs, (y, x), order=5, mode="mirror", prefilter=False)
    actual = emu.bspline5_sample(coeffs, x, y)
    assert actual.shape == x.shape
    assert _bits_differ(actual, expected) == 0, shape


def test_bspline5_pipeline_matches_scipy_bitwise():
    img = _bspline_image(61, 97)
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 96.0, 50_000)
    y = rng.uniform(0.0, 60.0, 50_000)
    expected = ndimage.map_coordinates(
        ndimage.spline_filter(img, order=5, mode="mirror"), (y, x), order=5,
        mode="mirror", prefilter=False)
    actual = emu.bspline5_sample(emu.bspline5_prefilter(img), x, y)
    assert _bits_differ(actual, expected) == 0


def test_bspline5_short_lines_match_scipy_bitwise():
    for n in range(2, 41):
        data = np.random.default_rng(5000 + n).random((n, 2000)) * 255.0
        expected = ndimage.spline_filter1d(data, order=5, axis=0, mode="mirror")
        actual = data.copy()
        emu._bspline5_filter_lines(actual)
        assert _bits_differ(actual, expected) == 0, n


def test_bspline5_regression_values():
    img = (np.arange(35, dtype=np.float64).reshape(5, 7) * 7.0) % 23.0
    coeffs = emu.bspline5_prefilter(img)
    assert float(coeffs[0, 0]).hex() == "-0x1.b6b3c1fe884e0p+4"
    assert float(coeffs[2, 3]).hex() == "-0x1.150f1ef1ef1e1p+3"
    assert float(coeffs[4, 6]).hex() == "0x1.fc3306cf9f427p+6"
    values = emu.bspline5_sample(coeffs, np.array([0.0, 2.25, 5.875]), np.array([0.0, 1.5, 3.9375]))
    assert [float(v).hex() for v in values] == [
        "0x1.fff09666d7f16p-49", "0x1.0ec60ce254af1p+4", "0x1.ed53e1e43860cp+2",
    ]


def test_bspline5_input_contract():
    with pytest.raises(ValueError):
        emu.bspline5_prefilter(np.zeros((2, 3, 4)))
    with pytest.raises(ValueError):
        emu.bspline5_sample(np.zeros(5), np.zeros(1), np.zeros(1))
    with pytest.raises(ValueError):
        emu.bspline5_sample(np.zeros((4, 4)), np.zeros(3), np.zeros(2))
    one = emu.bspline5_prefilter(np.array([[7.5]]))
    assert one.shape == (1, 1) and one[0, 0] == 7.5
    assert emu.bspline5_sample(one, np.array([0.0, 3.25, -2.0]), np.array([0.0, 1.5, 9.0])).tolist() == [7.5, 7.5, 7.5]
