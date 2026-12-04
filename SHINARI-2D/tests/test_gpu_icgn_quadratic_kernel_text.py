"""The quadratic IC-GN CUDA kernel texts, run on the CPU through C#.

No GPU is needed: the source strings of ``icgn_prepare_reference_quadratic``
and ``icgn_refine_quadratic`` are translated mechanically to C# (unsafe
pointers; one thread per block, so THREADS is 1 and every block reduction is
a sequential sum), compiled by Windows PowerShell's Add-Type and run on
small inputs. Their outputs must reproduce ``icgn_reference`` with
``shape="quadratic"``: the same statuses and iteration counts, the same
float32 translations, identical reference gradients, and the remaining
values within round-off of the summation order (1e-11 for the zero-mean
reference values, 1e-9 relative to the row maximum for the inverse Hessian,
1e-12 for the refined gradients and ZNCC, 1e-12 / h for the second
derivatives, h the subset half width). This checks the statement order,
indexing, status logic and arithmetic of the kernel text. It does not check
CUDA compilation, reductions with several threads or shared-memory limits;
tests/test_gpu_icgn_cuda.py and the GPU qualification do.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter

from src.gpu_worker.shinari_gpu_zncc import icgn_backend as backend
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ir

POWERSHELL = shutil.which("powershell.exe")
pytestmark = pytest.mark.skipif(sys.platform != "win32" or not POWERSHELL,
                                reason="requires Windows PowerShell (Add-Type) for the C# translation")


def _translate_function(text: str) -> str:
    text = text.replace('extern "C" __global__ void', "public static void")
    text = text.replace("__device__ __forceinline__", "public static")
    text = text.replace("extern __shared__ unsigned char raw_shared[];", "")
    text = re.sub(r"__shared__ double (\w+)\[(\d+)\];", r"double* \1 = stackalloc double[\2];", text)
    text = re.sub(r"__shared__ (double|int) (\w+);", r"\1 \2 = 0;", text)
    text = re.sub(r"__shared__ unsigned char (\w+);", r"byte \1 = 0;", text)
    text = re.sub(r"reinterpret_cast<(\w+)\*>\(([^()]*)\)", r"((\1*)(\2))", text)
    for name, rows, cols in re.findall(r"double (\w+)\[(\d+)\]\[(\d+)\];", text):
        text = text.replace(f"double {name}[{rows}][{cols}];",
                            f"double* {name} = stackalloc double[{rows} * {cols}];")
        text = re.sub(rf"\b{name}\[([^\[\]]+)\]\[([^\[\]]+)\]", rf"{name}[(\1) * {cols} + (\2)]", text)
    text = re.sub(r"\b(double|int) (\w+)\[(\d+)\];", r"\1* \2 = stackalloc \1[\3];", text)
    text = re.sub(r"\bconst\s+", "", text)
    text = text.replace("__restrict__", "").replace("unsigned char", "byte")
    return text.replace("(size_t)", "(long)").replace("size_t ", "long ")


def _translate(sources):
    defines, bodies, seen = {}, [], set()
    for source in sources:
        lines = []
        for line in source.splitlines():
            match = re.fullmatch(r"\s*#define\s+(\w+)\s+(.+?)\s*", line)
            if match:
                defines[match.group(1)] = match.group(2)
            elif not line.strip().startswith("#pragma"):
                lines.append(line)
        chunks = re.split(r"(?=__device__ __forceinline__|extern \"C\" __global__)", "\n".join(lines))
        for chunk in chunks:
            name = re.search(r"(?:__device__ __forceinline__|extern \"C\" __global__)\s+\w+\s+(\w+)\(", chunk)
            if name and name.group(1) in seen:
                continue
            if name:
                seen.add(name.group(1))
            bodies.append(_translate_function(chunk))
    text = "\n".join(bodies)
    assert not re.search(r"\bbase\b", text), "the C# translation cannot use the identifier 'base'"
    return text, defines


_HELPERS = r"""
    public class Dim3 { public int x; }
    public static Dim3 blockIdx = new Dim3();
    public static Dim3 threadIdx = new Dim3();
    public static Dim3 blockDim = new Dim3();
    public static byte* raw_shared;
    static double __dmul_rn(double a, double b) { return a * b; }
    static double __dadd_rn(double a, double b) { return a + b; }
    static double __dsub_rn(double a, double b) { return a - b; }
    static double __ddiv_rn(double a, double b) { return a / b; }
    static bool isfinite(double x) { return !double.IsNaN(x) && !double.IsInfinity(x); }
    static double sqrt(double x) { return Math.Sqrt(x); }
    static double fabs(double x) { return Math.Abs(x); }
    static double floor(double x) { return Math.Floor(x); }
    static double trunc(double x) { return Math.Truncate(x); }
    static double nan(string s) { return double.NaN; }
    static void __syncthreads() { }
    static T[] Read<T>(string path, int count) where T : struct {
        byte[] bytes = File.ReadAllBytes(path);
        T[] values = new T[count];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }
    static void Write<T>(string path, T[] values) where T : struct {
        int size = System.Runtime.InteropServices.Marshal.SizeOf(typeof(T));
        byte[] bytes = new byte[values.Length * size];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(path, bytes);
    }
    public static void RunPrepare(string dir, int height, int width, int n, int half, int pixels) {
        double[] reference = Read<double>(dir + "/p_reference.bin", height * width);
        int[] cx = Read<int>(dir + "/p_cx.bin", n);
        int[] cy = Read<int>(dir + "/p_cy.bin", n);
        byte[] edges = Read<byte>(dir + "/p_edges.bin", n);
        double[] zm = new double[n * pixels];
        double[] gx = new double[n * pixels];
        double[] gy = new double[n * pixels];
        double[] norm = new double[n];
        double[] hinv = new double[n * 144];
        byte[] status = new byte[n];
        for (int i = 0; i < n; ++i) status[i] = STATUS_REFERENCE_SINGULAR;
        fixed (double* pr = reference, pzm = zm, pgx = gx, pgy = gy, pn = norm, ph = hinv)
        fixed (int* pcx = cx, pcy = cy)
        fixed (byte* pe = edges, ps = status) {
            blockDim.x = 1; threadIdx.x = 0;
            for (int b = 0; b < n; ++b) {
                blockIdx.x = b;
                icgn_prepare_reference_quadratic(pr, height, width, n, pcx, pcy, pe, half, pixels,
                                                 pzm, pgx, pgy, pn, ph, ps);
            }
        }
        Write(dir + "/o_gx.bin", gx); Write(dir + "/o_gy.bin", gy); Write(dir + "/o_zm.bin", zm);
        Write(dir + "/o_hinv.bin", hinv); Write(dir + "/o_status.bin", status);
    }
    public static void RunRefine(string dir, int height, int width, int pixels, int half, int n, int m,
                                 int maxIter, double tol, double reject) {
        float[] current = Read<float>(dir + "/r_current.bin", height * width);
        double[] coeffs = Read<double>(dir + "/r_coeffs.bin", height * width);
        double[] zm = Read<double>(dir + "/r_zm.bin", n * pixels);
        double[] gx = Read<double>(dir + "/r_gx.bin", n * pixels);
        double[] gy = Read<double>(dir + "/r_gy.bin", n * pixels);
        double[] norm = Read<double>(dir + "/r_norm.bin", n);
        double[] hinv = Read<double>(dir + "/r_hinv.bin", n * 144);
        byte[] rstatus = Read<byte>(dir + "/r_rstatus.bin", n);
        int[] rows = Read<int>(dir + "/r_rows.bin", m);
        double[] ox = Read<double>(dir + "/r_ox.bin", m);
        double[] oy = Read<double>(dir + "/r_oy.bin", m);
        double[] p0 = Read<double>(dir + "/r_p0.bin", m * 12);
        byte[] seed = Read<byte>(dir + "/r_seed.bin", m);
        double[] pout = new double[m * 12];
        double[] zncc = new double[m];
        int[] iters = new int[m];
        byte[] status = new byte[m];
        byte[] conv = new byte[m];
        byte[] shared = new byte[pixels * 8 + 12 * 8 + 4 + 64];
        double[] workspace = new double[pixels];
        fixed (float* pc = current)
        fixed (double* pco = coeffs, pzm = zm, pgx = gx, pgy = gy, pn = norm, ph = hinv,
               pox = ox, poy = oy, pp0 = p0, pp = pout, pz = zncc, pw = workspace)
        fixed (byte* prs = rstatus, pse = seed, pst = status, pcv = conv, psh = shared)
        fixed (int* prw = rows, pit = iters) {
            raw_shared = psh;
            blockDim.x = 1; threadIdx.x = 0;
            for (int item = 0; item < m; ++item) {
                REFINE_CALL
            }
        }
        Write(dir + "/o_p.bin", pout); Write(dir + "/o_zncc.bin", zncc); Write(dir + "/o_iters.bin", iters);
        Write(dir + "/o_rstatus.bin", status);
    }
"""
_SHARED_CALL = ("blockIdx.x = item; icgn_refine_quadratic(pc, pco, height, width, pixels, half, pzm, pgx, pgy, "
                "pn, ph, prs, prw, pox, poy, pp0, pse, maxIter, tol, reject, pp, pz, pit, pst, pcv);")
_GLOBAL_CALL = ("blockIdx.x = 0; icgn_refine_quadratic(pc, pco, height, width, pixels, half, pzm, pgx, pgy, "
                "pn, ph, prs, prw, pox, poy, pp0, pse, maxIter, tol, reject, pp, pz, pit, pst, pcv, pw, item);")


def _run_powershell(script_path):
    return subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                           "-File", str(script_path)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=600)


@pytest.fixture(scope="module")
def csharp_available(tmp_path_factory):
    folder = tmp_path_factory.mktemp("csharp_probe")
    script = folder / "probe.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "$cp = New-Object System.CodeDom.Compiler.CompilerParameters\n"
        "$cp.CompilerOptions = '/unsafe'\n"
        "Add-Type -TypeDefinition 'public static unsafe class ShinariProbe { public static int One() "
        "{ int* p = stackalloc int[1]; p[0] = 1; return p[0]; } }' -CompilerParameters $cp\n"
        "[ShinariProbe]::One()\n", encoding="utf-8")
    run = _run_powershell(script)
    if run.returncode != 0 or run.stdout.strip() != "1":
        pytest.skip("the .NET C# compiler of Windows PowerShell is unavailable: " + run.stderr[-300:])


def _curved_pair(size=64, seed=11):
    rng = np.random.default_rng(seed)
    image = gaussian_filter(rng.normal(size=(size, size)), 1.4)
    image = (image - image.min()) / np.ptp(image) * 200 + 20
    c = size / 2.0
    a_u = (0.41, 0.011, -0.005, 0.0013, -0.0007, 0.0010)
    a_v = (-0.27, 0.004, 0.013, -0.0009, 0.0012, -0.0006)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    x, y = xx.copy(), yy.copy()
    for _ in range(60):
        dx, dy = x - c, y - c
        u = a_u[0] + a_u[1] * dx + a_u[2] * dy + .5 * a_u[3] * dx * dx + a_u[4] * dx * dy + .5 * a_u[5] * dy * dy
        v = a_v[0] + a_v[1] * dx + a_v[2] * dy + .5 * a_v[3] * dx * dx + a_v[4] * dx * dy + .5 * a_v[5] * dy * dy
        x, y = xx - u, yy - v
    current = map_coordinates(spline_filter(image, order=5, mode="mirror"), (y, x),
                              order=5, mode="mirror", prefilter=False).astype(np.float32)
    return image, current


@pytest.mark.parametrize("interpolation,storage,subset", [("bspline5", "shared", 13), ("bspline3", "global", 11)])
def test_quadratic_kernel_text_reproduces_the_reference(csharp_available, tmp_path, interpolation, storage, subset):
    body, defines = _translate([backend._reference_kernel_source_quadratic(),
                                backend._refine_kernel_source_quadratic(1, interpolation, storage)])
    constants = "\n".join(f"    const int {k} = {v};" for k, v in defines.items())
    helpers = _HELPERS.replace("REFINE_CALL", _GLOBAL_CALL if storage == "global" else _SHARED_CALL)
    (tmp_path / "kernels.cs").write_text("using System;\nusing System.IO;\n"
                                         "public static unsafe class QuadraticKernelText {\n"
                                         + constants + "\n" + helpers + "\n" + body + "\n}\n", encoding="utf-8")
    image, current = _curved_pair()
    size, half, pixels = image.shape[0], subset // 2, subset * subset
    flat = image.copy()
    flat[20:44, 20:44] = 100.0            # singular templates
    pts = np.array([(x, y) for y in range(2, size - 2, 5) for x in range(2, size - 2, 5)], dtype=np.int64)
    n = len(pts)
    edges = ir.reference_edges(pts[:, 0], pts[:, 1], subset, size, size)
    for name, array in (("p_reference", flat.astype(np.float64)), ("p_cx", pts[:, 0].astype(np.int32)),
                        ("p_cy", pts[:, 1].astype(np.int32)), ("p_edges", edges.astype(np.uint8))):
        (tmp_path / f"{name}.bin").write_bytes(np.ascontiguousarray(array).tobytes())
    pre = ir.prepare_reference(flat, pts[:, 0], pts[:, 1], subset, shape="quadratic")
    usable = pre.usable
    assert usable.sum() > 10 and (pre.status == ir.STATUS_REFERENCE_SINGULAR).any()
    prepared = ir.prepare_current(current, interpolation, backend="emulation")
    rng = np.random.default_rng(3)
    p0 = np.zeros((n, 12))
    p0[:, [1, 2, 4, 5]] = rng.normal(0, 2e-3, (n, 4))
    p0[:, 6:12] = rng.normal(0, 3e-4, (n, 6))
    ids = np.flatnonzero(usable)
    p0[ids[1], 0] = np.nan                # invalid start on a usable template
    seed = np.ones(n, dtype=np.uint8)
    seed[ids[2]] = 0
    # A start next to the flat area can collapse the warp (1 + du/dx near 0)
    # at the iteration limit; its ZNCC then depends on the summation order at
    # the 1e-11 level. The 0.9 gate rejects such warps (LOW_ZNCC).
    settings = ir.ICGNSettings(interpolation=interpolation, shape="quadratic", max_iter=25,
                               conv_tol=1e-3, reject_zncc=0.9)
    rows = np.arange(n, dtype=np.int32)
    ox, oy = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    expected = ir.refine_batch(prepared, current.shape, settings, pre, rows, ox, oy, p0, seed,
                               backend="emulation")
    order = list(ir.QUADRATIC_SOLVER_ORDER)
    inputs = {"r_current": current, "r_coeffs": prepared,
              "r_zm": np.where(usable[:, None], pre.f_zm, 0.0),
              "r_gx": np.where(usable[:, None], pre.gx, 0.0),
              "r_gy": np.where(usable[:, None], pre.gy, 0.0), "r_norm": pre.f_norm,
              "r_hinv": np.where(usable[:, None, None], pre.hinv, 0.0).reshape(n, 144),
              "r_rstatus": pre.status.astype(np.uint8), "r_rows": rows, "r_ox": ox, "r_oy": oy,
              "r_p0": p0[:, order], "r_seed": seed}
    for name, array in inputs.items():
        (tmp_path / f"{name}.bin").write_bytes(np.ascontiguousarray(array).tobytes())
    script = tmp_path / "run.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "$cp = New-Object System.CodeDom.Compiler.CompilerParameters\n"
        "$cp.CompilerOptions = '/unsafe /optimize'\n"
        f"$code = [IO.File]::ReadAllText('{tmp_path / 'kernels.cs'}')\n"
        "Add-Type -TypeDefinition $code -CompilerParameters $cp\n"
        f"[QuadraticKernelText]::RunPrepare('{tmp_path}', {size}, {size}, {n}, {half}, {pixels})\n"
        f"[QuadraticKernelText]::RunRefine('{tmp_path}', {size}, {size}, {pixels}, {half}, {n}, {n}, "
        f"{settings.max_iter}, {settings.conv_tol!r}, {settings.reject_zncc!r})\n", encoding="utf-8")
    run = _run_powershell(script)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    read = lambda name, dtype: np.fromfile(tmp_path / f"o_{name}.bin", dtype=dtype)
    # icgn_prepare_reference_quadratic
    np.testing.assert_array_equal(read("status", np.uint8), pre.status)
    np.testing.assert_array_equal(read("gx", np.float64).reshape(n, pixels)[usable], pre.gx[usable])
    np.testing.assert_array_equal(read("gy", np.float64).reshape(n, pixels)[usable], pre.gy[usable])
    np.testing.assert_allclose(read("zm", np.float64).reshape(n, pixels)[usable], pre.f_zm[usable],
                               rtol=0, atol=1e-11)
    hinv = read("hinv", np.float64).reshape(n, 12, 12)[usable]
    scale = np.max(np.abs(pre.hinv[usable]), axis=(1, 2))[:, None, None]
    assert np.max(np.abs(hinv - pre.hinv[usable]) / scale) < 1e-9
    # icgn_refine_quadratic, followed by the fold test that
    # FixedReferenceICGNSession.refine_batch applies after the kernel (worker 0.14.5).
    status = read("rstatus", np.uint8)
    ir.mark_folded(status, read("p", np.float64).reshape(n, 12)[:, order], half)
    np.testing.assert_array_equal(status, expected.status)
    np.testing.assert_array_equal(read("iters", np.int32), expected.iterations)
    names = {ir.STATUS_NAMES[int(code)] for code in expected.status}
    assert {"ACCEPTED_CONVERGED", "SEED_INVALID", "REFERENCE_SINGULAR", "LOW_ZNCC"} <= names
    p = read("p", np.float64).reshape(n, 12)[:, order]
    accepted = ir.accepted_mask(expected.status)
    assert accepted.sum() > 10
    for column, origin in ((0, ox), (3, oy)):
        a = (origin[accepted] + p[accepted, column]).astype(np.float32)
        b = (origin[accepted] + expected.p[accepted, column]).astype(np.float32)
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
    np.testing.assert_allclose(p[accepted][:, [1, 2, 4, 5]], expected.p[accepted][:, [1, 2, 4, 5]],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(p[accepted, 6:12], expected.p[accepted, 6:12], rtol=0, atol=1e-12 / half)
    np.testing.assert_allclose(read("zncc", np.float64)[accepted], expected.zncc[accepted], rtol=0, atol=1e-12)
