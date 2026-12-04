"""B-spline-only worker contracts; no CUDA execution is required."""
from contextlib import nullcontext
from dataclasses import fields
import hashlib
import inspect
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import gpu_execution as ge
from src.core.dic_engine import DICParameters
from src.gpu import provider, sampling_probe, worker_client
from src.gpu_worker.shinari_gpu_zncc import icgn_backend as ib
from src.gpu_worker.shinari_gpu_zncc import icgn_reference as ir
from src.gpu_worker.shinari_gpu_zncc import remap_emulation as em
from src.gpu_worker.shinari_gpu_zncc import worker


KERNEL_HASHES = {
    "prefilter": "303a82bc2ae9a4376b3b183c705810d91d95c368c82c85e7b19eb712b27fbd15",
    "sampler_bspline3": "267c1c22dfd98af68b39306e36173cd381c92e06d2d2285ded51ce0b604c649d",
    "sampler_bspline5": "ced626fc110bf06cda21de515bf13ece063d50a9aae85c4eadfe0a3c57dc065f",
    "reference": "6d7ae3a35770a89374514e6c532e9c4646aea0d0c93f4d55c9faeb346b5eebef",
    "refine_bspline3_64": "71fd592e6e49ed98152015595d402ae59d2930a557d93ac45f4b7fb8d503dea8",
    "refine_bspline3_128": "5bc327043d60abf982410bddab43439b6f0e3b6aded100c9511b497e1494d746",
    "refine_bspline3_256": "4fb734ca1a42e2ac9f897c6650cd83e055d7246ee003c04c475abb83b6db0139",
    "refine_bspline3_512": "a949ddb7d05812ca4b12ff3775c6d9b43445528fc06030660a11d3e8bbf6ce41",
    "refine_bspline5_128": "fd7e1ce3750f603331c33688183817635173e3208de0541e3ce619fd371511ae",
}


def test_bspline_kernel_sources_are_unchanged():
    sources = {
        "prefilter": ib._PREFILTER_SOURCE,
        "sampler_bspline3": ib._SAMPLERS["bspline3"],
        "sampler_bspline5": ib._SAMPLERS["bspline5"],
        "reference": ib._reference_kernel_source(),
    }
    for threads in (64, 128, 256, 512):
        sources[f"refine_bspline3_{threads}"] = ib._refine_kernel_source(threads, "bspline3")
    sources["refine_bspline5_128"] = ib._refine_kernel_source(128, "bspline5")
    assert {key: hashlib.sha256(value.encode("utf-8")).hexdigest()
            for key, value in sources.items()} == KERNEL_HASHES


def test_no_opencv_reproduction_is_left_in_the_worker():
    assert set(ib._SAMPLERS) == {"bspline3", "bspline5"}
    for name in ("_bicubic_table_source", "_BICUBIC_VARIANT_CODES"):
        assert not hasattr(ib, name)
    for name in ("opencv_remap_points", "opencv_remap_tables", "INTER_BITS", "INTER_TAB_SIZE",
                 "_remap_bicubic_block", "_remap_bilinear_block", "_fma32"):
        assert not hasattr(em, name)
    assert em._CHUNK == 262144
    assert not hasattr(ir, "BICUBIC_VARIANTS")
    assert "bicubic_variant" not in {item.name for item in fields(ir.ICGNSettings)}
    for fn in (ib.FixedReferenceICGNSession.__init__, ib._refine_kernel_source, ir.sample_points):
        assert "bicubic_variant" not in inspect.signature(fn).parameters
    for module in (ib, ir, em):
        source = Path(module.__file__).read_text(encoding="utf-8-sig").lower()
        for word in ("bicubic", "bilinear", "cv2", "opencv_remap", "inter_cubic", "inter_linear"):
            assert word not in source


@pytest.mark.parametrize("threads", (128, 256))
def test_session_host_code_compiles_exactly_three_known_kernels(monkeypatch, threads):
    compiled = []

    class Kernel:
        def __init__(self, source, name, **kwargs):
            compiled.append((name, hashlib.sha256(source.encode("utf-8")).hexdigest()))

        def compile(self):
            pass

        def __call__(self, *args):
            pass

    class Device:
        attributes = {"MaxSharedMemoryPerBlockOptin": 10**9}

        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class Pool:
        def malloc(self, *args):
            pass

        def free_all_blocks(self):
            pass

    fake = SimpleNamespace(
        asarray=np.asarray, asnumpy=np.asarray, empty=np.empty, zeros=np.zeros,
        full=np.full, float32=np.float32, float64=np.float64, uint8=np.uint8,
        RawKernel=Kernel, cuda=SimpleNamespace(
            Device=Device, MemoryPool=Pool, using_allocator=lambda *args: nullcontext(),
            get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None)),
    )
    # The real API exposes MemoryPool at top level.
    fake.MemoryPool = Pool
    monkeypatch.setattr(ib, "_require_cupy", lambda: fake)
    session = ib.FixedReferenceICGNSession(
        np.zeros((64, 80), dtype=np.float32), np.array([30, 45]), np.array([30, 35]),
        21, ir.ICGNSettings("bspline3"), threads_per_block=threads,
    )
    try:
        assert compiled == [
            ("icgn_prepare_reference", KERNEL_HASHES["reference"]),
            ("bspline3_filter_lines", KERNEL_HASHES["prefilter"]),
            ("icgn_refine", KERNEL_HASHES[f"refine_bspline3_{threads}"]),
        ]
        assert session.d_coeffs.shape == (64, 80) and session.d_coeffs.dtype == np.float64
        assert session.d_current.shape == (64, 80) and session.d_current.dtype == np.float32
        assert session.shared_bytes == 21 * 21 * 8 + 7 * threads * 8 + threads * 4
        assert not hasattr(session, "bicubic_variant")
    finally:
        session.close()


def test_session_rejects_removed_interpolations_before_cuda(monkeypatch):
    def forbidden():
        pytest.fail("CUDA must not be requested")
    monkeypatch.setattr(ib, "_require_cupy", forbidden)
    for interpolation in ("bicubic", "bilinear"):
        with pytest.raises(ValueError):
            ir.ICGNSettings(interpolation)
    with pytest.raises(TypeError):
        ib.FixedReferenceICGNSession(np.zeros((64, 80), np.float32), np.array([30]),
                                    np.array([30]), 21, ir.ICGNSettings(), bicubic_variant="fma")


def test_worker_and_client_reject_the_removed_fields():
    config = dict(interpolation="bspline5", max_iter=20, conv_tol=0.01, reject_zncc=0.5,
                  seed_retry=True, seed_retry_max_dev=2.0, grid_rows=1, grid_cols=2,
                  candidate_switch=False, candidate_trigger_delta=0.02,
                  candidate_min_zncc=0.99, candidate_min_gain=0.005,
                  candidate_limit=3, candidate_exclusion_radius=3, shape="affine")
    assert worker._parse_subpixel_request(dict(subpixel_method="icgn", icgn=config), 2)[0] == "icgn"
    assert worker_client._subpixel_configuration("icgn", config, 2)[0] == "icgn"
    for bad in ({**config, "bicubic_variant": "fma"},
                {**config, "interpolation": "bicubic"}, {**config, "interpolation": "bilinear"}):
        with pytest.raises(worker._ProtocolViolation):
            worker._parse_subpixel_request(dict(subpixel_method="icgn", icgn=bad), 2)
        with pytest.raises(ValueError):
            worker_client._subpixel_configuration("icgn", bad, 2)


def test_sampling_truth_has_only_b_spline_fields():
    truth = sampling_probe.probe_sampling_truth()
    assert tuple(item.name for item in fields(sampling_probe.SamplingTruth)) == (
        "bspline3", "bspline5", "scipy_version", "details")
    assert truth.bspline3 is True and truth.bspline5 is True
    assert all("bilinear" not in name and "bicubic" not in name for name in truth.details)
    assert not truth.supports("bicubic") and not truth.supports("bilinear")
    assert "cv2" not in Path(sampling_probe.__file__).read_text(encoding="utf-8-sig")


def test_provider_init_dict_has_no_bicubic_variant():
    settings = provider._icgn_worker_settings(
        DICParameters(subpixel_method="icgn", icgn_interp="bspline5"),
        np.array([[30., 30.], [45., 30.]]))
    assert set(settings) == {"interpolation", "max_iter", "conv_tol", "reject_zncc", "seed_retry",
                             "seed_retry_max_dev", "grid_rows", "grid_cols",
                             "candidate_switch", "candidate_trigger_delta", "candidate_min_zncc",
                             "candidate_min_gain", "candidate_limit", "candidate_exclusion_radius",
                             "shape"}


def test_qualification_scripts_offer_only_b_splines():
    root = Path(__file__).resolve().parents[1]
    for relative in ("scripts/gpu_selfcheck.py", "scripts/gpu_qualification/soak_cuda.py",
                     "scripts/gpu_qualification/benchmark_shinari_2d_product.py"):
        command = [sys.executable, "-B", str(root / relative)]
        for interpolation in ("bicubic", "bilinear"):
            result = subprocess.run(command + ["--icgn-interp", interpolation], cwd=root,
                                    capture_output=True, text=True, encoding="utf-8", timeout=60)
            assert result.returncode == 2
        result = subprocess.run(command + ["--help"], cwd=root, capture_output=True,
                                text=True, encoding="utf-8", timeout=60)
        assert result.returncode == 0
        assert "bicubic" not in result.stdout.lower() and "bilinear" not in result.stdout.lower()


def test_gpu_plan_rejects_a_mutated_legacy_name(monkeypatch):
    monkeypatch.setattr(ge, "_runtime_candidates", lambda project_root: [Path(sys.executable)])
    params = DICParameters(method="TplMatch", subset_size=21, step_size=10, search_range=12,
                           subpixel_method="icgn")
    params.icgn_interp = "bicubic"
    plan = ge.plan_gpu_execution(params, np.zeros((64, 80), np.uint8), None, 3, mode="auto")
    assert plan.backend == "cpu" and plan.reason_key == "setting_icgn_interp"
    assert "bicubic" in plan.reason


# Reject retired engine samplers without changing B-spline calculation.
REMOVED = ("icgn_interp='{icgn_interp}' は廃止されました。"
           "'bspline5' または 'bspline3' を指定してください。")
INVALID = "icgn_interp='{icgn_interp}' は無効です。有効値: {valid_interp}"


@pytest.fixture
def engine_japanese(monkeypatch):
    from src import i18n
    monkeypatch.setattr(i18n, "_LANG", "ja")


def _engine_texture():
    import cv2
    return cv2.GaussianBlur(
        np.random.default_rng(7).normal(120, 40, (96, 96)), (0, 0), 1.5,
    )


def _engine_precomp(image):
    from src.core.dic_engine import OpenCVBackend
    precomp = OpenCVBackend._icgn_precompute_at(image, 48, 48, 21)
    assert precomp[-1] is False
    return precomp


@pytest.mark.parametrize("name", ["bicubic", "bilinear"])
def test_engine_rejects_removed_interpolation_names(name, engine_japanese):
    for kwargs in ({}, {"subpixel_method": "parabola"}):
        with pytest.raises(ValueError) as caught:
            DICParameters(icgn_interp=name, **kwargs)
        assert str(caught.value) == REMOVED.format(icgn_interp=name)


def test_engine_keeps_the_generic_message_for_unknown_names(engine_japanese):
    with pytest.raises(ValueError) as caught:
        DICParameters(icgn_interp="nearest")
    assert str(caught.value) == INVALID.format(
        icgn_interp="nearest", valid_interp=("bspline3", "bspline5"),
    )


def test_removed_message_has_an_english_entry():
    from src.i18n_catalog import EN
    assert EN[REMOVED] == "icgn_interp='{icgn_interp}' has been removed. Use 'bspline5' or 'bspline3'."


def test_engine_names_and_default():
    from src.core.dic_engine import ICGN_INTERP_NAMES, LEGACY_ICGN_INTERP_NAMES
    assert ICGN_INTERP_NAMES == ("bspline3", "bspline5")
    assert LEGACY_ICGN_INTERP_NAMES == ("bicubic", "bilinear")
    assert DICParameters().icgn_interp == "bspline5"
    assert DICParameters(icgn_interp="bspline3").icgn_interp == "bspline3"


@pytest.mark.parametrize("name", ["bicubic", "bilinear", None])
def test_saved_settings_with_removed_names_still_load(name):
    from src.gui.batch_panel import dic_parameters_from_preset
    values = {"method": "TplMatch", "subset_size": 21, "step_size": 10,
              "search_range": 15, "subpixel_method": "icgn"}
    if name is not None:
        values["icgn_interp"] = name
    assert dic_parameters_from_preset(values).icgn_interp == "bspline5"


@pytest.mark.parametrize("name", ["bicubic", "bilinear", "nearest", "", None, 3])
def test_static_helpers_reject_everything_but_the_two_b_splines(name, engine_japanese):
    from src.core.dic_engine import OpenCVBackend, icgn_bspline_order
    image = _engine_texture()
    precomp = _engine_precomp(image)
    expected = (REMOVED if name in ("bicubic", "bilinear") else INVALID).format(
        icgn_interp=name, valid_interp=("bspline3", "bspline5"),
    )
    for call in (
        lambda: OpenCVBackend._icgn_prepare_frame(image, name),
        lambda: OpenCVBackend._icgn_refine(
            precomp, image.astype(np.float32), 48.0, 48.0, (0.0,) * 6, interp=name,
        ),
    ):
        with pytest.raises(ValueError) as caught:
            call()
        assert str(caught.value) == expected
    assert icgn_bspline_order("bspline3") == 3
    assert icgn_bspline_order("bspline5") == 5


def test_mutated_parameters_fail_at_analysis_time_with_the_same_message(engine_japanese):
    from src.core.dic_engine import DICEngine
    params = DICParameters(method="TplMatch", subset_size=21, step_size=10,
                           search_range=5, n_workers=1, subpixel_method="icgn")
    params.icgn_interp = "bicubic"
    image = _engine_texture()
    engine = DICEngine(params)
    try:
        engine.set_reference_image(image)
        with pytest.raises(ValueError) as caught:
            engine.process_frame(image)
        assert str(caught.value) == REMOVED.format(icgn_interp="bicubic")
    finally:
        engine.close()


def test_prepare_frame_returns_float64_coefficients_for_both_orders():
    from scipy.ndimage import spline_filter
    from src.core.dic_engine import OpenCVBackend
    image = _engine_texture()
    for interp, order in (("bspline3", 3), ("bspline5", 5)):
        result = OpenCVBackend._icgn_prepare_frame(image, interp)
        expected = spline_filter(image.astype(np.float64), order=order, mode="mirror")
        assert result.dtype == np.float64
        assert result.shape == image.shape
        assert result.tobytes() == expected.tobytes()


def test_refine_default_interpolation_is_bspline5():
    import cv2
    from src.core.dic_engine import OpenCVBackend
    image = _engine_texture()
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 0.4], [0, 1, -0.3]]),
                             (96, 96), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    prepared = OpenCVBackend._icgn_prepare_frame(shifted, "bspline5")
    args = (_engine_precomp(image), prepared, 48.0, 48.0, (0.0,) * 6)
    implicit = OpenCVBackend._icgn_refine(*args)
    explicit = OpenCVBackend._icgn_refine(*args, interp="bspline5")
    assert implicit == explicit
    assert implicit[-1] is True


@pytest.mark.parametrize("subset", [183, 185, 201])
@pytest.mark.parametrize("interp", ["bspline3", "bspline5"])
def test_large_subsets_run_with_both_b_splines(subset, interp):
    import cv2
    from src.core.dic_engine import DICEngine
    image = cv2.GaussianBlur(
        np.random.default_rng(7).normal(120, 40, (420, 420)), (0, 0), 1.5,
    )
    image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    engine = DICEngine(DICParameters(
        method="TplMatch", subset_size=subset, step_size=50, search_range=3,
        n_workers=1, subpixel_method="icgn", icgn_interp=interp,
    ))
    try:
        engine.set_reference_image(image)
        result = engine.process_frame(np.roll(image, 1, axis=1))
        assert result.u.size == 25
        assert np.isfinite(result.displacements).all()
        assert np.mean(result.u) == pytest.approx(1.0, abs=0.001)
    finally:
        engine.close()


def test_main_window_does_not_import_the_retired_mode():
    root = Path(__file__).resolve().parents[1]
    assert "SUBPIXEL_ICGN_BICUBIC" not in (root / "src/gui/app_window.py").read_text(encoding="utf-8-sig")


def test_only_listed_source_lines_name_the_removed_interpolations():
    import re
    root = Path(__file__).resolve().parents[1]
    expected = {
        "src/core/dic_engine.py": 3,
        "src/core/static_layer.py": 1,
        "src/gui/app_window.py": 7,
        "src/gui/overlay_render.py": 5,
        "src/i18n_catalog.py": 1,
        # The French catalog translates the same legacy-result notice (1.17.0).
        "src/i18n_catalog_fr.py": 1,
        # The GPU template warp's docstring names the order of OpenCV's float
        # sum in remapBicubic, which its Keys sum follows (1.25.0).
        "src/gpu_worker/shinari_gpu_zncc/progressive_warp.py": 1,
    }
    found = {}
    for path in (root / "src").rglob("*.py"):
        count = sum(bool(re.search("bicubic|bilinear", line, re.IGNORECASE))
                    for line in path.read_text(encoding="utf-8-sig").splitlines())
        if count:
            found[path.relative_to(root).as_posix()] = count
    assert found == expected
    # No retired sampler names remain in public scripts. Enumerate only files
    # actually present, so the public exporter may omit development scripts.
    for path in (root / "scripts").rglob("*.py"):
        assert not re.search("bicubic|bilinear", path.read_text(encoding="utf-8-sig"), re.IGNORECASE), str(path)
