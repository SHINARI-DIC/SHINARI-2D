"""Fixed-reference IC-GN checks of the search pipeline and fractional initial warp."""
import cv2
import numpy as np
from scipy import ndimage
from src.core import dic_engine as module

FIELDS = ("displacements", "correlation", "exx", "eyy", "exy", "grid_x", "grid_y")
CENTRE = (48.215255765059304, 47.87654321)
INITIAL = (-.2181503196640512, .0625, -.03125, -.234567891, .015625, -.0625)


def collect_fixed_case(interpolation):
    assert interpolation in ("bspline3", "bspline5")
    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        return _collect_fixed_case(interpolation)
    finally:
        cv2.setNumThreads(previous_threads)


def _collect_fixed_case(interpolation):
    arrays = {}

    def save(key, value):
        arrays[key] = np.array(value, copy=True, order="C")

    rng = np.random.default_rng(53)
    reference = cv2.GaussianBlur(rng.normal(120., 30., (96, 96)).astype(np.float32), (0, 0), 1.1)
    currents = [cv2.warpAffine(reference, np.float64([[1., 0., u], [0., 1., v]]),
                              (96, 96), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
                for u, v in ((.25, -.125), (.5, -.25))]
    save("input/reference", reference)
    for index, current in enumerate(currents):
        save(f"input/current{index}", current)
    # A small real fixed-reference pipeline, without patching the matcher.
    params = module.DICParameters(subset_size=21, step_size=16, search_range=6,
        subpixel_method="icgn", icgn_interp=interpolation, icgn_max_iter=20,
        icgn_conv_tol=1.0e-2, icgn_fallback="nan", n_workers=1,
        global_motion_comp=False, update_reference=False, adaptive_reference=False,
        extra={"intensity_mode": "native"})
    assert not params.update_reference and not params.adaptive_reference
    engine = module.DICEngine(params)
    try:
        engine.set_reference_image(reference, (28, 28, 40, 40))
        for index, current in enumerate(currents):
            result = engine.process_frame(current)
            for name in FIELDS:
                save(f"{interpolation}/frame{index}/{name}", getattr(result, name))
            assert np.asarray(result.displacements).size > 0
            assert np.isfinite(result.displacements).any(), "Reject vacuous all-NaN case"
    finally:
        engine.close()
    # Separate fixed-reference numerical layer with a fractional initial warp.
    # Real inverse/composition/iteration are retained; only sampling is observed.
    precomp = module.OpenCVBackend._icgn_precompute_at(reference, 48, 48, 21)
    prepared = module.OpenCVBackend._icgn_prepare_frame(currents[0], interpolation)
    sources = (*precomp[:5], prepared)
    before = [(x.dtype.str, x.shape, x.tobytes()) for x in sources]
    assert np.any((CENTRE[0] + precomp[0] + INITIAL[0]) !=
                  (CENTRE[0] + (precomp[0] + INITIAL[0])))
    real_map, calls = ndimage.map_coordinates, []

    def observed(image, coordinates, *positional, **kwargs):
        index = len(calls)
        save(f"{interpolation}/refine/sample{index}/coordinates", np.asarray(coordinates))
        result = real_map(image, coordinates, *positional, **kwargs)
        save(f"{interpolation}/refine/sample{index}/values", result)
        calls.append(index)
        return result

    ndimage.map_coordinates = observed
    try:
        result = module.OpenCVBackend._icgn_refine(
            precomp, prepared, *CENTRE, INITIAL, max_iter=2, conv_tol=0., interp=interpolation)
    finally:
        ndimage.map_coordinates = real_map
    assert len(calls) == 3 and result[-1], "Input viability must be established before adoption"
    assert before == [(x.dtype.str, x.shape, x.tobytes()) for x in sources]
    save(f"{interpolation}/refine/returned", np.asarray(result[:-1], dtype=np.float64))
    # ok means a finite, sampleable warp; it does not certify convergence.
    save(f"{interpolation}/refine/ok", np.asarray(result[-1], dtype=np.bool_))

    return arrays
