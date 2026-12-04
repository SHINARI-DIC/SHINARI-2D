"""GPU check Q01-Q06 (scripts/gpu_qualification/qualify_progressive_carryover.py).

CPU only, except the last test (SHINARI_TEST_CUDA=1): the fixed cases and
scene, the comparison partner's runs (the product's CPU route with the GPU's
Keys templates in float64), the paths each case's inputs exercise on that
partner, and the checks the recorder recomputes from a report.
"""
from __future__ import annotations

import copy
import json
import math
import os

import numpy as np
import pytest

from scripts.gpu_qualification import qualify_progressive_carryover as qpc
from scripts.gpu_qualification.keys_template_warp import KeysTemplateWarp
from src.core import dic_engine, gpu_execution as ge, progressive_dic
from tests.test_gpu_qualification_record import (
    _load_recorder, progressive_carryover_payload, progressive_carryover_record,
)

SOURCE = {"product_integration_hash": "a" * 64, "worker_identity": {"source_hash": "b" * 64},
          "product_environment": {"python": "3.14.0"}}
RUNTIME = {"device_index": 0}
TOKEN = "f" * 32


@pytest.fixture(scope="module")
def scenes():
    """The two scenes (built once): affine and quadratic."""
    return {"affine": qpc.build_scene(qpc.case_spec("Q04")),
            "quadratic": qpc.build_scene(qpc.case_spec("Q06"))}


def _scene(scenes, case_id):
    return scenes[qpc.case_spec(case_id)["icgn_shape"]]


# --- Fixed cases -------------------------------------------------------------

def test_cases_are_the_combination_keys_with_fixed_json_conditions():
    recorder = _load_recorder()
    assert qpc.CASE_IDS == ge._QUALIFICATION_PROGRESSIVE_CARRYOVER_CASES
    for case_id in qpc.CASE_IDS:
        spec = qpc.case_spec(case_id)
        assert spec["capability"] == ge._QUALIFICATION_CASE_CAPABILITY[case_id]
        assert recorder._identity_matches(json.loads(json.dumps(spec)), spec), case_id
        subpixel, interpolation, shape = qpc.solver(case_id)
        assert (spec["subpixel"], spec["icgn_interp"], spec["icgn_shape"]) == (
            subpixel, interpolation, shape)
        assert spec["variants"] == (["standard", "reject-parabola", "reject-nan"]
                                    if subpixel == "icgn" else ["standard"])
        assert spec["variant_frames"] == {name: qpc.variant_frames(name) for name in spec["variants"]}
        assert ("quadratic_step" in spec["scene"]) is (shape == "quadratic")
        assert spec["cpu_template_warp"] == qpc.PARTNER_TEMPLATE_WARP
        assert (spec["subset"], spec["search"]) == (17, 10)
        assert spec["progressive"]["refine_search_radii"] == [4, 8, 10]
    assert [qpc.solver(case)[0] for case in qpc.CASE_IDS] == [
        "parabola", "gaussian", "icgn", "icgn", "icgn", "icgn"]
    with pytest.raises(ValueError):
        qpc.case_spec("P01")


def test_parameters_follow_the_case_and_variant():
    spec = qpc.case_spec("Q06")
    params = qpc.parameters(spec, "reject-parabola", "required")
    assert (params.subset_size, params.search_range, params.step_size) == (17, 10, 20)
    assert (params.subpixel_method, params.icgn_interp, params.icgn_shape) == (
        "icgn", "bspline5", "quadratic")
    assert (params.icgn_fallback, params.icgn_reject_zncc) == ("parabola", 1.0)
    assert params.fixed_reference_carryover and params.n_workers == 1
    assert params.extra["gpu_execution"]["mode"] == "required"
    sequence = progressive_dic.progressive_subset_config_from_params(params).subset_sequence(17)
    assert list(sequence) == qpc.SUBSET_SEQUENCE
    assert ge.gpu_capability_key(params) == "progressive:carryover:quadratic:icgn:bspline5"
    assert ge.gpu_capability_key(qpc.parameters(qpc.case_spec("Q02"), "standard", "cpu")) \
        == "progressive:carryover:gaussian"


# --- Scene -------------------------------------------------------------------

def test_deformation_steps_and_the_jump_frame():
    scene = qpc.case_spec("Q06")["scene"]
    jump = scene["jump_frame"]
    for k in range(1, scene["frames"] + 1):
        turn, shrink, shift, scale = qpc.deformation(scene, k)
        regular = k - (k >= jump)
        assert scale == regular
        assert turn == pytest.approx(regular * scene["step_rotation_deg"])
        assert shrink == pytest.approx(regular * scene["step_compression"])
        expected = regular * np.asarray(scene["step_shift_px"])
        if k >= jump:
            expected = expected + np.asarray(scene["jump_shift_px"])
        np.testing.assert_allclose(shift, expected)
    # The jump frame only translates: equal deformation, shift jump_shift_px more.
    before, at = qpc.deformation(scene, jump - 1), qpc.deformation(scene, jump)
    assert before[0] == at[0] and before[1] == at[1] and before[3] == at[3]
    np.testing.assert_allclose(at[2] - before[2], scene["jump_shift_px"])


@pytest.mark.parametrize("case_id", ["Q04", "Q06"])
def test_material_positions_invert_the_displacement(case_id):
    scene = qpc.case_spec(case_id)["scene"]
    yy, xx = np.indices((scene["size"], scene["size"]), dtype=np.float64)
    for k in range(1, scene["frames"] + 1):
        mx, my = qpc.material_positions(scene, k, xx, yy)
        u, v = qpc.displacement(scene, k, mx, my)
        assert np.max(np.abs(mx + u - xx)) < 1e-9 and np.max(np.abs(my + v - yy)) < 1e-9


def test_scene_is_deterministic_with_squares_at_the_normalization_offset(scenes):
    spec = qpc.case_spec("Q04")
    reference, frames = scenes["affine"]
    again = qpc.build_scene(spec)
    assert reference.dtype == np.uint8 and reference.shape == (160, 160)
    assert len(frames) == spec["scene"]["frames"] == 6
    assert np.array_equal(reference, again[0])
    assert all(np.array_equal(a, b) for a, b in zip(frames, again[1]))
    roi = tuple(spec["scene"]["roi"])
    norm = dic_engine.compute_intensity_normalization(
        reference.astype(np.float32), roi, integer_source=True, source_dtype="uint8",
        stage=dic_engine.INTENSITY_STAGE_AFTER_PREPROCESS)
    normalized = dic_engine.apply_intensity_normalization(reference.astype(np.float32), norm)
    for x, y, side in spec["scene"]["flat_squares"]:
        half = side // 2
        square = reference[y - half:y + half + 1, x - half:x + half + 1]
        assert np.all(square == norm.offset), (x, y, side)
        assert np.all(normalized[y - half:y + half + 1, x - half:x + half + 1] == 0.0)
        # The next larger stage of that point has texture.
        ring = reference[y - half - 2:y + half + 3, x - half - 2:x + half + 3]
        assert float(np.std(ring.astype(np.float64))) > 1.0
    # No other grid point lies inside a square.
    x0, y0, w, h = roi
    xs = np.arange(max(8, x0 + 8), min(160 - 8, x0 + w - 8), spec["step"])
    ys = np.arange(max(8, y0 + 8), min(160 - 8, y0 + h - 8), spec["step"])
    centres = {(int(x), int(y)) for x, y, _side in spec["scene"]["flat_squares"]}
    for gx in xs:
        for gy in ys:
            if (int(gx), int(gy)) in centres:
                continue
            for x, y, side in spec["scene"]["flat_squares"]:
                assert max(abs(gx - x), abs(gy - y)) > side // 2, (gx, gy, x, y)
    assert centres <= {(int(x), int(y)) for x in xs for y in ys}
    # Speckle elsewhere: no constant 17 px template outside the squares.
    assert float(np.std(reference[20:37, 100:117].astype(np.float64))) > 10.0
    # The quadratic scene shares the reference and differs in the frames.
    assert np.array_equal(scenes["quadratic"][0], reference)
    assert not np.array_equal(scenes["quadratic"][1][-1], frames[-1])


def test_squares_move_with_the_material(scenes):
    spec = qpc.case_spec("Q04")
    scene = spec["scene"]
    reference, frames = scenes["affine"]
    value = reference[36, 36]
    for k, frame in enumerate(frames, start=1):
        for x, y, side in scene["flat_squares"]:
            u, v = qpc.displacement(scene, k, np.float64(x), np.float64(y))
            cx, cy = int(round(x + u)), int(round(y + v))
            core = frame[cy - side // 4:cy + side // 4 + 1, cx - side // 4:cx + side // 4 + 1]
            assert np.all(core == value), (k, x, y)


# --- The comparison partner on the CPU --------------------------------------

def _counts(run):
    metrics = dict(run.points)
    metrics["partner_warped_templates"] = run.warp["templates_returned"]
    metrics["partner_plain_after_warp"] = run.warp["none_returned"]
    return metrics


@pytest.mark.parametrize("case_id", ["Q04", "Q06"])
def test_icgn_inputs_exercise_the_chain_paths_on_the_partner(scenes, case_id):
    original_warp = progressive_dic.warped_reference_template
    original_point = dic_engine._match_progressive_carryover_point
    run = qpc.run_variant(case_id, "standard", "cpu", scene=_scene(scenes, case_id))
    assert progressive_dic.warped_reference_template is original_warp
    assert dic_engine._match_progressive_carryover_point is original_point
    counts = _counts(run)
    for key in ("first_frame_chain_points", "first_stage_carryover_points",
                "nontarget_icgn_points", "partner_warped_templates", "partner_plain_after_warp"):
        assert counts[key] > 0, (key, counts)
    assert counts["kind6_points"] == counts["rejected_nan_points"] == 0
    results = run.outcome.results
    assert len(results) == len(run.states) == len(run.carry) == 6 and run.records == []
    sizes = set(np.concatenate([np.asarray(r.progressive_subset_size).ravel() for r in results]))
    assert {33, 29, 25, 21, 17} <= {int(size) for size in sizes}
    # The worker makes a size's IC-GN session when it first refines that size
    # and refines the sizes of an image largest first (its record keeps the
    # order): replayed from the kept sizes, the order shows the case's purpose.
    from scripts.gpu_qualification.record_product_qualification import _session_order_evidence
    created, launches = [17], 0
    for result in results:
        kept = {int(v) for v in np.asarray(result.progressive_subset_size).ravel() if int(v) > 17}
        for size in sorted(kept, reverse=True):
            if size not in created:
                created.append(size)
            elif size > created[-1]:
                launches += 1
    assert created == [17, 33, 29, 25, 21]
    assert _session_order_evidence({"icgn_session_creation_order": created,
                                    "intermediate_subset_sizes": sorted(created[1:]),
                                    "larger_session_launches_after_smaller_creation": launches}, 17)
    assert all(np.any(np.isfinite(r.displacements)) for r in results)
    # The jump frame keeps every chain at the first stage's 33 px.
    jump = results[qpc.SCENE["jump_frame"] - 1].progressive_diagnostics
    assert jump["target_subset_success_count"] == 0
    assert jump["intermediate_subset_return_count"] > 0


def test_rejection_variants_keep_the_chain_value_or_leave_points_missing(scenes):
    kept = qpc.run_variant("Q03", "reject-parabola", "cpu", scene=scenes["affine"])
    assert kept.points["kind6_points"] > 0 and kept.points["rejected_nan_points"] == 0
    assert all(np.any(np.isfinite(r.displacements)) for r in kept.outcome.results)
    missing = qpc.run_variant("Q03", "reject-nan", "cpu", scene=scenes["affine"])
    assert missing.points["rejected_nan_points"] > 0 and missing.points["kind6_points"] == 0
    # Only the first two frames: without a start no chain leaves the grid point's range.
    assert len(missing.outcome.results) == len(missing.states) == 2
    assert all(not np.any(np.isfinite(r.displacements)) for r in missing.outcome.results)
    assert qpc.expected_frame_validity("Q03", "reject-nan") == [False] * 2
    assert qpc.expected_frame_validity("Q03", "reject-parabola") == [True] * 6
    assert len(kept.outcome.results) == 6


@pytest.mark.parametrize("case_id", ["Q01", "Q02"])
def test_peak_inputs_search_from_starts_and_chain_where_that_fails(scenes, case_id):
    run = qpc.run_variant(case_id, "standard", "cpu", scene=scenes["affine"])
    for key in ("first_frame_chain_points", "start_search_points", "search_failed_chain_points"):
        assert run.points[key] > 0, (key, run.points)
    # Plain templates only.
    assert run.warp["templates_returned"] == run.warp["none_returned"] == 0


def test_partner_runs_repeat_bit_for_bit_and_compare_as_equal(scenes):
    first = qpc.run_variant("Q03", "standard", "cpu", scene=scenes["affine"])
    second = qpc.run_variant("Q03", "standard", "cpu", scene=scenes["affine"])
    metrics = qpc.compare_runs("Q03", "standard", first, second)
    for flag in ("shapes_equal", "finite_masks_equal", "state_decisions_equal",
                 "selected_subset_sizes_equal", "diagnostics_equal", "carryover_counts_equal"):
        assert metrics[flag] is True, flag
    for key in qpc.LIMITS["icgn"]:
        assert metrics[key] == 0.0, key
    # No execution record: nothing proves CUDA.
    assert metrics["cuda_stages_proven"] is False
    assert metrics["gpu_warp_kernel_points"] == 0
    assert metrics["partner_warped_templates"] == first.warp["templates_returned"] > 0


def test_partner_is_the_keys_substitute():
    warp = qpc.partner_template_warp()
    assert isinstance(warp, KeysTemplateWarp)
    assert qpc.PARTNER_TEMPLATE_WARP == "keys-f64-substitute-v1"
    assert qpc.WORKER_TEMPLATE_SOURCE == "cuda-keys-f64"


# --- What the recorder recomputes --------------------------------------------

def _payload(case_id):
    return progressive_carryover_payload(case_id, source=SOURCE, runtime=RUNTIME, token=TOKEN)


@pytest.mark.parametrize("case_id", qpc.CASE_IDS)
def test_a_complete_report_passes(case_id):
    payload = _payload(case_id)
    assert qpc.report_passes(case_id, payload["variants"])
    flags = qpc.case_flags(case_id, payload["variants"])
    assert tuple(flags) == (qpc.ICGN_CASE_FLAGS if qpc.solver(case_id)[0] == "icgn"
                            else qpc.PEAK_CASE_FLAGS)
    assert all(flags.values())


@pytest.mark.parametrize("key,flag", [
    ("first_frame_chain_points", "first_frame_chain_exercised"),
    ("gpu_warped_stage_points", "warped_chain_exercised"),
    ("partner_warped_templates", "warped_chain_exercised"),
    ("gpu_warp_outside_points", "warp_outside_plain_exercised"),
    ("partner_plain_after_warp", "warp_outside_plain_exercised"),
    ("first_stage_carryover_points", "first_stage_carryover_exercised"),
    ("nontarget_icgn_points", "nontarget_icgn_exercised"),
    ("kind6_points", "fallback_kind6_exercised"),
    ("rejected_nan_points", "rejected_nan_exercised"),
    ("gpu_warp_kernel_points", "cuda_warp_proven"),
])
def test_an_icgn_path_left_out_of_every_variant_fails(key, flag):
    variants = _payload("Q04")["variants"]
    for variant in variants:
        variant["metrics"][key] = 0
    flags = qpc.case_flags("Q04", variants)
    assert flags[flag] is False
    assert [name for name, value in flags.items() if not value] == [flag]
    assert not qpc.report_passes("Q04", variants)
    # One variant is enough.
    variants[1]["metrics"][key] = 3
    assert qpc.report_passes("Q04", variants)


@pytest.mark.parametrize("key", ["start_search_points", "search_failed_chain_points",
                                 "first_frame_chain_points"])
def test_a_peak_path_left_out_fails(key):
    variants = _payload("Q01")["variants"]
    variants[0]["metrics"][key] = 0
    assert not qpc.report_passes("Q01", variants)


def test_the_session_order_must_show_a_smaller_session_after_a_larger_one():
    variants = _payload("Q05")["variants"]
    for variant in variants:
        variant["metrics"].update(icgn_session_creation_order=[17, 21, 25, 29, 33],
                                  larger_session_launches_after_smaller_creation=0)
    assert qpc.case_flags("Q05", variants)["icgn_session_order_exercised"] is False
    variants[2]["metrics"].update(icgn_session_creation_order=[17, 33, 29, 25, 21],
                                  larger_session_launches_after_smaller_creation=1)
    assert qpc.report_passes("Q05", variants)


@pytest.mark.parametrize("damage", [
    "agreement", "nonempty", "valid_frames", "valid_frames_int", "limit", "limit_bool",
    "p99", "count_bool", "count_negative", "frames", "points", "seconds", "name", "icgn",
    "record_device", "record_template", "record_config", "record_stage_order",
    "record_interpolation", "metrics_list",
])
def test_a_damaged_variant_fails(damage):
    variants = _payload("Q04")["variants"]
    variant = variants[0]
    metrics, record = variant["metrics"], variant["provider_record"]
    if damage == "agreement":
        metrics["carryover_counts_equal"] = False
    elif damage == "nonempty":
        metrics["nonempty_valid_results"] = 1
    elif damage == "valid_frames":
        metrics["valid_frames"] = [True] * 5 + [False]
    elif damage == "valid_frames_int":
        metrics["valid_frames"] = [1] * 6
    elif damage == "limit":
        metrics["displacement_px"] = qpc.LIMITS["icgn"]["displacement_px"] + 1e-6
    elif damage == "limit_bool":
        metrics["correlation"] = False
    elif damage == "p99":
        metrics["p99_displacement_px"] = 0.016
    elif damage == "count_bool":
        metrics["kind6_points"] = True
    elif damage == "count_negative":
        metrics["gpu_warped_stage_points"] = -1
    elif damage == "frames":
        metrics["gpu_frames"] = 5
    elif damage == "points":
        metrics["gpu_points"] = 0
    elif damage == "seconds":
        metrics["gpu_seconds"] = None
    elif damage == "name":
        variant["name"] = "other"
    elif damage == "icgn":
        variant["icgn"] = False
    elif damage == "record_device":
        record["last_actual_device"] = "cuda:0+opencv-cpu"
    elif damage == "record_template":
        record["progressive"]["template_source"] = "opencv-host"
    elif damage == "record_config":
        record["progressive"]["config"]["refine_search_radii"] = [4, 8, 12]
    elif damage == "record_stage_order":
        record["progressive"]["stages"][0]["subset_size"] = 29
    elif damage == "record_interpolation":
        record["icgn"]["interpolation"] = "bspline3"
    else:
        variant["metrics"] = list(metrics)
    assert not all(qpc.variant_checks("Q04", variant).values())
    assert not qpc.report_passes("Q04", variants)


def test_the_reject_nan_variant_is_judged_without_valid_points():
    variants = _payload("Q03")["variants"]
    nan = variants[2]
    assert nan["name"] == "reject-nan" and nan["metrics"]["valid_frames"] == [False] * 2
    assert nan["metrics"]["gpu_frames"] == 2
    nan["metrics"]["nonempty_valid_results"] = False
    assert all(qpc.variant_checks("Q03", nan).values())
    nan["metrics"]["valid_frames"] = [True] * 2
    assert not all(qpc.variant_checks("Q03", nan).values())
    nan["metrics"]["valid_frames"] = [False] * 2
    nan["metrics"]["gpu_frames"] = 6
    assert not all(qpc.variant_checks("Q03", nan).values())


def test_frame_record_proof_follows_the_solver():
    for case_id in qpc.CASE_IDS:
        record = progressive_carryover_record(case_id)
        assert qpc.frame_record_proves_cuda(record, case_id)
        assert not qpc.frame_record_proves_cuda(record, "Q01" if case_id != "Q01" else "Q03")
    record = progressive_carryover_record("Q06")
    for change in ({"selected_backend": "opencv"}, {"last_cpu_verified_subsets": 1},
                   {"last_kernel_ms": 0.0}, {"last_algorithm": "cpu"},
                   {"image_edge_policy": "clipped"}):
        damaged = {**copy.deepcopy(record), **change}
        assert not qpc.frame_record_proves_cuda(damaged, "Q06"), change
    damaged = copy.deepcopy(record)
    damaged["icgn"]["shape"] = "affine"
    assert not qpc.frame_record_proves_cuda(damaged, "Q06")
    damaged = copy.deepcopy(record)
    damaged["progressive"]["row_status_semantics"] = "progressive-match-v1"
    assert not qpc.frame_record_proves_cuda(damaged, "Q06")
    # A frame whose chain stopped early lists fewer stages; that is valid.
    shorter = copy.deepcopy(record)
    shorter["progressive"]["stages"] = shorter["progressive"]["stages"][:2]
    assert qpc.frame_record_proves_cuda(shorter, "Q06")


def _candidate():
    return {**copy.deepcopy(SOURCE), "runtime_fingerprint": dict(RUNTIME)}


def test_recorder_validates_q_reports():
    recorder = _load_recorder()
    payload = _payload("Q06")
    assert recorder._progressive_carryover_report_passed("Q06", payload, _candidate(), TOKEN)
    # A real failure is evidence of failure, not malformed evidence.
    failed = copy.deepcopy(payload)
    failed["variants"][1]["metrics"]["diagnostics_equal"] = False
    failed["passed"], failed["failures"] = False, ["reject-parabola: diagnostics_equal"]
    assert recorder._progressive_carryover_report_passed("Q06", failed, _candidate(), TOKEN) is False
    claimed = copy.deepcopy(payload)
    claimed["variants"][1]["metrics"]["diagnostics_equal"] = False
    with pytest.raises(ValueError, match="pass flag disagrees"):
        recorder._progressive_carryover_report_passed("Q06", claimed, _candidate(), TOKEN)
    for change in ("case", "token", "capability", "failures_disagree"):
        damaged = copy.deepcopy(payload)
        if change == "case":
            damaged["case"]["scene"]["jump_shift_px"] = [9.0, 0.0]
        elif change == "token":
            damaged["qualification_session"] = "0" * 32
        elif change == "capability":
            damaged["capability"] = "progressive:carryover:icgn:bspline5"
        else:
            damaged["failures"] = ["something"]
        with pytest.raises(ValueError, match="shape or identity"):
            recorder._progressive_carryover_report_passed("Q06", damaged, _candidate(), TOKEN)
    renamed = copy.deepcopy(payload)
    renamed["variants"] = renamed["variants"][:2]
    with pytest.raises(ValueError, match="variants are incomplete"):
        recorder._progressive_carryover_report_passed("Q06", renamed, _candidate(), TOKEN)


# --- The real GPU (SHINARI_TEST_CUDA=1) ----------------------------------------

GPU = pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1",
                         reason="requires SHINARI_TEST_CUDA=1 and a GPU runtime with this worker")


@GPU
@pytest.mark.parametrize("case_id", qpc.CASE_IDS)
def test_actual_cuda_case_passes_every_check_against_the_partner(scenes, case_id):
    """Every variant of a case on the worker (create_accelerated_engine, no record).

    The partner warps with the GPU's templates; the GPU route must pass every
    check and exercise every path of the case, as in the qualification run.
    """
    variants = []
    for name in qpc.case_spec(case_id)["variants"]:
        cpu = qpc.run_variant(case_id, name, "cpu", scene=_scene(scenes, case_id))
        gpu = qpc.run_variant(case_id, name, "accelerated", scene=_scene(scenes, case_id))
        metrics = qpc.compare_runs(case_id, name, cpu, gpu)
        metrics["source_unchanged"] = True
        variant = {"name": name, "icgn": qpc.solver(case_id)[0] == "icgn",
                   "metrics": qpc._jsonable(metrics), "provider_record": gpu.records[-1]}
        failed = [key for key, value in qpc.variant_checks(case_id, variant).items() if not value]
        assert failed == [], (name, failed, {key: variant["metrics"].get(key)
                                             for key in qpc.LIMITS["icgn"]})
        variants.append(variant)
    flags = qpc.case_flags(case_id, variants)
    assert all(flags.values()), flags
    assert all(math.isfinite(v["metrics"]["gpu_seconds"]) for v in variants)
