"""Schema-level regression tests for DICParameters batch transport."""

from __future__ import annotations

from dataclasses import fields
import inspect
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.dic_engine import DICParameters
from src.gui.batch_panel import (
    BatchAnalysisPanel,
    BatchAnalysisThread,
    _build_dicproj_preset,
    _params_to_picklable_dict,
)
from src.core.static_layer import _STATIC_LAYER_EXECUTION_RESULT_KEYS


def _assert_same_parameter_fields(
    expected: DICParameters,
    actual: DICParameters,
) -> None:
    """Compare dataclass fields and supplied extra values, including arrays."""
    for field in fields(DICParameters):
        expected_value = getattr(expected, field.name)
        actual_value = getattr(actual, field.name)
        if field.name != "extra":
            assert actual_value == expected_value, field.name
            continue

        assert actual_value.keys() == expected_value.keys()
        for key, value in expected_value.items():
            restored = actual_value[key]
            if isinstance(value, np.ndarray):
                assert isinstance(restored, np.ndarray), key
                np.testing.assert_array_equal(restored, value)
                assert restored.dtype == value.dtype
            else:
                assert restored == value, key


def test_batch_parameter_transport_is_complete_and_pickle_roundtrips() -> None:
    """Check schema keys and pickle reconstruction with representative values.

    Non-default values exercise selected analysis parameters. The payload keys
    are compared with the dataclass schema, and reconstruction preserves the
    supplied values except for runtime static-layer results excluded below.
    """
    calibration = np.arange(12, dtype=np.float32).reshape(3, 4)
    params = DICParameters(
        adaptive_update_threshold=0.61,
        adaptive_min_correlation=0.33,
        adaptive_max_fail=9,
        subpixel_method="icgn",
        icgn_seed_retry=False,
        icgn_seed_retry_max_dev=1.25,
        strain_source="icgn_affine",
        n_workers=7,
        use_gpu=True,
        extra={
            "strain_measure": "green_lagrange",
            "calibration": calibration,
            "nested": {"labels": ("a", "b")},
            "static_layer": np.ones((2, 2), dtype=np.float32),
        },
    )

    payload = _params_to_picklable_dict(params)
    assert set(payload) == {field.name for field in fields(DICParameters)}
    # The mapping is detached, while array objects are not coerced or deep-copied.
    assert payload["extra"] is not params.extra
    assert payload["extra"]["calibration"] is calibration
    # Static-layer results are excluded from transport; each job estimates them
    # separately rather than carrying runtime arrays in its parameter payload.
    assert "static_layer" not in payload["extra"]
    assert "static_layer" in params.extra

    wire_payload = pickle.loads(
        pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    )
    rebuilt = DICParameters(**wire_payload)
    expected_extra = {
        key: value
        for key, value in params.extra.items()
        if key not in _STATIC_LAYER_EXECUTION_RESULT_KEYS
    }
    expected = DICParameters(
        **{
            field.name: (
                expected_extra if field.name == "extra"
                else getattr(params, field.name)
            )
            for field in fields(DICParameters)
        }
    )
    _assert_same_parameter_fields(expected, rebuilt)


def test_picklable_dict_worker_override_changes_only_n_workers() -> None:
    params = DICParameters(
        adaptive_update_threshold=0.63,
        icgn_seed_retry=False,
        strain_source="icgn_affine",
        n_workers=19,
        use_gpu=True,
        extra={"array": np.array([1, 2, 3], dtype=np.int16)},
    )

    payload = _params_to_picklable_dict(params, n_workers_override=3)
    rebuilt = DICParameters(**pickle.loads(pickle.dumps(payload)))

    expected = _params_to_picklable_dict(params)
    expected["n_workers"] = 3
    expected_params = DICParameters(**expected)
    _assert_same_parameter_fields(expected_params, rebuilt)


def test_serial_and_job_process_paths_share_schema_transport() -> None:
    """Check that serial and parallel paths call the shared transport helper."""
    serial_source = inspect.getsource(BatchAnalysisThread._run_serial)
    parallel_source = inspect.getsource(BatchAnalysisThread._run_parallel)

    assert "_params_to_picklable_dict(job_params)" in serial_source
    assert parallel_source.count("_params_to_picklable_dict(") == 1
    assert "params_dict = {" not in parallel_source


@pytest.mark.parametrize("reference", ["carryover", "adaptive"])
def test_batch_project_preset_restores_analysis_affecting_parameters(reference) -> None:
    """Check selected analysis parameters after saving and restoring a preset.

    A batch project saved with the retired adaptive update keeps that flag;
    its next batch analysis carries the previous solution over instead.
    """

    original = DICParameters(
        adaptive_reference=reference == "adaptive",
        fixed_reference_carryover=reference == "carryover",
        adaptive_update_threshold=0.62,
        adaptive_min_correlation=0.31,
        adaptive_max_fail=8,
        subpixel_method="icgn",
        icgn_interp="bspline5",
        icgn_seed_retry=False,
        icgn_seed_retry_max_dev=1.4,
        strain_source="icgn_affine",
        use_gpu=True,
        extra={
            "strain_measure": "green_lagrange",
            "gpu_execution": {
                "schema_version": 1,
                "mode": "auto",
                "numerical_mode": "fast",
                "fused_threads": 512,
            },
        },
    )
    preset = _build_dicproj_preset(
        _params_to_picklable_dict(original),
        {"fps": 2000.0, "start_frame": 0, "end_frame": 10, "step": 1},
    )
    stub = SimpleNamespace(
        _override_preset=preset,
        _params_provider=lambda: DICParameters(),
        # Match the standalone/legacy panel contract: without an application
        # profile provider, Lab Mode fields remain available.
        _research_features_enabled=lambda: True,
    )

    assert preset["adaptive_reference"] is (reference == "adaptive")
    assert preset["fixed_reference_carryover"] is (reference == "carryover")

    restored = BatchAnalysisPanel._resolve_params(stub)

    assert restored.fixed_reference_carryover is True
    assert restored.adaptive_reference is False
    assert restored.update_reference is False
    assert restored.adaptive_update_threshold == original.adaptive_update_threshold
    assert restored.adaptive_min_correlation == original.adaptive_min_correlation
    assert restored.adaptive_max_fail == original.adaptive_max_fail
    assert restored.icgn_interp == original.icgn_interp
    assert restored.icgn_seed_retry is False
    assert restored.icgn_seed_retry_max_dev == original.icgn_seed_retry_max_dev
    assert restored.strain_source == original.strain_source
    # Legacy use_gpu stays false; gpu_execution_mode carries the execution choice.
    assert preset["use_gpu"] is False
    assert restored.use_gpu is False
    assert preset["gpu_execution_mode"] == "auto"
    assert restored.extra["gpu_execution"]["mode"] == "auto"
    assert restored.extra == original.extra


def test_unknown_batch_gpu_mode_fails_closed_to_cpu() -> None:
    stub = SimpleNamespace(
        _override_preset={
            "method": "TplMatch",
            "gpu_execution_mode": "future-unknown-mode",
        },
        _params_provider=lambda: DICParameters(),
        _research_features_enabled=lambda: True,
    )

    restored = BatchAnalysisPanel._resolve_params(stub)

    assert restored.extra["gpu_execution"]["mode"] == "cpu"


def test_saved_batch_mode_comes_from_executed_parameters_not_stale_extra() -> None:
    params = DICParameters(
        use_gpu=True,
        extra={"gpu_execution": {
            "schema_version": 1,
            "mode": "auto",
            "numerical_mode": "fast",
            "fused_threads": 512,
        }},
    )

    preset = _build_dicproj_preset(
        _params_to_picklable_dict(params),
        {"fps": 30.0, "start_frame": 0, "end_frame": 4, "step": 1},
        extra_preset={"gpu_execution_mode": "required"},
    )

    assert preset["gpu_execution_mode"] == "auto"
    # Legacy use_gpu stays false; gpu_execution_mode carries the execution choice.
    assert preset["use_gpu"] is False


def test_standard_batch_gates_research_parameters_and_preserves_carryover() -> None:
    preset = {
        "method": "muDIC",
        "update_reference": True,
        "global_motion_comp": True,
        "displacement_smoothing_sigma": 2.5,
        "preprocess_static_layer": True,
        "strain_source": "icgn_affine",
        "incompressibility_enabled": True,
    }
    standard_override = SimpleNamespace(
        _override_preset=preset,
        _research_features_enabled=lambda: False,
    )
    research_override = SimpleNamespace(
        _override_preset=preset,
        _research_features_enabled=lambda: True,
    )

    standard = BatchAnalysisPanel._resolve_params(standard_override)
    research = BatchAnalysisPanel._resolve_params(research_override)
    assert standard.method == "TplMatch"
    # Standard analysis carries the previous solution over, also for muDIC settings.
    assert standard.fixed_reference_carryover is True
    assert standard.update_reference is False
    assert standard.global_motion_comp is False
    assert standard.displacement_smoothing_sigma == 0.0
    assert standard.preprocess_static_layer is False
    assert standard.strain_source == "grid"
    assert research.method == "muDIC"
    assert research.update_reference is True
    # muDIC normalizes unsupported global-motion compensation off.
    assert research.global_motion_comp is False
    assert research.displacement_smoothing_sigma == 2.5
    assert research.preprocess_static_layer is True
    # muDIC normalizes the unsupported IC-GN affine source to grid strain.
    assert research.strain_source == "grid"
    assert preset["method"] == "muDIC"
    assert preset["preprocess_static_layer"] is True

    original = DICParameters(
        method="TplMatch",
        subpixel_method="icgn",
        fixed_reference_carryover=True,
        global_motion_comp=True,
        displacement_smoothing_sigma=2.5,
        preprocess_static_layer=True,
        strain_source="icgn_affine",
    )
    # Carry-over keeps the IC-GN gradients, so the requested source survives
    # construction; the standard analysis below must still switch it to grid.
    assert original.strain_source == "icgn_affine"
    standard_shared = SimpleNamespace(
        _override_preset=None,
        _params_provider=lambda: original,
        _research_features_enabled=lambda: False,
    )
    resolved = BatchAnalysisPanel._resolve_params(standard_shared)
    assert resolved.method == "TplMatch"
    assert resolved.fixed_reference_carryover is True
    assert resolved.update_reference is False
    assert resolved.global_motion_comp is False
    assert resolved.displacement_smoothing_sigma == 0.0
    assert resolved.preprocess_static_layer is False
    assert resolved.strain_source == "grid"
    assert original.method == "TplMatch"
    assert original.global_motion_comp is True
    assert original.strain_source == "icgn_affine"
    assert original.preprocess_static_layer is True

    carryover_preset = {
        "method": "TplMatch",
        "fixed_reference_carryover": True,
    }
    carryover_standard = BatchAnalysisPanel._resolve_params(SimpleNamespace(
        _override_preset=carryover_preset,
        _research_features_enabled=lambda: False,
    ))
    carryover_research = BatchAnalysisPanel._resolve_params(SimpleNamespace(
        _override_preset=carryover_preset,
        _research_features_enabled=lambda: True,
    ))
    assert carryover_standard.fixed_reference_carryover is True
    assert carryover_research.fixed_reference_carryover is True
    assert carryover_preset["fixed_reference_carryover"] is True

    # A saved adaptive update (retired) runs as carry-over; the preset is kept.
    adaptive_preset = {
        "method": "TplMatch",
        "adaptive_reference": True,
    }
    adaptive_standard = BatchAnalysisPanel._resolve_params(SimpleNamespace(
        _override_preset=adaptive_preset,
        _research_features_enabled=lambda: False,
    ))
    adaptive_research = BatchAnalysisPanel._resolve_params(SimpleNamespace(
        _override_preset=adaptive_preset,
        _research_features_enabled=lambda: True,
    ))
    for migrated in (adaptive_standard, adaptive_research):
        assert migrated.fixed_reference_carryover is True
        assert migrated.adaptive_reference is False
        assert migrated.update_reference is False
    assert adaptive_preset == {"method": "TplMatch", "adaptive_reference": True}

    carryover_original = DICParameters(
        method="TplMatch",
        fixed_reference_carryover=True,
    )
    carryover_shared = BatchAnalysisPanel._resolve_params(SimpleNamespace(
        _override_preset=None,
        _params_provider=lambda: carryover_original,
        _research_features_enabled=lambda: False,
    ))
    assert carryover_shared.fixed_reference_carryover is True
    assert carryover_original.fixed_reference_carryover is True

    # Parameters built directly with the engine's dormant adaptive path run as
    # carry-over in standard analysis; the caller's parameters are kept.
    adaptive_original = DICParameters(
        method="TplMatch",
        adaptive_reference=True,
    )
    adaptive_shared = BatchAnalysisPanel._resolve_params(SimpleNamespace(
        _override_preset=None,
        _params_provider=lambda: adaptive_original,
        _research_features_enabled=lambda: False,
    ))
    assert adaptive_shared.adaptive_reference is False
    assert adaptive_shared.fixed_reference_carryover is True
    assert adaptive_original.adaptive_reference is True

    extra = BatchAnalysisPanel._resolve_extra_preset(SimpleNamespace(
        _override_preset={"incompressibility_enabled": True},
        _preset_provider=None,
        _research_features_enabled=lambda: False,
    ))
    assert extra == {"incompressibility_enabled": False}
