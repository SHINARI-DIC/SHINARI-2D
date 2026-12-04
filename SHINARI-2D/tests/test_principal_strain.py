"""
test_principal_strain.py
========================
Tests the in-plane principal strain ε1/ε2 and principal angle θ_p (degrees)
properties on DICResult for synthetic tensor components (exy is tensor shear).
Checks numerical agreement with SHINARI's per-subset CSV export block
(ResultExporter._subset_strain_block) and overlay registration.
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from src.core.dic_engine import DICResult
from src.core.io_handler import ResultExporter


def _make_result(exx, eyy, exy) -> DICResult:
    exx = np.asarray(exx, dtype=np.float64)
    eyy = np.asarray(eyy, dtype=np.float64)
    exy = np.asarray(exy, dtype=np.float64)
    shape = exx.shape
    disp = np.zeros(shape + (2,), dtype=np.float64)
    corr = np.ones(shape, dtype=np.float64)
    gx, gy = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    return DICResult(
        displacements=disp, correlation=corr,
        exx=exx, eyy=eyy, exy=exy,
        grid_x=gx.astype(np.float64), grid_y=gy.astype(np.float64),
    )


def test_principal_ordering_and_trace_invariant():
    rng = np.random.default_rng(0)
    exx = rng.normal(0, 0.01, (5, 7))
    eyy = rng.normal(0, 0.01, (5, 7))
    exy = rng.normal(0, 0.01, (5, 7))
    r = _make_result(exx, eyy, exy)
    assert np.all(r.e1 >= r.e2 - 1e-12)                 # ε1 >= ε2
    assert np.allclose(r.e1 + r.e2, exx + eyy)          # trace invariant
    assert np.allclose(r.e1 - r.e2,
                       2.0 * np.sqrt(((exx - eyy) / 2) ** 2 + exy ** 2))


def test_theta_p_degrees():
    # Pure shear (exx=eyy=0, exy>0) -> principal axis at 45 deg
    assert np.isclose(_make_result([[0.0]], [[0.0]], [[0.02]]).theta_p[0, 0], 45.0)
    # Uniaxial (exx>0, eyy=exy=0) -> 0 deg
    assert np.isclose(_make_result([[0.03]], [[0.0]], [[0.0]]).theta_p[0, 0], 0.0)
    # Range [-90, 90] from half of atan2 in [-π, π], sampled below.
    rng = np.random.default_rng(1)
    r = _make_result(rng.normal(0, 0.01, (4, 4)),
                     rng.normal(0, 0.01, (4, 4)),
                     rng.normal(0, 0.01, (4, 4)))
    assert np.all(r.theta_p > -90.0001) and np.all(r.theta_p <= 90.0001)


def test_matches_subset_csv_exporter():
    """Compare ε1/ε2/θ_p with SHINARI's export block (φ converted to degrees)."""
    rng = np.random.default_rng(2)
    exx = rng.normal(0, 0.02, (3, 4))
    eyy = rng.normal(0, 0.02, (3, 4))
    exy = rng.normal(0, 0.02, (3, 4))
    r = _make_result(exx, eyy, exy)
    block = ResultExporter._subset_strain_block(r).reshape(-1, 7)
    assert np.allclose(r.e1.ravel(), block[:, 3])
    assert np.allclose(r.e2.ravel(), block[:, 4])
    assert np.allclose(r.theta_p.ravel(), np.degrees(block[:, 6]))


def test_overlay_registration():
    from src.gui.app_window import OVERLAY_LABELS
    assert OVERLAY_LABELS.get("ε1") == "e1"
    assert OVERLAY_LABELS.get("ε2") == "e2"
    assert OVERLAY_LABELS.get("θ_p") == "theta_p"
