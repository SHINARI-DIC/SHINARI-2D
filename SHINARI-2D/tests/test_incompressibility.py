"""Test incompressibility-based thickness-strain estimates and their export.

ezz uses -(exx+eyy); ezz_finite uses 1/det(F_2D)-1, an engineering thickness
strain estimate assuming volume preservation and no out-of-plane shear.
F_2D is the in-plane deformation gradient.
Constructed results check these formulas and CSV/NPZ output; they do not
measure thickness or establish incompressibility of a material."""

import json

import numpy as np
import pytest

from src.core.dic_engine import DICResult
from src.core.io_handler import ResultExporter


def _make_result(exx, eyy, exy=None, u=None, v=None) -> DICResult:
    """Construct a result with exx/eyy also used as diagonal displacement gradients.

    Cross-gradients are zero, so det(F_2D)=(1+exx)*(1+eyy) for this fixture.
    """
    exx = np.asarray(exx, dtype=np.float32)
    eyy = np.asarray(eyy, dtype=np.float32)
    shape = exx.shape
    if exy is None:
        exy = np.zeros(shape, dtype=np.float32)
    if u is None:
        u = np.zeros(shape, dtype=np.float32)
    if v is None:
        v = np.zeros(shape, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    return DICResult(
        displacements=np.stack([u, v], axis=-1),
        correlation=np.ones(shape, dtype=np.float32),
        exx=exx, eyy=eyy, exy=exy,
        grid_x=grid_x.astype(np.float32),
        grid_y=grid_y.astype(np.float32),
        backend="test",
        affine_dudx=exx,
        affine_dudy=np.zeros(shape, dtype=np.float32),
        affine_dvdx=np.zeros(shape, dtype=np.float32),
        affine_dvdy=eyy,
        strain_from_affine=True,
    )


# ----------------------------------------------------------
# DICResult.ezz / ezz_finite properties
# ----------------------------------------------------------

class TestEzzProperty:
    def test_zero_strain_yields_zero_ezz(self):
        r = _make_result(np.zeros((3, 3)), np.zeros((3, 3)))
        np.testing.assert_array_equal(r.ezz, np.zeros((3, 3)))

    def test_linear_formula_correctness(self):
        # eps_xx = 0.05, eps_yy = 0.03 -> eps_zz = -0.08
        exx = np.full((2, 2), 0.05)
        eyy = np.full((2, 2), 0.03)
        r = _make_result(exx, eyy)
        np.testing.assert_allclose(r.ezz, -0.08 * np.ones((2, 2)), atol=1e-7)

    def test_finite_formula_correctness(self):
        # eps_xx = 0.10, eps_yy = 0.10 -> eps_zz = 1/(1.1*1.1) - 1 ~= -0.1736
        exx = np.full((2, 2), 0.10)
        eyy = np.full((2, 2), 0.10)
        r = _make_result(exx, eyy)
        expected = 1.0 / (1.10 * 1.10) - 1.0
        np.testing.assert_allclose(r.ezz_finite, expected * np.ones((2, 2)), atol=1e-6)

    def test_linear_and_finite_agree_for_sampled_half_percent_gradients(self):
        # Compare the formulas on seeded diagonal gradients in [-0.005, 0.005].
        rng = np.random.default_rng(42)
        exx = rng.uniform(-0.005, 0.005, (5, 5)).astype(np.float32)
        eyy = rng.uniform(-0.005, 0.005, (5, 5)).astype(np.float32)
        r = _make_result(exx, eyy)
        # The sampled values must agree within absolute tolerance 1e-4.
        np.testing.assert_allclose(r.ezz, r.ezz_finite, atol=1e-4)

    def test_linear_and_finite_differ_for_twenty_percent_diagonal_stretch(self):
        # Compare the formulas for this fixed 20% stretch in both in-plane axes.
        exx = np.full((2, 2), 0.20)
        eyy = np.full((2, 2), 0.20)
        r = _make_result(exx, eyy)
        # Linear: eps_zz = -0.40
        # Finite: eps_zz = 1/(1.2*1.2) - 1 ~= -0.3056
        diff = float(np.abs(r.ezz - r.ezz_finite).max())
        assert diff > 0.05

    def test_finite_collapsed_cell_is_nan_and_unchanged_cell_is_zero(self):
        # dudx=-1 makes the in-plane determinant zero; this cell must return NaN.
        exx = np.array([[-1.0, 0.0], [0.0, 0.0]])
        eyy = np.zeros((2, 2))
        r = _make_result(exx, eyy)
        ezz_f = r.ezz_finite
        assert np.isnan(ezz_f[0, 0])
        # Check one unchanged cell separately.
        assert ezz_f[1, 1] == 0.0

    def test_finite_nonpositive_or_nonfinite_jacobians_are_nan(self):
        r = _make_result(np.zeros((2, 2)), np.zeros((2, 2)))
        r.inplane_jacobian = np.array([[1.0, -0.5], [0.0, np.nan]])
        assert r.ezz_finite[0, 0] == 0.0
        assert np.isnan(r.ezz_finite[0, 1])
        assert np.isnan(r.ezz_finite[1, 0])
        assert np.isnan(r.ezz_finite[1, 1])

    def test_finite_uses_full_gradient_for_rigid_rotation(self):
        yy, xx = np.indices((5, 5), dtype=np.float64)
        theta = np.deg2rad(30.0)
        c, s = np.cos(theta), np.sin(theta)
        cur_x = c * xx - s * yy
        cur_y = s * xx + c * yy
        u, v = cur_x - xx, cur_y - yy
        r = DICResult(
            displacements=np.stack([u, v], axis=-1),
            correlation=np.ones_like(xx),
            exx=np.full_like(xx, c - 1.0),
            eyy=np.full_like(xx, c - 1.0),
            exy=np.zeros_like(xx),
            grid_x=cur_x, grid_y=cur_y, backend="test",
        )

        np.testing.assert_allclose(r.ezz_finite, 0.0, atol=1e-12)


# ----------------------------------------------------------
# ResultExporter -- behavior of the incompressibility parameter
# ----------------------------------------------------------

class TestExporterIncompressibility:
    def _build_results(self) -> list:
        # eps_xx = 0.05, eps_yy = -0.02, for 1 frame
        exx = np.full((3, 4), 0.05)
        eyy = np.full((3, 4), -0.02)
        return [_make_result(exx, eyy)]

    def test_csv_no_incompressibility_no_ezz_columns(self, tmp_path):
        ex = ResultExporter(str(tmp_path))
        path = ex.to_csv(self._build_results(), incompressibility=None)
        text = path.read_text(encoding="utf-8")
        header = text.splitlines()[0]
        assert "mean_ezz" not in header
        assert "std_ezz" not in header

    def test_csv_linear_adds_ezz_columns(self, tmp_path):
        ex = ResultExporter(str(tmp_path))
        path = ex.to_csv(self._build_results(), incompressibility="linear")
        lines = path.read_text(encoding="utf-8").splitlines()
        header = lines[0].split(",")
        assert "mean_ezz" in header
        assert "std_ezz" in header
        # Value: eps_zz = -(0.05 + (-0.02)) = -0.03
        idx_mean = header.index("mean_ezz")
        row = lines[1].split(",")
        assert abs(float(row[idx_mean]) - (-0.03)) < 1e-6

    def test_csv_finite_adds_ezz_columns(self, tmp_path):
        ex = ResultExporter(str(tmp_path))
        path = ex.to_csv(self._build_results(), incompressibility="finite")
        lines = path.read_text(encoding="utf-8").splitlines()
        header = lines[0].split(",")
        idx_mean = header.index("mean_ezz")
        row = lines[1].split(",")
        # Finite form: 1/(1.05 * 0.98) - 1
        expected = 1.0 / (1.05 * 0.98) - 1.0
        assert abs(float(row[idx_mean]) - expected) < 1e-5

    def test_npz_no_incompressibility_no_ezz_key(self, tmp_path):
        ex = ResultExporter(str(tmp_path))
        path = ex.to_numpy(self._build_results(), incompressibility=None)
        with np.load(path) as data:
            assert "ezz" not in data.files

    def test_npz_linear_adds_ezz_key(self, tmp_path):
        ex = ResultExporter(str(tmp_path))
        path = ex.to_numpy(self._build_results(), incompressibility="linear")
        with np.load(path) as data:
            assert "ezz" in data.files
            # Value: shape = (1 frame, 3 rows, 4 cols), all -0.03
            np.testing.assert_allclose(data["ezz"], np.full((1, 3, 4), -0.03), atol=1e-6)

    def test_npz_finite_adds_ezz_key(self, tmp_path):
        ex = ResultExporter(str(tmp_path))
        path = ex.to_numpy(self._build_results(), incompressibility="finite")
        with np.load(path) as data:
            assert "ezz" in data.files
            expected = 1.0 / (1.05 * 0.98) - 1.0
            np.testing.assert_allclose(data["ezz"], np.full((1, 3, 4), expected), atol=1e-5)

    def test_npz_sidecar_records_mode(self, tmp_path):
        """When saved with params, the sidecar JSON records
        incompressibility_mode."""
        from src.core.dic_engine import DICParameters
        ex = ResultExporter(str(tmp_path))
        path = ex.to_numpy(
            self._build_results(),
            params=DICParameters(),
            incompressibility="linear",
        )
        sidecar = path.with_suffix(".json")
        assert sidecar.exists()
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        assert meta.get("incompressibility_mode") == "linear"
