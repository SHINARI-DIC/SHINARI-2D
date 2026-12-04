"""Geometric starting settings for muDIC and local digital image correlation (DIC).

The input is the expected radius of a roughly circular strain feature, in
pixels. The target B-spline knot-span width is ``h = max(2, radius / factor)``,
with ``factor`` limited to 2-6. These are SHINARI-2D heuristics, not estimates
of measurement resolution or optimal settings. Check the resulting errors
against known displacements or deformations before quantitative use.

For each supplied region-of-interest (ROI) dimension, the helper rounds
``ROI extent / h`` and limits the result to 2-60 knot spans. The spline degree
is added to that span count, and the resulting
control-point count is stored in ``n_elements_x/y``. In muDIC 0.2.1 spline mode,
``n_elx/n_ely`` are control-point counts: an open uniform spline with ``n``
control points and polynomial degree ``p`` has ``n - p`` non-zero knot spans.
Rounding and limits mean the resulting span width can differ from the target.
Without an ROI dimension, that axis's count is ``None``; the other suggested
settings are still returned.

muDIC: Olufsen, Andersen & Fagerholt (2020),
https://doi.org/10.1016/j.softx.2019.100391.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from src.i18n import tr


# Geometric starting range, not a universal accuracy optimum.
FACTOR_MIN = 2.0
FACTOR_MAX = 6.0
SEED_MIN = 3
SEED_MAX = 15
N_SPAN_MIN = 2
N_SPAN_MAX = 60


@dataclass
class MudicRecommendation:
    """Geometric starting settings for muDIC and a local-DIC comparison."""

    feature_radius_px: float
    factor: float
    element_size_px: float            # legacy name: target active-span size h [px]
    # Legacy public field names retained for project/preset compatibility.
    # In muDIC spline mode the values are control-point counts, not elements.
    n_elements_x: Optional[int]       # only when the ROI width is given
    n_elements_y: Optional[int]
    b_spline_order: int              # polynomial degree, despite the field name
    mudic_seed: int                  # evaluation points along each spline axis
    # Comparison settings for template matching.
    subset_size_px: int
    step_size_px: int
    roi_width_px: Optional[int]
    roi_height_px: Optional[int]

    def summary(self) -> str:
        """Return a Japanese summary of the geometric starting settings."""
        lines = [
            f"局所変形の半径 = {self.feature_radius_px:.1f} px",
            f"特徴分割数（半径あたりの目標区間数）= {self.factor:.0f}",
            f"→ 目標区間幅 h ≈ {self.element_size_px:.1f} px",
            "",
            "[muDIC]",
        ]
        has_x = self.n_elements_x is not None
        has_y = self.n_elements_y is not None
        if has_x and has_y:
            lines.append(
                f"  X 方向制御点数 = {self.n_elements_x}, "
                f"Y 方向制御点数 = {self.n_elements_y}"
                f"（ROI {self.roi_width_px}×{self.roi_height_px} px）"
            )
        elif has_x or has_y:
            if has_x:
                lines.append(
                    f"  X 方向制御点数 = {self.n_elements_x}"
                    f"（ROI 幅 {self.roi_width_px} px）"
                )
                lines.append("  Y 方向制御点数 = 未算出（ROI 高さが未指定）")
            else:
                lines.append("  X 方向制御点数 = 未算出（ROI 幅が未指定）")
                lines.append(
                    f"  Y 方向制御点数 = {self.n_elements_y}"
                    f"（ROI 高さ {self.roi_height_px} px）"
                )
        else:
            lines.append(
                "  制御点数は ROI サイズ依存: "
                f"n = min(60, max(2, round(ROI辺長 / {self.element_size_px:.1f}))) + 次数"
            )
        lines += [
            f"  B-スプライン次数 = {self.b_spline_order}",
            f"  各軸の評価点数 = {self.mudic_seed}",
            "",
            "[局所 DIC の比較設定（ZNCC）]",
            f"  サブセットサイズ ≈ {self.subset_size_px} px",
            f"  グリッド間隔 ≈ {self.step_size_px} px",
            "",
            "※ 特徴分割数を上げると細部とノイズが共に増え得ます。下げると細部が減る場合があります。",
            "※ 円形に近い局所変形を仮定した幾何学的な出発点です。既知の変形で誤差と細部の保持を確認してください。",
        ]
        return "\n".join(lines)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def recommend_mudic_settings(
    feature_radius_px: float,
    roi_width_px: Optional[int] = None,
    roi_height_px: Optional[int] = None,
    *,
    factor: float,
) -> MudicRecommendation:
    """Return geometric starting settings from a strain-feature radius.

    Parameters
    ----------
    feature_radius_px : float
        Expected strain-feature radius [px] (> 0).
    roi_width_px, roi_height_px : int, optional
        Width/height of the analysis ROI [px]. Each positive dimension
        supplies a control-point count in n_elements_x/y; otherwise that
        count is None.
    factor : float
        Number of target spans across the radius (clamped to 2-6).

    Returns
    -------
    MudicRecommendation
        Target span width, optional control-point counts, spline degree,
        evaluation-point count per axis, and local-DIC comparison settings.
    """
    if not math.isfinite(feature_radius_px) or feature_radius_px <= 0:
        raise ValueError(tr("局所変形の半径は正の値で指定してください。"))

    factor = _clamp(float(factor), FACTOR_MIN, FACTOR_MAX)
    h = feature_radius_px / factor                 # target active-span size [px]
    h = max(2.0, h)                                # minimum target span width [px]

    # Convert the rounded, bounded knot-span count to control-point count.
    # For an open uniform spline, non-zero knot spans = controls - degree.
    b_spline_order = 2
    n_elx = n_ely = None
    if roi_width_px and roi_width_px > 0:
        n_spans_x = int(_clamp(round(roi_width_px / h), N_SPAN_MIN, N_SPAN_MAX))
        n_elx = n_spans_x + b_spline_order
    if roi_height_px and roi_height_px > 0:
        n_spans_y = int(_clamp(round(roi_height_px / h), N_SPAN_MIN, N_SPAN_MAX))
        n_ely = n_spans_y + b_spline_order

    # This helper uses degree 2 without selecting a degree from image data.
    # muDIC Fields uses seed as the evaluation-point count per spline axis.
    # Keep at least one output interval per target spline span and avoid
    # lowering the GUI default (21 points per axis). This is a sampling rule,
    # not a claim of measured accuracy. The GUI supports up to 101 points.
    spans = [count - b_spline_order for count in (n_elx, n_ely) if count is not None]
    mudic_seed = min(101, max(21, max(spans, default=20) + 1))

    # The subset is bounded independently of the step; overlap is not guaranteed.
    subset = int(_clamp(round(h), 11, 101))
    if subset % 2 == 0:
        subset += 1                                # make odd
    step = int(max(2, round(h / 2.0)))

    return MudicRecommendation(
        feature_radius_px=float(feature_radius_px),
        factor=factor,
        element_size_px=float(h),
        n_elements_x=n_elx,
        n_elements_y=n_ely,
        b_spline_order=b_spline_order,
        mudic_seed=mudic_seed,
        subset_size_px=subset,
        step_size_px=step,
        roi_width_px=int(roi_width_px) if roi_width_px else None,
        roi_height_px=int(roi_height_px) if roi_height_px else None,
    )
