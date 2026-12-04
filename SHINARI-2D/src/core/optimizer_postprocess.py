"""Strain post-processing grid constants and the nominal strain footprint.

The Lab Mode position and spatial comparison evaluates the default grids
below, and the analysis panel shows the nominal local strain footprint.
"""
from __future__ import annotations

from typing import Tuple


# Sigma is in grid intervals; strain windows are in grid points.
# The regularisation coefficient is dimensionless.
DEFAULT_SMOOTHING_SIGMAS: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 2.5,
)
DEFAULT_STRAIN_WINDOWS: Tuple[int, ...] = (1, 3, 5, 7)
DEFAULT_DISP_REG_LAMBDAS: Tuple[float, ...] = (
    0.0, 20.0, 50.0, 80.0, 150.0,
)


def nominal_strain_gauge_width_px(
    subset_size: float,
    step_size: float,
    strain_window: int = 1,
    smoothing_sigma: float = 0.0,
) -> float:
    """Nominal reference-image span of local grid strain, in pixels.

    For an interior point on a complete, sufficiently large grid, the iDICs
    Good Practices Guide (2025), https://doi.org/10.32720/idics/gpg.ed2,
    p.111, Eq.7.3 gives subset + (window - 1) * step. N is strain_window
    rounded up to an odd width; the
    derivative spans three grid positions for central differences (N=1),
    or N positions for the local plane fit.  Smoothing before differentiation
    adds the Gaussian kernel radius on *both* sides of that stencil.

    ``smooth_field_preserve_gradient`` uses OpenCV's float GaussianBlur with
    sigma in grid intervals and automatic size: k = round(8*sigma + 1) | 1.
    Thus r=(k-1)/2 (about 4*sigma), and the combined window spans
    max(N,3) + 2*r positions. The supported OpenCV build rounds nearest with
    ties to even, as Python round does. The finite kernel truncates the
    Gaussian's theoretically infinite support.

    This is a nominal local footprint, not measured spatial resolution or
    an exact influence bound for every result.  Boundary extrapolation,
    missing-data filling, preprocessing and tracking can change influence;
    regularisation via the discrete cosine transform (DCT) can couple the
    whole region of interest (ROI) and is excluded here. This grid formula
    does not describe strain obtained directly from affine subset gradients
    or global DIC.
    """
    sigma = max(0.0, float(smoothing_sigma))
    radius = ((int(round(8.0 * sigma + 1.0)) | 1) // 2
              if sigma > 0.0 else 0)
    # Match DICParameters and lsq_plane_gradients: round an even N >= 2 up
    # to the next odd width, including values passed during GUI editing.
    window = max(3, 2 * (int(strain_window) // 2) + 1)
    return float(subset_size) + (window - 1 + 2 * radius) * float(step_size)
