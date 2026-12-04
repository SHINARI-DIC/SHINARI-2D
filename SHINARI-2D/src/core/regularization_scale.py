"""Axial wavelength of the displacement regularizer on a uniform image grid."""

import math


def regularization_wavelength_px(lam: float, step: float) -> float | None:
    """Return the period at 90% gain, or None if every sampled wave retains more."""
    if step <= 0 or lam < 0:
        raise ValueError("Expected a positive grid spacing and a nonnegative weight")
    if lam < 1.0 / 144.0:
        return None
    sine = (1.0 / 144.0 / lam) ** 0.25
    return math.pi * step / math.asin(sine)


def regularization_lambda_from_wavelength(wavelength_px: float, step: float) -> float:
    """Invert the axial gain 1 / (1 + 16 λ sin⁴(π step / wavelength)) at 0.9."""
    if step <= 0 or wavelength_px < 2.0 * step:
        raise ValueError("Wavelength must span at least two grid intervals")
    return 1.0 / (144.0 * math.sin(math.pi * step / wavelength_px) ** 4)
