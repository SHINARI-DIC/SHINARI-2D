"""Preprocessing steps, shared exceptions, and step-name registry.

``STEP_REGISTRY`` maps saved step names to classes for
``ProcessingPipeline.from_dict``. The GUI defines its addition menu and
editors separately.
"""

from typing import Dict, Type

from src.preprocess.steps.base import (
    BackgroundImageMissingError,
    BackgroundSizeMismatchError,
    FixedUint16CombinationError,
    FixedUint16RangeError,
    InvalidBackgroundPixelsError,
    ReferenceImageOutOfRangeError,
    RoiOutsideImageError,
    Step,
    ensure_float32,
)
from src.preprocess.steps.bc_adjust import BCAdjustStep, apply_bc_to_uint8
from src.preprocess.steps.clahe import CLAHEStep
from src.preprocess.steps.fixed_pattern import FixedPatternRemovalStep
from src.preprocess.steps.fixed_uint16_encoding import FixedUint16EncodingStep
from src.preprocess.steps.gaussian_blur import GaussianBlurStep
from src.preprocess.steps.i0_correction import I0CorrectionStep
from src.preprocess.steps.log_transform import LogTransformStep
from src.preprocess.steps.optical_density import OpticalDensityStep
from src.preprocess.steps.outlier_removal import OutlierRemovalStep
from src.preprocess.steps.spatial_self_background import SpatialSelfBackgroundStep
from src.preprocess.steps.temporal_average import TemporalAverageStep
from src.preprocess.steps.temporal_spike import TemporalSpikeRemovalStep

STEP_REGISTRY: Dict[str, Type[Step]] = {
    I0CorrectionStep.name: I0CorrectionStep,
    OpticalDensityStep.name: OpticalDensityStep,
    LogTransformStep.name: LogTransformStep,
    OutlierRemovalStep.name: OutlierRemovalStep,
    TemporalSpikeRemovalStep.name: TemporalSpikeRemovalStep,
    TemporalAverageStep.name: TemporalAverageStep,
    GaussianBlurStep.name: GaussianBlurStep,
    SpatialSelfBackgroundStep.name: SpatialSelfBackgroundStep,
    FixedPatternRemovalStep.name: FixedPatternRemovalStep,
    CLAHEStep.name: CLAHEStep,
    FixedUint16EncodingStep.name: FixedUint16EncodingStep,
    BCAdjustStep.name: BCAdjustStep,
}

__all__ = [
    "Step",
    "RoiOutsideImageError",
    "ReferenceImageOutOfRangeError",
    "BackgroundSizeMismatchError",
    "BackgroundImageMissingError",
    "InvalidBackgroundPixelsError",
    "FixedUint16RangeError",
    "FixedUint16CombinationError",
    "ensure_float32",
    "STEP_REGISTRY",
    "I0CorrectionStep",
    "OpticalDensityStep",
    "OutlierRemovalStep",
    "BCAdjustStep",
    "LogTransformStep",
    "TemporalSpikeRemovalStep",
    "TemporalAverageStep",
    "GaussianBlurStep",
    "SpatialSelfBackgroundStep",
    "FixedPatternRemovalStep",
    "CLAHEStep",
    "FixedUint16EncodingStep",
    "apply_bc_to_uint8",
]
