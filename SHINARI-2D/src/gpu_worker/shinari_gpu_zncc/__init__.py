"""CPU/CUDA interfaces for zero-mean normalized cross-correlation (ZNCC) and IC-GN refinement.

CUDA availability checks and CUDA backend creation load CuPy on demand.
Package import does not initialize CUDA.
"""

from .adapter import ShinariZNCCAdapter, ShinariZNCCFrame, ZNCCIntegrationMode
from .capability import CapabilityReport, probe_cuda
from .contracts import CompactZNCCResult, ZNCCGeometry
from .errors import (
    CUDAUnavailableError,
    UnsupportedWorkloadError,
    ZNCCCapacityError,
    ZNCCExecutionError,
    ZNCCInitializationError,
)
from .fused_backend import CupyFusedZNCCMatcher, FusedZNCCOptions
from .identity import PACKAGE_VERSION, runtime_identity
from .execution import (
    AdaptiveZNCCSession,
    ExecutionDecision,
    ExecutionMode,
    NumericalMode,
    plan_execution,
)

__all__ = [
    "CUDAUnavailableError",
    "CapabilityReport",
    "CompactZNCCResult",
    "CupyFusedZNCCMatcher",
    "FusedZNCCOptions",
    "AdaptiveZNCCSession",
    "ExecutionDecision",
    "ExecutionMode",
    "NumericalMode",
    "ShinariZNCCAdapter",
    "ShinariZNCCFrame",
    "ZNCCIntegrationMode",
    "UnsupportedWorkloadError",
    "ZNCCCapacityError",
    "ZNCCExecutionError",
    "ZNCCInitializationError",
    "ZNCCGeometry",
    "probe_cuda",
    "plan_execution",
    "runtime_identity",
]

__version__ = PACKAGE_VERSION
