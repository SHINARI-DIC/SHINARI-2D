"""Image preprocessing pipelines and batch tools included with SHINARI-2D.

For use without the GUI: ``from src.preprocess import ProcessingPipeline``.
"""

from src.preprocess.batch import (
    BatchResult,
    BatchTask,
    discover_from_paths,
    discover_three_level_tasks,
    run_batch,
    run_batch_parallel,
    validate_batch_task_paths,
)
from src.preprocess.hardware import HardwareProfile, detect_cached
from src.preprocess.output_transaction import (
    OutputTransaction,
    OutputTransactionConflictError,
    OutputTransactionError,
    OutputTransactionRecoveryError,
    RecoveryResult,
    recover_output_transactions,
)
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.steps import (
    BCAdjustStep,
    I0CorrectionStep,
    OutlierRemovalStep,
    Step,
    STEP_REGISTRY,
)

__all__ = [
    "ProcessingPipeline",
    "Step",
    "STEP_REGISTRY",
    "I0CorrectionStep",
    "OutlierRemovalStep",
    "BCAdjustStep",
    "BatchTask",
    "BatchResult",
    "discover_from_paths",
    "discover_three_level_tasks",
    "run_batch",
    "run_batch_parallel",
    "validate_batch_task_paths",
    "OutputTransaction",
    "OutputTransactionConflictError",
    "OutputTransactionError",
    "OutputTransactionRecoveryError",
    "RecoveryResult",
    "recover_output_transactions",
    "HardwareProfile",
    "detect_cached",
]
