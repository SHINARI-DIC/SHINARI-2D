"""Report current GPU readiness for setup using the product's preflight checks.

The checks match saved qualification evidence to the bundled source and product
environment, then probe the installed runtime and GPU in a separate process.
They include a small CUDA calculation, not a new DIC qualification run.
The JSON fields are ``available`` (readiness), ``reason`` (Japanese text), and
``runtime_python`` (the probed executable, or an empty string before that stage).
``reason_key`` identifies the status; ``capabilities`` lists method-specific
qualification results from a currently valid record, or an empty object.
Exit 0 means ready; exit 1 means unavailable. Analysis settings are checked later
by the product's execution planner. This helper writes no qualification record.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


PRODUCT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PRODUCT_ROOT))

from src.core.dic_engine import DICParameters  # noqa: E402
from src.core.gpu_execution import (  # noqa: E402
    probe_gpu_runtime, _qualified_product_snapshot, _project_root,
)


def main() -> int:
    params = DICParameters()
    status = probe_gpu_runtime(params, require_capability=False)
    payload, _ = _qualified_product_snapshot(_project_root(params))
    capabilities = dict(payload["capabilities"]) if payload is not None else {}
    print(
        json.dumps(
            {
                "available": status.available,
                "reason": status.reason,
                "reason_key": status.reason_key,
                "capabilities": capabilities,
                "runtime_python": status.runtime_python,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0 if status.available else 1


if __name__ == "__main__":
    raise SystemExit(main())
