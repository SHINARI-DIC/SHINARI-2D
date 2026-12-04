"""Open the preprocessing window with a generated TIFF stack and preset.

The event loop is asked to exit after 800 ms. Input dimensions are checked
before shutdown, and reader release is checked afterward. Preview completion
and numerical results are not asserted; the return value is the Qt exit code.
Run through ``scripts/run_tests.ps1 -Smoke`` for the headless setup.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

# Add the repository root to the import path (for src.preprocess / src.gui.preprocess)
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from src.gui.preprocess.main_window import MainWindow  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="preprocess_gui_smoke_") as temporary:
        return _run(Path(temporary))


def _run(tmpdir: Path) -> int:
    bg_path = tmpdir / "bg.tif"
    stack_path = tmpdir / "stack.tif"

    H, W, T = 100, 200, 5
    bg = np.ones((H, W), dtype=np.float32) * 2.0
    stack = np.ones((T, H, W), dtype=np.float32) * 4.0
    stack[2, 50, 100] = 50.0  # Add one synthetic bright outlier.

    tifffile.imwrite(str(bg_path), bg)
    tifffile.imwrite(str(stack_path), stack)

    test_preset = tmpdir / "preset.json"
    preset_dict = {
        "schema_version": "1.0",
        "steps": [
            {
                "name": "i0_correction",
                "enabled": True,
                "params": {"bg_path": str(bg_path).replace("\\", "/")},
            },
            {
                "name": "outlier_removal",
                "enabled": True,
                "params": {"radius": 2, "threshold": 0.10, "which": "Bright"},
            },
            {
                "name": "bc_adjust",
                "enabled": True,
                "params": {
                    "roi_x": 10,
                    "roi_y": 10,
                    "roi_width": 50,
                    "roi_height": 30,
                    "ref_slice": 2,
                },
            },
        ],
    }
    test_preset.write_text(json.dumps(preset_dict, indent=2), encoding="utf-8")

    app = QApplication(sys.argv)
    def fail_modal(_parent, title, message, *_args, **_kwargs):
        raise AssertionError(f"unexpected modal: {title}: {message}")
    QMessageBox.warning = fail_modal
    QMessageBox.critical = fail_modal
    win = MainWindow()
    win._load_preset_file(test_preset)
    win._load_source(str(stack_path))
    loaded_stack = win.stack
    assert loaded_stack is not None
    assert loaded_stack.n_frames == T
    assert (loaded_stack.height, loaded_stack.width) == (H, W)
    mapping = getattr(loaded_stack.data, "_mmap", None)
    win.show()

    QTimer.singleShot(800, app.quit)
    ret = app.exec()
    if not win.close():
        print("preprocessing window rejected close", file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    assert win.stack is None, "closed window retained its input stack"
    if mapping is not None:
        assert mapping.closed, "closed window retained its TIFF mapping"
    try:
        loaded_stack.get_frame(0)
    except ValueError:
        pass
    else:
        raise AssertionError("closed input stack still accepts frame reads")
    print(f"smoke_gui: loaded n_frames={T}, reader released, exit={ret}")
    return ret


if __name__ == "__main__":
    raise SystemExit(main())
