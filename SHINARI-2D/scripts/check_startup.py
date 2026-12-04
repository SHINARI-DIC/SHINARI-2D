"""Fast, isolated startup check; deliberately performs no DIC calculation."""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import sys
import sysconfig
import traceback


def verify_interpreter() -> None:
    if sys.version_info[:2] != (3, 14) or sys.maxsize <= 2**32:
        raise RuntimeError("A 64-bit Python 3.14 interpreter is required")
    if sys.implementation.name != "cpython" or sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise RuntimeError("The standard CPython build is required, not a free-threaded build")
    if os.name == "nt" and sysconfig.get_platform() != "win-amd64":
        raise RuntimeError("The x64 Python build is required; native Windows ARM Python is not supported by the dependency set")


def verify_gui() -> None:
    from PySide6.QtCore import QLibraryInfo, QtMsgType, qInstallMessageHandler
    from PySide6.QtWidgets import QApplication

    platform = os.environ.get("QT_QPA_PLATFORM", "windows" if os.name == "nt" else "")
    if os.name == "nt" and platform.split(":", 1)[0] == "windows":
        plugins = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
        if not (plugins / "platforms" / "qwindows.dll").is_file():
            raise ImportError("The Windows display component qwindows.dll is missing")

    def message_handler(message_type, context, message):
        print(message, file=sys.stderr, flush=True)
        # Qt otherwise shows its own native fatal-error dialog before aborting.
        # Exit in this expendable child and let the dependency-free launcher
        # explain the failure. No user data exists in this probe process.
        plugin_failure = "platform plugin" in message.lower() and (
            "could not" in message.lower() or "cannot" in message.lower()
        )
        if message_type == QtMsgType.QtFatalMsg or plugin_failure:
            os._exit(23)

    previous = qInstallMessageHandler(message_handler)
    try:
        app = QApplication.instance() or QApplication([])
        app.processEvents()
    finally:
        qInstallMessageHandler(previous)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        verify_interpreter()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 21
    try:
        if not args.gui_only:
            for name in ("numpy", "scipy", "cv2", "matplotlib", "tifffile", "imagecodecs", "psutil"):
                importlib.import_module(name)
        verify_gui()
    except ModuleNotFoundError:
        traceback.print_exc()
        return 20  # An interrupted package install can be repaired by setup.
    except Exception as exc:
        traceback.print_exc()
        message = str(exc).lower()
        # A path or an internal dispatcher error can contain "cpu" too.
        if any(hint in message for hint in (
            "baseline optimizations", "illegal instruction",
            "cpu does not support", "cpu doesn't support",
            "cpu is not supported", "unsupported cpu",
        )):
            return 22
        return 23  # Native loading/GUI failures must not trigger reinstall loops.
    print("SHINARI_STARTUP_READY", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
