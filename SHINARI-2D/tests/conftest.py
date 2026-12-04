"""Shared Qt fixtures for GUI tests.

``app`` provides the process's QApplication with module scope.
``main_window`` creates a window per test and calls close() during teardown.
``_isolated_app_preferences`` (autouse) points the preferences file of every
test at a temporary folder, so no test touches config/app_preferences.json.
It also points the default save folders at a temporary folder, so no test
creates User_Analysis_Output beside the installation.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication


def _validate_test_basetemp(product_root: Path, basetemp: str | None) -> None:
    """Do not leave test artifacts in a distribution or let pytest erase it."""
    if not basetemp:
        return
    product_root = product_root.resolve()
    # A Git directory or worktree file identifies a development checkout.
    # Recognize an installed product by its files even after its folder is renamed.
    if (product_root / ".git").exists():
        return
    if not ((product_root / "src/version.py").is_file()
            and (product_root / "Start_SHINARI-2D.bat").is_file()):
        return
    temporary = Path(basetemp).resolve()
    if (temporary.is_relative_to(product_root)
            or product_root.is_relative_to(temporary)):
        raise pytest.UsageError(
            "--basetemp must be outside the Portable folder and must not be "
            "one of its parents. Pytest clears this directory before use; "
            "test artifacts must not remain in Portable. Choose a new, short "
            "dedicated directory such as <some-folder>/pt-<unique-id>, "
            "or omit --basetemp to use pytest's default temporary directory."
        )


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    # Run before any fixture asks pytest to create/clear its temporary folder.
    _validate_test_basetemp(Path(__file__).resolve().parents[1],
                            config.getoption("basetemp"))


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    yield a


def pytest_generate_tests(metafunc):
    """Run a module's window tests once per display lane count it opts into.

    A module sets ``DISPLAY_LANE_COUNTS = (3, 1)``; each of its tests that
    uses ``main_window`` then runs with that many preparation lanes, so the
    single-lane path (the series is held while a display request runs and
    the single-frame conversion worker is kept during a drag) is exercised
    next to the multi-lane one.
    """
    counts = getattr(metafunc.module, "DISPLAY_LANE_COUNTS", None)
    if counts and "main_window" in metafunc.fixturenames:
        metafunc.parametrize("display_lanes", list(counts),
                             ids=[f"lanes{count}" for count in counts], indirect=True)


@pytest.fixture
def display_lanes(request):
    """The window's lane count for this test (None: the conftest default)."""
    count = getattr(request, "param", None)
    with pytest.MonkeyPatch.context() as patcher:
        if count is not None:
            patcher.setenv("SHINARI_DISPLAY_LANES", str(int(count)))
        yield count


@pytest.fixture
def main_window(app, display_lanes):
    from src.gui.app_window import MainWindow

    w = MainWindow()
    yield w
    # Suppress busy-work and unsaved-change confirmations only.
    w._shell_force_close = True
    with pytest.MonkeyPatch.context() as patcher:
        from PySide6.QtWidgets import QMessageBox
        patcher.setattr(QMessageBox, "information", lambda *_a, **_k: None)
        assert w.close(), "main window rejected teardown; restore worker stubs before closing"


@pytest.fixture(autouse=True)
def _isolated_app_preferences(tmp_path_factory):
    """Keep every test off the real config/app_preferences.json.

    Closing a shown main window saves its layout, and several dialogs save
    their settings, so a test would otherwise read and rewrite the file of the
    installation that runs the tests. A save dialog creates the default save
    folder of its kind, so those folders are pointed at a temporary folder too.

    This uses its own MonkeyPatch instead of the ``monkeypatch`` fixture.
    Requesting that fixture here would create it before ``main_window`` in
    every test, so a test's own patches would still be active while the
    window closes.
    """
    from src import i18n
    from src.gui import display_cache_ui, plot_export, save_locations, theme, ui_profile

    path = tmp_path_factory.mktemp("app-preferences") / "app_preferences.json"
    with pytest.MonkeyPatch.context() as patcher:
        for module in (i18n, plot_export, theme, ui_profile, display_cache_ui):
            patcher.setattr(module, "_PREF_PATH", path)
        # The display cache uses this root. Keep its derived files
        # outside both the installation and the Portable under test.
        patcher.setattr(display_cache_ui, "CACHE_OUTPUT_ROOT", path.parent / "output")
        # Redirect both the normal preset folder and the user's Documents.
        patcher.setattr(save_locations, "_PRODUCT_ROOT", path.parent / "product")
        patcher.setattr(save_locations, "_replacement_base", None)
        patcher.setattr(save_locations, "_documents_base", lambda: path.parent / "documents")
        # A window's display preparation service plans its lane count from
        # the CPU and the memory free at that moment. Fix it (two speculative
        # lanes and one reserve lane) so GUI tests behave the same on every
        # machine; services built directly in tests choose their own count,
        # and modules that set DISPLAY_LANE_COUNTS also run with one lane.
        patcher.setenv("SHINARI_DISPLAY_LANES", "3")
        yield
