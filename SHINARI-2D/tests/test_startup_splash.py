"""Tests for the startup splash: what loads before it and how its logo advances.

The splash logo is a GIF whose frames go from a faint logo to the full logo.
``src.main.main()`` shows the splash first and selects a later frame at each
stage of startup, so the logo becomes more intense while the application gets
ready. The user can see that only when

* the scientific packages load after the splash exists, not while ``src.main``
  itself is imported and not in ``main()`` before it builds the splash;
* the splash appears as soon as it is shown;
* ``main()`` selects each frame between two stages of loading, not after all
  of the loading;
* the stages are spread over startup, with no stage that owns most frames; and
* the frames between two stages are shown briefly, within a fixed total time.

A message about an error during startup is shown after the splash is closed,
because a splash that is still shown stays in front of the message.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

REPO = Path(__file__).resolve().parent.parent

# main() loads these after the splash is shown. Importing src.main must not.
_LOADED_AFTER_SPLASH = (
    "numpy", "cv2", "scipy", "matplotlib", "tifffile",
    "src.core", "src.gui.app_window", "src.gui.shell_window",
)


def test_importing_main_does_not_load_scientific_packages():
    """Importing src.main leaves NumPy, OpenCV, SciPy and tifffile unloaded.

    A module imported at the top of src/main.py that loads one of them, even
    indirectly, moves that work in front of the splash: its early progress
    stages then finish quickly because their packages are already loaded. The import runs in a new interpreter
    because this test process has usually loaded those packages already.
    """
    code = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import src.main\n"
        f"names = {_LOADED_AFTER_SPLASH!r}\n"
        "loaded = sorted(n for n in names if n in sys.modules and n not in before)\n"
        "print('LOADED=' + ','.join(loaded))\n"
    )
    env = dict(os.environ, PYTHONUTF8="1", QT_QPA_PLATFORM="offscreen")
    done = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=str(REPO), env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "LOADED=" in done.stdout.splitlines(), (
        "importing src.main loaded packages that main() must load after the "
        f"splash is shown: {done.stdout.strip()!r}"
    )


def test_error_messages_do_not_need_the_input_error_module(monkeypatch):
    """Messages are the same before and after src.core.input_errors is loaded.

    src.gui.user_errors finds its two input-error classes in sys.modules
    instead of importing them, because that import loads NumPy and OpenCV. An
    error of those classes can exist only once the module is loaded, so every
    other error must get the same message in both states.
    """
    import src.core.input_errors  # noqa: F401  (make sure it is loaded first)
    from src.gui import user_errors

    def messages() -> list[str]:
        errors = [
            FileNotFoundError(), PermissionError(), MemoryError(), OSError(),
            ImportError("detail"), ValueError("detail"), RuntimeError("detail"),
        ]
        contexts = [
            user_errors.GENERAL, user_errors.STARTUP,
            user_errors.OPEN_DATA, user_errors.ANALYSIS,
        ]
        return [
            user_errors.user_error_message(error, context=context)
            for error in errors for context in contexts
        ]

    with_module = messages()
    assert user_errors._input_error_class("ImagePageReadError") is not None

    monkeypatch.delitem(sys.modules, "src.core.input_errors")
    assert user_errors._input_error_class("ImagePageReadError") is None
    assert user_errors._input_error_class("ImagingUserError") is None
    assert messages() == with_module
    assert user_errors.imaging_user_message(RuntimeError("detail")) is None


def test_input_error_messages_work_once_their_module_is_loaded():
    """A failed image page and supplied guidance still get their own messages."""
    from src.core.input_errors import ImagePageReadError, ImagingUserError
    from src.gui import user_errors

    page = user_errors.user_error_message(
        ImagePageReadError(3, r"C:\private\experiment.tif"),
        context=user_errors.OPEN_DATA,
    )
    plain = user_errors.user_error_message(OSError(), context=user_errors.OPEN_DATA)
    assert page != plain
    assert "3" in page and "private" not in page
    assert page.count("\n") == 1

    guidance = "first line with the cause\nsecond line with the next step"
    assert user_errors.user_error_message(ImagingUserError(guidance)) == guidance
    outer = RuntimeError("outer")
    outer.__cause__ = ImagingUserError(guidance)
    assert user_errors.imaging_user_message(outer) == guidance
    assert user_errors.user_error_message(outer) == guidance


def _main_splash_fractions() -> list[float]:
    """Return the fractions main() passes to _splash_progress(), in order."""
    tree = ast.parse((REPO / "src" / "main.py").read_text(encoding="utf-8"))
    main_fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    calls = [
        node for node in ast.walk(main_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "_splash_progress"
    ]
    calls.sort(key=lambda node: (node.lineno, node.col_offset))
    return [float(ast.literal_eval(call.args[0])) for call in calls]


def test_startup_milestones_are_fine_grained_and_increasing():
    """No single startup stage may own more than 30 % of the logo frames.

    With a long stage the logo stays on one frame for most of startup and
    looks still. The last milestone selects the final frame.
    """
    fractions = _main_splash_fractions()
    assert fractions == sorted(fractions) and fractions[-1] == 1.0, fractions
    steps = [b - a for a, b in zip([0.0] + fractions, fractions)]
    assert len(fractions) >= 8, fractions
    assert max(steps) <= 0.30, (max(steps), fractions)


@pytest.fixture
def splash(app):
    """Build the real splash and register it as the one main() would drive."""
    import src.main as m

    previous = (m._SPLASH, m._SPLASH_MOVIE)
    widget = m._make_splash()
    m._SPLASH = widget
    try:
        yield m, widget
    finally:
        if m._SPLASH_MOVIE is not None:
            m._SPLASH_MOVIE.stop()
        m._SPLASH, m._SPLASH_MOVIE = previous
        widget.close()
        widget.deleteLater()


def test_splash_show_does_not_wait_for_its_own_window(splash):
    """show() returns at once.

    A plain QSplashScreen waits up to one second inside show() for its own
    window to become visible, and the splash appears that much later.
    """
    _m, widget = splash
    started = time.perf_counter()
    widget.show()
    elapsed = time.perf_counter() - started
    assert widget.isVisible()
    assert elapsed < 0.5, f"splash.show() blocked for {elapsed:.3f} s"


def test_static_fallback_splash_does_not_wait_either(app, monkeypatch, tmp_path):
    """The splash built without the GIF also returns from show() at once."""
    import src.main as m

    monkeypatch.setattr(m, "_SPLASH_GIF_PATH", tmp_path / "no_such.gif")
    monkeypatch.setattr(m, "_SPLASH_MOVIE", None)
    widget = m._make_splash()
    try:
        assert m._SPLASH_MOVIE is None
        started = time.perf_counter()
        widget.show()
        elapsed = time.perf_counter() - started
        assert widget.isVisible()
        assert elapsed < 0.5, f"splash.show() blocked for {elapsed:.3f} s"
    finally:
        widget.close()
        widget.deleteLater()


def test_shown_splash_still_paints_its_card_and_message(splash):
    """The splash draws its logo card and the message below it once shown."""
    from PySide6.QtGui import QImage

    _m, widget = splash
    widget.show()
    card = widget.pixmap().toImage().convertToFormat(QImage.Format.Format_RGB32)
    drawn = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    assert drawn.size() == card.size(), (drawn.size(), card.size())
    width, height = card.width(), card.height()
    # Logo, title and subtitle: painted exactly as the card.
    upper = (0, 0, width, height - 45)
    assert drawn.copy(*upper) == card.copy(*upper)
    # The startup message is drawn over the lower edge of the card.
    lower = (1, height - 45, width - 2, 44)
    assert drawn.copy(*lower) != card.copy(*lower)


def test_splash_progress_passes_every_frame_within_the_dwell_budget(splash, monkeypatch):
    """Following main()'s milestones shows every logo frame, in order."""
    m, _widget = splash
    movie = m._SPLASH_MOVIE
    assert movie is not None
    n = movie.frameCount()
    seen: list[int] = []
    movie.frameChanged.connect(seen.append)
    monkeypatch.setattr(m, "_splash_dwell_spent_s", 0.0)
    started = time.perf_counter()
    for fraction in _main_splash_fractions():
        m._splash_progress(fraction)
    elapsed = time.perf_counter() - started
    assert seen == sorted(seen) and seen[-1] == n - 1, seen
    assert set(range(1, n)) <= set(seen), "a frame was skipped on the way"
    # Painting a frame counts toward the time spent; allow for the last one.
    assert m._splash_dwell_spent_s <= m._SPLASH_DWELL_BUDGET_S + m._SPLASH_FRAME_DWELL_S + 0.05
    assert elapsed < m._SPLASH_DWELL_BUDGET_S + 1.0, elapsed


class _InstantClock:
    """Stand-in for the time module in src.main: sleeping only moves the clock."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.mark.parametrize("budget", [0.0, 0.05, 0.5])
def test_waiting_between_frames_never_exceeds_the_budget(splash, monkeypatch, budget):
    """The waits add up to the budget at most, and every milestone is reached.

    With no budget left the logo goes straight to the frame of the milestone,
    so a ready application is never held back longer than the budget.
    """
    m, _widget = splash
    movie = m._SPLASH_MOVIE
    assert movie is not None
    clock = _InstantClock()
    monkeypatch.setattr(m, "time", clock)
    monkeypatch.setattr(m, "_SPLASH_DWELL_BUDGET_S", budget)
    monkeypatch.setattr(m, "_splash_dwell_spent_s", 0.0)
    fractions = _main_splash_fractions()
    reached = []
    for fraction in fractions:
        m._splash_progress(fraction)
        reached.append(movie.currentFrameNumber())
    last = movie.frameCount() - 1
    assert reached == [int(round(fraction * last)) for fraction in fractions]
    assert sum(clock.sleeps) <= budget + 1e-9, clock.sleeps
    assert m._splash_dwell_spent_s <= budget + 1e-9
    assert all(0.0 < wait <= m._SPLASH_FRAME_DWELL_S + 1e-9 for wait in clock.sleeps)
    if budget == 0.0:
        assert clock.sleeps == []
    else:
        assert clock.sleeps, "frames between milestones were not shown"


def test_dwell_budget_keeps_startup_delay_within_half_a_second():
    """The time spent showing in-between frames is limited to 0.5 s in total."""
    import src.main as m

    assert 0.0 <= m._SPLASH_DWELL_BUDGET_S <= 0.5


def test_loading_gif_brightens_from_first_to_last_frame(app):
    """The logo frames themselves go from a faint logo to the full logo."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QImageReader
    import src.main as m

    reader = QImageReader(str(m._SPLASH_GIF_PATH))
    means = []
    while True:
        image = reader.read()
        if image.isNull():
            break
        small = image.convertToFormat(QImage.Format.Format_Grayscale8).scaled(
            32, 32, Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        means.append(
            sum(small.pixelColor(x, y).red() for x in range(32) for y in range(32)) / 1024.0
        )
    assert len(means) == 24
    assert means[-1] > means[0] * 1.5, (means[0], means[-1])
    assert all(b > a for a, b in zip(means, means[1:])), means


def test_new_splash_resets_its_own_dwell_budget(app, monkeypatch):
    """A second startup card does not inherit another card's exhausted budget."""
    import src.main as m

    monkeypatch.setattr(m, "_splash_dwell_spent_s", 0.5)
    previous_movie = m._SPLASH_MOVIE
    widget = m._make_splash()
    try:
        assert m._splash_dwell_spent_s == 0.0
    finally:
        if m._SPLASH_MOVIE is not None:
            m._SPLASH_MOVIE.stop()
        m._SPLASH_MOVIE = previous_movie
        widget.close()
        widget.deleteLater()


@pytest.mark.parametrize("failed", [False, True])
def test_startup_completion_and_failure_release_splash(splash, monkeypatch, tmp_path, failed):
    """Both paths release the decoder; an error is shown after the splash closes."""
    from PySide6.QtGui import QMovie
    from PySide6.QtWidgets import QWidget

    m, widget = splash
    widget.show()
    movie = m._SPLASH_MOVIE
    shown = []
    when_shown = []
    window = QWidget()
    try:
        if failed:
            def fail():
                raise ImportError("private startup detail")

            def notify(_parent, _title, message):
                shown.append(message)
                # Only record here: _run_entrypoint() ignores an error raised
                # while it notifies, so an assert in this function cannot fail
                # the test.
                when_shown.append((
                    widget.isVisible(), movie.state(), m._SPLASH, m._SPLASH_MOVIE,
                ))

            monkeypatch.setattr(m, "main", fail)
            monkeypatch.setattr(m.QMessageBox, "critical", notify)
            monkeypatch.setenv("SHINARI_STARTUP_ERROR_NOTIFIED_FILE", str(tmp_path / "notified"))
            assert m._run_entrypoint() == 1
            assert len(shown) == 1 and "setup.bat" in shown[0]
            assert "private" not in shown[0]
            # The splash was already closed when the message appeared; a
            # splash that is still shown stays in front of the message.
            assert when_shown == [
                (False, QMovie.MovieState.NotRunning, None, None)
            ]
            assert (tmp_path / "notified").read_text(encoding="ascii") == "notified\n"
        else:
            window.show()
            m._close_splash(window)
        assert not widget.isVisible()
        assert movie.state() == QMovie.MovieState.NotRunning
        assert m._SPLASH is None and m._SPLASH_MOVIE is None
    finally:
        window.close()
        window.deleteLater()


def test_progress_without_a_splash_or_movie_is_a_noop(monkeypatch):
    import src.main as m

    monkeypatch.setattr(m, "_SPLASH", None)
    monkeypatch.setattr(m, "_SPLASH_MOVIE", None)
    m._splash_progress(0.5)
    m._close_splash()


def test_unexpected_error_message_appears_after_the_splash_is_closed(
    splash, app, monkeypatch,
):
    """An unexpected error during startup closes the splash, then shows its message.

    The handler installed by main() reports errors that nothing else caught.
    While the splash is shown it must close the splash first, because a splash
    that is still shown stays in front of the message.
    """
    from PySide6.QtGui import QMovie

    m, widget = splash
    widget.show()
    movie = m._SPLASH_MOVIE
    assert widget.isVisible() and movie is not None
    when_shown = []

    def notify(_parent, _title, _message):
        # Only record here: the handler ignores an error raised while it notifies.
        when_shown.append((
            widget.isVisible(), movie.state(), m._SPLASH, m._SPLASH_MOVIE,
        ))

    # Put the current handler back after the test, and keep the traceback of
    # the test error out of the test output.
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(sys, "__excepthook__", lambda *_args: None)
    monkeypatch.setattr(m.QMessageBox, "critical", notify)

    m._install_excepthook(app)
    error = RuntimeError("unexpected error while the splash is shown")
    sys.excepthook(type(error), error, None)

    assert when_shown == [(False, QMovie.MovieState.NotRunning, None, None)]
    assert not widget.isVisible()


# Runs the real main() in a new interpreter and records what is loaded when the
# splash is built and at every _splash_progress() call. The run ends when the
# module of the main window has been loaded, before the window is built.
# Preferences and the log file are redirected to the folder given as argument.
_STARTUP_TRACE_CODE = r"""
import json
import os
import sys
from pathlib import Path

before = set(sys.modules)
import src.i18n as i18n
import src.main as m
from src.gui import theme
from PySide6.QtWidgets import QApplication

NAMES = __NAMES__
preferences = Path(sys.argv[1]) / "app_preferences.json"
i18n._PREF_PATH = theme._PREF_PATH = m._SAMPLE_PREF_PATH = preferences
m._configure_logging = lambda: None
# The trace must never open the sample, wait for input or enter the event loop.
m._maybe_load_sample_project = lambda *args, **kwargs: None
m._install_excepthook = lambda app: None
m.QMessageBox.critical = lambda *args, **kwargs: None
QApplication.exec = lambda *args, **kwargs: 0

trace = {"milestones": []}


class WindowModuleLoaded(BaseException):
    pass


def loaded():
    return sorted(n for n in NAMES if n in sys.modules and n not in before)


def stop_before_the_window_is_built():
    if "src.gui.shell_window" in sys.modules:
        raise WindowModuleLoaded


make_splash = m._make_splash
splash_message = m._splash_message
splash_progress = m._splash_progress


def traced_make_splash():
    splash = make_splash()
    trace["loaded_when_splash_was_built"] = loaded()
    return splash


def traced_message(text):
    if "splash_visible" not in trace:
        movie = m._SPLASH_MOVIE
        trace["splash_visible"] = bool(m._SPLASH is not None and m._SPLASH.isVisible())
        trace["first_frame"] = None if movie is None else movie.currentFrameNumber()
    splash_message(text)
    stop_before_the_window_is_built()


def traced_progress(fraction):
    splash_progress(fraction)
    movie = m._SPLASH_MOVIE
    trace["milestones"].append({
        "fraction": fraction,
        "frame": None if movie is None else movie.currentFrameNumber(),
        "last_frame": None if movie is None else movie.frameCount() - 1,
        "modules": len(sys.modules),
        "loaded": loaded(),
    })
    stop_before_the_window_is_built()


m._make_splash = traced_make_splash
m._splash_message = traced_message
m._splash_progress = traced_progress
try:
    m.main()
    trace["ended"] = "main() returned"
except WindowModuleLoaded:
    trace["ended"] = "window module loaded"
except BaseException as exc:
    trace["ended"] = "main() raised " + type(exc).__name__
m._close_splash()
print("TRACE=" + json.dumps(trace))
sys.stdout.flush()
os._exit(0)
"""


@pytest.fixture(scope="module")
def startup_trace(tmp_path_factory):
    """Record one real startup up to the point where the main window is built."""
    code = _STARTUP_TRACE_CODE.replace("__NAMES__", repr(_LOADED_AFTER_SPLASH))
    folder = tmp_path_factory.mktemp("startup-trace")
    env = dict(os.environ, PYTHONUTF8="1", QT_QPA_PLATFORM="offscreen")
    done = subprocess.run(
        [sys.executable, "-B", "-c", code, str(folder)], cwd=str(REPO), env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    lines = [line for line in done.stdout.splitlines() if line.startswith("TRACE=")]
    assert len(lines) == 1, (done.stdout[-2000:], done.stderr[-2000:])
    return json.loads(lines[0][len("TRACE="):])


def _fractions_before_the_window_is_built() -> list[float]:
    """Return the fractions main() passes to _splash_progress() before ShellWindow()."""
    tree = ast.parse((REPO / "src" / "main.py").read_text(encoding="utf-8"))
    main_fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    calls = [
        node for node in ast.walk(main_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    window_lines = [node.lineno for node in calls if node.func.id == "ShellWindow"]
    assert len(window_lines) == 1, window_lines
    milestones = [
        node for node in calls
        if node.func.id == "_splash_progress" and node.lineno < window_lines[0]
    ]
    milestones.sort(key=lambda node: (node.lineno, node.col_offset))
    return [float(ast.literal_eval(call.args[0])) for call in milestones]


def test_main_builds_the_splash_before_loading_scientific_packages(startup_trace):
    """main() itself shows the splash before NumPy, OpenCV, SciPy and the others.

    Importing src.main is checked above. This also covers what main() runs
    before the splash, such as applying the saved language and theme: a
    module loaded there that imports one of the packages would again move the
    loading in front of the splash.
    """
    assert startup_trace.get("loaded_when_splash_was_built") == [], startup_trace
    assert startup_trace.get("splash_visible") is True, startup_trace
    assert startup_trace.get("first_frame") == 0, startup_trace


def test_logo_advances_between_the_loading_stages_of_main(startup_trace):
    """Each milestone before the window is built follows some loading of its own.

    The logo shows how far startup has come only when main() calls
    _splash_progress() between its loading stages. If the loading were done
    first and the milestones called together afterwards, the logo would stay
    faint during the loading and then jump to a late frame.
    """
    milestones = startup_trace["milestones"]
    assert startup_trace.get("ended") == "window module loaded", startup_trace
    # Every milestone that main() places before building the window is
    # reached, in order, by the time the module of the window has been loaded.
    expected = _fractions_before_the_window_is_built()
    assert expected, "main() calls no milestone before it builds the window"
    assert [item["fraction"] for item in milestones] == expected, milestones
    # More has been loaded at each milestone than at the one before it.
    counts = [item["modules"] for item in milestones]
    assert all(b > a for a, b in zip(counts, counts[1:])), (
        "a milestone was reached with nothing loaded since the one before it",
        counts,
    )
    packages = [set(item["loaded"]) for item in milestones]
    assert packages[0] < packages[-1], packages
    # The logo is on the frame of each milestone, and not yet on the last frame.
    last = milestones[0]["last_frame"]
    frames = [item["frame"] for item in milestones]
    assert frames == [int(round(fraction * last)) for fraction in expected], frames
    assert frames == sorted(frames) and 0 < frames[0] and frames[-1] < last, frames
