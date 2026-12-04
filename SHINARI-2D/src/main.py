import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

# ────────────────────────────────────────────────────────────
# Set numerical-library thread defaults before importing scientific packages.
# These libraries may read thread settings when their runtimes initialize.
# A default of one thread limits nested parallelism when batch workers run
# concurrently. SHINARI_BLAS_THREADS supplies the default for unset variables;
# existing library-specific values take precedence through setdefault().
# OpenCV's setNumThreads() controls a separate threading setting.
# ────────────────────────────────────────────────────────────
_BLAS_THREADS = os.environ.get("SHINARI_BLAS_THREADS", "1").strip() or "1"
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _BLAS_THREADS)

# pythonw has no console for reporting a PySide6 import failure. Attempt a
# Windows-native error dialog before re-raising, even when Qt cannot load.
# Use Japanese and English because language preferences are not loaded yet.
try:
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox, QSplashScreen, QWidget
except Exception as _qt_exc:  # pragma: no cover - last-resort safety net for a broken environment
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                None,
                "SHINARI-2D を起動できませんでした（PySide6 の読み込みに失敗）。\n"
                "setup.bat を実行して環境を修復してください。\n\n"
                "SHINARI-2D failed to start (could not load PySide6).\n"
                "Run setup.bat to repair the environment.",
                "SHINARI-2D 起動エラー / startup error",
                0x10,  # MB_ICONERROR
            )
        except Exception:
            pass
    raise

from src.i18n import get_language, load_preference, set_language, tr
from src.gui.user_errors import (
    GENERAL as ERROR_GENERAL, STARTUP as ERROR_STARTUP, user_error_message,
)

# Window modules load cv2, numpy, matplotlib and other scientific packages.
# Import them inside main(), after showing the splash, so the user receives
# startup feedback before those imports. Actual startup time depends on the
# environment. The modules imported above must not load those packages
# indirectly either: tests/test_startup_splash.py imports this module in a
# separate process and checks which packages that loaded.
# tests/test_gui_smoke_mid_sequence.py::
# test_main_defers_heavy_import_for_splash checks for direct app_window imports
# at module level.


# Use the icon placed at the repository root as the Qt application icon.
# `__file__` = .../src/main.py -> parent.parent = repository root.
# The Windows taskbar prefers a multi-resolution .ico, so icon.ico is
# preferred, falling back to icon.png if absent.
_ROOT: Path = Path(__file__).resolve().parent.parent
ICON_PATH: Path = (_ROOT / "icon.ico") if (_ROOT / "icon.ico").exists() else (_ROOT / "icon.png")

# Bundled synthetic sample: an analytically prescribed displacement field
# rendered with the SHINARI Blue Glow colormap for the official logo. Opened
# automatically until successful display of this revision has been recorded;
# see _maybe_load_sample_project.
SAMPLE_PROJECT_PATH: Path = _ROOT / "samples" / "SHINARI-Logo-2D.dicproj"

# One-shot flag storage. Same file as the language/theme preferences
# (config/app_preferences.json; src/i18n.py and src/gui/theme.py keep their
# own path constants for the same file by existing convention).
_SAMPLE_PREF_PATH: Path = _ROOT / "config" / "app_preferences.json"
_SAMPLE_FLAG_KEY = "sample_loaded"
_SAMPLE_REVISION_KEY = "sample_loaded_revision"
# Revision 1 wrote the flag before the project finished opening, so it does not
# show that the sample was displayed.  Revision 2 was also written by versions
# that did not yet show the sample as the logo.  Revision 3 is written only after
# the results, settings, and view of the sample have been restored successfully.
_SAMPLE_REVISION = 3

# AppUserModelID for the Windows taskbar icon/grouping.
# Without setting this explicitly, when launched via pythonw.exe, Windows
# associates the taskbar button with the host process's (pythonw.exe) ID and
# shows the Python icon instead.
APP_USER_MODEL_ID = "SHINARI-2D.DIC.Analysis"


def _set_windows_app_user_model_id() -> None:
    """Set the AppUserModelID so the Windows taskbar icon is this app's own.

    Call before creating the QApplication / showing any window. Does nothing
    on non-Windows platforms.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            APP_USER_MODEL_ID
        )
    except Exception:
        logging.getLogger("shinari").debug(
            "AppUserModelID の設定に失敗（無視して継続）", exc_info=True
        )


def _configure_logging() -> Path | None:
    # pythonw has no stderr. A locked/unwritable temporary log must not prevent
    # the application from reaching its first window or its error handler.
    handlers = [logging.StreamHandler(sys.stderr)] if sys.stderr is not None else []
    log_path = None
    log_error = None
    try:
        log_dir = Path(tempfile.gettempdir()) / "shinari"
        log_dir.mkdir(parents=True, exist_ok=True)
        candidate = log_dir / "shinari.log"
        handlers.append(logging.FileHandler(candidate, encoding="utf-8"))
        log_path = candidate
    except (OSError, ValueError) as exc:
        log_error = exc
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers or [logging.NullHandler()],
    )
    if log_error is not None:
        logging.getLogger("shinari").warning(
            "Log-file creation failed; continuing without a file log: %s",
            type(log_error).__name__,
        )
    return log_path


# Startup splash (keep a module-level reference so it can be hidden from the excepthook)
_SPLASH: "QSplashScreen | None" = None

# Keep the Qt base translator alive for the lifetime of QApplication.  Our
# application strings use src.i18n.tr(), while native QMessageBox and
# QDialogButtonBox labels (Yes/No/Cancel/Close, etc.) come from Qt itself.
_QT_BASE_TRANSLATOR = None

# Retain the splash's QMovie for progress updates and explicit cleanup
# after the main window is ready.
_SPLASH_MOVIE = None

# Logo frames selected by startup progress, with timed playback paused.
# The bundled GIF has no NETSCAPE loop extension: QMovie.loopCount() is 0
# (no repeats). Frame selection here does not rely on the GIF's timing.
_SPLASH_GIF_PATH: Path = _ROOT / "assets" / "logo" / "SHINARI-2D-loading.gif"

# Each logo frame passed on the way to a new milestone stays visible for this
# long, so the logo brightens in steps the eye can follow instead of jumping.
# The total is bounded: startup never spends more than the budget on it.
_SPLASH_FRAME_DWELL_S = 0.020
_SPLASH_DWELL_BUDGET_S = 0.5
_splash_dwell_spent_s = 0.0


class _StartupSplash(QSplashScreen):
    """Splash screen that appears as soon as show() is called.

    QSplashScreen.event() answers QEvent.Show by waiting until the splash
    window is visible, for up to one second. This wait can delay the first
    visible card. Passing the event to QWidget skips the visibility wait;
    painting is still handled by QSplashScreen.
    """

    def event(self, event):  # noqa: N802 (Qt override)
        if event.type() == QEvent.Type.Show:
            return QWidget.event(self, event)
        return super().event(event)


def apply_saved_ui_preferences(app: QApplication) -> None:
    """Apply the saved language, theme and Qt standard-button translation.

    Shared by the main application (``main()``) and the standalone
    image-processing window (``scripts/preprocess_app.py``, opened by
    ``Start_Preprocess.bat``).  Call it right after creating the
    ``QApplication`` and before building any window, so that ``tr()``, the
    theme colors and Qt's standard buttons already follow the preferences
    saved in ``config/app_preferences.json`` ("takes effect on restart").
    """
    set_language(load_preference())
    from src.gui import theme as _theme
    _theme.set_theme(_theme.load_theme_preference())
    _install_qt_base_translator(app)


def _install_qt_base_translator(app: QApplication) -> bool:
    """Localize Qt's standard buttons to the selected application language."""
    global _QT_BASE_TRANSLATOR
    _QT_BASE_TRANSLATOR = None
    language = get_language()
    if language not in ("ja", "fr"):
        # English is Qt's own language.
        return True

    from PySide6.QtCore import QLibraryInfo, QTranslator

    translator = QTranslator(app)
    translations_dir = QLibraryInfo.path(
        QLibraryInfo.LibraryPath.TranslationsPath
    )
    if language == "fr":
        loaded = translator.load("qtbase_fr", translations_dir)
        failure = "Qt標準ボタンの仏語翻訳を読み込めませんでした: %s"
    else:
        loaded = translator.load("qtbase_ja", translations_dir)
        failure = "Qt標準ボタンの日本語翻訳を読み込めませんでした: %s"
    if not loaded:
        logging.getLogger("shinari").warning(failure, translations_dir)
        return False
    app.installTranslator(translator)
    _QT_BASE_TRANSLATOR = translator
    return True


def _make_splash() -> QSplashScreen:
    """Build startup feedback before importing the main window modules.

    The logo uses assets/logo/SHINARI-2D-loading.gif as a sequence of frames.
    Timed playback stays paused; _splash_progress() selects a frame at each
    startup milestone and processes events to refresh the display.
    _paint_card() redraws the title, acronym and border with each logo frame.
    A missing or unreadable GIF falls back to icon.png; if that image is also
    unavailable, the splash still displays its text.
    """
    global _splash_dwell_spent_s
    _splash_dwell_spent_s = 0.0
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QMovie, QPainter, QPixmap

    from src.gui import theme

    w, h = 460, 285

    def _paint_card(logo_pm: "QPixmap | None") -> QPixmap:
        """Render the splash text, border and optional logo pixmap."""
        pm = QPixmap(w, h)
        pm.fill(QColor(theme.c("bg_panel")))
        painter = QPainter(pm)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            # Logo (still works with text alone if absent)
            if logo_pm is not None and not logo_pm.isNull():
                scaled = logo_pm.scaled(
                    96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                painter.drawPixmap((w - scaled.width()) // 2, 28, scaled)
            painter.setPen(QColor(theme.c("text_primary")))
            f = QFont()
            f.setPointSize(20)
            f.setBold(True)
            painter.setFont(f)
            painter.drawText(0, 126, w, 36, Qt.AlignHCenter | Qt.AlignVCenter,
                             "SHINARI-2D")
            # The SHINARI acronym expansion -- the software's full name, shown at every launch.
            painter.setPen(QColor(theme.c("text_muted")))
            f2 = QFont()
            f2.setPointSize(9)
            painter.setFont(f2)
            painter.drawText(
                28, 166, w - 56, 48,
                Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
                "Software Harnessing Images for Numerical Analysis and Result Interpretation")
            f3 = QFont()
            f3.setPointSize(8)
            painter.setFont(f3)
            painter.drawText(0, 226, w, 20, Qt.AlignHCenter | Qt.AlignVCenter,
                             "2D Digital Image Correlation")
            painter.setPen(QColor(theme.c("border_input")))
            painter.drawRect(0, 0, w - 1, h - 1)
        finally:
            painter.end()
        return pm

    movie = None
    if _SPLASH_GIF_PATH.exists():
        candidate = QMovie(str(_SPLASH_GIF_PATH))
        if candidate.isValid():
            movie = candidate

    if movie is None:
        # Fall back to a static icon when the GIF cannot be loaded.
        logo_pm = None
        icon_png = _ROOT / "icon.png"
        if icon_png.exists():
            static_pm = QPixmap(str(icon_png))
            if not static_pm.isNull():
                logo_pm = static_pm
        splash = _StartupSplash(_paint_card(logo_pm))
    else:
        global _SPLASH_MOVIE
        _SPLASH_MOVIE = movie   # GC guard (see the comment at the definition)
        # Playback follows loading progress. The movie does not free-run on its
        # own timer (a fast machine can finish loading before the GIF plays);
        # main() advances it via _splash_progress() at load milestones, so the
        # last frame is displayed when the main window is ready. Start the
        # decoder, then pause timed playback; CacheAll retains decoded frames
        # for subsequent jumpToFrame() calls.
        movie.setCacheMode(QMovie.CacheMode.CacheAll)
        movie.start()
        movie.setPaused(True)
        movie.jumpToFrame(0)    # decode frame 0 synchronously for the initial card
        splash = _StartupSplash(_paint_card(movie.currentPixmap()))

        def _on_frame(_index: int) -> None:
            try:
                splash.setPixmap(_paint_card(movie.currentPixmap()))
            except RuntimeError:
                # The splash's C++ object is already gone (test teardown etc.)
                movie.stop()

        movie.frameChanged.connect(_on_frame)

    splash.showMessage(
        tr("起動しています…"),
        Qt.AlignBottom | Qt.AlignHCenter, QColor(theme.c("accent_bright")),
    )
    return splash


def _splash_message(text: str) -> None:
    """Update the splash's bottom message (no-op if the splash doesn't exist)."""
    if _SPLASH is None:
        return
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor

    from src.gui import theme
    _SPLASH.showMessage(text, Qt.AlignBottom | Qt.AlignHCenter,
                        QColor(theme.c("accent_bright")))
    app = QApplication.instance()
    if app is not None:
        app.processEvents()


def _splash_progress(fraction: float) -> None:
    """Advance the splash logo to the frame of a startup milestone.

    Clamp the dimensionless fraction to 0.0-1.0 and select the nearest frame,
    where 0.0 is the first frame and 1.0 is the last. The fractions represent
    estimated startup milestones, as listed in main(); they are not measured
    work proportions or elapsed or remaining time during this run.

    The frames between the displayed one and the selected one are shown in
    order, each for _SPLASH_FRAME_DWELL_S, so the logo brightens step by step.
    Over the whole startup these waits add up to at most
    _SPLASH_DWELL_BUDGET_S; after that the logo moves straight to the selected
    frame. Showing the selected frame itself never waits.
    No-op when the splash or the GIF is absent.
    """
    if _SPLASH is None or _SPLASH_MOVIE is None:
        return
    from PySide6.QtWidgets import QApplication

    global _splash_dwell_spent_s
    movie = _SPLASH_MOVIE
    app = QApplication.instance()
    n = movie.frameCount()
    if n > 0:
        f = min(1.0, max(0.0, float(fraction)))
        target = int(round(f * (n - 1)))
        # Walk through the frames between the displayed one and the target.
        for frame in range(movie.currentFrameNumber() + 1, target):
            budget_left = _SPLASH_DWELL_BUDGET_S - _splash_dwell_spent_s
            if budget_left <= 0.0:
                break
            started = time.perf_counter()
            movie.jumpToFrame(frame)
            if app is not None:
                app.processEvents()
            # Painting the frame counts toward its time on screen, and the
            # last wait is cut short so that the total stays within the budget.
            remaining = (min(_SPLASH_FRAME_DWELL_S, budget_left)
                         - (time.perf_counter() - started))
            if remaining > 0.0:
                time.sleep(remaining)
            _splash_dwell_spent_s += time.perf_counter() - started
        movie.jumpToFrame(target)
    if app is not None:
        app.processEvents()


def _close_splash(window=None) -> None:
    """Stop the logo decoder and release startup feedback on every exit path."""
    global _SPLASH, _SPLASH_MOVIE
    movie, splash = _SPLASH_MOVIE, _SPLASH
    _SPLASH_MOVIE = None
    _SPLASH = None
    if movie is not None:
        movie.stop()
    if splash is not None:
        if window is not None:
            splash.finish(window)
        else:
            splash.close()


def _sample_already_loaded() -> bool:
    """True only after this sample revision was displayed successfully.

    A missing config/app_preferences.json alone does not establish a first
    launch. Saving either preferences or sample display state creates it.
    The old boolean flag is ignored because earlier builds wrote it before the
    project had loaded, so a failed attempt could be recorded as success.
    """
    try:
        data = json.loads(_SAMPLE_PREF_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    revision = data.get(_SAMPLE_REVISION_KEY)
    return type(revision) is int and revision >= _SAMPLE_REVISION


def _mark_sample_loaded() -> bool:
    """Record atomically that the sample was displayed, keeping all other keys.

    Returns True on success and False on OSError (for example, when the install
    directory under Program Files is not writable), so a failed write cannot
    abort startup.  An existing malformed preference file is not overwritten:
    the sample stays visible for this run and is retried next time."""
    try:
        loaded = json.loads(_SAMPLE_PREF_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = {}
    except (OSError, ValueError):
        logging.getLogger("shinari").warning(
            "初回起動状態を読み取れないため既存設定を変更しません",
            exc_info=True,
        )
        return False
    else:
        if not isinstance(loaded, dict):
            logging.getLogger("shinari").warning(
                "初回起動状態が辞書形式でないため既存設定を変更しません"
            )
            return False
        data = loaded
    data[_SAMPLE_FLAG_KEY] = True
    data[_SAMPLE_REVISION_KEY] = _SAMPLE_REVISION
    tmp: Path | None = None
    try:
        _SAMPLE_PREF_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            dir=str(_SAMPLE_PREF_PATH.parent),
            prefix=".app_preferences_",
            suffix=".tmp",
        )
        tmp = Path(temp_name)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, _SAMPLE_PREF_PATH)
    except OSError:
        logging.getLogger("shinari").warning(
            "初回サンプルの表示済み状態を保存できません",
            exc_info=True,
        )
        return False
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                logging.getLogger("shinari").debug(
                    "初回起動状態の一時ファイルを削除できません: %s",
                    tmp,
                    exc_info=True,
                )
    return True


def _maybe_load_sample_project(window, logger: logging.Logger) -> None:
    """Open the bundled synthetic sample until successful display is recorded.

    samples/SHINARI-Logo-2D.dicproj contains analytically prescribed motion,
    not displacement recovered by image correlation. It demonstrates the
    results and strain heatmap in a populated window. Once successful display
    of this revision is saved, later launches skip automatic sample loading.
    Failed loading or preference writes leave the sample eligible for retry.
    """
    if _sample_already_loaded():
        return
    if not SAMPLE_PROJECT_PATH.is_file():
        logger.warning(
            "サンプルプロジェクトが見つかりません: %s", SAMPLE_PROJECT_PATH)
        return
    mw = window.current_main_window()
    if mw is None:
        return
    logger.info("初回起動: 合成サンプルを自動読込 %s", SAMPLE_PROJECT_PATH)
    token = object()
    expected_path = os.path.normcase(os.path.abspath(SAMPLE_PROJECT_PATH))
    handled = False

    def _show_status(message: str) -> None:
        try:
            mw.statusBar().showMessage(message, 0)
        except Exception:
            logger.debug("初回サンプルの状態表示に失敗", exc_info=True)

    def _completed(
        completed_token: object,
        completed_path: str,
        success: bool,
    ) -> None:
        nonlocal handled
        if (
            handled
            or completed_token is not token
            or os.path.normcase(os.path.abspath(completed_path))
            != expected_path
        ):
            return
        handled = True
        try:
            mw.project_load_finished.disconnect(_completed)
        except (RuntimeError, TypeError):
            pass
        if not success:
            logger.warning(
                "初回サンプルを完全に復元できなかったため次回起動で再試行します"
            )
            _show_status(tr(
                "同梱サンプルを開けませんでした。アプリは使用できます。"
                "次回起動時に再試行します。"
            ))
            return
        marked = _mark_sample_loaded()
        enable_choice = getattr(window, "enable_initial_profile_choice", None)
        if enable_choice is not None:
            enable_choice()
        if marked:
            _show_status(tr(
                "同梱サンプルを読み込みました: {name}"
                "（数式で与えた変位から、体積一定を仮定して推定した奥行き方向ひずみを表示）"
            ).format(name=SAMPLE_PROJECT_PATH.name))
            return
        _show_status(tr(
            "同梱サンプルを表示しましたが、表示済み状態を保存できませんでした。"
            "次回起動時にも開く可能性があります。"
        ))

    try:
        mw.project_load_finished.connect(_completed)
        # Treat the bundled sample as a template, not as the user's save target.
        # Ctrl+S therefore opens Save As and never overwrites the installation.
        # Opening the user's own input on this tab then starts from the
        # new-tab analysis settings instead of the sample's.
        started = mw._load_project_path(
            str(SAMPLE_PROJECT_PATH),
            bind_save_path=False,
            completion_token=token,
            bundled_sample=True,
        )
    except Exception:
        logger.exception("初回サンプルの読込要求を開始できませんでした")
        started = False
    if not started and not handled:
        try:
            mw.project_load_finished.disconnect(_completed)
        except (RuntimeError, TypeError):
            pass


def _install_excepthook(app: QApplication) -> None:
    """Notify the user of uncaught Python-level exceptions via QMessageBox."""
    def hook(exc_type, exc_value, exc_tb):
        logging.getLogger("shinari").exception(
            "未捕捉例外", exc_info=(exc_type, exc_value, exc_tb)
        )
        try:
            # Close the splash first if it's still showing, or it would hide the error dialog
            _close_splash()
        except Exception:
            pass
        try:
            QMessageBox.critical(
                None, tr("予期しないエラー"),
                user_error_message(exc_value, context=ERROR_GENERAL),
            )
        except Exception:
            pass
        sys.__excepthook__(exc_type, exc_value, exc_tb)
    sys.excepthook = hook


def _prepare_first_launch(window, logger: logging.Logger) -> None:
    """Show the sample first, then offer a mode choice at the next opening."""
    sample_previously_shown = _sample_already_loaded()
    _maybe_load_sample_project(window, logger)
    if sample_previously_shown:
        window.enable_initial_profile_choice(prompt_now=True)


def main():
    log_path = _configure_logging()
    logger = logging.getLogger("shinari")
    logger.info("起動: log=%s", log_path)

    # Set AppUserModelID before creating the QApplication (taskbar icon workaround)
    _set_windows_app_user_model_id()

    app = QApplication(sys.argv)
    # Apply the language and theme preferences ("takes effect on restart"
    # scheme) and Qt's standard-button translation before the splash and
    # MainWindow build any text, QSS or inline colors.  The standalone
    # image-processing window (scripts/preprocess_app.py) calls the same
    # function.
    apply_saved_ui_preferences(app)
    from src.gui import theme as _theme
    logger.info("言語: %s", get_language())
    logger.info("テーマ: %s", _theme.current_theme().id)
    _install_excepthook(app)

    # Display startup feedback before loading the scientific packages and
    # main window modules.
    global _SPLASH
    _SPLASH = _make_splash()
    _SPLASH.show()
    app.processEvents()

    # App icon (taskbar and title bar on Windows)
    if ICON_PATH.exists():
        app.setWindowIcon(QIcon(str(ICON_PATH)))
    else:
        logger.warning("アイコンが見つかりません: %s", ICON_PATH)

    _splash_message(tr("モジュールを読み込んでいます…"))
    # ShellWindow hosts one MainWindow per project tab, and its module imports
    # every package listed below. Importing the large ones here first, one
    # stage at a time, adds no work and lets the splash advance at each
    # boundary. Each milestone fraction is close to the share of the startup
    # time that had passed at that boundary when startup was timed with the
    # program files already in the operating system's file cache. The
    # fractions sit slightly ahead of those shares, because the early stages
    # take a larger share when startup is slow.
    import numpy  # noqa: F401
    _splash_progress(0.06)
    import cv2  # noqa: F401
    _splash_progress(0.09)
    import matplotlib  # noqa: F401
    import matplotlib.backends.backend_qtagg  # noqa: F401  (the backend the GUI canvases use)
    _splash_progress(0.21)
    import scipy.ndimage  # noqa: F401
    _splash_progress(0.34)
    import scipy.interpolate  # noqa: F401
    _splash_progress(0.49)
    import scipy.signal  # noqa: F401
    _splash_progress(0.6)
    import src.core  # noqa: F401  (DIC engine and image/project input and output)
    _splash_progress(0.63)
    from src.gui.shell_window import ShellWindow
    _splash_progress(0.87)

    _splash_message(tr("画面を構築しています…"))
    window = ShellWindow()
    # Scan/delete in a background thread, never in the opening or frame path.
    from src.gui.display_cache_ui import request_disk_cache_cleanup
    request_disk_cache_cleanup()
    _splash_progress(0.97)
    # Reflect the log path in the status bar (of the active tab's MainWindow)
    try:
        mw = window.current_main_window()
        if mw is not None:
            if log_path is not None:
                mw._lbl_status_log.setText(tr('ログ: {path}').format(path=log_path))
            else:
                mw._lbl_status_log.setText(tr("ログ保存なし"))
                mw._lbl_status_log.setToolTip(tr(
                    "動作記録を保存できませんでした。アプリは使用できます。\n"
                    "一時保存先の空き容量と書き込み権限を確認してください。"
                ))
    except AttributeError:
        pass
    _splash_progress(1.0)               # show the final logo frame
    # Start maximized (not fullscreen -- the title bar stays). ShellWindow's
    # resize(1320, 880) is kept by Qt as the normal geometry, i.e. the size the
    # window returns to when the user un-maximizes it.
    window.showMaximized()
    _close_splash(window)

    # Open the bundled synthetic sample if successful display of its
    # revision has not been recorded in config/app_preferences.json.
    _prepare_first_launch(window, logger)

    sys.exit(app.exec())


def _run_entrypoint() -> int:
    """Make Python-level startup failures visible even before Qt is ready."""
    try:
        main()
    except Exception as exc:
        logging.getLogger("shinari").exception("Application startup failed")
        message = user_error_message(exc, context=ERROR_STARTUP)
        notified = False
        try:
            _close_splash()
            if QApplication.instance() is not None:
                QMessageBox.critical(None, tr("起動できませんでした"), message)
                notified = True
            elif sys.platform == "win32":
                import ctypes
                notified = bool(ctypes.windll.user32.MessageBoxW(
                    None, message, "SHINARI-2D startup error", 0x10,
                ))
        except Exception:
            # A supervising launcher can still detect exit 1 if even native
            # desktop notification is unavailable (e.g. a noninteractive job).
            pass
        if notified:
            try:
                if sys.stderr is not None:
                    print("SHINARI_STARTUP_ERROR_NOTIFIED", file=sys.stderr, flush=True)
            except (OSError, ValueError):
                pass
            marker = os.environ.get("SHINARI_STARTUP_ERROR_NOTIFIED_FILE")
            if marker:
                try:
                    # Never replace an existing file, even if an environment
                    # variable was supplied outside the supervising launcher.
                    with Path(marker).open("x", encoding="ascii") as stream:
                        stream.write("notified\n")
                except OSError:
                    pass
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_run_entrypoint())
