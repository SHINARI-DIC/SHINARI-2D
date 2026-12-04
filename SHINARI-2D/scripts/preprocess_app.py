r"""preprocess_app.py
====================

画像処理画面を単独で起動するスクリプト。
処理エンジンは ``src/preprocess``、画面は ``src/gui/preprocess`` にある。
本体アプリの［画像処理］タブの［画像処理画面を起動…］からも同じ画面を開ける。
単独起動では保存した言語・テーマを読み込む。本体から開く場合は起動中の本体に従う。

通常は展開先の ``SHINARI-2D`` フォルダにある ``Start_Preprocess.bat`` から起動する。直接実行する場合は、
そのフォルダ（``Start_Preprocess.bat`` のあるフォルダ）で Windows PowerShell を開き、セットアップで
必要な依存パッケージを導入した次の Python 環境を使う::

    & "$env:LOCALAPPDATA\SHINARI-2D\venv\Scripts\python.exe" .\scripts\preprocess_app.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# スクリプトの直接実行時に src パッケージを参照できるようにする。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from PySide6.QtWidgets import QApplication

from src.main import apply_saved_ui_preferences
from src.gui.preprocess.main_window import MainWindow
from src.gui.styles import get_app_style
from src.gui.widgets import install_wheel_guard


def create_window(app: QApplication) -> MainWindow:
    """Apply the saved preferences to ``app`` and build the window.

    Apply the saved language, theme and Qt button translations before
    creating the window and its stylesheet. The main application uses the
    same initialization function.
    """
    apply_saved_ui_preferences(app)
    app.setApplicationName("Image Preprocessing")
    app.setStyleSheet(get_app_style())
    install_wheel_guard(app)
    return MainWindow()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    app = QApplication(sys.argv)
    win = create_window(app)
    win.show()

    # コマンドライン引数で初期ファイルを開く
    if len(sys.argv) > 1:
        win._load_source(sys.argv[1])

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
