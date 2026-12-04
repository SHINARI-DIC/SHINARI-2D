"""Test multipage TIFF input, numeric PNG ordering, and file-choice cancellation.

File dialogs are stubbed; image loading uses temporary synthetic files.
"""

import cv2
import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src import i18n


@pytest.fixture(autouse=True)
def fail_on_unexpected_message_box(monkeypatch):
    def unexpected_dialog(*args, **kwargs):
        pytest.fail(f"Unexpected input dialog: {args[1:]}")

    for name in ("critical", "warning", "information", "question"):
        monkeypatch.setattr(QMessageBox, name, unexpected_dialog)


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("suffix", [".tif", ".tiff"])
def test_open_file_dialog_loads_a_multipage_tiff(
    main_window, monkeypatch, tmp_path, language, suffix,
):
    monkeypatch.setattr(i18n, "_LANG", language)
    target = tmp_path / ("recording" + suffix)
    frames = np.stack([
        np.full((24, 32), value, dtype=np.uint8) for value in (20, 40, 60)
    ])
    tifffile.imwrite(target, frames, photometric="minisblack")
    dialog_calls = []

    def select_file(parent, title, start, file_filter):
        dialog_calls.append((title, file_filter))
        return str(target), ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", select_file)
    main_window._load_video()

    assert len(dialog_calls) == 1
    title, file_filter = dialog_calls[0]
    assert "TIFF" in title
    for extension in ("*.avi", "*.mp4", "*.mov", "*.mkv", "*.tif", "*.tiff"):
        assert extension in file_filter.split(";;")[0]
    assert main_window._loader.source_path == target
    assert main_window._loader.total_frames() == 3
    np.testing.assert_array_equal(main_window._loader.get_frame(2), frames[2])


def test_open_image_folder_loads_png_sequence_in_numeric_order(
    main_window, monkeypatch, tmp_path,
):
    for number, value in ((10, 80), (2, 40), (1, 20)):
        image = np.full((24, 32), value, dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / f"frame{number}.png"), image)
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path)
    )

    main_window._load_folder()

    assert main_window._loader.source_path == tmp_path
    assert main_window._loader.total_frames() == 3
    assert [int(main_window._loader.get_frame(i)[0, 0]) for i in range(3)] == [20, 40, 80]


def test_cancelled_file_dialog_preserves_current_input(
    main_window, monkeypatch, tmp_path,
):
    for index in range(2):
        image = np.full((24, 32), 20 + index, dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / f"frame{index}.png"), image)
    main_window._load_media_path(tmp_path)
    previous_loader = main_window._loader
    assert previous_loader is not None
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: ("", ""))

    main_window._load_video()

    assert main_window._loader is previous_loader


def test_video_tooltip_states_8bit(main_window):
    expected = i18n.tr(
        "AVI / MP4 / MOV / MKV の動画（8 bitで読み込みます）、または複数ページTIFFを開きます。\n"
        "ファイルをこの画面へドラッグ＆ドロップしても開けます。"
    )
    assert main_window._btn_load_video.toolTip() == expected
    assert main_window._btn_load_video.toolTip().count("\n") == 1


def test_batch_input_mode_tooltip_states_8bit(main_window):
    expected = i18n.tr(
        "動画: 親フォルダ直下の.avi/.mp4/.mov/.mkvを1ジョブずつ解析します（8 bitで読み込みます）。\n"
        "TIF シーケンス: 親フォルダ直下のサブフォルダ（それぞれに.tif/.tiffがあるもの）を1ジョブずつ解析します。\n"
        "マルチページ TIFF: フォルダ直下の.tif/.tiffファイル（1ファイルに複数ページ）を1ジョブずつ解析します。\n"
        "単ページの.tif（連番画像の1枚）は自動で除外されます。"
    )
    assert main_window._batch_panel._combo_input_mode.toolTip() == expected
    assert main_window._batch_panel._combo_input_mode.toolTip().count("\n") == 3
