"""Check selected manual guidance, limitations, and references in Japanese and English."""

import errno
from html import unescape
from pathlib import Path
import re

import pytest

from src import i18n
from src.gui.help_text import get_help
from src.gui.user_errors import SAVE_FILE, user_error_message


def _text(kind, language):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", get_help(kind, language))).split())


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_explains_gpu_startup_timeout_without_auto_cpu_fallback(language):
    text = _text("detailed", language)
    expected = {
        "ja": ("GPUの起動確認は最大2分", "その間も停止できます",
               "［自動］でもCPUへ切り替えず", "［CPUのみ］を明示"),
        "en": ("GPU start-up check waits for up to 2 minutes",
               "you can stop it while waiting", "does not switch to the CPU, even in Auto",
               "explicitly select CPU only"),
    }
    assert all(phrase in text for phrase in expected[language])


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("error", [
    OSError(errno.ENOSPC, "disk full"),
    PermissionError(errno.EACCES, "denied"),
    OSError(errno.EROFS, "read only"),
    MemoryError(),
    OSError(errno.EIO, "device operation failed"),
])
def test_manual_names_existing_failure_categories(monkeypatch, language, error):
    monkeypatch.setattr(i18n, "_LANG", language)
    cause = user_error_message(error, context=SAVE_FILE).splitlines()[0]
    assert cause in _text("detailed", language)


@pytest.mark.parametrize("language", ["ja", "en"])
def test_first_five_troubleshooting_rows_quote_the_displayed_first_lines(monkeypatch, language):
    """Chapter 30 says its first five rows quote the message; keep that true."""
    monkeypatch.setattr(i18n, "_LANG", language)
    html = get_help("detailed", language)
    section = html.split('<a name="sec-30"></a>', 1)[1].split('<a name="sec-', 1)[0]
    cells = re.findall(r"<tr>\s*<td>(.*?)</td>", section, flags=re.S)
    quoted = [" ".join(unescape(re.sub(r"<[^>]+>", " ", cell)).split()) for cell in cells[:5]]
    displayed = [
        user_error_message(error, context=SAVE_FILE).splitlines()[0]
        for error in (
            OSError(errno.ENOSPC, "disk full"),
            PermissionError(errno.EACCES, "denied"),
            OSError(errno.EROFS, "read only"),
            MemoryError(),
            OSError(errno.EIO, "device operation failed"),
        )
    ]
    assert quoted == displayed


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_names_the_displacement_threshold_checkbox_as_displayed(monkeypatch, language):
    """The display-settings paragraph must use the checkbox's real label."""
    monkeypatch.setattr(i18n, "_LANG", language)
    source = (Path(__file__).resolve().parents[1] / "src" / "gui" / "app_window.py").read_text(
        encoding="utf-8"
    )
    assert 'QCheckBox(tr("移動下限以上の点のみ表示"))' in source
    assert 'tr("移動下限 [px]:")' in source
    text = _text("detailed", language)
    checkbox = i18n.tr("移動下限以上の点のみ表示")
    threshold = i18n.tr("移動下限 [px]:")
    if language == "en":
        assert checkbox != "移動下限以上の点のみ表示"
    assert checkbox in text
    assert threshold in text
    obsolete = {
        "ja": ("動いている枠のみ表示", "サブセット枠だけを描く"),
        "en": ("Show moving frames only",),
    }
    assert not any(phrase in text for phrase in obsolete[language])
    # The threshold hides subset-center crosses, not images (frames).
    expected = {
        "ja": ("サブセット中心の十字だけを描きます",),
        "en": ("only the subset-center crosses",),
    }
    assert all(phrase in text for phrase in expected[language])


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_separates_destination_storage_from_setup_storage(language):
    text = _text("detailed", language)
    system_drive = {"ja": "Cドライブ", "en": "C:"}[language]
    for token in ("%LOCALAPPDATA%", "%TEMP%", system_drive):
        assert token in text
    expected = {
        "ja": ("保存先と同じドライブ", "どちらも通常はCドライブにあります"),
        "en": ("drive that holds the destination", "Both are usually on the C: drive"),
    }
    assert all(phrase in text for phrase in expected[language])


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_does_not_require_a_log_that_could_not_be_created(language):
    text = _text("detailed", language)
    expected = {
        "ja": ("ログを作れない場合", "表示されたエラー文", "最後に行った操作"),
        "en": ("If a log cannot be created", "displayed error message", "last operation"),
    }
    assert all(phrase in text for phrase in expected[language])


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_contains_correction_and_new_tab_instructions(language):
    text = _text("detailed", language)
    obsolete = {
        "ja": "補正トグルを OFF にすれば即座に元に戻せる",
        "en": "Turning the correction toggle OFF instantly reverts",
    }
    assert obsolete[language] not in text
    expected = {
        "ja": ("生の結果のヒートマップと比べます", "新しい空のプロジェクトタブ", "プロジェクト読込"),
        "en": ("compare with the raw heatmap", "new empty project tab", "Load project"),
    }
    assert all(phrase in text for phrase in expected[language])


@pytest.mark.parametrize("language", ["ja", "en"])
def test_quick_manual_references_chapter_17_without_local_anchor(language):
    html = get_help("simple", language)
    assert 'href="#sec-17"' not in html  # detailed chapter is not a local quick-manual anchor
    assert "§26" not in html


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_states_that_vector_density_thins_both_axes(language):
    text = _text("detailed", language)
    expected = {
        "ja": "矢印を縦横それぞれ N 点ごとに描きます",
        "en": "Draws an arrow at every N th point in each row and column",
    }
    assert expected[language] in text


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_describes_strain_source_and_search_edge_rejection(language):
    text = _text("detailed", language)
    expected = {
        "ja": ("保存された4つの変位勾配にも時系列フィルタを掛け", "端にピークが来た測定点は欠測になります",
               "サンプリング周波数の1/10–1/20"),
        "en": ("the filter also runs on the four stored displacement gradients",
               "A measurement point with its peak on that edge becomes a missing value",
               "1/10–1/20 of the sampling frequency"),
    }
    assert all(phrase in text for phrase in expected[language])
    obsolete = {
        "ja": ("変位が 15px で飽和", "局所変位構造が完全に消えます"),
        "en": ("makes the displacement saturate at 15 px", "wipes out 50–200 px structures"),
    }
    assert not any(phrase in text for phrase in obsolete[language])


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_describes_centered_average_windows_and_boundaries(language):
    text = _text("detailed", language)
    expected = {
        "ja": (
            "奇数枚は現在の画像を中心に前後同数を使い",
            "偶数枚は未来側を1枚多く使います",
            "先頭と末尾では利用できる画像だけを平均します",
        ),
        "en": (
            "an odd count uses equal numbers of past and future images",
            "an even count uses one more future image",
            "At the beginning and end, only available images are averaged",
        ),
    }
    assert all(phrase in text for phrase in expected[language])
    obsolete = {
        "ja": "偶数枚ではプレビューと書き出し",
        "en": "An even count can use different image windows",
    }
    assert obsolete[language] not in text


@pytest.mark.parametrize("count,windows", [
    (3, ((0, 1), (0, 1, 2), (1, 2, 3), (2, 3, 4),
         (3, 4, 5), (4, 5, 6), (5, 6))),
    (4, ((0, 1, 2), (0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5),
         (3, 4, 5, 6), (4, 5, 6), (5, 6))),
])
def test_manual_centered_average_description_matches_preview_and_export(count, windows):
    """Check the documented windows with actual preview and export calculations."""
    import numpy as np

    from src.gui.preprocess.main_window import MainWindow
    from src.preprocess.pipeline import ProcessingPipeline
    from src.preprocess.stack_io import ImageStack
    from src.preprocess.steps.temporal_average import TemporalAverageStep

    # Use the real preview helpers without constructing a window or Qt worker.
    # Neither optional fixed-pattern processing nor CLAHE is in this pipeline.
    class PreviewContext:
        _get_or_compute_fp_state = MainWindow._get_or_compute_fp_state
        _get_or_compute_clahe_range = MainWindow._get_or_compute_clahe_range

    images = np.square(np.arange(7, dtype=np.float32))[:, None, None]
    stack = ImageStack(images)
    step = TemporalAverageStep(n_frames=count, mode="centered")
    pipeline = ProcessingPipeline([step])
    preview_context = PreviewContext()
    preview_context.stack = stack
    preview_frames = []
    exported_frames = []
    try:
        for index, members in enumerate(windows):
            assert step._window_indices(index, len(images)) == (members[0], members[-1] + 1)
            neighbors = MainWindow._gather_temporal_neighbors(preview_context, pipeline, index)
            preview_frames.append(pipeline.apply_single(
                stack.get_frame(index), {"_temporal_neighbors": neighbors},
            ))
        pipeline.apply_streaming_with_temporal(
            stack, on_frame=lambda index, frame, ctx: exported_frames.append((index, frame.copy())),
        )
    finally:
        stack.close()

    # Explicit memberships are the independent expectation, not a second copy
    # of the production index formula. Squared values expose a shifted window.
    expected = [images[list(members)].mean(axis=0) for members in windows]
    assert [index for index, _ in exported_frames] == list(range(len(images)))
    np.testing.assert_allclose(preview_frames, expected)
    np.testing.assert_allclose([frame for _, frame in exported_frames], expected)


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_playback_and_fixed_reference_limitations(language):
    text = _text("detailed", language)
    expected = {
        "ja": ("解析のフレーム間隔", "全体10秒"),
        "en": ("analysis frame interval", "plays the whole sequence in 10 seconds"),
    }
    assert all(phrase in text for phrase in expected[language])
    assert "0.4x" in text and "4.0x" in text


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_points_to_the_installation_guide(language):
    text = _text("detailed", language)
    # The Japanese manual points to the Japanese guide, the English one to README.
    guide = {"ja": "GETTING_STARTED_JA.md", "en": "README.md"}[language]
    assert guide in text
    assert "INSTALL.txt" not in text
