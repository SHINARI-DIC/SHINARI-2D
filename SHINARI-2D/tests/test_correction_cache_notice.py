"""A saved old-policy cache explains rebuilding without modifying raw results."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QFont, QFontDatabase

from src import i18n
from src.core.io_handler import ProjectFile, rematch_cache_provenance
from src.core.correlation_rematch import source_digest
from src.gui import app_window as aw, theme
from src.gui.ui_profile import UiProfile
from tests.test_correction_cache_policy import cache_result
from tests.test_rematch_persistence import _result_v3
from tests.test_tfilter_legacy_cache_notice import window_factory, _reveal


@pytest.fixture(autouse=True)
def _readable_notice_font(app):
    """Offscreen Windows can start without fonts; measure actual glyphs."""
    previous = app.font()
    font_file = Path("C:/Windows/Fonts/meiryo.ttc")
    if font_file.is_file():
        font_id = QFontDatabase.addApplicationFont(str(font_file))
        assert font_id >= 0
        app.setFont(QFont(QFontDatabase.applicationFontFamilies(font_id)[0], 9))
    yield
    app.setFont(previous)


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("source_available", [False, True])
def test_old_policy_load_explains_both_caches_and_next_load_clears_notices(
        window_factory, app, tmp_path, monkeypatch, language, source_available):
    window, dialogs = window_factory(language)
    window._apply_ui_profile_from_shell(UiProfile.RESEARCH)
    window._temporal_integration_panel._enabled_checkbox.setChecked(True)
    preset = window._preset_dict()
    preset.update(tf_hampel_on=True, tf_median_on=False, tf_ma_on=False,
                  tf_lp_on=False, correction_enabled=False)
    raw = [_result_v3() for _ in range(3)]
    binding = rematch_cache_provenance(raw)
    binding.pop("correction_output_policy_id")
    context = {"worker_context": {"rematch_input": binding}}
    source_path = None
    if source_available:
        from PIL import Image
        source_path = tmp_path / "input"
        source_path.mkdir()
        for index in range(4):
            Image.fromarray(np.full((64, 64), 100 + index, dtype=np.uint8)).save(
                source_path / f"{index:03}.png")
    post_load_calls = []
    post_load = window._post_load

    def record_post_load():
        post_load_calls.append(True)
        return post_load()

    monkeypatch.setattr(window, "_post_load", record_post_load)
    path = ProjectFile.save(
        str(tmp_path / "policy_notice"), preset=preset, results=raw,
        source_path=str(source_path) if source_path else "", source_mode="folder",
        tfilter_results=[cache_result(r, exx=.05) for r in raw], tfilter_meta=context,
        temporal_integration_results=[cache_result(r, exx=.05) for r in raw],
        temporal_integration_meta=deepcopy(context),
    )
    loaded = ProjectFile.load(path)
    assert loaded.tfilter_restore_issue == "correction_output_policy_changed"
    assert loaded.temporal_integration_restore_issue == "correction_output_policy_changed"
    assert loaded.tfilter_results == loaded.temporal_integration_results == []
    for worker_type in (aw._TemporalFilterWorker, aw._TemporalIntegrationWorker):
        monkeypatch.setattr(worker_type, "start", lambda *_a, **_k: pytest.fail("No automatic rebuild"))
    finished = []
    finish = window._finish_project_load

    def record_finish(request, success):
        finish(request, success)
        finished.append(success)

    monkeypatch.setattr(window, "_finish_project_load", record_finish)
    monkeypatch.setattr(window, "_loading_project_path", path, raising=False)
    window._on_project_loaded(loaded)
    assert finished == [True]
    assert post_load_calls == ([True] if source_available else [])
    if source_available:
        assert window._loader is not None
        assert window._loader.total_frames() == 4
    assert window._chk_tf_hampel.isChecked()
    assert not window._correction_params().enabled
    assert window._tfilter_cache is None and window._temporal_integration_cache is None
    assert [source_digest(r) for r in window._results] == [source_digest(r) for r in raw]
    filter_label = window._lbl_tfilter_status
    temporal = window._temporal_integration_panel
    filter_text = i18n.tr("ステータス: 古い補正方法の結果は未適用\n「全解析結果に適用」で作り直せます")
    temporal_text = i18n.tr("状態: {text}").format(text=i18n.tr(
        "古い補正方法の結果は未適用\n「時系列推定を計算」で作り直せます"))
    assert filter_label.text() == filter_text
    assert filter_label.toolTip() == ""
    assert theme.c("status_warn") in filter_label.styleSheet()
    assert temporal.status_state() == "warning"
    assert temporal._status_label.text() == temporal_text
    assert dialogs == {"information": [], "warning": [], "critical": []}
    window.resize(820, 620)
    window.show()
    for label in (filter_label, temporal._status_label):
        _reveal(label)
        app.processEvents()
        height = label.heightForWidth(label.width())
        # Two lines occupy one glyph height plus one baseline separation;
        # lineSpacing alone omits the final glyph's descent/rounding.
        metrics = label.fontMetrics()
        two_lines = metrics.height() + metrics.lineSpacing()
        assert len(label.text().splitlines()) == 2
        assert 0 < height <= two_lines, {
            "text": label.text(), "width": label.width(), "height_for_width": height,
            "line_spacing": label.fontMetrics().lineSpacing(),
            "line_widths": [label.fontMetrics().horizontalAdvance(line)
                            for line in label.text().splitlines()],
        }
    # Load a second actual project, rather than merely constructing a fresh label.
    plain_path = ProjectFile.save(str(tmp_path / "raw_only"), preset=preset, results=raw)
    monkeypatch.setattr(window, "_loading_project_path", plain_path, raising=False)
    window._on_project_loaded(ProjectFile.load(plain_path))
    assert finished == [True, True]
    assert filter_label.text() == i18n.tr("ステータス: 未適用（解析結果が更新された）")
    assert filter_label.toolTip() == ""
    assert temporal.status_state() == "idle"
    assert temporal._status_label.text() == i18n.tr("状態: {text}").format(
        text=i18n.tr("未計算（解析結果が更新されました）"))
    assert dialogs == {"information": [], "warning": [], "critical": []}
