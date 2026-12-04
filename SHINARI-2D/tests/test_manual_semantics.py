"""Test selected Japanese/English manual wording and matching product behavior.
Checks cover manual tabs, phrases, and small constructed fields.
"""

from html import unescape
from types import SimpleNamespace
import re

import numpy as np
import pytest

from src import i18n
from src.core.dic_engine import DICResult, gamma_eq_incompressible
from src.core.optimizer_stage3_known_truth import _score_fields
from src.gui.help_text import get_help


def _text(kind, language):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", get_help(kind, language))).split())


def _section(language, number):
    html = get_help("detailed", language)
    section = html.split(f'<a name="sec-{number}"></a>', 1)[1]
    section = section.split('<a name="sec-', 1)[0]
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", section)).split())


@pytest.mark.parametrize("language", ["ja", "en"])
def test_quick_and_detailed_manual_tabs_have_distinct_content(app, monkeypatch, language):
    from src.gui.help_dialog import HelpDialog

    monkeypatch.setattr(i18n, "_LANG", language)
    dialog = HelpDialog(initial_tab="simple")
    try:
        assert dialog._tabs.count() == 2
        assert dialog._tabs.currentIndex() == 0
        assert dialog._tabs.tabText(0) == i18n.tr("簡易マニュアル")
        assert dialog._tabs.tabText(1) == i18n.tr("詳細マニュアル")
        for number in range(1, 6):
            assert f'name="qs-{number}"' in get_help("simple", language)
        assert "F1" in _text("simple", language)
        assert "Shift" in _text("simple", language)
        dialog.show_tab("detailed")
        assert dialog._tabs.currentIndex() == 1
        assert dialog._tabs.widget(0).toPlainText() != dialog._tabs.widget(1).toPlainText()
    finally:
        dialog.close()


@pytest.mark.parametrize("language", ["ja", "en"])
def test_quick_manual_finds_its_figures(app, monkeypatch, language):
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QPixmap, QTextDocument

    from src.gui.help_dialog import HelpDialog

    monkeypatch.setattr(i18n, "_LANG", language)
    figures = re.findall(r'<img src="([^"]+)"', get_help("simple", language))
    assert len(figures) == 5
    dialog = HelpDialog(initial_tab="simple")
    try:
        document = dialog._tabs.widget(0).document()
        for name in figures:
            assert name.startswith(f"{language}/")
            figure = document.resource(QTextDocument.ImageResource, QUrl(name))
            assert isinstance(figure, QPixmap) and not figure.isNull(), name
    finally:
        dialog.close()


@pytest.mark.parametrize("actual,expected,exact,accepted", [
    (0, 1, False, False),  # one readable reference is still zero analysis results
    (1, 2, False, True),
    (1, 2, True, False),
    (1, 3, False, True),
    (3, 2, False, False),
    (2, 2, True, True),
])
def test_video_completion_counts_analysis_results_not_the_reference(actual, expected, exact, accepted):
    from src.gui.batch_panel import _completed_frame_count_warning

    warning = _completed_frame_count_warning(
        SimpleNamespace(frame_count_is_exact=exact), actual, expected,
    )
    assert (warning is not None) is accepted
    if actual != expected and accepted:
        assert warning


@pytest.mark.parametrize("language", ["ja", "en"])
def test_video_exception_has_the_nonempty_result_condition_in_each_route(language):
    quick = _text("simple", language)
    input_section = _section(language, 2)
    batch = _section(language, 24)
    if language == "ja":
        for text in (input_section,):
            assert "1枚分以上の解析結果" in text
            assert "解析結果が0件" in text or "解析結果は0件" in text
        assert "§2.2" in batch and "不完全なプロジェクトは保存しません" in batch
        assert "参照画像は解析結果の枚数に数えません" in input_section
        assert "1枚も読めなかった場合を空の結果" not in input_section
    else:
        for text in (input_section,):
            assert "at least one analysis result" in text
            assert "no analysis result" in text.lower()
        assert "§2.2" in batch and "No incomplete project is saved" in batch
        assert "The reference image is not counted as an analysis result" in input_section
        assert "no selected frame could be read" not in input_section


@pytest.mark.parametrize("signed_strain", [-0.02, 0.0, 0.02])
def test_equivalent_shear_examples_use_magnitudes_for_both_signs(signed_strain):
    pure_shear = gamma_eq_incompressible(0.0, 0.0, signed_strain / 2)
    uniaxial = gamma_eq_incompressible(signed_strain, -signed_strain / 2, 0.0)
    assert pure_shear == pytest.approx(abs(signed_strain))
    assert uniaxial == pytest.approx(np.sqrt(3) * abs(signed_strain))


@pytest.mark.parametrize("language", ["ja", "en"])
def test_equivalent_shear_manual_preserves_model_and_absolute_values(language):
    text = _section(language, 18)
    assert "|γ|" in text
    assert "√3·|ε|" in text
    assert "ε_yy = ε_zz = −ε/2" in text
    assert "γ_eq = γ" not in text
    assert "γ_eq = √3·ε" not in text
    assert ("非圧縮で微小ひずみのモデル" if language == "ja" else "incompressible small-strain model") in text


def _score_example(*, gain=1.0, transverse_error=False, invalid_strain=False,
                   constant_truth=False, invalid_coords=False, invalid_truth_strain=False):
    ref_x = np.array([[0.0, 1.0, 2.0]])
    ref_y = np.zeros_like(ref_x)
    if invalid_coords:
        ref_x[0, 0] = np.nan

    def displacement(x, y):
        return (np.ones_like(x) if constant_truth else x - 1.0), np.zeros_like(y)

    def strain(x, y):
        exx = np.zeros_like(x) if constant_truth else np.ones_like(x)
        if invalid_truth_strain:
            exx[0, 0] = np.nan
        return exx, np.zeros_like(y), np.zeros_like(x)

    case = SimpleNamespace(
        roi=(0, 0, 3, 1),
        evaluation_mask=lambda x, y: np.ones_like(x, dtype=bool),
        displacement_at=displacement,
        strain_at=strain,
    )
    truth_u, truth_v = displacement(ref_x, ref_y)
    u = gain * truth_u
    v = np.array([[1.0, -2.0, 1.0]]) if transverse_error else truth_v.copy()
    exx, eyy, exy = strain(ref_x, ref_y)
    if invalid_truth_strain:
        exx[0, 0] = 1.0  # keep measured strain finite; only the truth excludes this point
    if invalid_strain:
        exx[0, 0] = np.nan
    result = DICResult(
        displacements=np.stack((u, v), axis=-1),
        correlation=np.ones_like(ref_x), exx=exx, eyy=eyy, exy=exy,
        grid_x=ref_x + u, grid_y=ref_y + v,
    )
    return _score_fields(result, case)


@pytest.mark.parametrize("gain,recovery", [(-1.0, 0.0), (0.5, 0.5), (1.0, 1.0), (3.0, 2.0)])
def test_amplitude_recovery_is_a_clipped_component_gain(gain, recovery):
    metrics = _score_example(gain=gain)
    assert metrics[0:3] == (3, 0, 0.0)
    assert metrics[7] == pytest.approx(recovery)


def test_full_amplitude_recovery_does_not_imply_zero_displacement_error():
    metrics = _score_example(transverse_error=True)
    assert metrics[7] == pytest.approx(1.0)
    assert metrics[3] == pytest.approx(np.sqrt(2.0))


def test_amplitude_needs_spatial_variation_and_three_jointly_valid_points():
    assert _score_example(constant_truth=True)[7] == 0.0
    metrics = _score_example(invalid_strain=True)
    assert metrics[0:2] == (3, 1)  # finite displacement alone does not make a point valid
    assert metrics[2] == pytest.approx(1 / 3)
    assert metrics[7] == 0.0


@pytest.mark.parametrize("invalid_field", ["invalid_coords", "invalid_truth_strain"])
def test_scoring_validity_also_requires_coordinates_and_truth_strain(invalid_field):
    metrics = _score_example(**{invalid_field: True})
    assert metrics[0:2] == (3, 1)
    assert metrics[2] == pytest.approx(1 / 3)
    assert metrics[7] == 0.0


@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_explains_amplitude_range_and_joint_validity(language):
    text = _section(language, 9)
    assert "0–200%" in text
    if language == "ja":
        assert "同じ形の変形成分" in text
        assert "別の形の誤差があっても100%" in text
        assert "座標、測定した変位2成分、測定と真値のひずみ3成分がすべて有限の点" in text
        assert "全点失敗" in text
    else:
        assert "same shape as the ground truth" in text
        assert "The value can be 100% even when an error of a different shape is present" in text
        assert "coordinates, both measured displacement components" in text
        assert "all three strain components in both the result and the ground truth" in text
        assert "If all points fail" in text
        assert "100% means exact agreement" not in text


@pytest.mark.parametrize("language", ["ja", "en"])
def test_log_guidance_uses_existing_report_fields_and_keeps_privacy_limits(language):
    from src.i18n_catalog import EN

    text = _section(language, 28)
    assert "8000" in text
    assert "PNG/JPEG" in text
    for label in ("内容（必須）", "返信先メール（任意）"):
        assert (label if language == "ja" else EN[label]) in text
    if language == "ja":
        for phrase in ("必要な部分だけ", "ログファイルは直接添付できません", "個人情報", "ログを作れない場合"):
            assert phrase in text
        assert "添付してください" not in _section(language, 30)
    else:
        for phrase in ("only the relevant lines", "not log files", "personal information", "If a log cannot be created"):
            assert phrase in text
        assert "attach the log file" not in _section(language, 30)


@pytest.mark.parametrize("language", ["ja", "en"])
def test_reference_averaging_and_plane_gradient_keep_their_assumptions(language):
    reference = _section(language, 4)
    parameters = _section(language, 6)
    if language == "ja":
        assert "静止した試料" in reference
        assert "各画像のランダムなノイズが独立で同程度" in reference
        assert "で選んだ測度のひずみを計算します" in parameters
        assert "その勾配をひずみとします" not in parameters
    else:
        assert "static" in reference
        assert "random noise in each image is independent and of similar magnitude" in reference
        assert "strain in the measure selected under" in parameters
        assert "used as the strain" not in parameters


def test_a_plane_gradient_is_not_itself_the_selected_finite_strain():
    from src.core.dic_engine import strain_fields_from_displacement

    y, x = np.indices((5, 5), dtype=np.float32)
    u, v = 0.2 * x, np.zeros_like(y)
    engineering = strain_fields_from_displacement(u, v, 1, strain_window=3, measure="engineering")
    finite = strain_fields_from_displacement(u, v, 1, strain_window=3, measure="green_lagrange")
    assert engineering[0][2, 2] == pytest.approx(0.2)
    assert finite[0][2, 2] == pytest.approx(0.22)


@pytest.mark.parametrize("actual,expected,kind", [
    (9, 10, "warning"), (8, 10, "warning"), (3, 10, "warning"),
    (1, 10, "warning"), (0, 10, "reject"), (11, 10, "reject"),
    (10, 10, "exact"),
])
def test_video_shortfall_table(actual, expected, kind):
    from src.gui.batch_panel import _completed_frame_count_warning

    warning = _completed_frame_count_warning(
        SimpleNamespace(frame_count_is_exact=False), actual, expected,
    )
    if kind == "warning":
        assert isinstance(warning, str) and warning
    elif kind == "reject":
        assert warning is None
    else:
        assert warning == ""


def test_shortfall_warning_names_the_missing_count(monkeypatch):
    from src.core.io_handler import video_frame_count_shortfall_warning

    monkeypatch.setattr(i18n, "_LANG", "ja")
    warning = video_frame_count_shortfall_warning(32, 40)
    assert "32枚" in warning
    assert "40枚" in warning
    assert "8枚少なく" in warning
    assert warning.count("\n") == 1

@pytest.mark.parametrize("language", ["ja", "en"])
def test_manual_separates_reference_updates_from_global_motion_prediction(language):
    text = _section(language, 6)
    if language == "ja":
        for phrase in (
            "大域動き補償は、固定参照、逐次参照更新、［逐次初期値更新］のどれとも併用でき",
            "照合に使う参照画像は選んだ方式に従います",
            "固定参照と逐次参照更新の探索中心は全体の動きから求めた予測位置になり",
            "前の解が無い測定点だけです",
        ):
            assert phrase in text
        assert "他の2つのチェックは自動で外れます" not in text
        assert "逐次参照更新、大域動き補償、適応参照更新は同時には使えません" not in text
    else:
        for phrase in (
            "Global motion prediction can be combined with a fixed reference, incremental correlation, or Incremental initial guess",
            "the search center under a fixed reference or incremental correlation is the position predicted from",
            "the prediction is used only at points without a previous solution",
        ):
            assert phrase in text
        assert "the three checkboxes clears the other two" not in text


@pytest.mark.parametrize("language", ["ja", "en"])
def test_quick_manual_covers_what_the_first_analysis_shows(language):
    manual = get_help("simple", language)
    if language == "ja":
        phrases = (
            "［<b>ROI 有効化</b>］をONにし、［<b>矩形選択</b>］で試料だけを囲みます",
            "試料の上で赤い十字や色の抜けが多い",
            "未保存の確認が開いたら",
            "スライダーの左端の画像は参照画像なので",
            "| 平均 0.9405",
            "推奨のサブセットが表示されます",
            "解析する領域を先に決めてから",
            "画面の画像番号に1を足した値です",
            "Spaceは、画像を1回クリックしてから押します",
        )
    else:
        phrases = (
            "Turn on <b>Enable ROI</b> on the <b>Input</b> tab, and then use <b>Pick rectangle</b>",
            "Many red crosses or uncolored areas on the specimen",
            "If a confirmation dialog about unsaved changes opens",
            "The image at the left end of the slider is the reference image",
            "| mean 0.9405",
            "shows the recommended subset.",
            "Set the region first",
            "the on-screen image number plus 1",
            "The first three column headings are in English",
            "Click the image once before pressing Space",
        )
    for phrase in phrases:
        assert phrase in manual
    # The specimen row comes first: it is the usual cause of red crosses on this path.
    specimen = "試料の外に十字がある" if language == "ja" else "Crosses outside the specimen"
    subset = "赤い十字や色の抜け" if language == "ja" else "Many red crosses"
    assert manual.index(specimen) < manual.index(subset)


@pytest.mark.parametrize("language", ["ja", "en"])
def test_strain_footprint_is_outside_the_lab_mode_text(language):
    manual = get_help("detailed", language)
    section = manual.split("<h3>6.8 ", 1)[1].split("<h3>6.9 ", 1)[0]
    heading = section.split("</h3>", 1)[0]
    tag = "【研究モード限定】" if language == "ja" else "[Lab Mode only]"
    assert tag not in heading
    footprint = "ひずみ参照幅" if language == "ja" else "VSG size"
    smoothing = "変位平滑 σ" if language == "ja" else "Displacement smoothing σ"
    first, second = re.findall(r"<h4>(.*?)</h4>", section)
    assert first == footprint
    assert second.startswith(smoothing) and tag in second


@pytest.mark.parametrize("language", ["ja", "en"])
def test_display_mode_table_names_where_a_removed_choice_goes(language):
    section = _section(language, 13)
    if language == "ja":
        assert "一覧から消えたときの表示" in section
        assert "表示は別の表示モードへ切り替わります" not in section
    else:
        assert "View after it leaves the list" in section
        assert "switches to another display mode" not in section
