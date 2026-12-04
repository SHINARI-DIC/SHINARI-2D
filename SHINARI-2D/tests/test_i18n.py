"""Test Japanese, English and French catalog entries, language settings, and selected GUI text.

Source scans check literal tr() calls, message-box arguments, and tooltip text.
Selected dynamic labels and manual phrases are checked separately.
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

import src.i18n as i18n
from src.i18n_catalog import EN
from src.i18n_catalog_fr import FR

_SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
_CATALOG_PATH = _SRC_ROOT / "i18n_catalog.py"
# Scanning src also covers preprocessing labels and their translations.
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)(?::[^}]*)?\}")


def _placeholders(s: str) -> set[str]:
    """Return named placeholders matched by the pattern, excluding escaped braces."""
    s = s.replace("{{", "").replace("}}", "")
    return set(_PLACEHOLDER_RE.findall(s))


def _iter_tr_calls_under(root: Path):
    """AST-walk every .py file under the given directory and enumerate tr(...) calls.

    Picks up both `tr("...")` (Name) and `i18n.tr("...")` (Attribute) forms.
    For `tr("...").format(...)`, the outer node is an Attribute Call while the
    inner tr(...) call is found as its own Call node during ast.walk.
    """
    for py in sorted(root.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_tr = (isinstance(func, ast.Name) and func.id == "tr") or (
                isinstance(func, ast.Attribute) and func.attr == "tr"
            )
            if is_tr and node.args:
                yield py, node.lineno, node


def _iter_tr_calls():
    yield from _iter_tr_calls_under(_SRC_ROOT)


# ----------------------------------------------------------------------
# (1) Coverage: every tr("literal") must have a translation entry in EN
# ----------------------------------------------------------------------

def test_all_tr_literals_have_catalog_entry():
    missing = []
    for py, lineno, node in _iter_tr_calls():
        arg0 = node.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
            if arg0.value not in EN:
                rel = py.relative_to(_SRC_ROOT.parent)
                missing.append(f"{rel}:{lineno}  tr({arg0.value!r})")
    assert not missing, (
        "No English translation in src/i18n_catalog.py:EN for this tr() literal:\n  "
        + "\n  ".join(missing)
    )


def test_main_source_orders_qt_translation_after_app_creation():
    main_source = (_SRC_ROOT / "main.py").read_text(encoding="utf-8")
    main_body = main_source[main_source.index("\ndef main():"):]
    app_offset = main_body.index("app = QApplication(sys.argv)")
    apply_offset = main_body.index("apply_saved_ui_preferences(app)")
    excepthook_offset = main_body.index("_install_excepthook(app)")
    assert app_offset < apply_offset < excepthook_offset
    shared = main_source[
        main_source.index("def apply_saved_ui_preferences(")
        :main_source.index("def _install_qt_base_translator(")
    ]
    language_offset = shared.index("set_language(load_preference())")
    theme_offset = shared.index("set_theme(_theme.load_theme_preference())")
    install_offset = shared.index("_install_qt_base_translator(app)")
    assert language_offset < install_offset
    assert theme_offset < install_offset
    assert 'translator.load("qtbase_ja", translations_dir)' in main_source


def test_shared_startup_function_applies_saved_language_and_theme(tmp_path, monkeypatch):
    """Apply saved English-language and theme preferences through the startup helper."""
    import json

    from PySide6.QtWidgets import QApplication

    import src.main as main_module
    from src.gui import theme

    other_theme = next(tid for tid in theme.THEMES if tid != theme.DEFAULT_THEME_ID)
    pref = tmp_path / "app_preferences.json"
    pref.write_text(
        json.dumps({"language": "en", "theme": other_theme}), encoding="utf-8"
    )
    monkeypatch.setattr(i18n, "_PREF_PATH", pref)
    monkeypatch.setattr(theme, "_PREF_PATH", pref)
    app = QApplication.instance() or QApplication([])
    previous_language = i18n.get_language()
    previous_theme = theme.current_theme().id
    try:
        main_module.apply_saved_ui_preferences(app)
        assert i18n.get_language() == "en"
        assert i18n.tr("画面を構築しています…") == EN["画面を構築しています…"]
        assert theme.current_theme().id == other_theme
        # English needs no Japanese translation of Qt's standard buttons.
        assert main_module._QT_BASE_TRANSLATOR is None
    finally:
        i18n.set_language(previous_language)
        theme.set_theme(previous_theme)


def test_catalog_has_no_duplicate_literal_keys():
    """A later dict entry must not silently replace an earlier translation."""
    tree = ast.parse(_CATALOG_PATH.read_text(encoding="utf-8"), filename=str(_CATALOG_PATH))
    catalog = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "EN"
    )
    assert isinstance(catalog, ast.Dict)
    first_lines: dict[str, int] = {}
    duplicates = []
    for key_node in catalog.keys:
        if not isinstance(key_node, ast.Constant) or not isinstance(key_node.value, str):
            continue
        key = key_node.value
        if key in first_lines:
            duplicates.append(f"{key!r}: lines {first_lines[key]} and {key_node.lineno}")
        else:
            first_lines[key] = key_node.lineno
    assert not duplicates, "Duplicate i18n catalog keys:\n  " + "\n  ".join(duplicates)


def test_tooltip_literals_are_compact_and_user_facing():
    """Check literal tooltip fragments against the length and vocabulary limits."""
    banned_terms = (
        "auto_inpaint",
        "cv2.inpaint",
        "local_median",
        "per_row",
        "proxy",
        "キャッシュ",
        "パイプライン",
        "Python サブプロセス",
        "overall progress",
        "メイン GUI",
    )
    problems = []
    for py in sorted((_SRC_ROOT / "gui").rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setToolTip"
                and node.args
            ):
                continue
            fragments = [
                child.value
                for child in ast.walk(node.args[0])
                if isinstance(child, ast.Constant)
                and isinstance(child.value, str)
            ]
            literal = "".join(fragments)
            if not literal:
                continue
            rel = py.relative_to(_SRC_ROOT.parent)
            for line in literal.splitlines():
                if len(line) > 64:
                    problems.append(
                        f"{rel}:{node.lineno} tooltip line has {len(line)} chars"
                    )
            for term in banned_terms:
                if term in literal:
                    problems.append(
                        f"{rel}:{node.lineno} tooltip exposes {term!r}"
                    )
    assert not problems, "Tooltip quality problems:\n  " + "\n  ".join(problems)


# ----------------------------------------------------------------------
# GUI message and manual wording contracts
# ----------------------------------------------------------------------

_JA_RE = re.compile(r"[ぁ-んァ-ヶ一-龥]")


def test_no_unwrapped_japanese_in_qmessagebox():
    """Check direct Japanese literal and f-string arguments to QMessageBox calls.

    The scan covers warning, critical, and information calls written with the
    QMessageBox name; it does not resolve variables or aliases.
    """
    bad = []
    for py in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute)
                    and func.attr in ("warning", "critical", "information")
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "QMessageBox"):
                continue
            # args[0]=parent, args[1]=title, args[2]=text
            for arg in node.args[1:]:
                if (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                        and _JA_RE.search(arg.value)):
                    rel = py.relative_to(_SRC_ROOT.parent)
                    bad.append(f"{rel}:{arg.lineno}  {arg.value[:40]!r}")
                if isinstance(arg, ast.JoinedStr):
                    txt = "".join(
                        v.value for v in arg.values
                        if isinstance(v, ast.Constant) and isinstance(v.value, str)
                    )
                    if _JA_RE.search(txt):
                        rel = py.relative_to(_SRC_ROOT.parent)
                        bad.append(f"{rel}:{arg.lineno}  f-string {txt[:40]!r}")
    assert not bad, (
        "QMessageBox Japanese literal is not wrapped in tr() "
        "(will show up untranslated in the English GUI):\n  " + "\n  ".join(bad)
    )


def test_io_busy_detail_is_not_a_raw_english_fstring():
    """The busy-indicator detail line must go through tr(), not a bare f-string.

    Regression: the time-series filter showed an untranslated "N frames"
    detail in the Japanese GUI.  The scan covers f-string detail arguments
    written directly in the _begin_io_busy call, whether passed as the second
    positional argument or as the keyword ``sub=``.
    """
    path = _SRC_ROOT / "gui" / "app_window.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bad = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_begin_io_busy"):
            continue
        # _begin_io_busy(self, message, sub="", *, cancellable=False):
        # the detail line is the 2nd positional argument or the keyword "sub".
        detail = None
        if len(node.args) >= 2:
            detail = node.args[1]
        else:
            for kw in node.keywords:
                if kw.arg == "sub":
                    detail = kw.value
                    break
        if detail is None:
            continue
        if isinstance(detail, ast.JoinedStr):
            txt = "".join(
                v.value for v in detail.values
                if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
            if re.search(r"[A-Za-z]{3,}", txt):
                bad.append(f"line {detail.lineno}: {txt!r}")
    assert not bad, (
        "_begin_io_busy detail is an f-string with English text "
        "(wrap it in tr()):\n  " + "\n  ".join(bad)
    )


def test_combo_label_dicts_have_catalog_entries():
    """Combo-box label dict keys are translated at runtime by _fill_combo()
    via tr(label), so they are invisible to the AST literal scan above.
    This test instead asserts every one of them has an entry in EN."""
    from src.gui import app_window as aw
    dicts = [
        "METHOD_LABELS", "OVERLAY_LABELS", "INCOMPRESSIBILITY_OVERLAY_LABELS",
        "OVERLAY_LONG_LABELS", "DISPLAY_MODES",
        "OVERLAY_CMAP_LABELS", "STRAIN_MEASURE_LABELS", "DRAW_STYLE_LABELS",
    ]
    missing = []
    for name in dicts:
        for label in getattr(aw, name).keys():
            if label not in EN:
                missing.append(f"{name}: {label!r}")
    assert not missing, "No English translation in EN for this combo label:\n  " + "\n  ".join(missing)


def test_uniform_translation_case_labels_use_consistent_english_term():
    """Use translation consistently for the generated uniform-shift cases."""
    from types import SimpleNamespace

    from src.gui.app_window import MainWindow

    previous = i18n.get_language()
    i18n.set_language("en")
    try:
        cases = (
            (
                SimpleNamespace(
                    truth_pair_id="translation_subpixel",
                    case_id="",
                    kind="translation",
                ),
                "Uniform subpixel translation",
            ),
            (
                SimpleNamespace(
                    truth_pair_id="translation_observed",
                    case_id="",
                    kind="translation",
                ),
                "Uniform translation matching the displacement observed in the real images",
            ),
            (
                SimpleNamespace(
                    truth_pair_id="",
                    case_id="translation_clean",
                    kind="translation",
                ),
                "Uniform translation",
            ),
        )
        for case, expected in cases:
            assert MainWindow._stage3_case_label(case) == expected
    finally:
        i18n.set_language(previous)


def test_icgn_strain_source_help_matches_measure_switch_contract():
    """Keep the manual aligned with the preserved strain-source behavior."""
    import numpy as np

    from src.core.dic_engine import (
        DICResult,
        STRAIN_MEASURE_ENGINEERING,
        STRAIN_MEASURE_GREEN_LAGRANGE,
        STRAIN_MEASURE_TRUE,
        recompute_result_strain_measure,
        strain_tensor_from_gradients,
    )
    from src.gui.help_text import get_help

    shape = (2, 2)
    zeros = np.zeros(shape, dtype=np.float64)
    affine = (
        np.full(shape, 0.20),
        np.full(shape, 0.10),
        np.full(shape, -0.05),
        np.full(shape, 0.15),
    )
    for source_measure, target_measure in (
        (STRAIN_MEASURE_GREEN_LAGRANGE, STRAIN_MEASURE_ENGINEERING),
        (STRAIN_MEASURE_ENGINEERING, STRAIN_MEASURE_GREEN_LAGRANGE),
        (STRAIN_MEASURE_ENGINEERING, STRAIN_MEASURE_TRUE),
    ):
        stored = strain_tensor_from_gradients(*affine, source_measure)
        result = DICResult(
            displacements=np.zeros(shape + (2,), dtype=np.float64),
            correlation=np.ones(shape, dtype=np.float64),
            exx=stored[0], eyy=stored[1], exy=stored[2],
            grid_x=zeros.copy(), grid_y=zeros.copy(), backend="icgn",
            affine_dudx=affine[0], affine_dudy=affine[1],
            affine_dvdx=affine[2], affine_dvdy=affine[3],
            strain_from_affine=True,
        )
        converted = recompute_result_strain_measure(
            result, target_measure, step=10.0,
            source_measure=source_measure,
        )
        expected = strain_tensor_from_gradients(*affine, target_measure)
        np.testing.assert_allclose(converted.exx, expected[0])
        np.testing.assert_allclose(converted.eyy, expected[1])
        np.testing.assert_allclose(converted.exy, expected[2])

    ja = get_help("detailed", "ja")
    en = get_help("detailed", "en")
    ja_normalized = re.sub(r"\s+", " ", ja)
    en_normalized = re.sub(r"\s+", " ", en)

    assert (
        "<td>ひずみ測度を切り替えたとき</td><td>解析時のひずみ源のまま計算し直します。"
        in ja_normalized
    )
    assert (
        "<td>When the strain measure is changed</td><td>Strain is recalculated with the "
        "strain source used in the analysis." in en_normalized
    )

    selector_tooltips = [
        translation
        for source, translation in EN.items()
        if source.startswith("表示と各出力で使うひずみの定義です。")
    ]
    assert len(selector_tooltips) == 1
    selector_tooltip_en = re.sub(r"\s+", " ", selector_tooltips[0])
    assert (
        "Existing results are switched by recalculating from the strain source "
        "used during analysis: stored within-subset gradients or the displacement grid."
    ) in selector_tooltip_en

    assert "格子微分ベースで動く" not in ja
    assert "解析済みプロジェクトでも変位場から再計算でき" not in ja
    assert "grid-differentiation basis as before" not in en
    assert "selected measure is recomputed from U/V" not in en
    # The strain-source selector keeps a two-line tooltip; the contract above
    # is stated by the manual and by the strain-measure selector.
    assert "有限ひずみ測度の表示切替は従来どおり格子微分ベース" not in "".join(EN)
    assert not any(
        "stays grid-differentiation based as before" in translation
        for translation in EN.values()
    )


def test_plot_settings_labels_have_catalog_entries():
    """Check catalog entries for the dynamically translated plot-settings labels."""
    from src.gui.subset_timeseries_dialog import (
        _CHOICE_LABELS,
        _FIELD_UI_LABELS,
        _SETTINGS_SPEC,
    )
    missing = []
    for section_title, entries in _SETTINGS_SPEC:
        if section_title not in EN:
            missing.append(f"section: {section_title!r}")
        for label, *_rest in entries:
            if label not in EN:
                missing.append(f"label: {label!r}")
    # Choice texts and component names are translated through tr(variable),
    # which the literal scan above cannot see.
    for labels in _CHOICE_LABELS.values():
        for label in labels.values():
            if label not in EN:
                missing.append(f"choice: {label!r}")
    for label in _FIELD_UI_LABELS.values():
        if label not in EN:
            missing.append(f"component: {label!r}")
    assert not missing, "No English translation in EN for this settings-panel label:\n  " + "\n  ".join(missing)


def test_detailed_manual_en_exists_and_is_english():
    """Check listed manual subjects, balanced tags, and Japanese characters."""
    from src.gui.help_text import DETAILED_MANUAL, get_help

    en = get_help("detailed", "en")
    ja = get_help("detailed", "ja")
    assert en and "Detailed manual" in en
    assert en != ja  # not falling back to the Japanese text
    # Check the listed subjects in each language; heading counts may differ.
    for phrase in (
        "Input data", "Image preprocessing", "Batch analysis",
            "Range / scale", "DIC parameters", "Compute device",
        "Export", "Project", "Display modes", "Colorbar",
        "Keyboard and mouse", "Troubleshooting",
    ):
        assert phrase in en, f"missing English manual subject: {phrase}"
    for phrase in (
        "入力データ", "解析前の画像処理", "一括解析",
        "範囲・スケール", "DIC パラメータ", "計算装置",
        "エクスポート", "保存の使い分け", "表示モード",
        "カラーバー", "キーボードとマウスの操作",
        "トラブルシューティング",
    ):
        assert phrase in ja, f"missing Japanese manual subject: {phrase}"
    assert 'id="gui-labels"' in en
    assert '<h2 id="gui-labels">Appendix A: GUI labels</h2>' in en
    # no leftover Japanese
    leftover = sorted(set(_JA_RE.findall(en)))
    assert not leftover, f"Leftover Japanese in the English detailed manual: {leftover[:30]}"
    # major tags are balanced open/close
    for tag in ("table", "ul", "ol", "li", "tr", "td", "th", "div", "p", "b",
                "code", "h1", "h2", "h3", "h4"):
        n_open = len(re.findall(rf"<{tag}\b", en))
        n_close = en.count(f"</{tag}>")
        assert n_open == n_close, f"<{tag}> open/close mismatch: open={n_open} close={n_close}"


def test_simple_manual_en_has_no_japanese():
    """Check the English simple manual for characters matched by the Japanese pattern."""
    from src.gui.help_text import get_help
    en = get_help("simple", "en")
    leftover = sorted(set(_JA_RE.findall(en)))
    assert not leftover, f"Leftover Japanese in the English simple manual: {leftover[:30]}"


def test_subset_csv_file_type_is_separate_from_translated_ui_label():
    """Japanese compatibility-file values must not leak into the English UI."""
    from src.gui import app_window as aw

    previous = i18n.get_language()
    i18n.set_language("en")
    try:
        cases = (
            (aw.STRAIN_MEASURE_ENGINEERING, "工学ひずみ"),
            (aw.STRAIN_MEASURE_GREEN_LAGRANGE, "Green-Lagrange ひずみ"),
            (aw.STRAIN_MEASURE_TRUE, "真ひずみ"),
        )
        for measure, expected_file_value in cases:
            file_value, display_name = aw._subset_csv_type_labels(
                measure, is_displacement=False)
            assert file_value == expected_file_value
            assert not _JA_RE.search(display_name)
        file_value, display_name = aw._subset_csv_type_labels(
            aw.STRAIN_MEASURE_ENGINEERING, is_displacement=True)
        assert file_value == "変位"
        assert display_name == "Displacement"
    finally:
        i18n.set_language(previous)


def test_tfilter_help_matches_project_storage_schema():
    """Check that the manual names every stored result member of a project."""
    from src.core.io_handler import ProjectFile
    from src.gui.help_text import get_help

    ja = get_help("detailed", "ja")
    en = get_help("detailed", "en")
    assert "exx/eyy/exy のみ float16" not in ja
    assert "exx/eyy/exy only, in float16" not in en
    for manual in (ja, en):
        for member in (
            ProjectFile.REMATCH_V3_NAME,
            ProjectFile.TFILTER_REMATCH_NAME,
            ProjectFile.TEMPORAL_INTEGRATION_REMATCH_NAME,
        ):
            assert member in manual


def test_optimizer_manual_explains_the_guarded_provisional_recommendation():
    """Check the listed recommendation criteria, denominators, and accuracy limits."""
    from types import SimpleNamespace

    from src.core.simple_optimizer_stage2 import stage12_candidate_evidence
    from src.gui.help_text import get_help

    def selection_for(rows):
        report = SimpleNamespace(
            cancelled=False,
            subset_results=tuple(
                SimpleNamespace(
                    subset_size=subset,
                    valid_point_count=valid,
                    total_point_count=total,
                    valid_point_ratio=valid / total,
                    search_resolved=resolved,
                    search_resolution_reason="test",
                )
                for subset, valid, total, resolved in rows
            ),
        )
        return stage12_candidate_evidence(report)[1]

    guarded = selection_for((
        (7, 9_999, 10_000, True),
        (9, 10_000, 10_000, True),
        (11, 10_000, 10_000, True),
    ))
    assert guarded.selected_subset == 9
    assert guarded.minimum_valid_point_ratio == pytest.approx(1.0)
    assert guarded.maximum_gap_to_best_larger_ratio == pytest.approx(0.0)
    assert guarded.required_larger_resolved_comparators == 1
    assert guarded.reason == "smallest_search_resolved_candidate_with_all_points_valid"

    provisional = selection_for(((7, 9_950, 10_000, True), (9, 9_970, 10_000, True),
                                 (11, 9_980, 10_000, True)))
    assert provisional.selected_subset == 7
    assert provisional.minimum_valid_point_ratio == pytest.approx(0.99)
    assert provisional.maximum_gap_to_best_larger_ratio == pytest.approx(0.005)
    assert provisional.required_larger_resolved_comparators == 2

    exact_without_comparators = selection_for((
        (7, 9_990, 10_000, True),
        (9, 10_000, 10_000, True),
    ))
    assert exact_without_comparators.selected_subset == 9
    assert exact_without_comparators.reason == (
        "smallest_search_resolved_candidate_with_all_points_valid")

    insufficient = selection_for((
        (7, 9_990, 10_000, True),
        (9, 9_995, 10_000, True),
    ))
    assert insufficient.selected_subset is None

    ja = re.sub(r"\s+", " ", get_help("detailed", "ja"))
    en = re.sub(r"\s+", " ", get_help("detailed", "en"))
    simple_ja = re.sub(r"\s+", " ", get_help("simple", "ja"))
    simple_en = re.sub(r"\s+", " ", get_help("simple", "en"))

    for text in (ja,):
        assert "サブセットの最小値と最大値" in text
        assert "予定した全測定点" in text
        assert "失敗点も分母に残" in text
        assert "99%以上" in text
        assert "より大き" in text and "2件以上" in text
        assert "0.5パーセントポイント" in text
        assert "次の4条件をすべて満たす最小のサブセット" in text
        assert "精度を保証しません" in text
        assert "範囲を広げ" in text
        assert "全測定点で成功した確認済み候補" not in text

    for text in (en,):
        assert "minimum and maximum subset sizes" in text
        assert "all planned measurement points" in text
        assert "remains in the denominator" in text
        assert "at least 99%" in text
        assert "at least two larger" in text
        assert "0.5 percentage points" in text
        assert "the smallest subset that meets all four of the following conditions" in text
        assert "does not guarantee displacement or strain accuracy" in text
        assert "widen" in text
        assert "succeeds at every planned point remains eligible" not in text

    assert "標準解析の100%成功という推奨条件" not in ja
    assert "rule that requires 100% success" not in en

    app_path = _SRC_ROOT / "gui" / "app_window.py"
    tree = ast.parse(
        app_path.read_text(encoding="utf-8"), filename=str(app_path)
    )
    app_tr_literals = {
        node.args[0].value
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "tr"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        )
    }
    no_recommendation_key = (
        "現在の推奨条件を満たす候補がありません。\n"
        "サブセット上限を大きくして、もう一度比較してください。"
    )
    assert no_recommendation_key in app_tr_literals
    assert "current recommendation criteria" in EN[no_recommendation_key]
    assert "100%" not in EN[no_recommendation_key]

    recommendation_reason = EN[
        "DIC解析成功率が{minimum}以上で、より大きい探索確認済み候補を"
        "{comparators}件以上比較し、その中の最高成功率を下回る幅が{gap}パーセントポイント以内となる"
        "最小値です。"
    ]
    assert "at least {comparators} larger candidates" in recommendation_reason
    assert "below their highest rate" in recommendation_reason

    for obsolete in (
        "軽量な第1・第2段階", "探索幅監査", "検証スコア",
        "固定144条件", "最適化履歴",
    ):
        assert obsolete not in ja
    for obsolete in (
        "lightweight Stages 1 and 2", "search-range audit",
        "Validation score", "fixed exhaustive set of 144 conditions",
        "History Table",
    ):
        assert obsolete not in en

    for phrase in ("補間方法", "空間処理", "結果画面"):
        assert phrase in ja
    for phrase in (
        "Subpixel method", "spatial processing", "results screen",
    ):
        assert phrase in en


def test_stage2_report_recommendation_messages_have_exact_english_entries():
    """Pin the reason-specific strings collected from tr(...) by AST."""
    report_path = _SRC_ROOT / "gui" / "simple_optimizer_report_dialog.py"
    tree = ast.parse(
        report_path.read_text(encoding="utf-8"), filename=str(report_path)
    )
    tr_literals = {
        node.args[0].value
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "tr"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        )
    }
    no_recommendation_keys = (
        "代表画像では候補を選べましたが、全画像確認に合格しなかったため、"
        "サブセットは推奨していません。",
        "この保存結果の規則では、全予定点を解析できる候補がなかったため、"
        "サブセットは推奨していません。",
        "探索範囲を確認できる候補がなかったため、"
        "サブセットは推奨していません。",
        "DIC解析成功率が{minimum}に達する候補がなかったため、"
        "サブセットは推奨していません。",
        "より大きい探索確認済み候補を{count}件以上比較できなかったため、"
        "サブセットは推奨していません。",
        "大きい候補の最高成功率を下回る幅が{gap}パーセントポイント以内に収まる候補が"
        "なかったため、サブセットは推奨していません。",
        "選定条件を満たす候補がなかったため、"
        "サブセットは推奨していません。",
    )
    recommendation_key = (
        "DIC解析成功率が{minimum}以上で、より大きい探索確認済み候補を"
        "{comparators}件以上比較し、その中の最高成功率を下回る幅が{gap}パーセントポイント以内となる"
        "最小値です。"
    )
    expected_keys = set(no_recommendation_keys) | {recommendation_key}

    assert expected_keys <= tr_literals
    for key in expected_keys:
        assert key in EN
        assert _placeholders(key) == _placeholders(EN[key])
        assert not _JA_RE.search(EN[key])
    for key in no_recommendation_keys:
        assert "no subset is recommended" in EN[key]

    older_result_en = EN[no_recommendation_keys[1]]
    assert "100%-success rule" in older_result_en
    assert "older result" in older_result_en
    recommendation_en = EN[recommendation_key]
    assert "at least {comparators} larger candidates" in recommendation_en
    assert "search ranges were confirmed sufficient" in recommendation_en
    assert "{gap} percentage points below their highest rate" in recommendation_en


def test_help_describes_temporal_control_names_and_locations():
    """Check manual phrases for temporal control names, locations, and application scope."""
    from src.gui.help_text import get_help

    ja = get_help("detailed", "ja")
    en = get_help("detailed", "en")

    for phrase in (
        "相関重み付き時系列推定（研究モード）",
        "解析で得た生の変位を、前後の時刻の値から推定し直す機能です",
        "［表示範囲を戻す］の横",
        "全解析結果に適用",
        "［最適化］タブ",
        "最適化結果",
    ):
        assert phrase in ja
    assert "［解析設定］タブ" in ja

    for phrase in (
        "<b>Time-series estimation (Lab Mode)</b>",
        "The inputs are the correlation value and the raw displacement before correction",
        "The weight of the fit is the square of the correlation value",
        "<b>Analysis</b> tab",
        "beside <b>Reset view range</b>",
        "Apply to all analysis results",
        "<b>Optimization</b> tab",
        "Optimization results",
    ):
        assert phrase in en

    for obsolete in (
        "時間方向フィルタ", "時間DIC", "右ペイン下部", "下部パネル", "「DIC」タブ",
        "最適化履歴タブ",
    ):
        assert obsolete not in ja
    for obsolete in (
        "Temporal DIC", "bottom of the right pane", "optimization history tab",
        "DIC tab",
    ):
        assert obsolete not in en


def check_english_readme_names_and_lab_mode_scope(readme_path: Path) -> None:
    """Check the English README's control names and the Lab Mode scope of the benchmark."""
    readme = " ".join(readme_path.read_text(encoding="utf-8").split())

    assert EN["最適化"] == "Optimization"
    assert EN["逐次参照更新"] == "Incremental correlation"
    for phrase in (
        "Select **Settings → Analysis mode → Lab Mode** to access experimental methods",
        "**Incremental correlation** (“sequential update” in the benchmark report), for some image series",
        "reproducing them in the application requires Lab Mode",
        "Optional GPU processing was not used in the benchmark",
        "The **Optimization** tab",
        "multi-page TIFF",
    ):
        assert phrase in readme


@pytest.mark.skipif(
    not (_SRC_ROOT.parent / "SOURCE_COMMIT").is_file(),
    reason="SOURCE_COMMIT is absent; skip exported English README checks",
)
def test_readme_matches_help_names_and_benchmark_reference_choice():
    check_english_readme_names_and_lab_mode_scope(_SRC_ROOT.parent / "README.md")


def test_manual_matches_current_public_workflow_and_output_contract():
    """Check the listed workflow, output, and control-label phrases in both manuals."""
    from src.gui.app_window import (
        DRAW_STYLE_LABELS,
        OVERLAY_CMAP_LABELS,
        OVERLAY_LABELS,
    )
    from src.gui.help_text import get_help

    ja = get_help("detailed", "ja")
    en = get_help("detailed", "en")
    simple_ja = get_help("simple", "ja")
    simple_en = get_help("simple", "en")

    # Quick guide focuses on the first-use path; detailed manual retains the full contract.
    for text in (simple_ja, simple_en):
        assert "ROI" in text and "CSV" in text
    assert "プロジェクトに入る画像は参照画像1枚だけです" in simple_ja
    assert "元の動画や画像は消さずに保管します" in simple_ja
    assert "The only image stored in the project is the reference image, so keep the original video or images" in simple_en
    for phrase in ("終了番号の画像は含みません", "サブセット21 px", "グリッド間隔10 px", "探索範囲30 px", "自動では反映されません", "名前を付けて保存", "プロジェクト読込"):
        assert phrase in simple_ja
    for phrase in ("image whose number you enter in <b>End:</b> is not included", "21 px subset", "10 px step size", "30 px search range", "not applied automatically", "Save as", "Load project"):
        assert phrase in simple_en
    assert "N−1" in ja and "N−1" in en

    assert len(OVERLAY_LABELS) == 9
    assert "選べるのはExx、Eyy、Exy、ε1、ε2、θ_p、相関、U、Vの9項目です" in ja
    assert "The nine items are Exx, Eyy, Exy, ε1, ε2, θ_p, Correlation, U, and V" in en
    assert len(DRAW_STYLE_LABELS) == 4
    for label in DRAW_STYLE_LABELS:
        assert f"［{label}］" in ja
    assert "文字コードはcp932、改行はCRLFです" in ja
    assert "Westerweel &amp; Scarano" in ja
    for gui_label in (
        "［名前を付けて保存…］",
        "［上書き保存］",
        "［設定］→［解析モード］→［研究モード］",
        "カスタム参照を作成",
        "ソース:",
        "解析と同じ",
        "別ファイル",
        "別フォルダ",
        "開始:",
        "終了:",
        "ステップ:",
        "ROI 有効化",
        "設定目安を計算",
        "動画エクスポート",
        "サブセット別 CSV",
        "外れ値しきい値:",
        "多項式次数:",
        "周囲の広さ:",
        "適用範囲:",
        "外れ値のみ置換",
        "全点を局所フィット",
        "変位平滑 σ:",
        "90%保持波長 [px]:",
        "画像処理画面を起動…",
        "シングル解析と同期",
    ):
        assert gui_label in ja
    for gui_label in (
        "Start:",
        "End:",
        "Frame step:",
        "Scale mm/px:",
        "Same as input",
        "Other file",
        "Other folder",
        "Pick rectangle",
        "Full image",
        "Subset:",
        "Step size:",
        "Search range:",
        "Incremental correlation",
        "Global motion prediction",
        "Displacement smoothing &sigma;:",
        "1 (diff)",
        "90% wavelength [px]:",
        "Regularization λ:",
        "Parabolic fit",
        "Gaussian fit",
        "Subset shape function",
        "Displacement field",
        "Post-processing / correction",
        "Outlier threshold:",
        "Neighborhood size:",
        "Replace outliers only",
        "Refit all points",
        "Optimization results",
        "Save as…",
        "Load project",
        "Outlier removal",
        "Flat-field correction (I/I0)",
        "Display range",
        "Log transform (Beer-Lambert)",
        "Time average",
        "Custom reference",
        "Source:",
        "Select source…",
        "Polynomial order:",
        "Apply to:",
        "Time-series estimation (Lab Mode)",
        "Use time-series estimation",
        "Run time-series estimation",
        "Temporal window [images]:",
        "Cutoff frequency [Hz]:",
        "Suggest settings",
    ):
        assert gui_label in en
    for obsolete in (
        "「DIC」タブ", "2. フレーム範囲", "全 8 種",
        "pip install muDIC", "σ を 2〜5", "σ=4〜5", "1〜2 が安全圏",
        "推奨設定を計算",
    ):
        assert obsolete not in ja
    for obsolete in (
        "［<b>プロジェクト保存</b>］",
        "［研究用モード］",
        "muDIC / Global",
        "参照フレームをカスタム作成する",
        "ROI を有効化",
        "接触円半径から推奨設定を計算・適用",
        "現在表示で動画エクスポート (AVI)",
        "サブセット別 CSV エクスポート（ひずみ/変位）",
        "np.gradient で strain",
        "純粋に「外れ値除去の効果」",
        "アウトライアのみ",
        "全点を再計算",
        "画像処理画面を起動...",
        "GUIと同期",
    ):
        assert obsolete not in ja
    for obsolete in (
        "Range &amp; Scale",
        "Build a custom reference frame",
        "Same as analysis data",
        "Compute &amp; apply recommended settings from contact radius",
        "Recompute all points by local fit",
        "difference between them visualizes purely the effect of outlier removal",
        "Use correlation-weighted time-series estimation",
        "Calculate time-series estimate",
        "Temporal window [frames]",
        "B&amp;C ROI measurement",  # former name
    ):
        assert obsolete not in en
    assert "DIC tab" not in en


def test_ghost_removal_help_and_tooltip_disclose_validation_limits(app, tmp_path, monkeypatch):
    """Keep the ghost-removal risk visible in the manual and tooltip in both languages."""
    from src.gui.help_text import get_help

    ja = " ".join(get_help("detailed", "ja").split())
    en = " ".join(get_help("detailed", "en").split())

    # Check the feature's own paragraph so unrelated warnings elsewhere in the
    # manual cannot satisfy the requirement to disclose its signal-change risk.
    ja = re.search(r"<h3>6\.10 .*?<p><a href", ja).group(0)
    en = re.search(r"<h3>6\.10 .*?<p><a href", en).group(0)
    for phrase in (
        "<b>【研究モード限定】</b>",
        "初期状態はOFFです",
        "試料の模様が混ざる",
        "測定する変位まで変わります",
        "ゴースト除去のONとOFFで結果を比べてください",
    ):
        assert phrase in ja
    for phrase in (
        "<b>[Lab Mode only]</b>",
        "off by default",
        "contains part of the specimen pattern, the measured displacement also changes",
        "Compare results with static artifact removal on and off",
    ):
        assert phrase in en

    from src.gui import ui_profile
    from src.gui.app_window import MainWindow

    monkeypatch.setattr(
        ui_profile,
        "_PREF_PATH",
        tmp_path / "missing" / "app_preferences.json",
    )
    previous_language = i18n.get_language()
    tooltips = {}
    quality_tooltips = {}
    try:
        for language in ("ja", "en"):
            i18n.set_language(language)
            window = MainWindow()
            try:
                tooltips[language] = window._chk_ghost.toolTip()
                quality_tooltips[language] = window._slider_quality.toolTip()
                assert window._chk_ghost.isChecked() is False
            finally:
                window._shell_force_close = True
                window.close()
                app.processEvents()
    finally:
        i18n.set_language(previous_language)

    for phrase in (
        "試料の模様を変える場合があります",
        "既知の変位で使用前後を比べてください",
        "初期状態はOFF",
    ):
        assert phrase in tooltips["ja"]
    for phrase in (
        "alter the specimen pattern",
        "Compare results with and without it on images with known displacement",
        "off by default",
    ):
        assert phrase in tooltips["en"]

    for phrase in (
        "表示色と相関集計だけ",
        "解析の数値は変わらず、点の棄却も補正も行いません",
    ):
        assert phrase in quality_tooltips["ja"]
    for phrase in (
        "only display colors and the correlation summary",
        "Analysis values stay the same, and no point is rejected or corrected",
    ):
        assert phrase in quality_tooltips["en"]


def test_user_facing_text_does_not_expose_the_obsolete_4c_section_name():
    """Neither source language may expose the former internal section number."""
    from src.gui.help_text import get_help

    assert "4c" not in get_help("detailed", "ja")
    assert "section 4c" not in get_help("detailed", "en")


# Dictionary value and placeholder consistency

def test_catalog_values_nonempty():
    bad = [k for k, v in EN.items() if not (isinstance(v, str) and v.strip())]
    assert not bad, f"Empty/non-string EN value: {bad}"


def test_catalog_placeholder_parity():
    mismatched = []
    for k, v in EN.items():
        if _placeholders(k) != _placeholders(v):
            mismatched.append(
                f"{k!r}: key={sorted(_placeholders(k))} != value={sorted(_placeholders(v))}"
            )
    assert not mismatched, (
        "Placeholder set mismatch between key and value (missing/differing {path} etc.):\n  "
        + "\n  ".join(mismatched)
    )


# ----------------------------------------------------------------------
# (3) Basic engine behavior
# ----------------------------------------------------------------------

def test_tr_falls_back_to_japanese_when_untranslated():
    prev = i18n.get_language()
    try:
        i18n.set_language("en")
        # a Japanese string with no catalog entry passes through unchanged (fallback)
        assert i18n.tr("__未登録の文字列__") == "__未登録の文字列__"
        i18n.set_language("ja")
        assert i18n.tr("どんな文字列でも") == "どんな文字列でも"
    finally:
        i18n.set_language(prev)


def test_set_language_clamps_unknown():
    prev = i18n.get_language()
    try:
        i18n.set_language("xx")
        assert i18n.get_language() == "ja"
        i18n.set_language("en")
        assert i18n.get_language() == "en"
        i18n.set_language("fr")
        assert i18n.get_language() == "fr"
    finally:
        i18n.set_language(prev)


def test_batch_csv_filename_example_is_fully_translated():
    key = (
        "各入力のサブセット別CSVを保存します。ファイル名は重複を避けて自動調整します。\n"
        "＜出力名＞_strain.csv / _displacement.csv / _components.csv（選んだ値による）\n"
        "文字コードcp932、改行CRLF。列の定義は詳細マニュアルを参照してください。"
    )
    translated = EN[key]
    assert "出力名" not in translated
    assert "<output_name>" in translated


def test_save_and_load_preference_roundtrip(tmp_path, monkeypatch):
    pref = tmp_path / "config" / "app_preferences.json"
    monkeypatch.setattr(i18n, "_PREF_PATH", pref)
    i18n.save_preference("en")
    assert i18n.load_preference() == "en"
    # other keys are preserved
    pref.write_text('{"language":"ja","window_w":800}', encoding="utf-8")
    i18n.save_preference("en")
    import json
    data = json.loads(pref.read_text(encoding="utf-8"))
    assert data["language"] == "en" and data["window_w"] == 800
    # a broken JSON file falls back to the default
    pref.write_text("{ broken", encoding="utf-8")
    assert i18n.load_preference() == "ja"


# ----------------------------------------------------------------------
# (4) Relaunch command and English window construction with selected internal IDs
# ----------------------------------------------------------------------

def test_relaunch_command_uses_module_invocation():
    """The relaunch command must use `-m src.main` form (not sys.argv) with the
    working directory set to REPO_ROOT, so absolute imports keep working.
    Verifies the static method only, no GUI construction needed."""
    from pathlib import Path

    import src.gui.app_window as _aw
    from src.gui.app_window import MainWindow
    program, args, cwd = MainWindow._relaunch_command()
    assert args == ["-m", "src.main"]
    # cwd must be the repository root, whatever the folder is named.
    assert Path(cwd).resolve() == Path(_aw.__file__).resolve().parents[2]
    assert program  # sys.executable is non-empty


def test_mainwindow_builds_under_english(app, tmp_path, monkeypatch):
    """Build the English window and check selected combo and preset identifiers."""
    prev = i18n.get_language()
    try:
        i18n.set_language("en")
        from src.gui import ui_profile
        monkeypatch.setattr(
            ui_profile,
            "_PREF_PATH",
            tmp_path / "missing" / "app_preferences.json",
        )
        from src.gui.app_window import MainWindow
        w = MainWindow()
        try:
            assert w.windowTitle()  # window title is set
            labels = {p.value: a.text() for p, a in w._ui_profile_actions.items()}
            assert labels == {"standard": "Standard Mode", "research": "Lab Mode"}
            assert labels["standard"] == EN["標準解析"]
            # combo box internal values are language-independent (backed by item data)
            assert w._selected_display_mode() == "heatmap_raw"
            assert w._combo_method.currentData() in ("TplMatch", "muDIC")
            assert w._selected_overlay_key() in ("exx", "eyy", "exy", "correlation", "u", "v")
            # the serialized (preset) value stays the internal id
            assert w._preset_dict()["method"] in ("TplMatch", "muDIC")
            # Lab-only methods retain their internal values under English display.
            w._apply_ui_profile_from_shell(ui_profile.UiProfile.RESEARCH)
            w._apply_preset({"method": "muDIC"})
            assert w._combo_method.currentData() == "muDIC"
            assert w._preset_dict()["method"] == "muDIC"
        finally:
            w.close()
    finally:
        i18n.set_language(prev)


# ----------------------------------------------------------------------
# (5) French catalog, French manuals and the third language in the GUI
# ----------------------------------------------------------------------

_CJK_RE = re.compile(r"[　-〿぀-ヿ㐀-鿿＀-￯]")
_TAG_RE = re.compile(r"<[^>]+>")
_FILTER_RE = re.compile(r"\(\*\.[^)]*\)")
_ENTITY_RE = re.compile(r"&(?:[a-zA-Z]+|#[0-9]+);")
_NO_BREAK = "  "


def _accelerator_count(text: str) -> int:
    return _ENTITY_RE.sub("", text.replace("&&", "")).count("&")


def _french_prose(text: str) -> str:
    """Remove the parts the French typography rules do not cover (tags, code, paths, filters)."""
    text = re.sub(r"<code>.*?</code>", " ", text, flags=re.S)
    text = _TAG_RE.sub(" ", text)
    text = _ENTITY_RE.sub(" ", text)
    text = text.replace("{{", " ").replace("}}", " ")
    text = _PLACEHOLDER_RE.sub("X", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[A-Za-z]:\\\S*|%[A-Z_]+%\\\S*", " ", text)
    text = _FILTER_RE.sub(" ", text)
    text = re.sub(r"\b\d{1,2}:\d{2}\b", " ", text)
    # Code values quoted as in the English (icgn_interp='X', 'bspline5') stay as they are.
    text = re.sub(r"[A-Za-z_][A-Za-z0-9_]*='[^'\s]*'|'[A-Za-z0-9_.+-]+'", " ", text)
    return text


def test_all_tr_literals_have_french_entry():
    missing = []
    for py, lineno, node in _iter_tr_calls():
        arg0 = node.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
            if arg0.value not in FR:
                rel = py.relative_to(_SRC_ROOT.parent)
                missing.append(f"{rel}:{lineno}  tr({arg0.value!r})")
    assert not missing, (
        "No French translation in src/i18n_catalog_fr.py:FR for this tr() literal:\n  "
        + "\n  ".join(missing)
    )


def test_french_catalog_has_the_same_keys_as_english():
    """Every English entry, dynamic keys included, has a French one, and no French key is stale."""
    assert sorted(set(EN) - set(FR)) == []
    assert sorted(set(FR) - set(EN)) == []


def test_french_number_before_px_keeps_a_nonbreaking_space():
    """A number or placeholder before px is followed by U+00A0 in French, not a plain space."""
    bad = [k for k, v in FR.items() if re.search(r"[}\d] px\b", v)]
    assert not bad, "Plain space before px in French entries:\n  " + "\n  ".join(bad)


def test_french_values_nonempty_and_without_japanese():
    bad = [k for k, v in FR.items() if not (isinstance(v, str) and v.strip())]
    assert not bad, f"Empty/non-string FR value: {bad}"
    # Japanese stays only where the English keeps it, such as the language menu.
    leaked = [
        k for k, v in FR.items()
        if set(_CJK_RE.findall(v)) - set(_CJK_RE.findall(EN[k]))
    ]
    assert not leaked, "Japanese characters in French entries:\n  " + "\n  ".join(leaked)


def test_french_keeps_placeholders_breaks_tags_filters_and_accelerators():
    problems = []
    for k, v in FR.items():
        en = EN[k]
        if _placeholders(k) != _placeholders(v):
            problems.append(f"placeholders {k!r}: {sorted(_placeholders(v))}")
        if en.count("\n") != v.count("\n"):
            problems.append(f"line breaks {k!r}")
        if _TAG_RE.findall(en) != _TAG_RE.findall(v):
            problems.append(f"HTML tags {k!r}")
        if _FILTER_RE.findall(en) != _FILTER_RE.findall(v) or en.count(";;") != v.count(";;"):
            problems.append(f"file filter {k!r}")
        if _accelerator_count(en) != _accelerator_count(v):
            problems.append(f"accelerator {k!r}")
    assert not problems, "\n  ".join(["French entries differ from English in:"] + problems)


def test_french_typography():
    """French typography: ’ and …, guillemets with no-break spaces, no-break space before : ; ! ? %."""
    problems = []
    for k, v in FR.items():
        prose = _french_prose(v)
        if "'" in prose or "..." in prose or '"' in prose:
            problems.append(f"straight quote or ASCII ellipsis {k!r}")
        for match in re.finditer(r"(.)([:;!?])(?=\s|$|\)|»)", prose):
            if match.group(1) not in _NO_BREAK and not match.group(1).isdigit():
                problems.append(f"no no-break space before {match.group(2)!r} {k!r}")
        if re.search(r"«(?![  ])|(?<![  ])»", prose):
            problems.append(f"guillemets without no-break space {k!r}")
        if re.search(r"\d ?%", prose):
            problems.append(f"percent sign without no-break space {k!r}")
    assert not problems, "\n  ".join(["French typography:"] + problems)


def test_tr_uses_english_for_a_key_missing_in_french(monkeypatch):
    monkeypatch.setitem(EN, "__英語だけの文字列__", "English only")
    monkeypatch.setattr(i18n, "_LANG", "fr")
    assert i18n.tr("__英語だけの文字列__") == "English only"
    assert i18n.tr("__未登録の文字列__") == "__未登録の文字列__"
    assert i18n.tr("閉じる") == FR["閉じる"]


def test_by_language_and_join_items_follow_the_active_language(monkeypatch):
    for language, separator in (("ja", "、"), ("en", "; "), ("fr", " ; ")):
        monkeypatch.setattr(i18n, "_LANG", language)
        assert i18n.by_language(ja="j", en="e", fr="f") == language[0]
        joined = i18n.join_items(["Échec de A", "ZNCC B"])
        if language == "ja":
            assert joined == "Échec de A、ZNCC B"
        else:
            assert joined == f"échec de A{separator}ZNCC B"


def test_save_and_load_french_preference(tmp_path, monkeypatch):
    pref = tmp_path / "config" / "app_preferences.json"
    monkeypatch.setattr(i18n, "_PREF_PATH", pref)
    i18n.save_preference("fr")
    assert i18n.load_preference() == "fr"


def test_shared_startup_function_installs_french_qt_buttons(tmp_path, monkeypatch):
    import json

    from PySide6.QtWidgets import QApplication

    import src.main as main_module
    from src.gui import theme

    pref = tmp_path / "app_preferences.json"
    pref.write_text(
        json.dumps({"language": "fr", "theme": theme.DEFAULT_THEME_ID}), encoding="utf-8")
    monkeypatch.setattr(i18n, "_PREF_PATH", pref)
    monkeypatch.setattr(theme, "_PREF_PATH", pref)
    app = QApplication.instance() or QApplication([])
    previous_language = i18n.get_language()
    previous_theme = theme.current_theme().id
    try:
        main_module.apply_saved_ui_preferences(app)
        assert i18n.get_language() == "fr"
        assert i18n.tr("画面を構築しています…") == FR["画面を構築しています…"]
        assert main_module._QT_BASE_TRANSLATOR is not None
    finally:
        if main_module._QT_BASE_TRANSLATOR is not None:
            app.removeTranslator(main_module._QT_BASE_TRANSLATOR)
            main_module._QT_BASE_TRANSLATOR = None
        i18n.set_language(previous_language)
        theme.set_theme(previous_theme)


@pytest.mark.parametrize("kind", ["simple", "detailed"])
def test_french_manual_mirrors_the_english_manual(kind):
    from src.gui.help_text import get_help

    en = get_help(kind, "en")
    fr = get_help(kind, "fr")
    assert fr != en, "the French manual is missing and falls back to English"
    en_tags = [tag.replace('src="en/', 'src="fr/') for tag in _TAG_RE.findall(en)]
    assert _TAG_RE.findall(fr) == en_tags
    assert not (set(_CJK_RE.findall(_TAG_RE.sub(" ", fr)))
                - set(_CJK_RE.findall(_TAG_RE.sub(" ", en))))
    figures = Path(__file__).resolve().parent.parent / "assets" / "manual"
    for source in re.findall(r'<img src="([^"]+)"', fr):
        assert source.startswith("fr/") and (figures / source).is_file(), source


def test_french_manual_typography():
    from src.gui.help_text import get_help

    problems = []
    for kind in ("simple", "detailed"):
        body = re.sub(r"<style>.*?</style>", " ", get_help(kind, "fr"), flags=re.S)
        # §31.1 lists the cited works under their English titles.
        body = re.sub(
            r'<a name="method-references"></a>.*?(?=<a name=)', " ", body, flags=re.S)
        for block in re.split(r"<(?:p|li|tr|td|th|h[1-4])\b[^>]*>", body):
            prose = _french_prose(block)
            snippet = " ".join(prose.split())[:80]
            if "'" in prose or "..." in prose:
                problems.append(f"{kind}: straight apostrophe or ASCII ellipsis: {snippet}")
            for match in re.finditer(r"(.)([:;!?])(?=\s|$|\)|»)", prose):
                if match.group(1) not in _NO_BREAK and not match.group(1).isdigit():
                    problems.append(
                        f"{kind}: no no-break space before {match.group(2)!r}: {snippet}")
    assert not problems, "\n  ".join(["French manual typography:"] + problems)


def test_mainwindow_builds_under_french(app, tmp_path, monkeypatch):
    """Build the French window: the language menu lists French, menus read French."""
    prev = i18n.get_language()
    try:
        i18n.set_language("fr")
        from src.gui import ui_profile
        monkeypatch.setattr(
            ui_profile, "_PREF_PATH", tmp_path / "missing" / "app_preferences.json")
        from src.gui.app_window import MainWindow
        w = MainWindow()
        try:
            actions = w._lang_action_group.actions()
            assert [a.data() for a in actions] == ["ja", "en", "fr"]
            assert [a.text() for a in actions] == ["日本語", "English", "Français"]
            labels = {p.value: a.text() for p, a in w._ui_profile_actions.items()}
            assert labels == {"standard": "Mode standard", "research": "Mode laboratoire"}
            assert w._selected_display_mode() == "heatmap_raw"
            assert w._preset_dict()["method"] in ("TplMatch", "muDIC")
        finally:
            w.close()
    finally:
        i18n.set_language(prev)
