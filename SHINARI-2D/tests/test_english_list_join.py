"""English list joins found by the 2026-11-04 English review.

Items such as the reasons why progressive subset reduction is unavailable may
contain commas, so English joins them with "; " and starts each item in lower
case. Japanese keeps the ideographic comma.
"""
import pytest

from src.gui.batch_panel import load_notice_line
from src.i18n import get_language, join_items, set_language, tr


@pytest.fixture
def language():
    old = get_language()
    yield set_language
    set_language(old)


def test_japanese_join_keeps_the_ideographic_comma(language):
    language("ja")
    assert join_items(["A", "", None, "B"]) == "A\u3001B"


def test_english_join_uses_semicolons_and_lower_case_items(language):
    language("en")
    reasons = [tr("解析方法はZNCCが必要"), tr("固定参照が必要"),
               tr("サブピクセル法は放物線、Gaussian、IC-GNのいずれかが必要")]
    assert join_items(reasons) == (
        "ZNCC analysis is required; a fixed reference is required; "
        "the subpixel method must be Parabolic fit, Gaussian fit, or IC-GN")


def test_english_join_keeps_acronyms_and_hyphenated_names(language):
    language("en")
    assert join_items(["IC-GN only", "Lucas-Kanade results", "A"]) == (
        "IC-GN only; Lucas-Kanade results; a")


def test_older_project_line_reads_as_one_english_list(language):
    language("en")
    line = load_notice_line([
        tr("Lucas-Kanadeの保存結果（方式は廃止、再解析はZNCC）"),
        tr("逐次の放物線・ガウスは廃止（次回は逐次初期値更新、保存済み結果は保持）"),
        tr("適応参照更新は廃止（次回は逐次初期値更新、保存済み結果は保持）"),
        tr("8 bit変換で解析した結果"),
    ])
    assert line == (
        "Older project: saved Lucas-Kanade results (method retired, rerun with ZNCC); "
        "incremental parabolic/Gaussian: now initial guess, results kept; "
        "adaptive reference: now incremental initial guess, results kept; "
        "results analyzed after 8-bit conversion")
