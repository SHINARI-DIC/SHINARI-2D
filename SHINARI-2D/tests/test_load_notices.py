"""Settings notices share one dialog; project labels form a status-bar line."""
import pytest
from PySide6.QtWidgets import QMessageBox

from src import i18n
from src.gui.batch_panel import load_notice_line, show_load_notices
from src.i18n_catalog import EN


@pytest.fixture(autouse=True)
def japanese(monkeypatch):
    monkeypatch.setattr(i18n, "_LANG", "ja")


@pytest.fixture
def information_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(QMessageBox, "information",
                        lambda parent, title, body: calls.append((parent, title, body)))
    return calls


def test_no_notice_shows_no_dialog(information_calls):
    assert show_load_notices(None, "題", ["", None, ""]) is False
    assert information_calls == []


def test_single_notice_is_shown_unchanged(information_calls):
    assert show_load_notices(None, "題", ["", "一行目\n二行目", ""]) is True
    assert information_calls == [(None, "題", "一行目\n二行目")]


def test_notices_are_joined_in_order_with_one_blank_line(information_calls):
    assert show_load_notices(None, "題", ["A1\nA2", "S1\nS2", "T1\nT2"]) is True
    assert information_calls == [(None, "題", "A1\nA2\n\nS1\nS2\n\nT1\nT2")]


def test_empty_slots_are_skipped(information_calls):
    assert show_load_notices(None, "題", ["A1", "", "T1"]) is True
    assert information_calls == [(None, "題", "A1\n\nT1")]


def test_line_is_empty_without_labels():
    assert load_notice_line(["", None, ""]) == ""
    assert load_notice_line([]) == ""


def test_line_wraps_a_single_label():
    assert load_notice_line(["", "L2", ""]) == "旧版のプロジェクト: L2"


def test_line_joins_labels_in_order():
    assert load_notice_line(["L1", "L2", "L3"]) == "旧版のプロジェクト: L1、L2、L3"


def test_line_skips_empty_slots():
    assert load_notice_line(["L1", "", "L3"]) == "旧版のプロジェクト: L1、L3"


def test_line_uses_the_english_form_and_separator(monkeypatch):
    monkeypatch.setattr(i18n, "_LANG", "en")
    assert load_notice_line(["L1", "", "L3"]) == "Older project: L1; L3"


def test_line_texts_have_the_decided_english_entries():
    assert EN["旧版のプロジェクト: {labels}"] == "Older project: {labels}"
    assert EN["8 bit変換で解析した結果"] == "results analyzed after 8-bit conversion"


def test_load_notice_line_only_returns_text(information_calls):
    assert load_notice_line(["L1"]) == "旧版のプロジェクト: L1"
    assert information_calls == []
