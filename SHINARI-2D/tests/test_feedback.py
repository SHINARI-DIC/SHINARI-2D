"""Test feedback UI, request identifiers, and save locks with a stub client."""

from copy import deepcopy
import base64
import os
from pathlib import Path
from uuid import UUID

import pytest
from PySide6.QtCore import QObject, QPoint, Signal
from PySide6.QtGui import QColor, QFontDatabase, QImage
from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from src import i18n
from src.gui import feedback
from src.gui.widgets import acquire_project_save_ui_lock, release_project_save_ui_lock


class FakeClient(QObject):
    finished = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.busy = False
        self.sent = []
        self.allow_start = True
        self.cancelled = 0

    def send(self, payload):
        self.sent.append(deepcopy(payload))
        self.busy = self.allow_start
        return self.allow_start

    def respond(self, status="unknown", reason="network_error", **extra):
        self.busy = False
        self.finished.emit({
            "protocol": 1, "request_id": self.sent[-1]["request_id"],
            "status": status, "reason": reason, "retryable": status != "accepted",
            **extra,
        })

    def cancel(self):
        self.cancelled += 1
        self.respond(reason="cancelled")


@pytest.fixture(autouse=True)
def private_preferences(monkeypatch, tmp_path):
    from src.gui import plot_export, theme, ui_profile

    preference_path = tmp_path / "app_preferences.json"
    for module in (i18n, plot_export, theme, ui_profile):
        monkeypatch.setattr(module, "_PREF_PATH", preference_path)
    monkeypatch.setattr(i18n, "_LANG", "ja")
    monkeypatch.setattr(feedback.transport, "FeedbackClient", FakeClient)
    monkeypatch.setattr(feedback.transport, "configured", lambda: True)


@pytest.fixture
def editor(app):
    widget = feedback.FeedbackWidget()
    yield widget
    widget.close()


def test_only_explicit_fields_and_selected_images_are_submitted(editor, monkeypatch, tmp_path):
    image_path = tmp_path / "private-name.png"
    image = QImage(8, 8, QImage.Format.Format_RGB32)
    image.fill(QColor("blue"))
    image.setText("Author", "private account")
    assert image.save(str(image_path))
    assert QImage(str(image_path)).text("Author") == "private account"
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([str(image_path)], ""))
    editor._description.setPlainText("The preview does not match.")
    editor._steps.setPlainText("Open the input, then preview.")
    editor._type.setCurrentIndex(1)
    editor._choose_images()
    assert editor._client.sent == []
    editor._submit()
    payload = editor._client.sent[0]
    assert set(payload) == {
        "protocol", "request_id", "type", "description", "steps", "name",
        "email", "app_version", "attachments",
    }
    assert UUID(payload["request_id"]).version == 4
    assert payload["type"] == "feature"
    assert payload["name"] == payload["email"] == ""
    assert payload["app_version"] == feedback.__version__
    assert len(payload["attachments"]) == 1
    assert set(payload["attachments"][0]) == {"mime", "data"}
    raw = base64.b64decode(payload["attachments"][0]["data"])
    attached = QImage.fromData(raw)
    assert not attached.isNull()
    assert attached.textKeys() == []
    assert b"private account" not in raw
    assert "private-name" not in str(payload)
    feedback.transport.encode_payload(payload)


@pytest.mark.parametrize("description,steps", [("", ""), (" " * 3, ""), ("x" * 8001, ""), ("valid", "x" * 4001)])
def test_invalid_text_preserves_the_draft_and_starts_no_request(editor, description, steps):
    editor._description.setPlainText(description)
    editor._steps.setPlainText(steps)
    editor._submit()
    assert editor._client.sent == []
    assert editor._description.toPlainText() == description
    assert editor._steps.toPlainText() == steps
    assert editor._status.text()


def test_unconfigured_receiver_keeps_draft_without_starting(editor, monkeypatch):
    monkeypatch.setattr(feedback.transport, "configured", lambda: False)
    editor._description.setPlainText("Please add this feature.")
    editor._submit()
    assert editor._client.sent == []
    assert "報告窓口の設定を確認できない" in editor._status.text()


@pytest.mark.parametrize("email", ["not-an-email", "name@example", "a b@example.com", "a@@example.com"])
def test_invalid_optional_email_has_an_actionable_explanation(editor, email):
    editor._description.setPlainText("Report")
    editor._email.setText(email)
    editor._submit()
    assert editor._client.sent == []
    assert "メールの形式" in editor._status.text()
    assert "空欄" in editor._status.text()
    assert editor._email.text() == email


def test_retries_reuse_id_and_changes_get_another_id(editor):
    editor._description.setPlainText("Report A")
    editor._submit()
    first_id = editor._client.sent[-1]["request_id"]
    editor._submit()
    assert len(editor._client.sent) == 1
    assert not editor._editor.isEnabled()
    editor._client.respond()
    assert editor._editor.isEnabled()
    editor._submit()
    assert editor._client.sent[-1]["request_id"] == first_id
    editor._client.respond()
    editor._description.setPlainText("Report B")
    editor._submit()
    assert editor._client.sent[-1]["request_id"] != first_id
    editor._client.respond()
    editor._description.setPlainText("Report A")
    editor._submit()
    assert editor._client.sent[-1]["request_id"] == first_id


@pytest.mark.parametrize("notification", ["sent", "pending"])
def test_acceptance_keeps_input_and_displays_receipt_without_resending(editor, notification):
    editor._description.setPlainText("Please investigate.")
    editor._submit()
    editor._client.respond("accepted", receipt_id="SHINARI-123", notification=notification)
    assert editor._description.toPlainText() == "Please investigate."
    assert editor._receipt.text() == "SHINARI-123"
    assert not editor._send.isEnabled()
    if notification == "pending":
        assert "開発者への通知メールは未確認" in editor._status.text()
        assert "処理中" not in editor._status.text()
    editor._submit()
    assert len(editor._client.sent) == 1
    assert "受付済み" in editor._status.text()


def test_privacy_tooltip_states_that_reports_are_not_deleted_automatically(editor):
    from PySide6.QtWidgets import QLabel

    tips = [
        label.toolTip() for label in editor.findChildren(QLabel)
        if "非公開で保管" in label.toolTip()
    ]
    assert len(tips) == 1
    assert "自動削除されません" in tips[0]
    assert max(len(line) for line in tips[0].split("\n")) <= 64


def test_client_start_failure_can_still_explain_queued_rejection(editor):
    editor._description.setPlainText("Report")
    editor._client.allow_start = False
    editor._submit()
    assert not editor._sending
    assert editor._send.isEnabled()
    editor._client.respond("rejected", reason="invalid_request")
    assert "受付条件" in editor._status.text()
    assert editor._description.toPlainText() == "Report"


def test_synchronous_client_failure_keeps_the_specific_reason(editor, monkeypatch):
    editor._description.setPlainText("Report")

    def reject(payload):
        editor._client.finished.emit({
            "request_id": payload["request_id"], "status": "rejected",
            "reason": "payload_too_large", "retryable": False,
        })
        return False

    monkeypatch.setattr(editor._client, "send", reject)
    editor._submit()
    assert "容量が上限" in editor._status.text()
    assert editor._send.isEnabled()


def test_cancel_keeps_draft_and_same_retry_id(editor):
    editor._description.setPlainText("Report")
    editor._submit()
    first_id = editor._client.sent[-1]["request_id"]
    editor._cancel_submission()
    assert editor._client.cancelled == 1
    assert editor._description.toPlainText() == "Report"
    assert "受付済みの可能性" in editor._status.text()
    editor._submit()
    assert editor._client.sent[-1]["request_id"] == first_id


def test_old_request_callback_cannot_end_current_send(editor):
    editor._description.setPlainText("Report A")
    editor._submit()
    old_id = editor._client.sent[-1]["request_id"]
    editor._client.respond()
    editor._description.setPlainText("Report B")
    editor._submit()
    editor._client.finished.emit({
        "request_id": old_id, "status": "accepted", "receipt_id": "old",
        "notification": "sent",
    })
    assert editor._sending
    assert editor._receipt.text() == ""


def test_save_owner_blocks_send_even_if_window_is_reenabled(app):
    window = QWidget()
    editor = feedback.FeedbackWidget(window)
    editor._description.setPlainText("Report")
    owner = object()
    try:
        assert acquire_project_save_ui_lock(editor, owner)
        window.setEnabled(True)
        editor._submit()
        assert editor._client.sent == []
    finally:
        release_project_save_ui_lock(editor, owner)
        window.close()


def test_send_completion_preserves_active_project_save_lock(editor):
    editor._description.setPlainText("Report")
    editor._submit()
    owner = object()
    assert acquire_project_save_ui_lock(editor, owner)
    try:
        editor._client.respond("accepted", receipt_id="SHINARI-123", notification="sent")
        assert not editor.isEnabled()
        assert getattr(editor, "_shinari_project_save_lock_owner") is owner
    finally:
        assert release_project_save_ui_lock(editor, owner)


def test_new_report_requires_confirmation_and_resets_submission_id(editor, monkeypatch):
    editor._description.setPlainText("Report")
    editor._submit()
    original_id = editor._client.sent[-1]["request_id"]
    editor._client.respond()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.No)
    editor._new_report()
    assert editor._description.toPlainText() == "Report"
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    editor._new_report()
    assert editor._description.toPlainText() == ""
    assert editor._last_request_id is None
    editor._description.setPlainText("Report")
    editor._submit()
    assert editor._client.sent[-1]["request_id"] != original_id


@pytest.mark.parametrize("mode", ["count", "total", "invalid"])
def test_rejected_image_selection_preserves_previous_attachments(editor, monkeypatch, mode):
    first = {"mime": "image/png", "data": base64.b64encode(b"first").decode()}
    editor._attachments = [("original.png", first, 5)]
    editor._image_list.addItem("original.png")
    paths = ["a.png"] * (3 if mode == "count" else 2)
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: (paths, ""))

    def prepare(_path):
        if mode == "invalid":
            raise feedback.transport.FeedbackInputError("attachment_invalid")
        return {"mime": "image/png", "data": base64.b64encode(b"x" * (3 * 1024 * 1024)).decode()}

    monkeypatch.setattr(feedback.transport, "prepare_image", prepare)
    editor._choose_images()
    assert editor._attachments == [("original.png", first, 5)]
    assert editor._image_list.count() == 1
    assert editor._status.text()


@pytest.mark.parametrize("language", ["ja", "en"])
@pytest.mark.parametrize("reason", [
    "network_error", "timeout", "invalid_response", "cancelled", "ssl_error",
    "not_configured", "not_initialized", "invalid_request", "unsupported_protocol",
    "attachment_unreadable", "attachment_too_large", "attachment_invalid", "attachment_dimensions",
    "invalid_attachment", "payload_too_large", "id_conflict", "storage_conflict",
    "daily_limit", "storage_limit", "busy", "temporary_failure", "service_unavailable",
    "unsafe_redirect", "raw unknown exception with private path",
])
def test_failure_messages_use_two_lines_and_hide_raw_reasons(monkeypatch, language, reason):
    monkeypatch.setattr(i18n, "_LANG", language)
    message = feedback.FeedbackWidget._failure_text(reason)
    assert message.count("\n") == 1
    if "_" in reason or reason.startswith("raw "):
        assert reason not in message
    if language == "en":
        assert not any("\u3040" <= char <= "\u9fff" for char in message)


@pytest.mark.parametrize("language", ["ja", "en"])
def test_native_help_navigation_save_guard_and_narrow_render(app, monkeypatch, tmp_path, language):
    from src.gui.app_window import MainWindow
    from src.gui.styles import get_app_style

    # Register available Windows fonts for offscreen rendering in this process.
    # Product font settings remain unchanged.
    font_ids = []
    font_directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for filename in ("segoeui.ttf", "meiryo.ttc"):
        font_path = font_directory / filename
        if font_path.is_file():
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            if font_id >= 0:
                font_ids.append(font_id)
    monkeypatch.setattr(i18n, "_LANG", language)
    window = MainWindow()
    window.setStyleSheet(get_app_style())
    window.resize(820, 620)
    window.show()
    app.processEvents()
    window._main_splitter.setSizes([240, 576])
    try:
        window._act_feedback.trigger()
        app.processEvents()
        editor = window._feedback_widget
        page = window._tabs_panel.currentWidget()
        assert page.isAncestorOf(editor)
        assert editor._description.isVisible()
        assert editor._client.sent == []
        assert page.horizontalScrollBar().maximum() == 0
        assert window.width() == 820 and window.height() == 620
        # Optional screenshot destination for visual inspection; pixels are not compared here.
        artifacts = Path(os.environ.get("SHINARI_FEEDBACK_ARTIFACTS", str(tmp_path)))
        artifacts.mkdir(parents=True, exist_ok=True)
        assert window.grab().save(str(artifacts / f"feedback_{language}_top.png"))
        page.ensureWidgetVisible(editor._new)
        app.processEvents()
        assert window.grab().save(str(artifacts / f"feedback_{language}_bottom.png"))
        for control in (
            editor._type, editor._description, editor._steps, editor._name,
            editor._email, editor._image_list, editor._send, editor._cancel, editor._new,
        ):
            pos = control.mapTo(page.widget(), QPoint())
            assert pos.x() >= 0
            assert pos.x() + control.width() <= page.viewport().width() + 1
        window._tabs_panel.setCurrentIndex(0)
        old_index = window._tabs_panel.currentIndex()
        owner = object()
        assert acquire_project_save_ui_lock(window, owner)
        try:
            editor._description.setPlainText("Do not send while saving.")
            editor._submit()
            assert editor._client.sent == []
            window._act_feedback.trigger()
            assert window._tabs_panel.currentIndex() == old_index
        finally:
            release_project_save_ui_lock(window, owner)
    finally:
        window._shell_force_close = True
        window.close()
        for font_id in font_ids:
            QFontDatabase.removeApplicationFont(font_id)
