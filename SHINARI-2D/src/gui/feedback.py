"""Feedback form for user-initiated reports with optional contact details and images."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QMessageBox, QPlainTextEdit, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from src.gui import feedback_transport as transport, theme
from src.gui.widgets import (
    _PROJECT_SAVE_LOCK_OWNER_ATTR, _project_save_lock_scope,
)
from src.i18n import tr
from src.version import __version__


class FeedbackWidget(QWidget):
    """Keep the draft in memory and own one asynchronous submission at a time."""

    def __init__(self, parent=None, *, client=None):
        super().__init__(parent)
        self.setMinimumWidth(0)
        self._client = client if client is not None else transport.FeedbackClient(self)
        self._client.finished.connect(self._on_finished)
        self._attachments = []
        self._last_fingerprint = None
        self._last_request_id = None
        self._request_ids = {}
        self._active_request_id = None
        self._accepted_fingerprint = None
        self._accepted_receipt = ""
        self._revision = 0
        self._accepted_revision = -1
        self._sending = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        title = QLabel(tr("不具合報告・要望"))
        title.setWordWrap(True)
        title.setStyleSheet(f"color: {theme.c('accent_bright')}; font-weight: bold;")
        layout.addWidget(title)
        privacy = QLabel(tr("ログイン不要・連絡先は任意"))
        privacy.setWordWrap(True)
        privacy.setToolTip(tr(
            "送信するのは入力内容、表示中のアプリの版、選択した画像だけです。\n"
            "送信した内容は、開発者が管理するGoogleの保存先に非公開で保管され、自動削除されません。\n"
            "開発者が設定した宛先へ、報告内容と画像のメール送信も試みます。\n"
            "Googleアカウント情報、ログ、解析データは自動取得しません。\n"
            "画像の付加情報は除去しますが、画像内の写り込みは残ります。\n"
            "個人情報や未公開データが写っていないか確認してください。"
        ))
        layout.addWidget(privacy)
        layout.addWidget(QLabel(tr("送信する版: {version}").format(version=__version__)))

        self._editor = QWidget()
        fields = QVBoxLayout(self._editor)
        fields.setContentsMargins(0, 0, 0, 0)
        fields.setSpacing(4)
        self._type = QComboBox()
        for label, value in ((tr("不具合"), "bug"),
                             (tr("機能の要望"), "feature"),
                             (tr("質問"), "question")):
            self._type.addItem(label, value)
        fields.addWidget(self._type)
        fields.addWidget(QLabel(tr("内容（必須）")))
        self._description = QPlainTextEdit()
        self._description.setPlaceholderText(tr("現象や希望することを入力してください。"))
        self._description.setToolTip(tr("内容は8000文字以内で入力してください。"))
        self._description.setFixedHeight(86)
        fields.addWidget(self._description)
        fields.addWidget(QLabel(tr("再現手順（任意）")))
        self._steps = QPlainTextEdit()
        self._steps.setToolTip(tr("再現手順は4000文字以内で入力してください。"))
        self._steps.setFixedHeight(58)
        fields.addWidget(self._steps)
        contact = QFormLayout()
        contact.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self._name = QLineEdit()
        self._name.setMaxLength(100)
        self._email = QLineEdit()
        self._email.setMaxLength(254)
        self._email.setToolTip(tr("返信を希望する場合だけメールアドレスを入力してください。"))
        contact.addRow(tr("名前（任意）"), self._name)
        contact.addRow(tr("返信先メール（任意）"), self._email)
        fields.addLayout(contact)
        image_label = QLabel(tr("画像（任意・3枚まで）"))
        image_label.setWordWrap(True)
        image_label.setToolTip(tr(
            "PNG/JPEGは各2 MiB以下。送信用に変換後も各2 MiB以下、合計5 MiB以下です。\n"
            "各画像は縦横16384画素以下、画素数2400万以下です。\n"
            "選択した画像だけを送信し、元画像の付加情報は取り除きます。"
        ))
        fields.addWidget(image_label)
        image_buttons = QHBoxLayout()
        self._add_image = QPushButton(tr("画像追加"))
        self._add_image.clicked.connect(self._choose_images)
        self._remove_image = QPushButton(tr("添付解除"))
        self._remove_image.setToolTip(tr("選択した添付だけを外します。元画像は削除しません。"))
        self._remove_image.clicked.connect(self._remove_selected_image)
        image_buttons.addWidget(self._add_image)
        image_buttons.addWidget(self._remove_image)
        fields.addLayout(image_buttons)
        self._image_list = QListWidget()
        self._image_list.setFixedHeight(64)
        self._image_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._image_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self._image_list.currentRowChanged.connect(self._refresh_buttons)
        fields.addWidget(self._image_list)
        layout.addWidget(self._editor)

        self._status = QLabel()
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self._receipt = QLineEdit()
        self._receipt.setReadOnly(True)
        self._receipt.setToolTip(tr("受付番号。選択してコピーできます。"))
        self._receipt.setVisible(False)
        layout.addWidget(self._receipt)
        destination = QLabel(tr("送信先: 開発者（Google保管）"))
        destination.setWordWrap(True)
        destination.setStyleSheet(f"color: {theme.c('text_muted')}; font-size: 11px;")
        layout.addWidget(destination)
        buttons = QHBoxLayout()
        self._send = QPushButton(tr("送信"))
        self._send.setObjectName("PrimaryButton")
        self._send.clicked.connect(self._submit)
        self._cancel = QPushButton(tr("送信中止"))
        self._cancel.clicked.connect(self._cancel_submission)
        buttons.addWidget(self._send)
        buttons.addWidget(self._cancel)
        layout.addLayout(buttons)
        self._new = QPushButton(tr("新しい報告"))
        self._new.clicked.connect(self._new_report)
        layout.addWidget(self._new)

        for field in (self._description, self._steps, self._name, self._email):
            field.textChanged.connect(self._draft_changed)
            field.setMinimumWidth(0)
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._type.currentIndexChanged.connect(self._draft_changed)
        self._refresh_buttons()

    def can_interact(self):
        """Allow interaction when enabled and no project save holds the window lock."""
        scope = _project_save_lock_scope(self)
        return (self.isEnabled()
                and getattr(scope, _PROJECT_SAVE_LOCK_OWNER_ATTR, None) is None)

    def focus_description(self):
        self._description.setFocus()

    def _draft_changed(self, *_args):
        self._revision += 1
        if self._accepted_receipt and not self._sending:
            self._status.setText(tr("編集した内容は未送信です。受付番号は前回送信した内容のものです。"))
            self._receipt.setToolTip(tr("前回送信した内容の受付番号。選択してコピーできます。"))
        self._refresh_buttons()

    def _refresh_buttons(self, *_args):
        self._editor.setEnabled(not self._sending)
        self._send.setEnabled(not self._sending
                              and self._revision != self._accepted_revision)
        self._cancel.setEnabled(self._sending)
        self._new.setEnabled(not self._sending)
        self._add_image.setEnabled(len(self._attachments) < 3)
        self._remove_image.setEnabled(self._image_list.currentRow() >= 0)

    def _choose_images(self):
        if not self.can_interact() or self._sending:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr("添付する画像を選択"), "",
            tr("画像 (*.png *.jpg *.jpeg)"),
        )
        if not paths:
            return
        if len(self._attachments) + len(paths) > 3:
            self._status.setText(tr("画像は3枚までです。\n枚数を減らして選び直してください。"))
            return
        prepared = []
        try:
            for path in paths:
                attachment = transport.prepare_image(path)
                size = len(base64.b64decode(attachment["data"], validate=True))
                prepared.append((Path(path).name, attachment, size))
        except transport.FeedbackInputError as exc:
            self._status.setText(tr("画像 {name}: {reason}").format(
                name=Path(path).name,
                reason=self._failure_text(getattr(exc, "code", "attachment_invalid"))))
            return
        if sum(item[2] for item in self._attachments + prepared) > 5 * 1024 * 1024:
            self._status.setText(self._failure_text("payload_too_large"))
            return
        self._attachments.extend(prepared)
        for name, _attachment, size in prepared:
            self._image_list.addItem(f"{name} ({size / 1024:.0f} KiB)")
        self._draft_changed()

    def _remove_selected_image(self):
        if not self.can_interact() or self._sending:
            return
        row = self._image_list.currentRow()
        if 0 <= row < len(self._attachments):
            self._attachments.pop(row)
            self._image_list.takeItem(row)
            self._draft_changed()

    def _draft_payload(self):
        return {
            "protocol": 1, "type": self._type.currentData(),
            "description": self._description.toPlainText().strip(),
            "steps": self._steps.toPlainText().strip(),
            "name": self._name.text().strip(), "email": self._email.text().strip(),
            "app_version": __version__,
            "attachments": [dict(item[1]) for item in self._attachments],
        }

    def _submit(self):
        if not self.can_interact() or self._sending or self._client.busy:
            return
        payload = self._draft_payload()
        for key in ("description", "steps", "email", "name"):
            value = payload.get(key, "")
            pattern = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]" if key in {"description", "steps"} else r"[\x00-\x1f\x7f]"
            if re.search(pattern, value):
                self._status.setText(tr("入力に使えない制御文字が含まれています。\n該当する文字を取り除いてから送信してください。"))
                return
        if not payload["description"] or len(payload["description"]) > 8000:
            self._status.setText(tr("内容は必須で、8000文字までです。\n内容を確認してから送信してください。"))
            self._description.setFocus()
            return
        if len(payload["steps"]) > 4000:
            self._status.setText(tr("再現手順は4000文字までです。\n短くしてから送信してください。"))
            self._steps.setFocus()
            return
        if payload["email"] and not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", payload["email"]):
            self._status.setText(tr("返信先メールの形式を確認してください。\n返信が不要なら空欄で送信できます。"))
            self._email.setFocus()
            return
        if not transport.configured():
            self._status.setText(self._failure_text("not_configured"))
            return
        fingerprint = hashlib.sha256(json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        if fingerprint == self._accepted_fingerprint:
            self._status.setText(tr("この内容は受付済みです。\n新しく送る場合は［新しい報告］を選んでください。"))
            self._receipt.setText(self._accepted_receipt)
            self._receipt.setVisible(True)
            self._accepted_revision = self._revision
            self._refresh_buttons()
            return
        self._last_request_id = self._request_ids.setdefault(fingerprint, str(uuid4()))
        self._last_fingerprint = fingerprint
        payload["request_id"] = self._last_request_id
        self._active_request_id = self._last_request_id
        self._sending = True
        self._receipt.setVisible(False)
        self._status.setText(tr("送信中です。\n受付の確認が終わるまでお待ちください。"))
        self._refresh_buttons()
        started = self._client.send(payload)
        if not started and self._active_request_id is not None:
            self._sending = False
            self._status.setText(tr("送信を開始できませんでした。\n入力は残しています。時間を置いて再送してください。"))
            self._refresh_buttons()

    def _on_finished(self, response):
        if (self._active_request_id is None
                or response.get("request_id") != self._active_request_id):
            return
        self._sending = False
        self._active_request_id = None
        if response.get("status") == "accepted" and response.get("receipt_id"):
            self._accepted_fingerprint = self._last_fingerprint
            self._accepted_revision = self._revision
            self._accepted_receipt = str(response["receipt_id"])
            self._receipt.setText(self._accepted_receipt)
            self._receipt.setToolTip(tr("受付番号。選択してコピーできます。"))
            self._receipt.setCursorPosition(0)
            self._receipt.setVisible(True)
            if response.get("notification") == "pending":
                self._status.setText(tr("受け付けました。開発者への通知メールは未確認です。\n再送せず、受付番号を控えてください。"))
            else:
                self._status.setText(tr("受け付けました。\n受付番号を控えてください。"))
        else:
            self._status.setText(self._failure_text(response.get("reason", "invalid_response")))
        self._refresh_buttons()

    @staticmethod
    def _failure_text(reason):
        if reason == "attachment_dimensions":
            return tr("画像の縦横または画素数が上限を超えています。\n画像を縮小してから選び直してください。")
        if reason in {"not_configured", "not_initialized"}:
            return tr("報告窓口の設定を確認できないため送信できません。\n入力を控え、配布元に窓口の設定を確認してください。")
        if reason in {"attachment_unreadable", "attachment_invalid", "invalid_attachment"}:
            return tr("添付画像を読み込めないか、形式が対応していません。\n開けるPNG/JPEG画像を選び直してください。")
        if reason in {"attachment_too_large", "payload_too_large"}:
            return tr("添付画像の容量が上限を超えています。\n画像を減らすか、小さい画像へ変更してください。")
        if reason in {"invalid_request", "unsupported_protocol"}:
            return tr("報告内容またはアプリの版が受付条件に合いません。\n入力を確認し、最新のアプリで再試行してください。")
        if reason in {"id_conflict", "storage_conflict"}:
            return tr("送信情報が競合したため受け付けられません。\n内容を控え、［新しい報告］から送信し直してください。")
        if reason in {"daily_limit", "storage_limit", "busy", "temporary_failure", "service_unavailable"}:
            return tr("報告窓口が混み合っているか、受付上限に達しています。\n入力は残しています。時間を置いて再送してください。")
        if reason in {"ssl_error", "unsafe_redirect"}:
            return tr("接続の安全性を確認できませんでした。\n通信環境を確認してから再送してください。")
        if reason == "cancelled":
            return tr("送信を中止しました。受付済みの可能性があります。\n同じ内容で再送すると受付状況を確認できます。")
        return tr("通信先からの受付を確認できませんでした。\n入力は残しています。同じ内容で再送できます。")

    def _cancel_submission(self):
        if self.can_interact() and self._sending:
            self._client.cancel()

    def _new_report(self):
        if not self.can_interact() or self._sending:
            return
        payload = self._draft_payload()
        if any(payload[key] for key in ("description", "steps", "name", "email", "attachments")):
            answer = QMessageBox.question(
                self, tr("新しい報告"),
                tr("入力内容と添付を消して、新しい報告を作りますか？"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        for field in (self._description, self._steps, self._name, self._email):
            field.clear()
        self._type.setCurrentIndex(0)
        self._attachments.clear()
        self._image_list.clear()
        self._last_fingerprint = self._last_request_id = None
        self._active_request_id = None
        self._request_ids.clear()
        self._accepted_fingerprint = None
        self._accepted_receipt = ""
        self._accepted_revision = -1
        self._status.clear()
        self._receipt.clear()
        self._receipt.setVisible(False)
        self._refresh_buttons()
        self.focus_description()
