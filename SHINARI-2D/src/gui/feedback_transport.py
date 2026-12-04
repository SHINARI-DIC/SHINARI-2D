"""Image preparation and HTTPS transport for the feedback dialog."""

from __future__ import annotations

import base64
import binascii
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from PySide6.QtCore import QByteArray, QBuffer, QIODevice, QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QImage, QImageReader, QPainter
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest


# Feedback goes to the original SHINARI-2D developer. Redistributors can
# replace this /exec URL with their own compatible receiver, or set it to an
# empty string to disable submission; no credential belongs in this file.
FEEDBACK_ENDPOINT = "https://script.google.com/macros/s/AKfycbxFtZWJH_zeJ_mmGu18mXqLb8y0jRP7HR5nh_QcANgsjsPrmsJuOnYhEpoX5xmV5tod/exec"
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PAYLOAD_BYTES = 7 * 1024 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
MAX_IMAGE_PIXELS = 24_000_000
REQUEST_TIMEOUT_MS = 90_000
_UUID4 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\Z")
_FIELDS = {
    "protocol", "request_id", "type", "description", "steps", "name",
    "email", "app_version", "attachments",
}
_REASONS = {
    "invalid_request", "unsupported_protocol", "invalid_attachment",
    "payload_too_large", "id_conflict", "daily_limit", "storage_limit",
    "busy", "temporary_failure", "not_initialized",
    "not_configured", "storage_conflict", "service_unavailable",
}


class FeedbackInputError(ValueError):
    """Validation failure identified by a machine-readable reason code."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def configured() -> bool:
    """Check whether the endpoint is an HTTPS Apps Script /exec URL."""
    return _valid_endpoint(FEEDBACK_ENDPOINT)


def _valid_endpoint(endpoint: str) -> bool:
    try:
        parsed = urlsplit(endpoint)
        return (
            parsed.scheme == "https" and parsed.netloc == "script.google.com"
            and not parsed.query and not parsed.fragment
            and re.fullmatch(r"/macros/s/[A-Za-z0-9_-]+/exec", parsed.path) is not None
        )
    except (TypeError, ValueError):
        return False


def prepare_image(path: str | Path) -> dict[str, str]:
    """Re-encode PNG/JPEG pixels after applying stored image orientation.

    Source metadata is not copied; JPEG output uses quality 90.
    """
    try:
        source = Path(path)
        if source.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise FeedbackInputError("attachment_invalid")
        with source.open("rb") as stream:
            raw = stream.read(MAX_IMAGE_BYTES + 1)
    except FeedbackInputError:
        raise
    except (OSError, ValueError):
        raise FeedbackInputError("attachment_unreadable") from None
    if len(raw) > MAX_IMAGE_BYTES:
        raise FeedbackInputError("attachment_too_large")
    buffer = QBuffer()
    buffer.setData(QByteArray(raw))
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer)
    reader.setDecideFormatFromContent(True)
    reader.setAutoTransform(True)
    image_format = bytes(reader.format()).lower()
    size = reader.size()
    if (
        image_format not in {b"png", b"jpeg", b"jpg"}
        or size.width() <= 0 or size.height() <= 0
    ):
        raise FeedbackInputError("attachment_invalid")
    if max(size.width(), size.height()) > 16384 or size.width() * size.height() > MAX_IMAGE_PIXELS:
        raise FeedbackInputError("attachment_dimensions")
    decoded = reader.read()
    if decoded.isNull():
        raise FeedbackInputError("attachment_invalid")
    # Draw onto a fresh image so source text/EXIF is not copied.
    pixels = QImage(decoded.size(), QImage.Format.Format_ARGB32)
    if pixels.isNull():
        raise FeedbackInputError("attachment_invalid")
    pixels.fill(0)
    painter = QPainter(pixels)
    painter.drawImage(0, 0, decoded)
    painter.end()
    output = QBuffer()
    output.open(QIODevice.OpenModeFlag.WriteOnly)
    is_png = image_format == b"png"
    if not pixels.save(output, "PNG" if is_png else "JPEG", -1 if is_png else 90):
        raise FeedbackInputError("attachment_invalid")
    encoded = bytes(output.data())
    if len(encoded) > MAX_IMAGE_BYTES:
        raise FeedbackInputError("attachment_too_large")
    return {
        "mime": "image/png" if is_png else "image/jpeg",
        "data": base64.b64encode(encoded).decode("ascii"),
    }


def encode_payload(payload: dict) -> bytes:
    """Validate feedback fields and encode protocol 1 as UTF-8 JSON."""
    if not isinstance(payload, dict) or set(payload) != _FIELDS:
        raise FeedbackInputError("invalid_request")
    if type(payload["protocol"]) is not int or payload["protocol"] != 1:
        raise FeedbackInputError("unsupported_protocol")
    if not isinstance(payload["request_id"], str) or not _UUID4.fullmatch(payload["request_id"]):
        raise FeedbackInputError("invalid_request")
    if payload["type"] not in ("bug", "feature", "question"):
        raise FeedbackInputError("invalid_request")
    for key, limit in (("description", 8000), ("steps", 4000), ("name", 100), ("email", 254), ("app_version", 32)):
        value = payload[key]
        if (
            not isinstance(value, str) or len(value) > limit
            or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", value)
        ):
            raise FeedbackInputError("invalid_request")
        if key in {"description", "app_version"} and not value.strip():
            raise FeedbackInputError("invalid_request")
        if key in {"name", "email", "app_version"} and any(c in value for c in "\r\n\t"):
            raise FeedbackInputError("invalid_request")
    if payload["email"] and not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", payload["email"]):
        raise FeedbackInputError("invalid_request")
    attachments = payload["attachments"]
    if not isinstance(attachments, list) or len(attachments) > 3:
        raise FeedbackInputError("invalid_attachment")
    total = 0
    for item in attachments:
        if not isinstance(item, dict) or set(item) != {"mime", "data"}:
            raise FeedbackInputError("invalid_attachment")
        if item["mime"] not in ("image/png", "image/jpeg") or not isinstance(item["data"], str):
            raise FeedbackInputError("invalid_attachment")
        if len(item["data"]) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
            raise FeedbackInputError("payload_too_large")
        try:
            raw = base64.b64decode(item["data"], validate=True)
        except (binascii.Error, ValueError):
            raise FeedbackInputError("invalid_attachment") from None
        matches = (
            len(raw) >= 33 and raw.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR") if item["mime"] == "image/png"
            else raw.startswith(b"\xff\xd8\xff") and raw.endswith(b"\xff\xd9")
        )
        if not matches or not raw:
            raise FeedbackInputError("invalid_attachment")
        total += len(raw)
        if len(raw) > MAX_IMAGE_BYTES or total > MAX_TOTAL_IMAGE_BYTES:
            raise FeedbackInputError("payload_too_large")
    try:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (UnicodeError, ValueError, TypeError):
        raise FeedbackInputError("invalid_request") from None
    if len(encoded) > MAX_PAYLOAD_BYTES:
        raise FeedbackInputError("payload_too_large")
    return encoded


def _decode_response(raw: bytes, request_id: str) -> dict:
    if len(raw) > MAX_RESPONSE_BYTES:
        raise FeedbackInputError("invalid_response")
    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        raise FeedbackInputError("invalid_response") from None
    if (
        not isinstance(result, dict) or type(result.get("protocol")) is not int
        or result["protocol"] != 1 or result.get("request_id") != request_id
        or result.get("status") not in ("accepted", "rejected", "unknown")
    ):
        raise FeedbackInputError("invalid_response")
    if result["status"] == "accepted":
        receipt = result.get("receipt_id")
        if (
            not isinstance(receipt, str)
            or not re.fullmatch(r"[A-Za-z0-9-]{1,80}", receipt)
            or result.get("notification") not in ("sent", "pending")
            or type(result.get("duplicate")) is not bool
        ):
            raise FeedbackInputError("invalid_response")
        return {
            "protocol": 1, "request_id": request_id, "status": "accepted",
            "receipt_id": receipt, "notification": result["notification"],
            "duplicate": result["duplicate"], "retryable": False,
        }
    if (
        not isinstance(result.get("reason"), str)
        or result["reason"] not in _REASONS or type(result.get("retryable")) is not bool
    ):
        raise FeedbackInputError("invalid_response")
    retry_after = result.get("retry_after", 0)
    if type(retry_after) is not int or not 0 <= retry_after <= 86400:
        raise FeedbackInputError("invalid_response")
    return {
        "protocol": 1, "request_id": request_id, "status": result["status"],
        "reason": result["reason"], "retryable": result["retryable"],
        "retry_after": retry_after,
    }


class FeedbackClient(QObject):
    """Submit one report asynchronously, with a timeout and no automatic retry."""

    finished = Signal(dict)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._manager = QNetworkAccessManager(self)
        self._reply = None
        self._request_id = ""
        self._response = bytearray()
        self._redirects = 0
        self._generation = 0
        self.busy = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(lambda: self._fail("timeout"))

    def send(self, payload: dict) -> bool:
        """Return True when started; busy returns False without a finished signal.

        Validation failure returns False and queues a rejected finished result;
        start failures complete with a failure result. Started requests emit
        finished once on acceptance, rejection, timeout, or cancellation.
        """
        if self.busy:
            return False
        self._generation += 1
        generation = self._generation
        self._request_id = payload.get("request_id", "") if isinstance(payload, dict) else ""
        try:
            if not configured():
                raise FeedbackInputError("not_configured")
            data = encode_payload(payload)
        except FeedbackInputError as exc:
            result = self._failure(exc.code, "rejected")
            QTimer.singleShot(0, self, lambda: self.finished.emit(result) if generation == self._generation else None)
            return False
        self.busy = True
        self._redirects = 0
        self._timer.start(REQUEST_TIMEOUT_MS)
        try:
            self._start(QUrl(FEEDBACK_ENDPOINT), data)
        except Exception:
            self._fail("network_error")
            return False
        return True

    def _start(self, url: QUrl, data: bytes | None = None) -> None:
        request = QNetworkRequest(url)
        request.setAttribute(QNetworkRequest.Attribute.RedirectPolicyAttribute, QNetworkRequest.RedirectPolicy.ManualRedirectPolicy)
        request.setAttribute(QNetworkRequest.Attribute.CookieLoadControlAttribute, QNetworkRequest.LoadControl.Manual)
        request.setAttribute(QNetworkRequest.Attribute.CookieSaveControlAttribute, QNetworkRequest.LoadControl.Manual)
        request.setAttribute(QNetworkRequest.Attribute.AuthenticationReuseAttribute, QNetworkRequest.LoadControl.Manual)
        request.setRawHeader(b"Accept", b"application/json")
        request.setRawHeader(b"User-Agent", b"SHINARI-2D-Feedback/1")
        self._response = bytearray()
        if data is not None:
            request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json; charset=utf-8")
            reply = self._manager.post(request, QByteArray(data))
        else:
            reply = self._manager.get(request)
        self._reply = reply
        reply.readyRead.connect(lambda: self._read(reply))
        reply.finished.connect(lambda: self._complete(reply))
        reply.sslErrors.connect(lambda _errors: self._fail("ssl_error") if self._reply is reply else None)

    def _read(self, reply) -> None:
        if reply is not self._reply:
            return
        self._response.extend(bytes(reply.read(MAX_RESPONSE_BYTES + 1 - len(self._response))))
        if len(self._response) > MAX_RESPONSE_BYTES:
            self._fail("invalid_response")

    def _complete(self, reply) -> None:
        if reply is not self._reply:
            return
        self._read(reply)
        if reply is not self._reply:
            return
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if status in (301, 302, 303, 307, 308):
            target = reply.attribute(QNetworkRequest.Attribute.RedirectionTargetAttribute)
            target = reply.url().resolved(target) if isinstance(target, QUrl) else QUrl()
            # ContentService returns a one-use result URL. Follow it with GET,
            # never forward the original POST/attachments to a redirected host.
            if (
                status not in (302, 303) or self._redirects >= 3
                or target.scheme() != "https" or target.host() != "script.googleusercontent.com"
                or target.userName() or target.password() or target.port(-1) != -1
            ):
                self._fail("unsafe_redirect")
                return
            self._reply = None
            reply.deleteLater()
            self._redirects += 1
            try:
                self._start(target)
            except Exception:
                self._fail("network_error")
            return
        if reply.error() != QNetworkReply.NetworkError.NoError or status != 200:
            self._fail("network_error")
            return
        try:
            result = _decode_response(bytes(self._response), self._request_id)
        except FeedbackInputError as exc:
            self._fail(exc.code)
            return
        self._finish(result)

    def _failure(self, reason: str, status: str = "unknown") -> dict:
        return {
            "protocol": 1, "request_id": self._request_id, "status": status,
            "reason": reason, "retryable": status == "unknown",
        }

    def _fail(self, reason: str) -> None:
        if self.busy:
            self._finish(self._failure(reason))

    def _finish(self, result: dict) -> None:
        self._timer.stop()
        reply, self._reply = self._reply, None
        self.busy = False
        if reply is not None:
            if not reply.isFinished():
                reply.abort()
            reply.deleteLater()
        self._response.clear()
        self.finished.emit(result)

    def cancel(self) -> None:
        """Complete an active request as unknown/cancelled; server acceptance may exist."""
        self._fail("cancelled")
