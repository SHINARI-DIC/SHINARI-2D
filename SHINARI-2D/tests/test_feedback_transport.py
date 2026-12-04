"""Validate feedback inputs and response handling with a fake network manager."""

import base64
import copy
import json
import uuid

import pytest
from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QObject, QUrl, Signal
from PySide6.QtGui import QImage
from PySide6.QtNetwork import QNetworkReply, QNetworkRequest

from src.gui import feedback_transport as transport


ENDPOINT = "https://script.google.com/macros/s/TEST_ONLY_NOT_DEPLOYED/exec"


def payload():
    return {
        "protocol": 1, "request_id": str(uuid.uuid4()), "type": "bug",
        "description": "報告内容", "steps": "", "name": "", "email": "",
        "app_version": "1.1.0", "attachments": [],
    }


def accepted(request_id):
    return {
        "protocol": 1, "request_id": request_id, "status": "accepted",
        "receipt_id": request_id, "duplicate": False, "notification": "sent",
    }


@pytest.mark.parametrize("url", [
    "", "http://script.google.com/macros/s/id/exec", "https://script.google.com/macros/s/id/dev",
    "https://script.google.com.evil.invalid/macros/s/id/exec",
    "https://attacker@script.google.com/macros/s/id/exec",
    "https://script.google.com:443/macros/s/id/exec",
    "https://script.google.com/macros/s/id/exec?token=x",
    "https://script.google.com/macros/s/id/exec#x",
    "https://docs.google.com/forms/x", None,
])
def test_endpoint_validator_rejects_disallowed_url_forms(url):
    assert not transport._valid_endpoint(url)


def test_public_endpoint_without_credentials():
    assert transport._valid_endpoint(ENDPOINT)


def test_shipped_endpoint_is_configured_not_a_test_placeholder():
    assert transport.configured()
    assert transport.FEEDBACK_ENDPOINT != ENDPOINT


def test_explicit_payload_only_and_no_mutation():
    value = payload()
    original = copy.deepcopy(value)
    assert json.loads(transport.encode_payload(value)) == original
    assert value == original
    value["project_path"] = "must-not-leave-the-app"
    with pytest.raises(transport.FeedbackInputError, match="invalid_request"):
        transport.encode_payload(value)


@pytest.mark.parametrize("field,value,code", [
    ("protocol", True, "unsupported_protocol"),
    ("protocol", 2, "unsupported_protocol"),
    ("request_id", "not-a-uuid", "invalid_request"),
    ("description", " \n", "invalid_request"),
    ("description", "a" * 8001, "invalid_request"),
    ("steps", "a" * 4001, "invalid_request"),
    ("name", "a" * 101, "invalid_request"),
    ("email", "a\nb", "invalid_request"),
    ("app_version", "", "invalid_request"),
    ("type", "relay-mail", "invalid_request"),
    ("attachments", [{}] * 4, "invalid_attachment"),
    ("attachments", [{"mime": "image/png", "data": "invalid!!!"}], "invalid_attachment"),
    ("attachments", [{"mime": "image/png", "data": base64.b64encode(b"text").decode()}], "invalid_attachment"),
])
def test_invalid_inputs_rejected_before_network(field, value, code):
    item = payload()
    item[field] = value
    with pytest.raises(transport.FeedbackInputError, match=code):
        transport.encode_payload(item)


def test_image_reencoded_without_source_metadata_or_path(app, tmp_path):
    source = QImage(20, 12, QImage.Format.Format_ARGB32)
    source.fill(0xff8899aa)
    source.setText("Author", "private-name")
    image_path = tmp_path / "private-filename.png"
    assert source.save(str(image_path), "PNG")
    item = transport.prepare_image(image_path)
    assert set(item) == {"mime", "data"}
    assert item["mime"] == "image/png"
    raw = base64.b64decode(item["data"])
    assert b"private-name" not in raw
    assert b"private-filename" not in raw
    restored = QImage.fromData(raw)
    assert restored.size() == source.size()
    assert restored.textKeys() == []
    assert restored.pixel(4, 4) == source.pixel(4, 4)
    submission = payload()
    submission["attachments"] = [item]
    transport.encode_payload(submission)


def test_jpeg_and_invalid_images(app, tmp_path):
    source = QImage(10, 10, QImage.Format.Format_RGB32)
    source.fill(0xff123456)
    path = tmp_path / "selected.jpeg"
    assert source.save(str(path), "JPEG")
    item = transport.prepare_image(path)
    assert item["mime"] == "image/jpeg"
    value = payload()
    value["attachments"] = [item]
    transport.encode_payload(value)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(transport.FeedbackInputError, match="attachment_invalid"):
        transport.prepare_image(bad)
    with pytest.raises(transport.FeedbackInputError, match="attachment_unreadable"):
        transport.prepare_image(tmp_path / "missing.png")
    with pytest.raises(transport.FeedbackInputError, match="attachment_invalid"):
        transport.prepare_image(tmp_path / "not-a-photo.exe")


def test_selected_file_size_limit(app, tmp_path):
    path = tmp_path / "large.png"
    path.write_bytes(b"a" * (transport.MAX_IMAGE_BYTES + 1))
    with pytest.raises(transport.FeedbackInputError, match="attachment_too_large"):
        transport.prepare_image(path)


def test_compressed_image_exceeding_pixel_limit_is_rejected(app, tmp_path):
    source = QImage(6000, 5000, QImage.Format.Format_Mono)
    source.fill(0)
    path = tmp_path / "oversized-dimensions.png"
    assert source.save(str(path), "PNG")
    assert path.stat().st_size < transport.MAX_IMAGE_BYTES
    with pytest.raises(transport.FeedbackInputError, match="attachment_dimensions"):
        transport.prepare_image(path)


@pytest.mark.parametrize("change", [
    {"protocol": True}, {"request_id": "someone-else"}, {"status": "ok"},
    {"receipt_id": "<script>"}, {"notification": "unknown"}, {"duplicate": 0},
    {"status": "rejected", "reason": ["bad"], "retryable": True},
])
def test_untrusted_responses_do_not_leak_or_claim_success(change):
    value = payload()
    reply = accepted(value["request_id"])
    reply.update(change)
    with pytest.raises(transport.FeedbackInputError, match="invalid_response"):
        transport._decode_response(json.dumps(reply).encode(), value["request_id"])


def test_nested_response_is_rejected_without_a_callback_exception(client):
    sender, results = client
    assert sender.send(payload())
    sender._manager.calls[0][3].deliver(b"[" * 18000 + b"0" + b"]" * 18000)
    assert results[0]["reason"] == "invalid_response"
    assert not sender.busy


def test_delayed_validation_result_cancelled_when_parent_is_deleted(app, monkeypatch, capfd):
    monkeypatch.setattr(transport, "FEEDBACK_ENDPOINT", "")
    parent = QObject()
    sender = transport.FeedbackClient(parent)
    results = []
    sender.finished.connect(results.append)
    assert not sender.send(payload())
    parent.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    assert results == []
    assert "Signal source has been deleted" not in capfd.readouterr().err


class FakeReply(QObject):
    readyRead = Signal()
    finished = Signal()
    sslErrors = Signal(list)

    def __init__(self, request):
        super().__init__()
        self.request = request
        self.data = b""
        self.status = 200
        self.redirect = None
        self.error_value = QNetworkReply.NetworkError.NoError
        self.done = False
        self.aborted = False

    def read(self, limit):
        data, self.data = self.data[:limit], self.data[limit:]
        return QByteArray(data)

    def attribute(self, key):
        if key == QNetworkRequest.Attribute.HttpStatusCodeAttribute:
            return self.status
        if key == QNetworkRequest.Attribute.RedirectionTargetAttribute:
            return self.redirect

    def url(self):
        return self.request.url()

    def error(self):
        return self.error_value

    def isFinished(self):
        return self.done

    def abort(self):
        self.aborted = True
        self.done = True
        self.finished.emit()

    def deliver(self, body=b"", *, status=200, redirect=None, error=None):
        self.data = body
        self.status = status
        self.redirect = QUrl(redirect) if redirect else None
        if error is not None:
            self.error_value = error
        self.readyRead.emit()
        self.done = True
        self.finished.emit()


class FakeManager:
    def __init__(self):
        self.calls = []

    def post(self, request, body):
        reply = FakeReply(request)
        self.calls.append(("POST", request, bytes(body), reply))
        return reply

    def get(self, request):
        reply = FakeReply(request)
        self.calls.append(("GET", request, None, reply))
        return reply


@pytest.fixture
def client(app, monkeypatch):
    monkeypatch.setattr(transport, "FEEDBACK_ENDPOINT", ENDPOINT)
    result = transport.FeedbackClient()
    result._manager = FakeManager()
    replies = []
    result.finished.connect(replies.append)
    yield result, replies
    result.cancel()
    result.deleteLater()


def test_content_service_redirect_accepts_valid_response(client):
    sender, results = client
    value = payload()
    assert sender.send(value)
    assert sender.busy
    assert not sender.send(value)
    method, request, body, first = sender._manager.calls[0]
    assert method == "POST" and json.loads(body) == value
    for attr in ("CookieLoadControlAttribute", "CookieSaveControlAttribute", "AuthenticationReuseAttribute"):
        assert request.attribute(getattr(QNetworkRequest.Attribute, attr)) == QNetworkRequest.LoadControl.Manual
    first.deliver(status=302, redirect="https://script.googleusercontent.com/macros/echo?key=one-use")
    assert results == [] and sender.busy
    method, request, body, second = sender._manager.calls[1]
    assert method == "GET" and body is None
    second.deliver(json.dumps(accepted(value["request_id"])).encode())
    assert not sender.busy and not sender._timer.isActive()
    assert results[0]["status"] == "accepted"


@pytest.mark.parametrize("target,status", [
    ("https://accounts.google.com/login", 302),
    ("http://script.googleusercontent.com/result", 302),
    ("https://evil.invalid/result", 302),
    ("https://script.googleusercontent.com/result", 307),
    ("https://user:secret@script.googleusercontent.com/result", 303),
])
def test_redirect_does_not_leak_to_other_destinations(client, target, status):
    sender, results = client
    assert sender.send(payload())
    sender._manager.calls[-1][3].deliver(status=status, redirect=target)
    assert len(sender._manager.calls) == 1
    assert results[0]["status"] == "unknown"
    assert results[0]["reason"] == "unsafe_redirect"


@pytest.mark.parametrize("failure", ["html", "too_large", "network", "timeout", "cancel", "ssl"])
def test_failure_is_uncertain_and_completes_once(client, failure):
    sender, results = client
    value = payload()
    before = copy.deepcopy(value)
    assert sender.send(value)
    reply = sender._manager.calls[0][3]
    if failure == "html":
        reply.deliver(b"<html>private-server-error</html>")
    elif failure == "too_large":
        reply.deliver(b"x" * (transport.MAX_RESPONSE_BYTES + 100))
    elif failure == "network":
        reply.deliver(error=QNetworkReply.NetworkError.RemoteHostClosedError)
    elif failure == "timeout":
        sender._timer.timeout.emit()
    elif failure == "cancel":
        sender.cancel()
    else:
        reply.sslErrors.emit([])
    reply.finished.emit()
    assert len(results) == 1
    assert results[0]["status"] == "unknown"
    assert results[0]["retryable"] is True
    assert "private-server-error" not in str(results)
    assert not sender.busy and not sender._timer.isActive()
    assert value == before


def test_accepted_response_with_pending_notification_is_reported_as_accepted(client):
    sender, results = client
    value = payload()
    assert sender.send(value)
    reply = accepted(value["request_id"])
    reply["notification"] = "pending"
    sender._manager.calls[0][3].deliver(json.dumps(reply).encode())
    assert results[0]["status"] == "accepted"
    assert results[0]["notification"] == "pending"


def test_no_request_without_configured_receiver(client, monkeypatch, app):
    sender, results = client
    monkeypatch.setattr(transport, "FEEDBACK_ENDPOINT", "")
    assert not sender.send(payload())
    app.processEvents()
    assert sender._manager.calls == []
    assert results[0]["reason"] == "not_configured"


def test_daily_limit_remains_rejected(client):
    sender, results = client
    value = payload()
    assert sender.send(value)
    response = {
        "protocol": 1, "request_id": value["request_id"], "status": "rejected",
        "reason": "daily_limit", "retryable": True, "retry_after": 3600,
    }
    sender._manager.calls[0][3].deliver(json.dumps(response).encode())
    assert results[0]["status"] == "rejected" and results[0]["retry_after"] == 3600
