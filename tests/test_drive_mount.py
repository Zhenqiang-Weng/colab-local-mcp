"""Tests for native ColabRuntime hook-based Google Drive mount and VM GCP auth."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from colab_cli.state import SessionState

from colab_local_mcp.drive_mount import DriveMountManager, GcpAuthManager


@dataclass
class FakeResponse:
    status_code: int
    text: str


class FakeStdinChannel:
    def __init__(self) -> None:
        self.sent: List[Dict[str, Any]] = []

    def send(self, msg: Dict[str, Any]) -> None:
        self.sent.append(msg)


class FakeWsSession:
    def msg(self, msg_type: str, content: Dict[str, Any]) -> Dict[str, Any]:
        return {"header": {"msg_type": msg_type}, "content": content}


class FakeWsClient:
    def __init__(self) -> None:
        self.session = FakeWsSession()
        self.stdin_channel = FakeStdinChannel()


class FakeAuthorizedSession:
    def __init__(self, responses: List[FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": method, "url": url, "kwargs": kwargs})
        return self._responses.pop(0)


class FakeDriveRuntime:
    def __init__(self, outputs: List[Dict[str, Any]] | None = None) -> None:
        self.colab_request_hook = None
        self.wsclient = FakeWsClient()
        self.stopped = False
        self._outputs = outputs or [
            {"output_type": "stream", "name": "stdout", "text": "Mounted at /content/drive\n"}
        ]

    def execute_code(self, code: str, allow_stdin: bool = False, **kwargs: Any):
        assert allow_stdin is True
        assert "drive.mount" in code
        assert self.colab_request_hook is not None
        msg = {
            "msg_type": "colab_request",
            "header": {"msg_id": "hdr-1"},
            "metadata": {"colab_msg_id": 42},
            "content": {"request": {"authType": "dfs_ephemeral"}},
        }
        handled = self.colab_request_hook(msg, self.wsclient)
        assert handled is True
        return self._outputs

    def stop(self) -> None:
        self.stopped = True


def _sample_session() -> SessionState:
    return SessionState(
        name="s1",
        token="proxy-tok",
        url="https://example.colab.runtime",
        endpoint="m-s-abc123",
    )


def test_drive_mount_auto_authorized_single_step():
    rt = FakeDriveRuntime()
    auth_sess = FakeAuthorizedSession(
        [
            FakeResponse(200, ")]}'\n" + json.dumps({"token": "xsrf-123"})),
            FakeResponse(200, ")]}'\n" + json.dumps({"success": True})),
            FakeResponse(200, ")]}'\n" + json.dumps({"success": True})),
        ]
    )
    opened: List[str] = []
    mgr = DriveMountManager(
        runtime_factory=lambda _s: rt,
        browser_opener=lambda u: opened.append(u) or True,
    )

    res = mgr.start_mount(
        _sample_session(),
        auth_sess,
        "https://colab.research.google.com",
        mount_path="/content/drive",
        fast_wait_seconds=5.0,
    )

    assert res["status"] == "mounted"
    assert res["auto_authorized"] is True
    assert res["mydrive_path"] == "/content/drive/MyDrive"
    assert opened == []
    assert len(rt.wsclient.stdin_channel.sent) == 1
    assert rt.wsclient.stdin_channel.sent[0]["content"]["value"]["colab_msg_id"] == 42
    assert rt.stopped is True


def test_drive_mount_two_step_consent_flow():
    rt = FakeDriveRuntime()
    consent_url = "https://accounts.google.com/o/oauth2/auth?scope=drive"
    auth_sess = FakeAuthorizedSession(
        [
            FakeResponse(200, ")]}'\n" + json.dumps({"token": "xsrf-456"})),
            FakeResponse(
                200,
                ")]}'\n"
                + json.dumps({"success": False, "unauthorized_redirect_uri": consent_url}),
            ),
            FakeResponse(200, ")]}'\n" + json.dumps({"success": True})),
        ]
    )
    opened: List[str] = []
    mgr = DriveMountManager(
        runtime_factory=lambda _s: rt,
        browser_opener=lambda u: opened.append(u) or True,
    )

    start_res = mgr.start_mount(
        _sample_session(),
        auth_sess,
        "https://colab.research.google.com",
        mount_path="/content/drive",
        open_browser=True,
        fast_wait_seconds=5.0,
        account_email="user@example.com",
    )
    assert start_res["status"] == "authorization_required"
    assert start_res["auth_url"] == consent_url
    assert start_res["browser_opened"] is True
    assert opened == [consent_url]

    done_res = mgr.complete_mount("s1", timeout_seconds=5.0)
    assert done_res["status"] == "mounted"
    assert done_res["auto_authorized"] is False
    assert "Mounted at /content/drive" in done_res["output"]
    assert auth_sess.calls[-1]["kwargs"]["params"]["dryrun"] == "false"


def test_drive_mount_propagation_failure_reports_actionable_error():
    rt = FakeDriveRuntime(outputs=[])
    consent_url = "https://accounts.google.com/o/oauth2/auth?scope=drive"
    auth_sess = FakeAuthorizedSession(
        [
            FakeResponse(200, ")]}'\n" + json.dumps({"token": "xsrf-789"})),
            FakeResponse(
                200,
                ")]}'\n"
                + json.dumps({"success": False, "unauthorized_redirect_uri": consent_url}),
            ),
            FakeResponse(403, ")]}'\n" + json.dumps({"error": "account mismatch"})),
        ]
    )
    mgr = DriveMountManager(
        runtime_factory=lambda _s: rt,
        browser_opener=lambda _u: False,
    )

    start_res = mgr.start_mount(
        _sample_session(),
        auth_sess,
        "https://colab.research.google.com",
        fast_wait_seconds=5.0,
    )
    assert start_res["status"] == "authorization_required"

    done_res = mgr.complete_mount("s1", timeout_seconds=5.0)
    assert done_res["status"] == "error"
    assert "HTTP 403" in done_res["error"]
    assert "same Google account" in done_res["error"]
    # Kernel still received colab_reply so it does not hang!
    assert len(rt.wsclient.stdin_channel.sent) == 1


def test_drive_mount_cancel():
    rt = FakeDriveRuntime(outputs=[])
    auth_sess = FakeAuthorizedSession(
        [
            FakeResponse(200, ")]}'\n" + json.dumps({"token": "xsrf-cancel"})),
            FakeResponse(
                200,
                ")]}'\n"
                + json.dumps(
                    {"success": False, "unauthorized_redirect_uri": "https://accounts.google.com/consent"}
                ),
            ),
        ]
    )
    mgr = DriveMountManager(
        runtime_factory=lambda _s: rt,
        browser_opener=lambda _u: True,
    )

    start_res = mgr.start_mount(
        _sample_session(), auth_sess, "https://colab.research.google.com", fast_wait_seconds=5.0
    )
    assert start_res["status"] == "authorization_required"

    cancel_res = mgr.cancel_mount("s1")
    assert cancel_res["status"] == "cancelled"
    assert len(rt.wsclient.stdin_channel.sent) == 1


def test_gcp_auth_two_step_captures_url_and_submits_code():
    received_codes: List[str] = []

    class FakeGcpRuntime:
        def execute_code(self, code: str, allow_stdin: bool = False, stdin_hook=None, **kwargs):
            assert allow_stdin is True
            assert stdin_hook is not None
            val = stdin_hook(
                "Enter verification code: [AUTH_URL=https://accounts.google.com/o/oauth2/auth?client=1]"
            )
            received_codes.append(val)
            return [{"output_type": "stream", "name": "stdout", "text": "GCP_AUTH_COMPLETE\n"}]

        def stop(self) -> None:
            pass

    opened: List[str] = []
    mgr = GcpAuthManager(
        runtime_factory=lambda _s: FakeGcpRuntime(),
        browser_opener=lambda u: opened.append(u) or True,
    )

    start_res = mgr.start_auth(_sample_session(), open_browser=True, wait_seconds=5.0)
    assert start_res["status"] == "verification_code_required"
    assert start_res["auth_url"] == "https://accounts.google.com/o/oauth2/auth?client=1"
    assert opened == ["https://accounts.google.com/o/oauth2/auth?client=1"]

    done_res = mgr.complete_auth("s1", "4/0A-sample-code", timeout_seconds=5.0)
    assert done_res["status"] == "authenticated"
    assert received_codes == ["4/0A-sample-code"]
