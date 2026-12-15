"""Native Google Drive mounting and VM GCP authentication over ColabRuntime hooks.

Instead of scraping a pseudo-terminal (`pty`) around `colab drivemount`, this
module directly attaches `ColabRuntime.colab_request_hook` to intercept Colab's
`dfs_ephemeral` credential-propagation handshake:

1. Kernel executes `from google.colab import drive; drive.mount(path)`.
2. Kernel emits a `colab_request` (`authType == "dfs_ephemeral"`).
3. Our hook sends `GET` + `POST (dryrun=true)` to
   `/tun/m/credentials-propagation/{endpoint}`.
   - Fast path: if `success` is already `True`, it immediately sends
     `POST (dryrun=false)` and replies to the kernel -> one-step mount!
   - Consent path: if Google returns `unauthorized_redirect_uri`, the worker
     thread pauses on `confirm_event`, surfaces the consent URL (and optionally
     opens the local browser), and waits for `complete_mount(...)`.
4. Once confirmed, `POST (dryrun=false)` propagates credentials to the VM and
   `_send_colab_reply` unblocks `drive.mount(...)`.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from colab_cli.runtime import ColabRuntime
from colab_cli.state import SessionState
from colab_cli.utils import get_status_code, render_display_data

logger = logging.getLogger(__name__)

DEFAULT_MOUNT_TIMEOUT_SEC: Optional[float] = None
DEFAULT_FAST_WAIT_SEC = 25.0
URL_PATTERN = re.compile(r"https://[^\s'\"<>\]\)]+")


def parse_propagation_response(resp: Any) -> Dict[str, Any]:
    """Parse Colab's XSSI-prefixed JSON payload defensively (never raises)."""
    text = getattr(resp, "text", "") or ""
    for candidate in (text, text.split("\n", 1)[-1], text.rsplit("\n", 1)[-1]):
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return {}


def send_colab_reply(wsclient: Any, deserialize_msg: Dict[str, Any], msg_id: Any) -> None:
    """Send `colab_reply` on the Jupyter stdin channel so the kernel stops waiting."""
    reply = wsclient.session.msg(
        "input_reply",
        {"value": {"type": "colab_reply", "colab_msg_id": msg_id}},
    )
    if "header" in deserialize_msg:
        reply["parent_header"] = deserialize_msg["header"]
    wsclient.stdin_channel.send(reply)


def format_kernel_outputs(outputs: List[Dict[str, Any]]) -> str:
    """Flatten Jupyter kernel output messages into readable text."""
    parts: List[str] = []
    for out in outputs or []:
        if "text" in out:
            parts.append(str(out["text"]))
        elif "data" in out:
            rendered = render_display_data(out["data"])
            if rendered is not None:
                parts.append(str(rendered))
        elif out.get("output_type") == "error":
            tb = out.get("traceback")
            if tb:
                parts.append("".join(tb))
            else:
                parts.append(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}")
    return "".join(parts).strip()


@dataclass
class PendingDriveMount:
    session_name: str
    mount_path: str
    created_at: float = field(default_factory=time.monotonic)
    auth_event: threading.Event = field(default_factory=threading.Event)
    confirm_event: threading.Event = field(default_factory=threading.Event)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    auth_url: Optional[str] = None
    browser_opened: bool = False
    auto_authorized: bool = False
    propagation_ok: Optional[bool] = None
    error: Optional[str] = None
    outputs_text: str = ""
    thread: Optional[threading.Thread] = None


class DriveMountManager:
    """Coordinates non-blocking Google Drive mounts across Colab sessions."""

    def __init__(
        self,
        runtime_factory: Optional[Callable[[SessionState], ColabRuntime]] = None,
        browser_opener: Optional[Callable[[str], bool]] = None,
        confirm_timeout_sec: Optional[float] = DEFAULT_MOUNT_TIMEOUT_SEC,
    ) -> None:
        self._runtime_factory = runtime_factory or self._default_runtime_factory
        self._browser_opener = browser_opener or (lambda u: bool(webbrowser.open(u)))
        self._confirm_timeout_sec = confirm_timeout_sec
        self._lock = threading.Lock()
        self._pending: Dict[str, PendingDriveMount] = {}

    @staticmethod
    def _default_runtime_factory(session_state: SessionState) -> ColabRuntime:
        return ColabRuntime(
            session_state.url,
            session_state.token,
            session_name=session_state.name,
            kernel_id=session_state.kernel_id,
            session_id=session_state.session_id,
        )

    def get_pending(self, session_name: str) -> Optional[PendingDriveMount]:
        with self._lock:
            p = self._pending.get(session_name)
            if p and p.done_event.is_set():
                return p
            return p

    def _clear_pending(self, session_name: str, expected: Optional[PendingDriveMount] = None) -> None:
        with self._lock:
            cur = self._pending.get(session_name)
            if cur is not None and (expected is None or cur is expected):
                del self._pending[session_name]

    def start_mount(
        self,
        session_state: SessionState,
        authorized_session: Any,
        colab_domain: str,
        mount_path: str = "/content/drive",
        force_remount: bool = False,
        open_browser: bool = True,
        fast_wait_seconds: float = DEFAULT_FAST_WAIT_SEC,
        account_email: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Start mounting Google Drive on the given Colab session.

        If Drive is already authorized for this session/account, this completes
        in a single call and returns `status="mounted"`. Otherwise it returns
        `status="authorization_required"` with `auth_url` and pauses the mount
        worker until `complete_mount(session_name)` is invoked.
        """
        session_name = session_state.name

        with self._lock:
            existing = self._pending.get(session_name)
            if existing is not None and not existing.done_event.is_set():
                if existing.auth_url:
                    return {
                        "status": "authorization_required",
                        "session": session_name,
                        "mount_path": existing.mount_path,
                        "auth_url": existing.auth_url,
                        "browser_opened": existing.browser_opened,
                        "account_email": account_email,
                        "already_pending": True,
                        "next_step": (
                            "Approve Google Drive access in your browser (make sure "
                            "to pick the same Google account as Colab CLI), then call "
                            f"`colab_drive_mount_complete(session={session_name!r})`."
                        ),
                    }
                return {
                    "status": "in_progress",
                    "session": session_name,
                    "mount_path": existing.mount_path,
                    "message": "A Drive mount operation is already in progress for this session.",
                }

            pending = PendingDriveMount(session_name=session_name, mount_path=mount_path)
            self._pending[session_name] = pending

        code = (
            "from google.colab import drive\n"
            f"drive.mount({mount_path!r}, force_remount={bool(force_remount)!r})\n"
        )

        def worker() -> None:
            runtime = self._runtime_factory(session_state)

            def drivefs_hook(deserialize_msg: Dict[str, Any], wsclient: Any) -> bool:
                content = deserialize_msg.get("content", {})
                if content.get("request", {}).get("authType") != "dfs_ephemeral":
                    return False

                msg_id = deserialize_msg.get("metadata", {}).get("colab_msg_id")
                prop_url = (
                    f"{colab_domain.rstrip('/')}/tun/m/credentials-propagation/"
                    f"{session_state.endpoint}"
                )
                params = {
                    "authuser": "0",
                    "authtype": "dfs_ephemeral",
                    "version": "2",
                    "dryrun": "true",
                    "propagate": "true",
                    "record": "false",
                }
                try:
                    resp = authorized_session.request("GET", prop_url, params=params)
                    data = parse_propagation_response(resp)
                    status_code = get_status_code(resp)
                    token = data.get("token") if status_code == 200 else None
                    if not token:
                        pending.propagation_ok = False
                        pending.error = (
                            f"Failed fetching Drive propagation XSRF token "
                            f"(HTTP {status_code}): {data.get('error') or data.get('message') or ''}"
                        ).strip()
                        return True

                    headers = {"x-goog-colab-token": token}
                    resp = authorized_session.request(
                        "POST",
                        prop_url,
                        params=params,
                        headers=headers,
                        files={"file_id": (None, "empty.ipynb")},
                    )
                    data = parse_propagation_response(resp)
                    status_code = get_status_code(resp)

                    if data.get("success"):
                        pending.auto_authorized = True
                    else:
                        uri = data.get("unauthorized_redirect_uri")
                        if not uri:
                            pending.propagation_ok = False
                            pending.error = (
                                f"Drive credential propagation dry-run failed "
                                f"(HTTP {status_code}): {data.get('error') or data.get('message') or 'no redirect URI returned'}"
                            )
                            return True

                        pending.auth_url = uri
                        if open_browser:
                            try:
                                pending.browser_opened = bool(self._browser_opener(uri))
                            except Exception:
                                pending.browser_opened = False
                        pending.auth_event.set()

                        # Wait until user calls complete_mount() or cancel_mount()
                        deadline = (
                            None
                            if self._confirm_timeout_sec is None
                            else time.monotonic() + self._confirm_timeout_sec
                        )
                        while deadline is None or time.monotonic() < deadline:
                            if pending.cancel_event.is_set():
                                pending.propagation_ok = False
                                pending.error = "Drive mount cancelled by user."
                                return True
                            if pending.confirm_event.wait(timeout=0.25):
                                break
                        else:
                            pending.propagation_ok = False
                            pending.error = (
                                f"Timed out after {int(self._confirm_timeout_sec or 0)}s "
                                "waiting for Drive authorization confirmation."
                            )
                            return True

                    # Propagate credentials to VM (`dryrun=false`)
                    params["dryrun"] = "false"
                    resp = authorized_session.request(
                        "POST",
                        prop_url,
                        params=params,
                        headers=headers,
                        files={"file_id": (None, "empty.ipynb")},
                    )
                    status_code = get_status_code(resp)
                    if status_code == 200:
                        pending.propagation_ok = True
                    else:
                        err_data = parse_propagation_response(resp)
                        detail = err_data.get("error") or err_data.get("message") or ""
                        pending.propagation_ok = False
                        pending.error = (
                            f"Drive credentials could not be propagated (HTTP {status_code}). "
                            f"{detail} "
                            "Make sure you approved Drive access using the same Google "
                            "account reported by `colab_auth_status`."
                        ).strip()
                except Exception as exc:
                    pending.propagation_ok = False
                    pending.error = f"Drive credential propagation exception: {exc}"
                finally:
                    try:
                        send_colab_reply(wsclient, deserialize_msg, msg_id)
                    except Exception as exc:
                        logger.warning("Failed sending colab_reply: %s", exc)
                return True

            runtime.colab_request_hook = drivefs_hook
            try:
                outputs = runtime.execute_code(
                    code,
                    allow_stdin=True,
                    timeout=self._confirm_timeout_sec,
                )
                pending.outputs_text = format_kernel_outputs(outputs)
                # Detect kernel-level Python error output
                for out in outputs or []:
                    if out.get("output_type") == "error" and not pending.error:
                        pending.error = (
                            f"{out.get('ename', 'Error')}: {out.get('evalue', '')}"
                        )
            except Exception as exc:
                if not pending.error:
                    pending.error = str(exc)
            finally:
                try:
                    runtime.stop()
                except Exception:
                    pass
                pending.done_event.set()

        t = threading.Thread(
            target=worker,
            name=f"colab-drivemount-{session_name}",
            daemon=True,
        )
        pending.thread = t
        t.start()

        # Poll until either the mount completes (auto-authorized / already mounted)
        # or Google requests browser consent (`auth_event`).
        deadline = time.monotonic() + max(1.0, fast_wait_seconds)
        while time.monotonic() < deadline:
            if pending.done_event.is_set():
                self._clear_pending(session_name, expected=pending)
                if pending.error:
                    return {
                        "status": "error",
                        "session": session_name,
                        "mount_path": mount_path,
                        "error": pending.error,
                        "output": pending.outputs_text,
                    }
                return {
                    "status": "mounted",
                    "session": session_name,
                    "mount_path": mount_path,
                    "mydrive_path": f"{mount_path.rstrip('/')}/MyDrive",
                    "auto_authorized": pending.auto_authorized,
                    "output": pending.outputs_text,
                }
            if pending.auth_event.is_set():
                return {
                    "status": "authorization_required",
                    "session": session_name,
                    "mount_path": mount_path,
                    "auth_url": pending.auth_url,
                    "browser_opened": pending.browser_opened,
                    "account_email": account_email,
                    "next_step": (
                        "Open the authorization URL (already opened in your browser if "
                        "supported), sign in with the same Google account as Colab, click "
                        "Allow, and then call "
                        f"`colab_drive_mount_complete(session={session_name!r})`."
                    ),
                }
            time.sleep(0.1)

        return {
            "status": "in_progress",
            "session": session_name,
            "mount_path": mount_path,
            "message": (
                f"Mount is still running after {fast_wait_seconds:.0f}s without requesting "
                "new authorization. Call `colab_drive_status` or `colab_drive_mount_complete` "
                "shortly to check completion."
            ),
        }

    def complete_mount(
        self,
        session_name: str,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Signal that the user approved Google Drive consent and await mount completion."""
        with self._lock:
            pending = self._pending.get(session_name)

        if pending is None:
            return {
                "status": "no_pending_mount",
                "session": session_name,
                "message": (
                    f"No pending Drive mount for session '{session_name}'. "
                    "Call `colab_drive_status` to check if Drive is already mounted, "
                    "or `colab_drive_mount_start` to start mounting."
                ),
            }

        pending.confirm_event.set()
        wait_timeout = None if timeout_seconds is None else max(1.0, float(timeout_seconds))
        finished = pending.done_event.wait(timeout=wait_timeout)
        if not finished:
            return {
                "status": "timeout",
                "session": session_name,
                "mount_path": pending.mount_path,
                "error": (
                    f"Timed out after {float(timeout_seconds or 0):.0f}s waiting for `drive.mount` "
                    "to complete on the Colab kernel."
                ),
            }

        self._clear_pending(session_name, expected=pending)
        if pending.error:
            return {
                "status": "error",
                "session": session_name,
                "mount_path": pending.mount_path,
                "error": pending.error,
                "output": pending.outputs_text,
            }
        return {
            "status": "mounted",
            "session": session_name,
            "mount_path": pending.mount_path,
            "mydrive_path": f"{pending.mount_path.rstrip('/')}/MyDrive",
            "auto_authorized": pending.auto_authorized,
            "output": pending.outputs_text,
        }

    def cancel_mount(self, session_name: str) -> Dict[str, Any]:
        """Cancel a pending Drive mount cleanly."""
        with self._lock:
            pending = self._pending.get(session_name)
        if pending is None:
            return {
                "status": "no_pending_mount",
                "session": session_name,
            }
        pending.cancel_event.set()
        pending.done_event.wait(timeout=10.0)
        self._clear_pending(session_name, expected=pending)
        return {
            "status": "cancelled",
            "session": session_name,
            "mount_path": pending.mount_path,
        }


@dataclass
class PendingGcpAuth:
    session_name: str
    created_at: float = field(default_factory=time.monotonic)
    prompt_event: threading.Event = field(default_factory=threading.Event)
    code_event: threading.Event = field(default_factory=threading.Event)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    prompt_text: str = ""
    auth_url: Optional[str] = None
    browser_opened: bool = False
    verification_code: str = ""
    error: Optional[str] = None
    outputs_text: str = ""
    thread: Optional[threading.Thread] = None


class GcpAuthManager:
    """Two-step VM-side GCP authentication (`google.colab.auth.authenticate_user()`)."""

    def __init__(
        self,
        runtime_factory: Optional[Callable[[SessionState], ColabRuntime]] = None,
        browser_opener: Optional[Callable[[str], bool]] = None,
        timeout_sec: Optional[float] = DEFAULT_MOUNT_TIMEOUT_SEC,
    ) -> None:
        self._runtime_factory = runtime_factory or DriveMountManager._default_runtime_factory
        self._browser_opener = browser_opener or (lambda u: bool(webbrowser.open(u)))
        self._timeout_sec = timeout_sec
        self._lock = threading.Lock()
        self._pending: Dict[str, PendingGcpAuth] = {}

    def start_auth(
        self,
        session_state: SessionState,
        open_browser: bool = True,
        wait_seconds: float = 25.0,
    ) -> Dict[str, Any]:
        """Start `auth.authenticate_user()` on the VM for GCS / BigQuery access."""
        session_name = session_state.name
        with self._lock:
            existing = self._pending.get(session_name)
            if existing and not existing.done_event.is_set() and existing.prompt_event.is_set():
                return {
                    "status": "verification_code_required",
                    "session": session_name,
                    "auth_url": existing.auth_url,
                    "prompt": existing.prompt_text,
                    "browser_opened": existing.browser_opened,
                    "already_pending": True,
                }
            pending = PendingGcpAuth(session_name=session_name)
            self._pending[session_name] = pending

        code = (
            "import builtins, os, re, sys\n"
            "os.environ['USE_AUTH_EPHEM'] = '0'\n"
            "_orig_stdout = sys.stdout\n"
            "_orig_input = builtins.input\n"
            "_captured = []\n"
            "class _AuthTee:\n"
            "    def write(self, s):\n"
            "        _captured.append(s)\n"
            "        return _orig_stdout.write(s)\n"
            "    def flush(self):\n"
            "        return _orig_stdout.flush()\n"
            "def _patched_input(prompt=''):\n"
            "    urls = re.findall(r'https://[^\\s\\'\"<>]+', ''.join(_captured))\n"
            "    hint = f' [AUTH_URL={urls[-1]}]' if urls else ''\n"
            "    return _orig_input(f'{prompt}{hint}')\n"
            "sys.stdout = _AuthTee()\n"
            "builtins.input = _patched_input\n"
            "try:\n"
            "    from google.colab import auth\n"
            "    auth.authenticate_user()\n"
            "    print('GCP_AUTH_COMPLETE')\n"
            "finally:\n"
            "    sys.stdout = _orig_stdout\n"
            "    builtins.input = _orig_input\n"
        )

        def worker() -> None:
            runtime = self._runtime_factory(session_state)

            def stdin_hook(prompt: str) -> str:
                pending.prompt_text = str(prompt or "")
                # Also inspect any buffered output if URL wasn't in prompt directly
                match = URL_PATTERN.search(pending.prompt_text)
                if match:
                    pending.auth_url = match.group(0)
                    if open_browser:
                        try:
                            pending.browser_opened = bool(self._browser_opener(pending.auth_url))
                        except Exception:
                            pending.browser_opened = False
                pending.prompt_event.set()

                deadline = (
                    None
                    if self._timeout_sec is None
                    else time.monotonic() + self._timeout_sec
                )
                while deadline is None or time.monotonic() < deadline:
                    if pending.cancel_event.is_set():
                        return ""
                    if pending.code_event.wait(timeout=0.25):
                        return pending.verification_code
                pending.error = "Timed out waiting for GCP verification code."
                return ""

            try:
                outputs = runtime.execute_code(
                    code,
                    allow_stdin=True,
                    stdin_hook=stdin_hook,
                    timeout=self._timeout_sec,
                )
                pending.outputs_text = format_kernel_outputs(outputs)
                for out in outputs or []:
                    if out.get("output_type") == "error" and not pending.error:
                        pending.error = f"{out.get('ename', 'Error')}: {out.get('evalue', '')}"
            except Exception as exc:
                if not pending.error:
                    pending.error = str(exc)
            finally:
                try:
                    runtime.stop()
                except Exception:
                    pass
                pending.done_event.set()

        t = threading.Thread(target=worker, name=f"colab-gcp-auth-{session_name}", daemon=True)
        pending.thread = t
        t.start()

        deadline = time.monotonic() + max(1.0, wait_seconds)
        while time.monotonic() < deadline:
            if pending.done_event.is_set():
                with self._lock:
                    self._pending.pop(session_name, None)
                if pending.error:
                    return {
                        "status": "error",
                        "session": session_name,
                        "error": pending.error,
                        "output": pending.outputs_text,
                    }
                return {
                    "status": "authenticated",
                    "session": session_name,
                    "output": pending.outputs_text,
                }
            if pending.prompt_event.is_set():
                # Try extracting URL from prompt; note Colab sometimes prints URL
                # to stdout before sending `Enter verification code:`.
                return {
                    "status": "verification_code_required",
                    "session": session_name,
                    "auth_url": pending.auth_url,
                    "prompt": pending.prompt_text,
                    "browser_opened": pending.browser_opened,
                    "next_step": (
                        "Visit the Google auth link in your browser, copy the "
                        "verification code, and call "
                        f"`colab_gcp_auth_complete(session={session_name!r}, verification_code=...)`."
                    ),
                }
            time.sleep(0.1)

        return {
            "status": "in_progress",
            "session": session_name,
            "message": "GCP auth flow started and is still waiting for kernel prompt.",
        }

    def complete_auth(
        self,
        session_name: str,
        verification_code: str,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            pending = self._pending.get(session_name)
        if pending is None:
            return {
                "status": "no_pending_auth",
                "session": session_name,
                "message": "No pending VM GCP auth flow. Call `colab_gcp_auth_start` first.",
            }
        pending.verification_code = verification_code.strip()
        pending.code_event.set()
        wait_timeout = None if timeout_seconds is None else max(1.0, float(timeout_seconds))
        finished = pending.done_event.wait(timeout=wait_timeout)
        with self._lock:
            self._pending.pop(session_name, None)
        if not finished:
            return {
                "status": "timeout",
                "session": session_name,
                "error": f"Timed out after {float(timeout_seconds or 0):.0f}s waiting for GCP auth to finish.",
            }
        if pending.error:
            return {
                "status": "error",
                "session": session_name,
                "error": pending.error,
                "output": pending.outputs_text,
            }
        return {
            "status": "authenticated",
            "session": session_name,
            "output": pending.outputs_text,
        }
