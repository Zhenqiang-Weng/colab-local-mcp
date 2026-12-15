"""Core Google Colab session, execution, Drive, job, and file manager."""

from __future__ import annotations

import base64
import datetime
import io
import json
import logging
import os
import posixpath
import re
import tarfile
import tempfile
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote

import nbformat
from nbformat.v4 import new_output

from colab_cli.client import (
    Accelerator,
    Client,
    ColabRequestError,
    HIGH_MEM_ONLY_ACCELERATORS,
    PostAssignmentResponse,
    Prod,
    Shape,
    TooManyAssignmentsError,
    Variant,
    resolve_assign_shape,
    shape_display_label,
)
from colab_cli.commands.session import GPU_ACCELERATORS, TPU_ACCELERATORS
from colab_cli.contents import ContentsClient
from colab_cli.history import HistoryLogger
from colab_cli.runtime import ColabRuntime
from colab_cli.state import SessionState, SettingsStore, StateStore
from colab_cli.utils import get_status_code, render_display_data

from colab_local_mcp.auth import (
    OAuthLoginManager,
    get_authorized_session,
    inspect_auth_status,
)
from colab_local_mcp.config import ColabMcpConfig, load_config
from colab_local_mcp.drive_mount import DriveMountManager, GcpAuthManager
from colab_local_mcp.proxy import ensure_proxy_env

logger = logging.getLogger(__name__)

TOKEN_REFRESH_MARGIN = datetime.timedelta(minutes=5)
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

DEFAULT_MAX_OUTPUT_CHARS = 30_000
DEFAULT_PLOTS_DIR = os.path.expanduser("~/.config/colab-local-mcp/plots")
REMOTE_JOBS_ROOT = "/content/.colab_mcp_jobs"

PROTECTED_RM_PATHS = frozenset(
    {
        "/",
        "/content",
        "/content/drive",
        "/content/drive/MyDrive",
        "/content/drive/Shareddrives",
        "/root",
        "/home",
        "/etc",
        "/usr",
        "/var",
    }
)

UPLOAD_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", ".mypy_cache"}
)
UPLOAD_SKIP_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
UPLOAD_SKIP_NAMES = frozenset({".env", ".DS_Store"})


def strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text or "")


def truncate_text(text: str, limit: int = DEFAULT_MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n\n... [{omitted} chars truncated] ...\n\n{text[-tail:]}"


def normalize_remote_path(path: str) -> str:
    """Normalize a remote VM POSIX path cleanly (always starts with `/`)."""
    raw = (path or "/content").strip()
    if not raw.startswith("/"):
        raw = "/" + raw
    norm = posixpath.normpath(raw)
    if not norm.startswith("/"):
        norm = "/" + norm
    return norm


def to_contents_api_path(remote_path: str) -> str:
    """Convert an absolute VM path (`/content/foo`) to Jupyter Contents API path (`content/foo`)."""
    norm = normalize_remote_path(remote_path)
    return norm.lstrip("/")


def build_colab_browser_url(
    endpoint: str, host: str = "https://colab.research.google.com"
) -> str:
    """Build the official dual-signal Colab URL that attaches the web UI to an active VM."""
    host_clean = host.rstrip("/")
    backend_path = f"/tun/m/{endpoint}"
    dbu_value = quote(backend_path, safe="")
    fragment_value = f"{host_clean}{backend_path}"
    return (
        f"{host_clean}/notebooks/empty.ipynb"
        f"?dbu={dbu_value}"
        f"#datalabBackendUrl={fragment_value}"
    )


def _validate_session_name(name: str) -> str:
    cleaned = name.strip()
    if not SESSION_NAME_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid session name {name!r}. Use 1-64 chars of letters, digits, `.`, `_`, `-`."
        )
    return cleaned


def _validate_job_id(job_id: str) -> str:
    cleaned = job_id.strip()
    if not JOB_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid job_id {job_id!r}.")
    return cleaned


def _resolve_runtime_options(
    gpu: Optional[str] = None,
    tpu: Optional[str] = None,
    high_mem: bool = False,
) -> tuple[Variant, Accelerator, Optional[Shape]]:
    if gpu and tpu:
        raise ValueError("Specify at most one of `gpu` or `tpu`, not both.")
    if tpu:
        key = tpu.strip().lower()
        if key not in TPU_ACCELERATORS:
            supported = ", ".join(k.upper() for k in TPU_ACCELERATORS)
            raise ValueError(f"Unsupported TPU {tpu!r}. Supported: {supported}.")
        variant = Variant.TPU
        accelerator = TPU_ACCELERATORS[key]
    elif gpu:
        key = gpu.strip().lower()
        if key not in GPU_ACCELERATORS:
            supported = ", ".join(k.upper() for k in GPU_ACCELERATORS)
            raise ValueError(f"Unsupported GPU {gpu!r}. Supported: {supported}.")
        variant = Variant.GPU
        accelerator = GPU_ACCELERATORS[key]
    else:
        variant = Variant.DEFAULT
        accelerator = Accelerator.NONE

    shape = resolve_assign_shape(accelerator, high_mem=high_mem)
    return variant, accelerator, shape


def _build_env_prelude(env_vars: Optional[Dict[str, str]]) -> str:
    if not env_vars:
        return ""
    lines = ["import os"]
    for key, val in env_vars.items():
        if not ENV_KEY_RE.fullmatch(str(key)):
            raise ValueError(f"Invalid environment variable name: {key!r}")
        lines.append(f"os.environ[{str(key)!r}] = {str(val)!r}")
    return "\n".join(lines) + "\n"


def _hardware_label(accelerator: str) -> str:
    return "CPU" if str(accelerator).upper() in ("NONE", "") else str(accelerator)


class ColabManager:
    """High-level controller for Google Colab runtimes, Drive mounts, jobs, and files."""

    def __init__(
        self,
        *,
        config: Optional[ColabMcpConfig] = None,
        state_store: Optional[StateStore] = None,
        settings_store: Optional[SettingsStore] = None,
        history: Optional[HistoryLogger] = None,
        client_factory: Optional[Callable[[], Client]] = None,
        authorized_session_factory: Optional[Callable[[], Any]] = None,
        runtime_factory: Optional[Callable[[SessionState], ColabRuntime]] = None,
        contents_factory: Optional[Callable[[SessionState], ContentsClient]] = None,
        drive_manager: Optional[DriveMountManager] = None,
        gcp_auth_manager: Optional[GcpAuthManager] = None,
        login_manager: Optional[OAuthLoginManager] = None,
        plots_dir: Optional[str] = None,
    ) -> None:
        self.config = config or load_config()
        ensure_proxy_env(
            http_proxy=self.config.http_proxy,
            https_proxy=self.config.https_proxy,
            auto_detect=self.config.auto_detect_system_proxy,
        )
        self.store = state_store or StateStore()
        self.settings_store = settings_store or SettingsStore()
        self.history = history or HistoryLogger()
        self._client_factory = client_factory
        self._authorized_session_factory = authorized_session_factory or (
            lambda: get_authorized_session(config=self.config)
        )
        self._runtime_factory = runtime_factory or self._default_runtime_factory
        self._contents_factory = contents_factory or (lambda s: ContentsClient(s))
        self.drive_manager = drive_manager or DriveMountManager(
            runtime_factory=self._runtime_factory,
            confirm_timeout_sec=self.config.drive_mount_timeout_s,
        )
        self.gcp_auth_manager = gcp_auth_manager or GcpAuthManager(
            runtime_factory=self._runtime_factory,
            timeout_sec=self.config.drive_mount_timeout_s,
        )
        self.login_manager = login_manager or OAuthLoginManager(
            config_path=self.config.oauth_config_path,
            config=self.config,
        )
        self.plots_dir = plots_dir or self.config.plots_dir
        self.max_output_chars = self.config.max_output_chars
        self.colab_host = self.config.colab_host
        self.remote_jobs_root = (
            self.config.remote_jobs_root
            if self.config.remote_jobs_root != "/content/.colab_mcp_jobs"
            else REMOTE_JOBS_ROOT
        )
        self.default_drive_mount_path = self.config.drive_mount_path
        self.default_exec_timeout_s = self.config.default_exec_timeout_s
        self.token_refresh_margin = datetime.timedelta(
            minutes=self.config.token_refresh_margin_minutes
        )

    def _default_runtime_factory(self, s: SessionState) -> ColabRuntime:
        def _on_kernel(kid: str) -> None:
            s.kernel_id = kid
            self.store.add(s)

        def _on_session(sid: str) -> None:
            s.session_id = sid
            self.store.add(s)

        return ColabRuntime(
            s.url,
            s.token,
            session_name=s.name,
            history=self.history,
            kernel_id=s.kernel_id,
            session_id=s.session_id,
            on_kernel_started=_on_kernel,
            on_session_started=_on_session,
        )

    def _get_client(self) -> Client:
        if self._client_factory is not None:
            return self._client_factory()
        auth_session = self._authorized_session_factory()
        return Client(Prod(), auth_session)

    def _check_drive_path_policy(self, remote_path: str) -> None:
        """Optional guardrail when `drive_allowed_prefix` / `COLAB_MCP_DRIVE_ALLOWED_PREFIX` is configured."""
        allowed_prefix = (
            os.environ.get("COLAB_MCP_DRIVE_ALLOWED_PREFIX")
            or self.config.drive_allowed_prefix
            or ""
        ).strip()
        if not allowed_prefix:
            return
        norm = normalize_remote_path(remote_path)
        if not norm.startswith("/content/drive"):
            return
        allowed_norm = normalize_remote_path(allowed_prefix)
        if norm != allowed_norm and not norm.startswith(allowed_norm + "/"):
            raise PermissionError(
                f"Access to Drive path {norm!r} is blocked by "
                f"COLAB_MCP_DRIVE_ALLOWED_PREFIX={allowed_norm!r}."
            )

    # ------------------------------------------------------------------
    # Authentication & Usage
    # ------------------------------------------------------------------
    def auth_status(self) -> Dict[str, Any]:
        return inspect_auth_status(config=self.config)

    def auth_login_start(self, open_browser: bool = True) -> Dict[str, Any]:
        return self.login_manager.start_login(open_browser=open_browser)

    def auth_login_complete(self, authorization_code: str) -> Dict[str, Any]:
        return self.login_manager.complete_login(authorization_code)

    def get_usage(self) -> Dict[str, Any]:
        client = self._get_client()
        info = client.get_consumption_user_info()
        data = info.model_dump(mode="json") if hasattr(info, "model_dump") else dict(info)
        return {
            "status": "ok",
            "usage": data,
        }

    # ------------------------------------------------------------------
    # Session Management + Web Colab Bridge
    # ------------------------------------------------------------------
    def _resolve_session_name(self, session: Optional[str]) -> str:
        if session:
            return session.strip()
        sessions = self.store.list()
        if len(sessions) == 1:
            return next(iter(sessions.keys()))
        if not sessions:
            raise KeyError(
                "No local active Colab session found. Call `colab_session_create` "
                "(or `colab_session_attach` if you already have a live Colab runtime)."
            )
        names = ", ".join(sorted(sessions.keys()))
        raise ValueError(
            f"Multiple local sessions exist ({names}); please specify `session`."
        )

    def _get_live_session(self, session: Optional[str]) -> SessionState:
        name = self._resolve_session_name(session)
        s = self.store.get(name)
        if s is None:
            raise KeyError(
                f"Session '{name}' not found locally. Call `colab_session_list` "
                "to see active sessions."
            )

        needs_refresh = (
            not s.token_expires_at
            or (
                s.token_expires_at.replace(tzinfo=datetime.timezone.utc)
                if s.token_expires_at.tzinfo is None
                else s.token_expires_at
            )
            - datetime.datetime.now(datetime.timezone.utc)
            <= self.token_refresh_margin
        )
        if needs_refresh:
            client = self._get_client()
            by_endpoint = {a.endpoint: a for a in client.list_assignments()}
            if s.endpoint in by_endpoint:
                proxy_info = by_endpoint[s.endpoint].runtime_proxy_info
                s.token = proxy_info.token
                s.url = proxy_info.url
                s.token_expires_at = proxy_info.expires_at()
                self.store.add(s)
            else:
                self.store.remove(name)
                raise KeyError(
                    f"Session '{name}' (endpoint {s.endpoint}) is no longer active "
                    "on Google Colab and was pruned from local state. Create a new "
                    "session with `colab_session_create`."
                )
        return s

    def list_sessions(self) -> Dict[str, Any]:
        client = self._get_client()
        assignments = client.list_assignments()
        by_endpoint = {a.endpoint: a for a in assignments}
        local_sessions = self.store.list()

        active_local: List[Dict[str, Any]] = []
        pruned: List[str] = []
        matched_endpoints = set()

        for name, s in sorted(local_sessions.items()):
            if s.endpoint in by_endpoint:
                matched_endpoints.add(s.endpoint)
                a = by_endpoint[s.endpoint]
                # Refresh proxy token silently in store
                s.token = a.runtime_proxy_info.token
                s.url = a.runtime_proxy_info.url
                s.token_expires_at = a.runtime_proxy_info.expires_at()
                self.store.add(s)
                active_local.append(
                    {
                        "name": name,
                        "endpoint": s.endpoint,
                        "hardware": _hardware_label(s.accelerator),
                        "variant": s.variant,
                        "machine_shape": shape_display_label(s.machine_shape),
                        "kernel_id": s.kernel_id,
                        "browser_url": build_colab_browser_url(s.endpoint, self.colab_host),
                    }
                )
            else:
                self.store.remove(name)
                pruned.append(name)

        unattached_remote: List[Dict[str, Any]] = []
        for a in assignments:
            if a.endpoint not in matched_endpoints:
                accel = a.accelerator.value if hasattr(a.accelerator, "value") else str(a.accelerator)
                variant = a.variant.name if hasattr(a.variant, "name") else str(a.variant)
                unattached_remote.append(
                    {
                        "endpoint": a.endpoint,
                        "hardware": _hardware_label(accel),
                        "variant": variant,
                        "machine_shape": shape_display_label(a.machine_shape),
                        "browser_url": build_colab_browser_url(a.endpoint, self.colab_host),
                        "hint": (
                            f"Call `colab_session_attach(endpoint={a.endpoint!r}, name='web')` "
                            "to adopt this live Google Colab runtime into MCP."
                        ),
                    }
                )

        return {
            "sessions": active_local,
            "unattached_remote_assignments": unattached_remote,
            "pruned_stale_sessions": pruned,
        }

    def attach_session(self, endpoint: str, name: str = "attached") -> Dict[str, Any]:
        """Adopt an already-running Colab server assignment (e.g. from browser Google Colab)."""
        clean_name = _validate_session_name(name)
        client = self._get_client()
        assignments = client.list_assignments()
        target = next((a for a in assignments if a.endpoint == endpoint.strip()), None)
        if target is None:
            available = [a.endpoint for a in assignments]
            raise KeyError(
                f"Active Colab endpoint {endpoint!r} not found. Active endpoints: {available}"
            )

        accel = (
            target.accelerator.value
            if hasattr(target.accelerator, "value")
            else str(target.accelerator)
        )
        variant = (
            target.variant.name if hasattr(target.variant, "name") else str(target.variant)
        )
        shape_name = (
            target.machine_shape.name
            if hasattr(target.machine_shape, "name")
            else str(target.machine_shape)
        )
        s = SessionState(
            name=clean_name,
            token=target.runtime_proxy_info.token,
            url=target.runtime_proxy_info.url,
            endpoint=target.endpoint,
            token_expires_at=target.runtime_proxy_info.expires_at(),
            variant=variant,
            accelerator=accel,
            machine_shape=shape_name,
        )
        self.store.add(s)
        return {
            "status": "attached",
            "session": clean_name,
            "endpoint": s.endpoint,
            "hardware": _hardware_label(s.accelerator),
            "machine_shape": shape_display_label(s.machine_shape),
            "browser_url": build_colab_browser_url(s.endpoint, self.colab_host),
        }

    def create_session(
        self,
        name: Optional[str] = None,
        gpu: Optional[str] = None,
        tpu: Optional[str] = None,
        high_mem: bool = False,
    ) -> Dict[str, Any]:
        clean_name = _validate_session_name(name or f"colab-{uuid.uuid4().hex[:6]}")
        existing = self.store.get(clean_name)
        if existing is not None:
            # Verify whether it's still live before refusing overwrite
            client = self._get_client()
            live_eps = {a.endpoint for a in client.list_assignments()}
            if existing.endpoint in live_eps:
                raise ValueError(
                    f"Session '{clean_name}' already exists and is live. "
                    f"Use `colab_session_create(name={clean_name!r}, reuse_if_exists=True)` "
                    "to reuse it, pick another name, or stop it first."
                )
            self.store.remove(clean_name)

        variant, accelerator, shape = _resolve_runtime_options(
            gpu=gpu, tpu=tpu, high_mem=high_mem
        )
        notes: List[str] = []
        if high_mem and accelerator in HIGH_MEM_ONLY_ACCELERATORS:
            notes.append(
                f"--high-mem ignored: {accelerator.value} only offers a single high-RAM shape."
            )

        client = self._get_client()
        try:
            res = client.assign(
                uuid.uuid4(), variant=variant, accelerator=accelerator, shape=shape
            )
        except TooManyAssignmentsError as exc:
            raise RuntimeError(
                "Colab refused allocation (HTTP 412: too many active sessions or "
                "temporary capacity limit). Call `colab_session_list` and stop unused "
                "sessions, or try a different accelerator."
            ) from exc
        except ColabRequestError as exc:
            if get_status_code(exc) == 400 and accelerator != Accelerator.NONE:
                raise RuntimeError(
                    f"Backend rejected accelerator '{accelerator.value}' (HTTP 400). "
                    "Your account may lack quota for this tier; try `gpu='T4'` or CPU."
                ) from exc
            raise

        if isinstance(res, PostAssignmentResponse):
            proxy_info = res.runtime_proxy_info
            endpoint = res.endpoint
        else:
            proxy_info = getattr(res, "runtime_proxy_info", None)
            endpoint = res.endpoint

        token = proxy_info.token if proxy_info else getattr(res, "runtime_proxy_token", "")
        url = proxy_info.url if proxy_info else ""
        expires_at = proxy_info.expires_at() if proxy_info else None

        s = SessionState(
            name=clean_name,
            token=token,
            url=url,
            endpoint=endpoint,
            token_expires_at=expires_at,
            variant=variant.value,
            accelerator=accelerator.value,
            machine_shape=(
                Shape.HIGH_RAM.name if shape == Shape.HIGH_RAM else Shape.STANDARD.name
            ),
        )
        self.store.add(s)
        self.history.log_event(
            clean_name,
            "session_created",
            {
                "endpoint": endpoint,
                "variant": variant.value,
                "accelerator": accelerator.value,
                "machine_shape": s.machine_shape,
            },
        )
        return {
            "status": "ready",
            "session": clean_name,
            "endpoint": endpoint,
            "hardware": _hardware_label(accelerator.value),
            "variant": variant.value,
            "machine_shape": shape_display_label(s.machine_shape),
            "browser_url": build_colab_browser_url(endpoint, self.colab_host),
            "notes": notes,
        }

    def ensure_session(
        self,
        name: str = "default",
        gpu: Optional[str] = None,
        tpu: Optional[str] = None,
        high_mem: bool = False,
    ) -> Dict[str, Any]:
        clean_name = _validate_session_name(name)
        try:
            s = self._get_live_session(clean_name)
            return {
                "status": "reused",
                "session": s.name,
                "endpoint": s.endpoint,
                "hardware": _hardware_label(s.accelerator),
                "variant": s.variant,
                "machine_shape": shape_display_label(s.machine_shape),
                "browser_url": build_colab_browser_url(s.endpoint, self.colab_host),
            }
        except KeyError:
            return self.create_session(name=clean_name, gpu=gpu, tpu=tpu, high_mem=high_mem)

    def session_status(self, session: Optional[str] = None) -> Dict[str, Any]:
        s = self._get_live_session(session)
        info: Dict[str, Any] = {
            "session": s.name,
            "endpoint": s.endpoint,
            "hardware": _hardware_label(s.accelerator),
            "variant": s.variant,
            "machine_shape": shape_display_label(s.machine_shape),
            "kernel_id": s.kernel_id,
            "token_expires_at": s.token_expires_at.isoformat() if s.token_expires_at else None,
            "browser_url": build_colab_browser_url(s.endpoint, self.colab_host),
        }
        # Quick non-invasive kernel probe (RAM/disk/GPU/Drive mount)
        probe_code = """
import json, os, shutil, subprocess
res = {
    "cwd": os.getcwd(),
    "drive_mounted": os.path.isdir("/content/drive/MyDrive"),
    "disk_content": shutil.disk_usage("/content")._asdict(),
}
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        stderr=subprocess.DEVNULL, text=True, timeout=5
    ).strip()
    if out:
        res["gpu"] = out
except Exception:
    pass
print("__COLAB_STATUS_JSON__" + json.dumps(res))
"""
        try:
            exec_res = self.exec_code(probe_code, session=s.name, timeout_seconds=25)
            for line in (exec_res.get("stdout") or "").splitlines():
                if line.startswith("__COLAB_STATUS_JSON__"):
                    info["vm_probe"] = json.loads(line[len("__COLAB_STATUS_JSON__"):])
                    break
        except Exception as exc:
            info["vm_probe_warning"] = str(exc)
        return info

    def session_url(
        self, session: Optional[str] = None, open_browser: bool = False
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        url = build_colab_browser_url(s.endpoint, self.colab_host)
        opened = False
        if open_browser:
            try:
                opened = bool(webbrowser.open(url))
            except Exception:
                opened = False
        return {
            "session": s.name,
            "endpoint": s.endpoint,
            "browser_url": url,
            "browser_opened": opened,
        }

    def restart_kernel(self, session: Optional[str] = None) -> Dict[str, Any]:
        s = self._get_live_session(session)
        runtime = self._runtime_factory(s)
        try:
            runtime.stop(shutdown_kernel=True)
        except Exception:
            pass
        s.kernel_id = None
        s.session_id = None
        self.store.add(s)
        return {
            "status": "kernel_restarted",
            "session": s.name,
            "note": "Kernel reset cleanly; files under /content and mounted Drive remain intact.",
        }

    def stop_session(self, session: Optional[str] = None) -> Dict[str, Any]:
        name = self._resolve_session_name(session)
        s = self.store.get(name)
        if s is None:
            return {"status": "not_found", "session": name}

        try:
            self.drive_manager.cancel_mount(name)
        except Exception:
            pass

        try:
            runtime = self._runtime_factory(s)
            runtime.stop(shutdown_kernel=True)
        except Exception:
            pass

        client = self._get_client()
        already_gone = False
        try:
            client.unassign(s.endpoint)
        except Exception as exc:
            status_code = get_status_code(exc)
            msg_low = str(exc).lower()
            if status_code == 404 or "not found" in msg_low or "no longer active" in msg_low:
                already_gone = True
                logger.info("unassign(%s) reported already gone (%s); pruning local state.", s.endpoint, exc)
            else:
                logger.warning(
                    "unassign(%s) failed (%s); preserving local session record to avoid losing a billable VM.",
                    s.endpoint,
                    exc,
                )
                return {
                    "ok": False,
                    "status": "stop_unconfirmed",
                    "session": name,
                    "endpoint": s.endpoint,
                    "error": str(exc),
                    "next_step": (
                        "Remote VM termination could not be confirmed; local session state was preserved "
                        "so you do not lose track of a potentially billable runtime. Re-run `colab_session_stop` "
                        "or verify via `colab_session_list` / Google Colab UI."
                    ),
                }

        self.store.remove(name)
        self.history.log_event(name, "session_terminated", {"reason": "mcp_requested"})
        result: Dict[str, Any] = {
            "ok": True,
            "status": "stopped",
            "session": name,
            "endpoint": s.endpoint,
        }
        if already_gone:
            result["note"] = "Remote assignment was already gone; pruned local state."
        return result

    # ------------------------------------------------------------------
    # Native Google Drive Mount & VM GCP Auth
    # ------------------------------------------------------------------
    def drive_status(
        self,
        session: Optional[str] = None,
        mount_path: Optional[str] = None,
        list_root: bool = False,
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        norm_mount = normalize_remote_path(mount_path or self.default_drive_mount_path)
        mydrive = posixpath.join(norm_mount, "MyDrive")
        code = f"""
import json, os, shutil
mount_path = {norm_mount!r}
mydrive = {mydrive!r}
mounted = os.path.isdir(mydrive) and os.path.ismount(mount_path)
if not mounted:
    mounted = os.path.isdir(mydrive)
res = {{
    "mounted": mounted,
    "mount_path": mount_path,
    "mydrive_path": mydrive,
}}
if mounted:
    try:
        du = shutil.disk_usage(mydrive)
        res["total_gb"] = round(du.total / (1024**3), 2)
        res["used_gb"] = round(du.used / (1024**3), 2)
        res["free_gb"] = round(du.free / (1024**3), 2)
    except Exception as e:
        res["disk_usage_error"] = str(e)
    if {bool(list_root)!r}:
        try:
            entries = sorted(os.listdir(mydrive))[:100]
            res["mydrive_entries"] = entries
        except Exception as e:
            res["list_error"] = str(e)
print("__COLAB_DRIVE_JSON__" + json.dumps(res))
"""
        exec_res = self.exec_code(code, session=s.name, timeout_seconds=30)
        for line in (exec_res.get("stdout") or "").splitlines():
            if line.startswith("__COLAB_DRIVE_JSON__"):
                payload = json.loads(line[len("__COLAB_DRIVE_JSON__"):])
                payload["session"] = s.name
                return payload
        return {
            "session": s.name,
            "mounted": False,
            "mount_path": norm_mount,
            "raw_output": exec_res,
        }

    def drive_mount_start(
        self,
        session: Optional[str] = None,
        mount_path: Optional[str] = None,
        force_remount: bool = False,
        open_browser: bool = True,
        fast_wait_seconds: float = 25.0,
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        norm_mount = normalize_remote_path(mount_path or self.default_drive_mount_path)

        if not force_remount:
            status = self.drive_status(session=s.name, mount_path=norm_mount, list_root=False)
            if status.get("mounted"):
                status["status"] = "already_mounted"
                return status

        auth_session = self._authorized_session_factory()
        account_email = None
        try:
            account_email = self.auth_status().get("email")
        except Exception:
            pass

        return self.drive_manager.start_mount(
            session_state=s,
            authorized_session=auth_session,
            colab_domain=self.colab_host,
            mount_path=norm_mount,
            force_remount=force_remount,
            open_browser=open_browser,
            fast_wait_seconds=fast_wait_seconds,
            account_email=account_email,
        )

    def drive_mount_complete(
        self, session: Optional[str] = None, timeout_seconds: Optional[float] = None
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        result = self.drive_manager.complete_mount(
            session_name=s.name, timeout_seconds=timeout_seconds
        )
        if result.get("status") == "mounted":
            # Verify MyDrive is live
            try:
                status = self.drive_status(
                    session=s.name,
                    mount_path=result.get("mount_path", self.default_drive_mount_path),
                    list_root=False,
                )
                result["verified_mounted"] = bool(status.get("mounted"))
                if "free_gb" in status:
                    result["free_gb"] = status["free_gb"]
            except Exception:
                pass
        return result

    def drive_mount_cancel(self, session: Optional[str] = None) -> Dict[str, Any]:
        name = self._resolve_session_name(session)
        return self.drive_manager.cancel_mount(name)

    def gcp_auth_start(
        self, session: Optional[str] = None, open_browser: bool = True
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        return self.gcp_auth_manager.start_auth(s, open_browser=open_browser)

    def gcp_auth_complete(
        self,
        verification_code: str,
        session: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        return self.gcp_auth_manager.complete_auth(
            s.name, verification_code, timeout_seconds=timeout_seconds
        )

    # ------------------------------------------------------------------
    # Code, Notebook, and Package Execution
    # ------------------------------------------------------------------
    def _collect_outputs(
        self, outputs: List[Dict[str, Any]], save_images: bool = True
    ) -> Dict[str, Any]:
        stdout_parts: List[str] = []
        stderr_parts: List[str] = []
        display_parts: List[str] = []
        saved_images: List[str] = []
        error_info: Optional[Dict[str, Any]] = None

        for out in outputs or []:
            otype = out.get("output_type")
            if otype == "stream" or ("text" in out and otype is None):
                text = str(out.get("text", ""))
                if out.get("name") == "stderr":
                    stderr_parts.append(text)
                else:
                    stdout_parts.append(text)
            elif "data" in out:
                data = out["data"]
                rendered = render_display_data(data)
                if rendered is not None:
                    display_parts.append(str(rendered))
                if save_images:
                    for mime, ext in (("image/png", "png"), ("image/jpeg", "jpg")):
                        b64_img = data.get(mime)
                        if b64_img:
                            os.makedirs(self.plots_dir, exist_ok=True)
                            img_path = os.path.join(
                                self.plots_dir,
                                f"plot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.{ext}",
                            )
                            raw = base64.b64decode(b64_img)
                            with open(img_path, "wb") as f:
                                f.write(raw)
                            saved_images.append(img_path)
            elif otype == "error":
                tb = "".join(out.get("traceback") or [])
                error_info = {
                    "ename": out.get("ename", "Error"),
                    "evalue": out.get("evalue", ""),
                    "traceback": truncate_text(strip_ansi(tb), self.max_output_chars),
                }

        return {
            "ok": error_info is None,
            "stdout": truncate_text(strip_ansi("".join(stdout_parts)), self.max_output_chars),
            "stderr": truncate_text(strip_ansi("".join(stderr_parts)), self.max_output_chars),
            "display": truncate_text(
                strip_ansi("\n".join(display_parts)), self.max_output_chars
            ),
            "saved_images": saved_images,
            "error": error_info,
        }

    def exec_code(
        self,
        code: str,
        session: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout_seconds: Optional[float] = None,
        save_images: bool = True,
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        prelude = _build_env_prelude(env)
        full_code = prelude + code
        eff_timeout = self.default_exec_timeout_s if timeout_seconds is None else timeout_seconds

        runtime = self._runtime_factory(s)
        try:
            outputs = runtime.execute_code(
                full_code,
                allow_stdin=False,
                timeout=eff_timeout if eff_timeout and eff_timeout > 0 else None,
            )
        finally:
            try:
                runtime.stop()
            except Exception:
                pass

        result = self._collect_outputs(outputs, save_images=save_images)
        result["session"] = s.name
        return result

    def exec_file(
        self,
        local_path: str,
        session: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout_seconds: Optional[float] = None,
        save_notebook_outputs: bool = False,
    ) -> Dict[str, Any]:
        p = Path(local_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Local file not found: {p}")

        if p.suffix.lower() != ".ipynb":
            code = p.read_text(encoding="utf-8")
            res = self.exec_code(
                code, session=session, env=env, timeout_seconds=timeout_seconds
            )
            res["file"] = str(p)
            return res

        # Execute Jupyter Notebook cell by cell on the persistent remote kernel
        s = self._get_live_session(session)
        nb = nbformat.read(str(p), as_version=4)
        eff_timeout = self.default_exec_timeout_s if timeout_seconds is None else timeout_seconds
        prelude = _build_env_prelude(env)
        if prelude:
            self.exec_code(prelude, session=s.name, timeout_seconds=eff_timeout, save_images=False)

        cell_results: List[Dict[str, Any]] = []
        failed_cell: Optional[int] = None

        runtime = self._runtime_factory(s)
        try:
            for idx, cell in enumerate(nb.cells):
                if cell.cell_type != "code" or not cell.source.strip():
                    continue
                outputs = runtime.execute_code(
                    cell.source,
                    allow_stdin=False,
                    timeout=eff_timeout if eff_timeout and eff_timeout > 0 else None,
                )
                if save_notebook_outputs:
                    cell.outputs = []
                    for out in outputs or []:
                        if out.get("output_type") == "stream":
                            cell.outputs.append(
                                new_output(
                                    output_type="stream",
                                    name=out.get("name", "stdout"),
                                    text=out.get("text", ""),
                                )
                            )
                        elif "data" in out:
                            cell.outputs.append(
                                new_output(
                                    output_type=out.get("output_type", "display_data"),
                                    data=out["data"],
                                    metadata=out.get("metadata", {}),
                                )
                            )
                        elif out.get("output_type") == "error":
                            cell.outputs.append(
                                new_output(
                                    output_type="error",
                                    ename=out.get("ename", "Error"),
                                    evalue=out.get("evalue", ""),
                                    traceback=out.get("traceback", []),
                                )
                            )
                parsed = self._collect_outputs(outputs, save_images=True)
                parsed["cell_index"] = idx
                cell_results.append(parsed)
                if not parsed["ok"]:
                    failed_cell = idx
                    break
        finally:
            try:
                runtime.stop()
            except Exception:
                pass

        if save_notebook_outputs:
            nbformat.write(nb, str(p))

        return {
            "ok": failed_cell is None,
            "session": s.name,
            "file": str(p),
            "executed_cells": len(cell_results),
            "failed_cell": failed_cell,
            "saved_notebook_outputs": save_notebook_outputs,
            "cells": cell_results,
        }

    def install_packages(
        self,
        packages: Optional[List[str]] = None,
        requirements_file: Optional[str] = None,
        session: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        args: List[str] = []
        if requirements_file:
            req_path = Path(requirements_file).expanduser().resolve()
            if not req_path.is_file():
                raise FileNotFoundError(f"Requirements file not found: {req_path}")
            remote_req = f"/content/{req_path.name}"
            self.upload_file(str(req_path), remote_req, session=s.name)
            args.extend(["-r", remote_req])
        if packages:
            args.extend(str(pkg) for pkg in packages if str(pkg).strip())
        if not args:
            raise ValueError("Provide at least one package name or `requirements_file`.")

        code = f"""
import shutil, subprocess, sys
args = {args!r}
if shutil.which("uv"):
    try:
        subprocess.check_call(["uv", "pip", "install", "--system", *args])
        print("INSTALLED_VIA=uv")
    except subprocess.CalledProcessError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *args])
        print("INSTALLED_VIA=pip_fallback")
else:
    subprocess.check_call([sys.executable, "-m", "pip", "install", *args])
    print("INSTALLED_VIA=pip")
"""
        return self.exec_code(code, session=s.name, timeout_seconds=timeout_seconds)

    # ------------------------------------------------------------------
    # Async Background Job Management (for long training/data pipelines)
    # ------------------------------------------------------------------
    def job_start(
        self,
        command: str,
        session: Optional[str] = None,
        job_name: Optional[str] = None,
        workdir: str = "/content",
        env: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        job_id = _validate_job_id(
            job_name or f"job-{datetime.datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}"
        )
        norm_workdir = normalize_remote_path(workdir)
        clean_env: Dict[str, str] = {}
        for k, v in (env or {}).items():
            if not ENV_KEY_RE.fullmatch(str(k)):
                raise ValueError(f"Invalid env key {k!r}")
            clean_env[str(k)] = str(v)

        code = f"""
import json, os, subprocess, sys, time
job_id = {job_id!r}
job_dir = os.path.join({self.remote_jobs_root!r}, job_id)
os.makedirs(job_dir, exist_ok=True)
workdir = {norm_workdir!r}
command = {command!r}
extra_env = {clean_env!r}

runner_script = os.path.join(job_dir, "runner.py")
log_path = os.path.join(job_dir, "output.log")
meta_path = os.path.join(job_dir, "meta.json")

runner_code = '''import json, os, subprocess, sys, time
meta_path = sys.argv[1]
log_path = sys.argv[2]
with open(meta_path, "r", encoding="utf-8") as f:
    meta = json.load(f)
env = os.environ.copy()
env.update(meta.get("env", {{}}))
env.setdefault("PYTHONUNBUFFERED", "1")
with open(log_path, "ab", buffering=0) as logf:
    proc = subprocess.Popen(
        ["/bin/bash", "-lc", meta["command"]],
        cwd=meta["workdir"],
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    meta["child_pid"] = proc.pid
    meta["status"] = "running"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    rc = proc.wait()
    meta["exit_code"] = rc
    meta["status"] = "succeeded" if rc == 0 else "failed"
    meta["finished_at"] = time.time()
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
'''

with open(runner_script, "w", encoding="utf-8") as f:
    f.write(runner_code)

meta = {{
    "job_id": job_id,
    "command": command,
    "workdir": workdir,
    "env": extra_env,
    "log_path": log_path,
    "started_at": time.time(),
    "status": "starting",
    "exit_code": None,
}}
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

p = subprocess.Popen(
    [sys.executable, runner_script, meta_path, log_path],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
meta["runner_pid"] = p.pid
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

# Give child a moment to spawn
time.sleep(0.3)
with open(meta_path, "r", encoding="utf-8") as f:
    latest = json.load(f)
latest.pop("env", None)
print("__COLAB_JOB_JSON__" + json.dumps(latest))
"""
        exec_res = self.exec_code(code, session=s.name, timeout_seconds=30)
        for line in (exec_res.get("stdout") or "").splitlines():
            if line.startswith("__COLAB_JOB_JSON__"):
                payload = json.loads(line[len("__COLAB_JOB_JSON__"):])
                payload["session"] = s.name
                return payload
        raise RuntimeError(f"Failed starting background job: {exec_res}")

    def job_status(
        self, job_id: Optional[str] = None, session: Optional[str] = None
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        clean_id = _validate_job_id(job_id) if job_id else None
        code = f"""
import json, os, time
root = {self.remote_jobs_root!r}
target_id = {clean_id!r}

def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False

def read_job(jid):
    mpath = os.path.join(root, jid, "meta.json")
    if not os.path.isfile(mpath):
        return None
    with open(mpath, "r", encoding="utf-8") as f:
        m = json.load(f)
    m.pop("env", None)
    alive = pid_alive(m.get("child_pid")) or pid_alive(m.get("runner_pid"))
    if m.get("status") in ("starting", "running") and not alive and m.get("exit_code") is None:
        m["status"] = "exited_unexpectedly"
    m["alive"] = alive
    now = m.get("finished_at") or time.time()
    m["elapsed_seconds"] = round(max(0.0, now - float(m.get("started_at", now))), 1)
    lpath = m.get("log_path")
    if lpath and os.path.isfile(lpath):
        m["log_bytes"] = os.path.getsize(lpath)
    return m

if target_id:
    res = {{"job": read_job(target_id)}}
else:
    jobs = []
    if os.path.isdir(root):
        for entry in sorted(os.listdir(root)):
            j = read_job(entry)
            if j:
                jobs.append(j)
    res = {{"jobs": jobs}}
print("__COLAB_JOB_STATUS__" + json.dumps(res))
"""
        exec_res = self.exec_code(code, session=s.name, timeout_seconds=30)
        for line in (exec_res.get("stdout") or "").splitlines():
            if line.startswith("__COLAB_JOB_STATUS__"):
                payload = json.loads(line[len("__COLAB_JOB_STATUS__"):])
                payload["session"] = s.name
                return payload
        raise RuntimeError(f"Failed inspecting job status: {exec_res}")

    def job_logs(
        self, job_id: str, session: Optional[str] = None, tail_lines: int = 100
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        clean_id = _validate_job_id(job_id)
        lines_n = max(1, min(int(tail_lines), 2000))
        code = f"""
import collections, json, os
log_path = os.path.join({self.remote_jobs_root!r}, {clean_id!r}, "output.log")
if not os.path.isfile(log_path):
    res = {{"exists": False, "lines": []}}
else:
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        tail = list(collections.deque(f, maxlen={lines_n}))
    res = {{"exists": True, "size_bytes": os.path.getsize(log_path), "text": "".join(tail)}}
print("__COLAB_JOB_LOGS__" + json.dumps(res))
"""
        exec_res = self.exec_code(code, session=s.name, timeout_seconds=30)
        for line in (exec_res.get("stdout") or "").splitlines():
            if line.startswith("__COLAB_JOB_LOGS__"):
                payload = json.loads(line[len("__COLAB_JOB_LOGS__"):])
                if "text" in payload:
                    payload["text"] = truncate_text(
                        strip_ansi(payload["text"]), self.max_output_chars
                    )
                payload["session"] = s.name
                payload["job_id"] = clean_id
                return payload
        raise RuntimeError(f"Failed reading job logs: {exec_res}")

    def job_cancel(
        self, job_id: str, session: Optional[str] = None, force: bool = False
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        clean_id = _validate_job_id(job_id)
        code = f"""
import json, os, signal, time
mpath = os.path.join({self.remote_jobs_root!r}, {clean_id!r}, "meta.json")
if not os.path.isfile(mpath):
    res = {{"status": "not_found"}}
else:
    with open(mpath, "r", encoding="utf-8") as f:
        m = json.load(f)
    sig = signal.SIGKILL if {bool(force)!r} else signal.SIGTERM
    killed = []
    for key in ("child_pid", "runner_pid"):
        pid = m.get(key)
        if pid:
            try:
                os.killpg(os.getpgid(int(pid)), sig)
                killed.append(pid)
            except Exception:
                try:
                    os.kill(int(pid), sig)
                    killed.append(pid)
                except Exception:
                    pass
    m["status"] = "cancelled"
    m["finished_at"] = time.time()
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    res = {{"status": "cancelled", "signalled_pids": killed}}
print("__COLAB_JOB_CANCEL__" + json.dumps(res))
"""
        exec_res = self.exec_code(code, session=s.name, timeout_seconds=30)
        for line in (exec_res.get("stdout") or "").splitlines():
            if line.startswith("__COLAB_JOB_CANCEL__"):
                payload = json.loads(line[len("__COLAB_JOB_CANCEL__"):])
                payload["session"] = s.name
                payload["job_id"] = clean_id
                return payload
        raise RuntimeError(f"Failed cancelling job: {exec_res}")

    # ------------------------------------------------------------------
    # Remote File Management (VM & mounted Drive)
    # ------------------------------------------------------------------
    def list_files(
        self, remote_path: str = "/content", session: Optional[str] = None
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        norm = normalize_remote_path(remote_path)
        self._check_drive_path_policy(norm)
        contents = self._contents_factory(s)
        data = contents.list_dir(to_contents_api_path(norm))
        if data.get("type") == "directory":
            entries = [
                {
                    "name": item.get("name"),
                    "type": item.get("type"),
                    "size": item.get("size"),
                    "last_modified": item.get("last_modified"),
                    "path": normalize_remote_path(item.get("path", "")),
                }
                for item in data.get("content", [])
            ]
            return {"session": s.name, "path": norm, "type": "directory", "entries": entries}
        return {
            "session": s.name,
            "path": norm,
            "type": data.get("type"),
            "size": data.get("size"),
            "last_modified": data.get("last_modified"),
        }

    def upload_file(
        self, local_path: str, remote_path: str, session: Optional[str] = None
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        src = Path(local_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Local path not found: {src}")

        norm_remote = normalize_remote_path(remote_path)
        self._check_drive_path_policy(norm_remote)

        if src.is_dir():
            return self._upload_directory(s, src, norm_remote)

        # Ensure remote parent directory exists if nested
        parent = posixpath.dirname(norm_remote)
        if parent and parent not in ("/", "/content"):
            self.exec_code(
                f"import os; os.makedirs({parent!r}, exist_ok=True)",
                session=s.name,
                timeout_seconds=20,
                save_images=False,
            )

        contents = self._contents_factory(s)
        contents.upload(str(src), to_contents_api_path(norm_remote))
        return {
            "status": "uploaded",
            "session": s.name,
            "local_path": str(src),
            "remote_path": norm_remote,
            "size_bytes": src.stat().st_size,
        }

    def _upload_directory(
        self, s: SessionState, src_dir: Path, remote_dir: str
    ) -> Dict[str, Any]:
        """Bundle a local directory (skipping .git, caches, secrets) as tar.gz and unpack on VM."""
        buf = io.BytesIO()
        included = 0
        skipped: List[str] = []
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for root, dirs, files in os.walk(src_dir):
                dirs[:] = [d for d in dirs if d not in UPLOAD_SKIP_DIRS]
                for fname in files:
                    if fname in UPLOAD_SKIP_NAMES or fname.endswith(UPLOAD_SKIP_SUFFIXES):
                        skipped.append(fname)
                        continue
                    fpath = Path(root) / fname
                    if fpath.is_symlink():
                        skipped.append(fname)
                        continue
                    rel = fpath.relative_to(src_dir)
                    tf.add(fpath, arcname=str(rel))
                    included += 1

        tmp_archive_remote = f"/tmp/colab_upload_{uuid.uuid4().hex[:8]}.tar.gz"
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmpf:
            tmpf.write(buf.getvalue())
            tmp_local = tmpf.name

        try:
            contents = self._contents_factory(s)
            contents.upload(tmp_local, to_contents_api_path(tmp_archive_remote))
        finally:
            try:
                os.unlink(tmp_local)
            except OSError:
                pass

        unpack_code = f"""
import os, tarfile
dest = {remote_dir!r}
archive = {tmp_archive_remote!r}
os.makedirs(dest, exist_ok=True)
with tarfile.open(archive, "r:gz") as tf:
    if hasattr(tarfile, "data_filter"):
        tf.extractall(dest, filter="data")
    else:
        for member in tf.getmembers():
            target = os.path.realpath(os.path.join(dest, member.name))
            if not (target == os.path.realpath(dest) or target.startswith(os.path.realpath(dest) + os.sep)):
                raise RuntimeError(f"Unsafe tar entry: {{member.name}}")
        tf.extractall(dest)
os.remove(archive)
print("UNPACK_OK")
"""
        exec_res = self.exec_code(unpack_code, session=s.name, timeout_seconds=120, save_images=False)
        if not exec_res.get("ok"):
            raise RuntimeError(f"Failed unpacking uploaded directory: {exec_res}")
        return {
            "status": "uploaded_directory",
            "session": s.name,
            "local_path": str(src_dir),
            "remote_path": remote_dir,
            "files_uploaded": included,
            "files_skipped": len(skipped),
        }

    def download_file(
        self, remote_path: str, local_path: str, session: Optional[str] = None
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        norm_remote = normalize_remote_path(remote_path)
        self._check_drive_path_policy(norm_remote)
        dest = Path(local_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)

        contents = self._contents_factory(s)
        contents.download(to_contents_api_path(norm_remote), str(dest))
        return {
            "status": "downloaded",
            "session": s.name,
            "remote_path": norm_remote,
            "local_path": str(dest),
            "size_bytes": dest.stat().st_size,
        }

    def remove_path(
        self, remote_path: str, session: Optional[str] = None, recursive: bool = False
    ) -> Dict[str, Any]:
        s = self._get_live_session(session)
        norm_remote = normalize_remote_path(remote_path)
        self._check_drive_path_policy(norm_remote)

        if norm_remote in PROTECTED_RM_PATHS:
            raise PermissionError(
                f"Refusing to delete protected path {norm_remote!r}."
            )

        if recursive:
            code = f"""
import os, shutil
p = {norm_remote!r}
if os.path.isdir(p) and not os.path.islink(p):
    shutil.rmtree(p)
elif os.path.lexists(p):
    os.unlink(p)
else:
    raise FileNotFoundError(f"Not found: {{p}}")
print("RM_OK")
"""
            res = self.exec_code(code, session=s.name, timeout_seconds=60, save_images=False)
            if not res.get("ok"):
                raise RuntimeError(f"Failed removing {norm_remote}: {res.get('error')}")
        else:
            contents = self._contents_factory(s)
            contents.rm(to_contents_api_path(norm_remote))

        return {
            "status": "removed",
            "session": s.name,
            "remote_path": norm_remote,
            "recursive": recursive,
        }
