"""MCP Server exposing Google Colab runtimes, browser Colab handoff, native Drive mounting,
VM GCP auth, async background jobs, and file transfer tools.

Supports both `mcp` 2.x (`MCPServer`) and `mcp` 1.x (`FastMCP`) while keeping CLI helpers
(`--help`, `--version`, `config`, `mcp-config`, `install-mcp`, `doctor --offline`) fast and
decoupled from heavyweight runtime imports.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import inspect
import json
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from colab_local_mcp import __version__
from colab_local_mcp.client_config import (
    SUPPORTED_CLIENTS,
    install_mcp_client,
    render_snippet,
    resolve_executable,
    uninstall_mcp_client,
)
from colab_local_mcp.config import (
    CONFIG_SCHEMA,
    ColabMcpConfig,
    init_config,
    load_config,
    resolve_config_path,
    set_config_value,
    unset_config_value,
)
from colab_local_mcp.proxy import detect_system_proxies, ensure_proxy_env

if TYPE_CHECKING:
    from colab_local_mcp.manager import ColabManager

DEFAULT_SERVER_NAME = "colab-local"
CODEX_STARTUP_TIMEOUT_SEC = 20
CODEX_TOOL_TIMEOUT_SEC = 3600

SERVER_INSTRUCTIONS = """\
Local Google Colab MCP Server connecting AI agents to Google Colab cloud runtimes
(CPU, GPU: T4/L4/G4/A100/H100, TPU: v5e1/v6e1), browser Google Colab UI, and native
Google Drive mounting.

Recommended workflow:
1. Call `colab_auth_status` to confirm credentials (or `colab_auth_login_start` /
   `colab_auth_login_complete` if not signed in).
2. Call `colab_session_list` to see existing live runtimes (including ones started in
   browser Google Colab, which can be adopted via `colab_session_attach`), or create
   one with `colab_session_create(name=..., gpu=..., reuse_if_exists=True)`.
3. To mount Google Drive on the VM, call `colab_drive_mount_start(session=...)`.
   - If already authorized, it mounts automatically in one call.
   - If `status == "authorization_required"`, wait for the user to approve the link in
     their browser (using the same Google account) and then call
     `colab_drive_mount_complete(session=...)`.
4. Use `colab_session_url(session=..., open_browser=True)` whenever you want to open
   the exact same live VM in browser Google Colab UI.
5. For long-running data pipelines or GPU training, prefer `colab_job_start` +
   `colab_job_status` / `colab_job_logs` so MCP calls stay asynchronous and resumable.
6. Always call `colab_session_stop` when finished to save Compute Units.
"""


def _configure_logging() -> None:
    """Route all server and third-party logs to stderr so stdout stays pure JSON-RPC."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


def _resolve_mcp_server_class() -> tuple[Any, str]:
    """Import MCPServer (mcp 2.x) with graceful fallback to FastMCP (mcp 1.x)."""
    try:
        from mcp.server.mcpserver import MCPServer  # type: ignore[import-not-found]

        return MCPServer, "mcp.server.mcpserver.MCPServer"
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        return FastMCP, "mcp.server.fastmcp.FastMCP"


def _build_mcp_instance() -> Any:
    server_cls, _ = _resolve_mcp_server_class()
    sig = inspect.signature(server_cls.__init__)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: dict[str, Any] = {"name": "colab-local-mcp"}
    optional_kwargs = {
        "title": "Google Colab Local MCP",
        "instructions": SERVER_INSTRUCTIONS,
        "version": __version__,
    }
    for key, val in optional_kwargs.items():
        if accepts_varkw or key in params:
            kwargs[key] = val
    return server_cls(**kwargs)


async def _run_sync(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    try:
        result = await asyncio.to_thread(fn, *args, **kwargs)
        return _dump_json(result)
    except Exception as exc:
        logging.getLogger("colab_local_mcp").warning(
            "Tool %s failed: %s: %s", getattr(fn, "__name__", repr(fn)), type(exc).__name__, exc
        )
        return _dump_json(
            {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )


def create_server(
    manager: Optional[ColabManager] = None,
    config: Optional[ColabMcpConfig] = None,
) -> Any:
    """Create and configure the MCP server with all Colab + Drive tools."""
    from colab_local_mcp.manager import ColabManager

    cfg = config or (manager.config if manager is not None else load_config())
    ensure_proxy_env(
        http_proxy=cfg.http_proxy,
        https_proxy=cfg.https_proxy,
        auto_detect=cfg.auto_detect_system_proxy,
    )
    mgr = manager or ColabManager(config=cfg)
    mcp = _build_mcp_instance()

    # ------------------------------------------------------------------
    # Authentication & Account Usage
    # ------------------------------------------------------------------
    @mcp.tool()
    async def colab_auth_status() -> str:
        """Check Google Colab authentication status, active email, scopes, and token expiry."""
        return await _run_sync(mgr.auth_status)

    @mcp.tool()
    async def colab_auth_login_start(open_browser: bool = True) -> str:
        """Start non-blocking Google Colab OAuth2 login. Returns an authorization URL
        (and opens the browser if enabled). After approving, pass the code to
        `colab_auth_login_complete`."""
        return await _run_sync(mgr.auth_login_start, open_browser=open_browser)

    @mcp.tool()
    async def colab_auth_login_complete(authorization_code: str) -> str:
        """Complete Google Colab OAuth2 login by exchanging the authorization code and saving
        the token securely in the OS Keychain."""
        return await _run_sync(mgr.auth_login_complete, authorization_code)

    @mcp.tool()
    async def colab_usage() -> str:
        """Check Google Colab Compute Units (CCU) balance, hourly burn rate, and active assignments count."""
        return await _run_sync(mgr.get_usage)

    # ------------------------------------------------------------------
    # Session Lifecycle & Browser Google Colab Bridge
    # ------------------------------------------------------------------
    @mcp.tool()
    async def colab_session_list() -> str:
        """List all active Colab sessions (both local named sessions and unattached live
        assignments from browser Google Colab), automatically pruning stale local entries."""
        return await _run_sync(mgr.list_sessions)

    @mcp.tool()
    async def colab_session_create(
        name: Optional[str] = None,
        gpu: Optional[str] = None,
        tpu: Optional[str] = None,
        high_mem: bool = False,
        reuse_if_exists: bool = False,
    ) -> str:
        """Create a new Google Colab runtime (or reuse an existing live session when
        `reuse_if_exists=True`).

        Args:
            name: Friendly session name (auto-generated if omitted).
            gpu: Optional GPU accelerator: T4, L4, G4, A100, or H100.
            tpu: Optional TPU accelerator: v5e1 or v6e1.
            high_mem: Request high-RAM shape (Colab Pro/Pro+; ignored for L4/TPU).
            reuse_if_exists: If True and `name` is already live, reuse it instead of creating a new VM.
        """
        if reuse_if_exists and name:
            return await _run_sync(
                mgr.ensure_session, name=name, gpu=gpu, tpu=tpu, high_mem=high_mem
            )
        return await _run_sync(
            mgr.create_session, name=name, gpu=gpu, tpu=tpu, high_mem=high_mem
        )

    @mcp.tool()
    async def colab_session_attach(endpoint: str, name: str = "attached") -> str:
        """Attach an already-running Google Colab server assignment (for example one
        started in the Colab browser UI, discovered via `colab_session_list`) to a
        local session name so MCP tools can execute code and mount Drive on it."""
        return await _run_sync(mgr.attach_session, endpoint=endpoint, name=name)

    @mcp.tool()
    async def colab_session_status(session: Optional[str] = None) -> str:
        """Inspect a live Colab session's hardware, kernel ID, GPU utilization, disk space,
        Drive mount state, and direct Google Colab browser URL."""
        return await _run_sync(mgr.session_status, session=session)

    @mcp.tool()
    async def colab_session_url(
        session: Optional[str] = None, open_browser: bool = False
    ) -> str:
        """Get the direct Google Colab web URL that connects your browser's Colab UI to
        this exact running VM (without allocating a new runtime). Set `open_browser=True`
        to launch it immediately."""
        return await _run_sync(
            mgr.session_url, session=session, open_browser=open_browser
        )

    @mcp.tool()
    async def colab_session_restart_kernel(session: Optional[str] = None) -> str:
        """Restart the Jupyter kernel on a Colab session without releasing the VM or losing
        files in `/content` or mounted Drive."""
        return await _run_sync(mgr.restart_kernel, session=session)

    @mcp.tool()
    async def colab_session_stop(session: Optional[str] = None) -> str:
        """Terminate a Colab VM session and release its billable compute resources."""
        return await _run_sync(mgr.stop_session, session=session)

    # ------------------------------------------------------------------
    # Native Google Drive Mounting (via Colab credentials-propagation hook)
    # ------------------------------------------------------------------
    @mcp.tool()
    async def colab_drive_status(
        session: Optional[str] = None,
        mount_path: Optional[str] = None,
        list_root: bool = False,
    ) -> str:
        """Check whether Google Drive is mounted on the Colab VM, report free/used space,
        and optionally list top-level entries in `MyDrive`."""
        return await _run_sync(
            mgr.drive_status,
            session=session,
            mount_path=mount_path,
            list_root=list_root,
        )

    @mcp.tool()
    async def colab_drive_mount_start(
        session: Optional[str] = None,
        mount_path: Optional[str] = None,
        force_remount: bool = False,
        open_browser: bool = True,
    ) -> str:
        """Mount Google Drive onto the Colab VM at `mount_path` (defaults to configured `drive_mount_path`).

        Uses Google Colab's native `dfs_ephemeral` credentials-propagation handshake:
        - If already mounted or already authorized, returns `status="already_mounted"` or
          `status="mounted"` immediately in one step.
        - If user consent is required, opens the Google consent URL in your browser and
          returns `status="authorization_required"`. After clicking Allow (with the same
          Google account as Colab), call `colab_drive_mount_complete`.
        """
        return await _run_sync(
            mgr.drive_mount_start,
            session=session,
            mount_path=mount_path,
            force_remount=force_remount,
            open_browser=open_browser,
        )

    @mcp.tool()
    async def colab_drive_mount_complete(
        session: Optional[str] = None, timeout_seconds: Optional[float] = None
    ) -> str:
        """Finish a pending Google Drive mount after the user clicked Allow in their browser.
        Propagates the credentials to the VM and verifies `MyDrive` is ready."""
        return await _run_sync(
            mgr.drive_mount_complete,
            session=session,
            timeout_seconds=timeout_seconds,
        )

    @mcp.tool()
    async def colab_drive_mount_cancel(session: Optional[str] = None) -> str:
        """Cancel a pending Google Drive mount attempt and unblock the remote kernel."""
        return await _run_sync(mgr.drive_mount_cancel, session=session)

    # ------------------------------------------------------------------
    # VM-side GCP / GCS Authentication (`google.colab.auth`)
    # ------------------------------------------------------------------
    @mcp.tool()
    async def colab_gcp_auth_start(
        session: Optional[str] = None, open_browser: bool = True
    ) -> str:
        """Start VM-side GCP authentication (`google.colab.auth.authenticate_user()`) so code
        on the Colab VM can access Google Cloud Storage (`gs://`) or BigQuery. Returns the
        Google auth URL; then pass the verification code to `colab_gcp_auth_complete`."""
        return await _run_sync(
            mgr.gcp_auth_start, session=session, open_browser=open_browser
        )

    @mcp.tool()
    async def colab_gcp_auth_complete(
        verification_code: str,
        session: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> str:
        """Complete VM-side GCP authentication by submitting the verification code from Google."""
        return await _run_sync(
            mgr.gcp_auth_complete,
            verification_code=verification_code,
            session=session,
            timeout_seconds=timeout_seconds,
        )

    # ------------------------------------------------------------------
    # Code, Notebook, and Package Execution
    # ------------------------------------------------------------------
    @mcp.tool()
    async def colab_exec(
        code: str,
        session: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout_seconds: Optional[float] = None,
    ) -> str:
        """Execute Python (or IPython `!cmd` / `%%bash`) on the session's persistent Jupyter
        kernel. Imports and variables persist across calls until kernel restart or stop.
        Defaults to configured `default_exec_timeout_s` (null = no timeout cap)."""
        return await _run_sync(
            mgr.exec_code,
            code=code,
            session=session,
            env=env,
            timeout_seconds=timeout_seconds,
        )

    @mcp.tool()
    async def colab_exec_file(
        local_path: str,
        session: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout_seconds: Optional[float] = None,
        save_notebook_outputs: bool = False,
    ) -> str:
        """Execute a local `.py` script or `.ipynb` notebook on the remote Colab kernel
        without manually uploading it first. Set `save_notebook_outputs=True` to write
        cell outputs back into the local `.ipynb` file."""
        return await _run_sync(
            mgr.exec_file,
            local_path=local_path,
            session=session,
            env=env,
            timeout_seconds=timeout_seconds,
            save_notebook_outputs=save_notebook_outputs,
        )

    @mcp.tool()
    async def colab_install(
        packages: Optional[List[str]] = None,
        requirements_file: Optional[str] = None,
        session: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> str:
        """Install Python packages on the remote Colab VM (prefers `uv pip install --system`
        and automatically falls back to `pip`)."""
        return await _run_sync(
            mgr.install_packages,
            packages=packages,
            requirements_file=requirements_file,
            session=session,
            timeout_seconds=timeout_seconds,
        )

    # ------------------------------------------------------------------
    # Async Background Jobs (long-running pipelines & GPU training)
    # ------------------------------------------------------------------
    @mcp.tool()
    async def colab_job_start(
        command: str,
        session: Optional[str] = None,
        job_name: Optional[str] = None,
        workdir: str = "/content",
        env: Optional[Dict[str, str]] = None,
    ) -> str:
        """Launch a detached background shell command on the Colab VM.
        Use `colab_job_status`, `colab_job_logs`, and `colab_job_cancel` to manage it."""
        return await _run_sync(
            mgr.job_start,
            command=command,
            session=session,
            job_name=job_name,
            workdir=workdir,
            env=env,
        )

    @mcp.tool()
    async def colab_job_status(
        job_id: Optional[str] = None, session: Optional[str] = None
    ) -> str:
        """Check status, exit code, elapsed runtime, and log size for one background job
        (or list all background jobs on the VM when `job_id` is omitted)."""
        return await _run_sync(mgr.job_status, job_id=job_id, session=session)

    @mcp.tool()
    async def colab_job_logs(
        job_id: str, session: Optional[str] = None, tail_lines: int = 100
    ) -> str:
        """Read the trailing lines of a background job's stdout/stderr log."""
        return await _run_sync(
            mgr.job_logs, job_id=job_id, session=session, tail_lines=tail_lines
        )

    @mcp.tool()
    async def colab_job_cancel(
        job_id: str, session: Optional[str] = None, force: bool = False
    ) -> str:
        """Stop a running background job on the Colab VM (SIGTERM, or SIGKILL if `force=True`)."""
        return await _run_sync(
            mgr.job_cancel, job_id=job_id, session=session, force=force
        )

    # ------------------------------------------------------------------
    # Remote File Management (Colab VM & mounted Drive)
    # ------------------------------------------------------------------
    @mcp.tool()
    async def colab_ls(
        remote_path: str = "/content", session: Optional[str] = None
    ) -> str:
        """List files or inspect metadata at a path on the Colab VM (including mounted Drive
        paths such as `/content/drive/MyDrive/...`)."""
        return await _run_sync(mgr.list_files, remote_path=remote_path, session=session)

    @mcp.tool()
    async def colab_upload(
        local_path: str, remote_path: str, session: Optional[str] = None
    ) -> str:
        """Upload a local file OR directory (packed safely via tar.gz excluding `.git`,
        caches, and `.env`/key files) to the Colab VM or mounted Drive."""
        return await _run_sync(
            mgr.upload_file,
            local_path=local_path,
            remote_path=remote_path,
            session=session,
        )

    @mcp.tool()
    async def colab_download(
        remote_path: str, local_path: str, session: Optional[str] = None
    ) -> str:
        """Download a file from the Colab VM (or mounted Google Drive) to a local path."""
        return await _run_sync(
            mgr.download_file,
            remote_path=remote_path,
            local_path=local_path,
            session=session,
        )

    @mcp.tool()
    async def colab_rm(
        remote_path: str, session: Optional[str] = None, recursive: bool = False
    ) -> str:
        """Delete a file or directory on the Colab VM (refuses protected system/Drive roots)."""
        return await _run_sync(
            mgr.remove_path,
            remote_path=remote_path,
            session=session,
            recursive=recursive,
        )

    return mcp


def _pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _run_doctor(config_arg: str | None, *, offline: bool) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, status: str, detail: str, fix: str | None = None, **extra: Any) -> None:
        item: dict[str, Any] = {"name": name, "status": status, "detail": detail}
        if fix:
            item["fix"] = fix
        item.update(extra)
        checks.append(item)

    # 1. Python
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    add("python", "pass" if sys.version_info >= (3, 12) else "fail", f"Python {py_ver} ({sys.executable})")

    # 2. MCP SDK
    mcp_ver = _pkg_version("mcp")
    try:
        _, cls_name = _resolve_mcp_server_class()
        add("mcp_sdk", "pass", f"mcp {mcp_ver or 'installed'} ({cls_name})")
    except Exception as exc:
        add(
            "mcp_sdk",
            "fail",
            f"Unable to import MCP server SDK: {exc}",
            fix="Install dependencies with `uv tool install colab-local-mcp` or `pip install colab-local-mcp`.",
        )

    # 3. google-colab-cli
    colab_cli_ver = _pkg_version("google-colab-cli")
    if colab_cli_ver:
        add("google_colab_cli", "pass", f"google-colab-cli {colab_cli_ver}")
    else:
        try:
            import colab_cli  # noqa: F401

            add("google_colab_cli", "pass", "colab_cli importable")
        except Exception as exc:
            add(
                "google_colab_cli",
                "fail",
                f"google-colab-cli unavailable: {exc}",
                fix="Reinstall colab-local-mcp so google-colab-cli is available in this environment.",
            )

    # 4. Config
    cfg: ColabMcpConfig | None = None
    try:
        cfg = load_config(config_arg)
        add(
            "config",
            "pass",
            f"Loaded config (provider={cfg.auth_provider}, file={cfg.config_file}, exists={cfg.config_file.is_file()})",
            config_file=str(cfg.config_file),
            auth_provider=cfg.auth_provider,
            default_exec_timeout_s=cfg.default_exec_timeout_s,
            drive_mount_timeout_s=cfg.drive_mount_timeout_s,
        )
    except Exception as exc:
        add(
            "config",
            "fail",
            f"Invalid configuration: {exc}",
            fix="Fix your config.json or run `colab-local-mcp config init --force`.",
        )

    # 5. Executable path
    exe = resolve_executable("colab-local-mcp")
    exe_exists = Path(exe).is_file() and os.access(exe, os.X_OK)
    add(
        "executable",
        "pass" if exe_exists else "warn",
        f"Resolved binary: {exe}" if exe_exists else f"Binary '{exe}' not found on PATH / venv bin",
        fix=None if exe_exists else "Install with `uv tool install .` or pass `--command /abs/path/colab-local-mcp`.",
        executable=exe,
    )

    # 6. Proxy detection
    env_proxies = {
        k: os.environ[k]
        for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "ALL_PROXY")
        if os.environ.get(k)
    }
    sys_proxies = detect_system_proxies()
    if env_proxies:
        add("proxy", "pass", f"Environment proxy configured: {', '.join(sorted(env_proxies))}")
    elif sys_proxies:
        add("proxy", "pass", f"System proxy detected ({', '.join(sorted(sys_proxies))}); auto-mirrored at runtime.")
    else:
        add("proxy", "pass", "Direct connection (no HTTP/HTTPS proxy detected).")

    # 7. Live auth & Colab API (unless --offline)
    if offline:
        add("auth", "skip", "Skipped live authentication check (--offline).")
        add("colab_api", "skip", "Skipped live Colab API check (--offline).")
    elif cfg is not None:
        from colab_local_mcp.manager import ColabManager

        mgr = ColabManager(config=cfg)
        auth_info = mgr.auth_status()
        if auth_info.get("authenticated"):
            email = auth_info.get("email") or "authenticated"
            add(
                "auth",
                "pass",
                f"Signed in ({auth_info.get('provider')}: {email})",
                email=auth_info.get("email"),
                provider=auth_info.get("provider"),
            )
            try:
                sessions_info = mgr.list_sessions()
                n_local = len(sessions_info.get("sessions", []))
                n_unattached = len(sessions_info.get("unattached_remote_assignments", []))
                add(
                    "colab_api",
                    "pass",
                    f"Colab API reachable ({n_local} attached session(s), {n_unattached} unattached remote runtime(s)).",
                    attached_sessions=n_local,
                    unattached_remote=n_unattached,
                )
            except Exception as exc:
                add(
                    "colab_api",
                    "fail",
                    f"Colab API request failed: {exc}",
                    fix="Check network/proxy settings (`colab-local-mcp config show`) or re-authenticate.",
                )
        else:
            add(
                "auth",
                "fail",
                auth_info.get("error") or "Not authenticated with Google Colab.",
                fix="Run `colab-local-mcp auth login` (or call `colab_auth_login_start` inside your MCP client).",
                provider=auth_info.get("provider"),
            )
            add("colab_api", "skip", "Skipped Colab API check because authentication is missing.")

    ok = all(c["status"] != "fail" for c in checks)
    return {
        "ok": ok,
        "version": __version__,
        "offline": offline,
        "checks": checks,
    }


def _print_doctor_human(report: dict[str, Any]) -> None:
    print(f"colab-local-mcp {report['version']} doctor ({'offline' if report['offline'] else 'live'})")
    for chk in report["checks"]:
        badge = chk["status"].upper().ljust(4)
        print(f"  [{badge}] {chk['name']}: {chk['detail']}")
        if chk.get("fix"):
            print(f"         Fix: {chk['fix']}")
    print("Status: READY" if report["ok"] else "Status: ACTION REQUIRED")


def _build_mcp_args(config_arg: str | None) -> list[str]:
    if not config_arg:
        return []
    abs_cfg = str(Path(config_arg).expanduser().resolve())
    return ["serve", "--config", abs_cfg]


def _build_parser() -> argparse.ArgumentParser:
    cfg_parent = argparse.ArgumentParser(add_help=False)
    cfg_parent.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Override config.json path (works before or after the subcommand).",
    )

    ap = argparse.ArgumentParser(
        prog="colab-local-mcp",
        description="Local Google Colab + Drive MCP server and CLI utility.",
    )
    ap.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="Override config.json path (works before or after the subcommand).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser(
        "serve",
        parents=[cfg_parent],
        help="Run the stdio MCP server (default when invoked with no arguments).",
    )

    p_doc = sub.add_parser(
        "doctor",
        parents=[cfg_parent],
        help="Verify Python, MCP SDK, config, proxy, Google auth, and Colab API connectivity.",
    )
    p_doc.add_argument("--offline", action="store_true", help="Skip live Google OAuth and Colab API checks.")
    p_doc.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    p_auth = sub.add_parser("auth", parents=[cfg_parent], help="Check status or sign in to Google Colab.")
    asub = p_auth.add_subparsers(dest="acmd", required=True)
    asub.add_parser("status", parents=[cfg_parent], help="Check cached Colab OAuth2/ADC credentials.")
    p_alogin = asub.add_parser("login", parents=[cfg_parent], help="Sign in to Google Colab via OAuth2.")
    p_alogin.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser.")
    p_alogin.add_argument("--code", default=None, help="Supply authorization code non-interactively.")

    p_sess = sub.add_parser("sessions", parents=[cfg_parent], help="Inspect active Colab runtimes.")
    ssub = p_sess.add_subparsers(dest="scmd")
    ssub.add_parser("list", parents=[cfg_parent], help="List attached and unattached live Colab sessions.")

    sub.add_parser("usage", parents=[cfg_parent], help="Show Google Colab Compute Units (CCU) balance.")

    p_cfg = sub.add_parser("config", parents=[cfg_parent], help="View or edit colab-local-mcp configuration.")
    csub = p_cfg.add_subparsers(dest="ccmd", required=True)
    csub.add_parser("show", parents=[cfg_parent], help="Show active merged configuration.")
    csub.add_parser("path", parents=[cfg_parent], help="Print active config.json path.")
    csub.add_parser("keys", parents=[cfg_parent], help="List supported configuration keys and environment variables.")
    p_cinit = csub.add_parser("init", parents=[cfg_parent], help="Create starter config.json.")
    p_cinit.add_argument("--force", action="store_true")
    p_cset = csub.add_parser("set", parents=[cfg_parent], help="Set a configuration value in config.json.")
    p_cset.add_argument("key")
    p_cset.add_argument("value")
    p_cunset = csub.add_parser("unset", parents=[cfg_parent], help="Remove a configuration key override.")
    p_cunset.add_argument("key")

    p_mcp = sub.add_parser(
        "mcp-config",
        parents=[cfg_parent],
        help="Print ready-to-paste MCP client configuration snippet.",
    )
    p_mcp.add_argument("--client", choices=SUPPORTED_CLIENTS, default="antigravity")
    p_mcp.add_argument("--name", default=DEFAULT_SERVER_NAME, help="MCP server name in client config.")
    p_mcp.add_argument("--command", default=None, help="Override executable path.")
    p_mcp.add_argument("--schema", choices=("v1", "v2"), default="v2", help="OpenCode schema version.")

    p_inst = sub.add_parser(
        "install-mcp",
        parents=[cfg_parent],
        help="Safely register colab-local-mcp in an MCP client config (creates automatic backup).",
    )
    p_inst.add_argument("--client", choices=SUPPORTED_CLIENTS, required=True)
    p_inst.add_argument("--name", default=DEFAULT_SERVER_NAME)
    p_inst.add_argument("--command", default=None, help="Override executable path.")
    p_inst.add_argument("--config-path", default=None, help="Override client config file path.")
    p_inst.add_argument("--schema", choices=("auto", "v1", "v2"), default="auto", help="OpenCode schema mode.")
    p_inst.add_argument("--replace", action="store_true", help="Overwrite an existing conflicting registration.")
    p_inst.add_argument("--dry-run", action="store_true", help="Preview changes without modifying disk.")

    p_uninst = sub.add_parser(
        "uninstall-mcp",
        parents=[cfg_parent],
        help="Safely remove colab-local-mcp from an MCP client config.",
    )
    p_uninst.add_argument("--client", choices=SUPPORTED_CLIENTS, required=True)
    p_uninst.add_argument("--name", default=DEFAULT_SERVER_NAME)
    p_uninst.add_argument("--config-path", default=None, help="Override client config file path.")
    p_uninst.add_argument("--dry-run", action="store_true", help="Preview removal without modifying disk.")

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Zero arguments: immediately start stdio MCP server (backwards-compatible default)
    if not raw_argv:
        _configure_logging()
        if sys.stdin.isatty():
            sys.stderr.write(
                f"colab-local-mcp {__version__}: waiting for MCP JSON-RPC requests on stdio.\n"
                "Tip: Run `colab-local-mcp doctor` to check setup, `colab-local-mcp auth login` to sign in,\n"
                "     `colab-local-mcp install-mcp --client antigravity` to register, or `--help` for all commands.\n"
            )
            sys.stderr.flush()
        server = create_server()
        server.run(transport="stdio")
        return 0

    ap = _build_parser()
    args = ap.parse_args(raw_argv)
    cfg_arg: str | None = getattr(args, "config", None)

    if args.cmd == "serve":
        _configure_logging()
        cfg = load_config(cfg_arg)
        server = create_server(config=cfg)
        server.run(transport="stdio")
        return 0

    if args.cmd == "doctor":
        report = _run_doctor(cfg_arg, offline=args.offline)
        if args.json:
            print(_dump_json(report))
        else:
            _print_doctor_human(report)
        return 0 if report["ok"] else 1

    if args.cmd == "auth":
        from colab_local_mcp.manager import ColabManager

        cfg = load_config(cfg_arg)
        mgr = ColabManager(config=cfg)
        if args.acmd == "status":
            res = mgr.auth_status()
            print(_dump_json(res))
            return 0 if res.get("authenticated") else 1
        if args.acmd == "login":
            start = mgr.auth_login_start(open_browser=not args.no_browser)
            print(f"Open this URL in your browser to authorize Google Colab:\n  {start['auth_url']}\n", file=sys.stderr)
            code = args.code
            if not code:
                if not sys.stdin.isatty():
                    print(
                        _dump_json(
                            {
                                "ok": False,
                                "error": "Non-interactive stdin; pass `--code <AUTHORIZATION_CODE>` or run in a TTY.",
                                "auth_url": start["auth_url"],
                            }
                        )
                    )
                    return 2
                code = input("Paste the authorization code here: ").strip()
            done = mgr.auth_login_complete(code)
            print(_dump_json(done))
            return 0 if done.get("authenticated") else 1

    if args.cmd == "sessions":
        from colab_local_mcp.manager import ColabManager

        cfg = load_config(cfg_arg)
        mgr = ColabManager(config=cfg)
        print(_dump_json(mgr.list_sessions()))
        return 0

    if args.cmd == "usage":
        from colab_local_mcp.manager import ColabManager

        cfg = load_config(cfg_arg)
        mgr = ColabManager(config=cfg)
        print(_dump_json(mgr.get_usage()))
        return 0

    if args.cmd == "mcp-config":
        cmd = resolve_executable("colab-local-mcp", explicit=args.command)
        mcp_args = _build_mcp_args(cfg_arg)
        print(
            render_snippet(
                client=args.client,
                server_name=args.name,
                command=cmd,
                args=mcp_args,
                opencode_schema=args.schema,
                codex_startup_timeout_sec=CODEX_STARTUP_TIMEOUT_SEC if args.client == "codex" else None,
                codex_tool_timeout_sec=CODEX_TOOL_TIMEOUT_SEC if args.client == "codex" else None,
            ),
            end="" if args.client == "codex" else "\n",
        )
        return 0

    if args.cmd == "install-mcp":
        cmd = resolve_executable("colab-local-mcp", explicit=args.command)
        mcp_args = _build_mcp_args(cfg_arg)
        res = install_mcp_client(
            client=args.client,
            server_name=args.name,
            command=cmd,
            args=mcp_args,
            config_path=args.config_path,
            opencode_schema=args.schema,
            codex_startup_timeout_sec=CODEX_STARTUP_TIMEOUT_SEC if args.client == "codex" else None,
            codex_tool_timeout_sec=CODEX_TOOL_TIMEOUT_SEC if args.client == "codex" else None,
            replace=args.replace,
            dry_run=args.dry_run,
        )
        print(_dump_json(res.to_dict()))
        return 0 if res.ok else 1

    if args.cmd == "uninstall-mcp":
        res = uninstall_mcp_client(
            client=args.client,
            server_name=args.name,
            config_path=args.config_path,
            dry_run=args.dry_run,
        )
        print(_dump_json(res.to_dict()))
        return 0 if res.ok else 1

    if args.cmd == "config":
        if args.ccmd == "path":
            print(str(resolve_config_path(cfg_arg)))
            return 0
        if args.ccmd == "keys":
            print(json.dumps(CONFIG_SCHEMA, indent=2, ensure_ascii=False))
            return 0
        if args.ccmd == "show":
            print(json.dumps(load_config(cfg_arg).to_dict(), indent=2, ensure_ascii=False))
            return 0
        if args.ccmd == "init":
            path = init_config(cfg_arg, force=args.force)
            print(json.dumps({"ok": True, "config_file": str(path)}, indent=2))
            return 0
        if args.ccmd == "set":
            path, val = set_config_value(args.key, args.value, cfg_arg)
            print(json.dumps({"ok": True, "config_file": str(path), "key": args.key, "value": val}, indent=2))
            return 0
        if args.ccmd == "unset":
            path = unset_config_value(args.key, cfg_arg)
            print(json.dumps({"ok": True, "config_file": str(path), "unset": args.key}, indent=2))
            return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
