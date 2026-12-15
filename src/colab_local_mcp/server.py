"""MCP Server exposing Google Colab runtimes, browser Colab handoff, native Drive mounting,
VM GCP auth, async background jobs, and file transfer tools.

Built on the official `mcp` Python SDK (2.x `MCPServer`) and `google-colab-cli`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from mcp.server.mcpserver import MCPServer

from colab_local_mcp.config import (
    CONFIG_SCHEMA,
    ColabMcpConfig,
    init_config,
    load_config,
    resolve_config_path,
    set_config_value,
    unset_config_value,
)
from colab_local_mcp.manager import ColabManager
from colab_local_mcp.proxy import ensure_proxy_env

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
   `colab_job_status` / `colab_job_logs` so MCP calls never time out.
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
) -> MCPServer:
    """Create and configure the MCPServer with all Colab + Drive tools."""
    cfg = config or (manager.config if manager is not None else load_config())
    ensure_proxy_env(
        http_proxy=cfg.http_proxy,
        https_proxy=cfg.https_proxy,
        auto_detect=cfg.auto_detect_system_proxy,
    )
    mgr = manager or ColabManager(config=cfg)

    mcp = MCPServer(
        name="colab-local-mcp",
        title="Google Colab Local MCP",
        instructions=SERVER_INSTRUCTIONS,
        version="0.2.0",
    )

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
        mount_path: str = "/content/drive",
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
        mount_path: str = "/content/drive",
        force_remount: bool = False,
        open_browser: bool = True,
    ) -> str:
        """Mount Google Drive onto the Colab VM at `mount_path` (default `/content/drive`).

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
        session: Optional[str] = None, timeout_seconds: float = 120.0
    ) -> str:
        """Finish a pending Google Drive mount after the user clicked Allow in their browser.
        Propagates the credentials to the VM and verifies `/content/drive/MyDrive` is ready."""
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
        verification_code: str, session: Optional[str] = None
    ) -> str:
        """Complete VM-side GCP authentication by submitting the verification code from Google."""
        return await _run_sync(
            mgr.gcp_auth_complete,
            verification_code=verification_code,
            session=session,
        )

    # ------------------------------------------------------------------
    # Code, Notebook, and Package Execution
    # ------------------------------------------------------------------
    @mcp.tool()
    async def colab_exec(
        code: str,
        session: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout_seconds: float = 120.0,
    ) -> str:
        """Execute Python (or IPython `!cmd` / `%%bash`) on the session's persistent Jupyter
        kernel. Imports and variables persist across calls until kernel restart or stop."""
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
        timeout_seconds: float = 300.0,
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
        timeout_seconds: float = 300.0,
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
        """Launch a detached background shell command on the Colab VM (survives MCP timeouts).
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


def _resolve_mcp_command() -> str:
    found = shutil.which("colab-local-mcp")
    if found:
        return found
    candidate = Path(sys.executable).resolve().parent / "colab-local-mcp"
    if candidate.is_file():
        return str(candidate)
    return "colab-local-mcp"


def _render_mcp_snippet(client: str, command: str) -> str:
    if client == "codex":
        return f'[mcp_servers.colab-local]\ncommand = "{command}"\nargs = []\n'
    if client == "opencode":
        return json.dumps(
            {"mcp": {"servers": {"colab-local": {"type": "local", "command": [command]}}}},
            indent=2,
        )
    return json.dumps(
        {"mcpServers": {"colab-local": {"command": command, "args": []}}},
        indent=2,
    )


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Zero arguments: immediately start stdio MCP server (backwards-compatible default)
    if not raw_argv:
        _configure_logging()
        server = create_server()
        server.run(transport="stdio")
        return 0

    ap = argparse.ArgumentParser(
        prog="colab-local-mcp",
        description="Local Google Colab + Drive MCP server and configuration utility.",
    )
    ap.add_argument("--config", default=None, help="Override config.json path.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("serve", help="Run the stdio MCP server (default when invoked with no arguments).")

    p_cfg = sub.add_parser("config", help="View or edit colab-local-mcp configuration.")
    csub = p_cfg.add_subparsers(dest="ccmd", required=True)
    csub.add_parser("show", help="Show active merged configuration.")
    csub.add_parser("path", help="Print active config.json path.")
    csub.add_parser("keys", help="List supported configuration keys and environment variables.")
    p_cinit = csub.add_parser("init", help="Create starter config.json.")
    p_cinit.add_argument("--force", action="store_true")
    p_cset = csub.add_parser("set", help="Set a configuration value in config.json.")
    p_cset.add_argument("key")
    p_cset.add_argument("value")
    p_cunset = csub.add_parser("unset", help="Remove a configuration key override.")
    p_cunset.add_argument("key")

    p_mcp = sub.add_parser("mcp-config", help="Print ready-to-paste MCP client configuration snippet.")
    p_mcp.add_argument("--client", choices=("antigravity", "codex", "opencode", "claude", "cursor"), default="antigravity")
    p_mcp.add_argument("--command", default=None)

    args = ap.parse_args(raw_argv)

    if args.cmd == "serve":
        _configure_logging()
        cfg = load_config(args.config)
        server = create_server(config=cfg)
        server.run(transport="stdio")
        return 0

    if args.cmd == "mcp-config":
        cmd = args.command or _resolve_mcp_command()
        print(_render_mcp_snippet(args.client, cmd))
        return 0

    if args.cmd == "config":
        if args.ccmd == "path":
            print(str(resolve_config_path(args.config)))
            return 0
        if args.ccmd == "keys":
            print(json.dumps(CONFIG_SCHEMA, indent=2, ensure_ascii=False))
            return 0
        if args.ccmd == "show":
            print(json.dumps(load_config(args.config).to_dict(), indent=2, ensure_ascii=False))
            return 0
        if args.ccmd == "init":
            path = init_config(args.config, force=args.force)
            print(json.dumps({"ok": True, "config_file": str(path)}, indent=2))
            return 0
        if args.ccmd == "set":
            path, val = set_config_value(args.key, args.value, args.config)
            print(json.dumps({"ok": True, "config_file": str(path), "key": args.key, "value": val}, indent=2))
            return 0
        if args.ccmd == "unset":
            path = unset_config_value(args.key, args.config)
            print(json.dumps({"ok": True, "config_file": str(path), "unset": args.key}, indent=2))
            return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
