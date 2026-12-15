"""CI-safe offline end-to-end MCP stdio transport test."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


EXPECTED_TOOLS = {
    "colab_auth_status",
    "colab_auth_login_start",
    "colab_auth_login_complete",
    "colab_usage",
    "colab_session_list",
    "colab_session_create",
    "colab_session_attach",
    "colab_session_status",
    "colab_session_url",
    "colab_session_restart_kernel",
    "colab_session_stop",
    "colab_drive_status",
    "colab_drive_mount_start",
    "colab_drive_mount_complete",
    "colab_drive_mount_cancel",
    "colab_gcp_auth_start",
    "colab_gcp_auth_complete",
    "colab_exec",
    "colab_exec_file",
    "colab_install",
    "colab_job_start",
    "colab_job_status",
    "colab_job_logs",
    "colab_job_cancel",
    "colab_ls",
    "colab_upload",
    "colab_download",
    "colab_rm",
}


@pytest.mark.asyncio
async def test_mcp_stdio_server_lists_all_tools_offline(tmp_path: Path) -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"auto_detect_system_proxy": false}\n', encoding="utf-8")

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "colab_local_mcp.server", "serve", "--config", str(cfg_file)],
        env=env,
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            assert init_res.server_info.name == "colab-local-mcp"

            tools_res = await session.list_tools()
            tool_names = {t.name for t in tools_res.tools}
            assert tool_names == EXPECTED_TOOLS

            # Pure offline validation check (never calls Google API or OS keychain)
            err_res = await session.call_tool(
                "colab_auth_login_complete", {"authorization_code": "   "}
            )
            assert err_res.content
            payload = json.loads(err_res.content[0].text)
            assert payload["ok"] is False
            assert payload["error_type"] == "ValueError"
