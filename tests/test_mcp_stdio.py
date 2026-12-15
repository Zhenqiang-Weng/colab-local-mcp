"""End-to-end MCP stdio transport integration test against the real server binary."""

from __future__ import annotations

import json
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
async def test_mcp_stdio_server_lists_tools_and_handles_readonly_calls():
    venv_bin = Path(sys.executable).parent / "colab-local-mcp"
    assert venv_bin.is_file(), f"Missing entry point script at {venv_bin}"

    params = StdioServerParameters(command=str(venv_bin), args=[])
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            assert init_res.server_info.name == "colab-local-mcp"

            tools_res = await session.list_tools()
            tool_names = {t.name for t in tools_res.tools}
            assert EXPECTED_TOOLS.issubset(tool_names)
            assert len(tool_names) == len(EXPECTED_TOOLS)

            # Live read-only calls verifying Keychain + macOS proxy + Colab API over stdio
            auth_res = await session.call_tool("colab_auth_status", {})
            assert auth_res.content
            auth_payload = json.loads(auth_res.content[0].text)
            assert auth_payload["authenticated"] is True
            assert auth_payload.get("email")

            usage_res = await session.call_tool("colab_usage", {})
            usage_payload = json.loads(usage_res.content[0].text)
            assert usage_payload["status"] == "ok"
            assert "usage" in usage_payload

            list_res = await session.call_tool("colab_session_list", {})
            list_payload = json.loads(list_res.content[0].text)
            assert "sessions" in list_payload
            assert "unattached_remote_assignments" in list_payload
