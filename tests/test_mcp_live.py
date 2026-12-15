"""Opt-in live Google Colab MCP stdio test (requires COLAB_MCP_LIVE_TESTS=1 and active credentials)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


pytestmark = pytest.mark.skipif(
    os.environ.get("COLAB_MCP_LIVE_TESTS") != "1",
    reason="Set COLAB_MCP_LIVE_TESTS=1 to run live Google Colab integration tests.",
)


@pytest.mark.asyncio
async def test_mcp_stdio_live_readonly_calls() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "colab_local_mcp.server", "serve"],
        env=env,
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            auth_res = await session.call_tool("colab_auth_status", {})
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
