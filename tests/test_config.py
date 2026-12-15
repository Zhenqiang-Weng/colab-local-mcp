"""Tests for colab-local-mcp JSON config file, env precedence, and CLI helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from colab_local_mcp.config import (
    init_config,
    load_config,
    set_config_value,
    unset_config_value,
)
from colab_local_mcp.proxy import ensure_proxy_env
from colab_local_mcp.server import main as server_main


def test_config_file_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.json"
    for var in (
        "COLAB_MCP_AUTH_PROVIDER",
        "COLAB_MCP_MAX_OUTPUT",
        "COLAB_MCP_DRIVE_ALLOWED_PREFIX",
        "COLAB_MCP_AUTO_PROXY",
    ):
        monkeypatch.delenv(var, raising=False)

    init_config(cfg_file)
    set_config_value("auth_provider", "adc", cfg_file)
    set_config_value("max_output_chars", "45000", cfg_file)
    set_config_value("drive_allowed_prefix", "/content/drive/MyDrive/workspace", cfg_file)
    set_config_value("auto_detect_system_proxy", "false", cfg_file)

    cfg = load_config(cfg_file)
    assert cfg.auth_provider == "adc"
    assert cfg.max_output_chars == 45000
    assert cfg.drive_allowed_prefix == "/content/drive/MyDrive/workspace"
    assert cfg.auto_detect_system_proxy is False

    # Env overrides config file
    monkeypatch.setenv("COLAB_MCP_AUTH_PROVIDER", "oauth2")
    monkeypatch.setenv("COLAB_MCP_MAX_OUTPUT", "12000")
    cfg_env = load_config(cfg_file)
    assert cfg_env.auth_provider == "oauth2"
    assert cfg_env.max_output_chars == 12000

    # Unset reverts to default
    monkeypatch.delenv("COLAB_MCP_AUTH_PROVIDER", raising=False)
    unset_config_value("auth_provider", cfg_file)
    assert load_config(cfg_file).auth_provider == "oauth2"

    with pytest.raises(ValueError):
        set_config_value("auth_provider", "invalid", cfg_file)
    with pytest.raises(ValueError):
        set_config_value("max_output_chars", "10", cfg_file)


def test_proxy_explicit_config_override(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    added = ensure_proxy_env(
        http_proxy="http://127.0.0.1:7890",
        https_proxy="http://127.0.0.1:7890",
        auto_detect=False,
    )
    assert added == {
        "HTTPS_PROXY": "http://127.0.0.1:7890",
        "HTTP_PROXY": "http://127.0.0.1:7890",
    }
    assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:7890"


def test_cli_config_and_mcp_snippet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_file = tmp_path / "config.json"
    assert server_main(["--config", str(cfg_file), "config", "init"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    assert server_main(["--config", str(cfg_file), "config", "set", "max_output_chars", "50000"]) == 0
    assert json.loads(capsys.readouterr().out)["value"] == 50000

    assert server_main(["--config", str(cfg_file), "config", "show"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["max_output_chars"] == 50000

    assert server_main(["mcp-config", "--client", "codex"]) == 0
    assert "[mcp_servers.colab-local]" in capsys.readouterr().out
