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
    codex_out = capsys.readouterr().out
    assert "[mcp_servers.colab-local]" in codex_out
    assert "tool_timeout_sec = 3600" in codex_out

    # --config works AFTER subcommand as well as BEFORE
    assert server_main(["config", "show", "--config", str(cfg_file)]) == 0
    shown_after = json.loads(capsys.readouterr().out)
    assert shown_after["max_output_chars"] == 50000
    assert shown_after["default_exec_timeout_s"] is None
    assert shown_after["drive_mount_timeout_s"] is None

    # mcp-config preserves custom --config path in args
    assert server_main(["mcp-config", "--client", "antigravity", "--config", str(cfg_file)]) == 0
    snippet = json.loads(capsys.readouterr().out)
    assert snippet["mcpServers"]["colab-local"]["args"] == ["serve", "--config", str(cfg_file.resolve())]


def test_optional_timeouts_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.json"
    monkeypatch.delenv("COLAB_MCP_EXEC_TIMEOUT_S", raising=False)
    monkeypatch.delenv("COLAB_MCP_DRIVE_MOUNT_TIMEOUT_S", raising=False)

    init_config(cfg_file)
    cfg = load_config(cfg_file)
    assert cfg.default_exec_timeout_s is None
    assert cfg.drive_mount_timeout_s is None

    set_config_value("default_exec_timeout_s", "45.5", cfg_file)
    assert load_config(cfg_file).default_exec_timeout_s == 45.5

    # Env 'none' overrides numeric config file value back to unlimited
    monkeypatch.setenv("COLAB_MCP_EXEC_TIMEOUT_S", "unlimited")
    assert load_config(cfg_file).default_exec_timeout_s is None

    monkeypatch.delenv("COLAB_MCP_EXEC_TIMEOUT_S", raising=False)
    set_config_value("default_exec_timeout_s", "none", cfg_file)
    assert load_config(cfg_file).default_exec_timeout_s is None

    for bad in ("0", "-10", "nan", "inf"):
        with pytest.raises(ValueError):
            set_config_value("default_exec_timeout_s", bad, cfg_file)


def test_doctor_offline_and_install_mcp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_file = tmp_path / "config.json"
    init_config(cfg_file)

    assert server_main(["doctor", "--offline", "--json", "--config", str(cfg_file)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["offline"] is True
    check_names = {c["name"] for c in report["checks"]}
    assert {"python", "mcp_sdk", "google_colab_cli", "config", "proxy", "auth"}.issubset(check_names)

    # Install + idempotent re-run + conflict + uninstall into temp Antigravity config
    ag_cfg = tmp_path / "mcp_config.json"
    fake_bin = tmp_path / "colab-local-mcp"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    assert (
        server_main(
            [
                "install-mcp",
                "--client",
                "antigravity",
                "--config-path",
                str(ag_cfg),
                "--command",
                str(fake_bin),
                "--dry-run",
            ]
        )
        == 0
    )
    dry = json.loads(capsys.readouterr().out)
    assert dry["action"] == "dry_run"
    assert not ag_cfg.exists()

    assert (
        server_main(
            [
                "install-mcp",
                "--client",
                "antigravity",
                "--config-path",
                str(ag_cfg),
                "--command",
                str(fake_bin),
            ]
        )
        == 0
    )
    created = json.loads(capsys.readouterr().out)
    assert created["action"] == "created"
    assert ag_cfg.is_file()

    # Re-running identically is unchanged
    assert (
        server_main(
            [
                "install-mcp",
                "--client",
                "antigravity",
                "--config-path",
                str(ag_cfg),
                "--command",
                str(fake_bin),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["action"] == "unchanged"

    # Uninstall cleanly
    assert (
        server_main(
            [
                "uninstall-mcp",
                "--client",
                "antigravity",
                "--config-path",
                str(ag_cfg),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["action"] == "removed"
    assert "colab-local" not in json.loads(ag_cfg.read_text(encoding="utf-8")).get("mcpServers", {})
