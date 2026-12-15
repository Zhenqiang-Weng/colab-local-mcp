"""Configuration loader and persistence helpers for colab-local-mcp.

Precedence (highest to lowest):
1. Explicit arguments passed programmatically
2. Environment variables (`COLAB_MCP_*`)
3. JSON config file (`$COLAB_MCP_CONFIG` or `~/.config/colab-local-mcp/config.json`)
4. Built-in defaults
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "colab-local-mcp" / "config.json"
DEFAULT_PLOTS_DIR = "~/.config/colab-local-mcp/plots"
DEFAULT_COLAB_HOST = "https://colab.research.google.com"
DEFAULT_DRIVE_MOUNT_PATH = "/content/drive"
DEFAULT_REMOTE_JOBS_ROOT = "/content/.colab_mcp_jobs"
DEFAULT_MAX_OUTPUT_CHARS = 30_000
DEFAULT_EXEC_TIMEOUT_S: float | None = None
DEFAULT_DRIVE_MOUNT_TIMEOUT_S: float | None = None
DEFAULT_TOKEN_REFRESH_MARGIN_MIN = 5.0

CONFIG_SCHEMA: dict[str, dict[str, Any]] = {
    "auth_provider": {
        "type": "enum(oauth2|adc)",
        "env": "COLAB_MCP_AUTH_PROVIDER",
        "description": "Authentication provider: 'oauth2' (OS keyring) or 'adc' (Application Default Credentials).",
    },
    "oauth_config_path": {
        "type": "optional_path",
        "env": "COLAB_MCP_OAUTH_CONFIG_PATH",
        "description": "Optional custom OAuth client JSON path (falls back to ~/.colab-cli-oauth-config.json or bundled).",
    },
    "colab_host": {
        "type": "str",
        "env": "COLAB_MCP_HOST",
        "description": "Google Colab base URL (default: https://colab.research.google.com).",
    },
    "drive_mount_path": {
        "type": "str",
        "env": "COLAB_MCP_DRIVE_MOUNT_PATH",
        "description": "Default VM mount path for Google Drive (default: /content/drive).",
    },
    "drive_allowed_prefix": {
        "type": "optional_str",
        "env": "COLAB_MCP_DRIVE_ALLOWED_PREFIX",
        "description": "Optional Drive path guardrail prefix (e.g. /content/drive/MyDrive/my-project).",
    },
    "plots_dir": {
        "type": "path",
        "env": "COLAB_MCP_PLOTS_DIR",
        "description": "Local directory where rendered Matplotlib/PNG images are saved.",
    },
    "max_output_chars": {
        "type": "int",
        "env": "COLAB_MCP_MAX_OUTPUT",
        "description": "Maximum text characters returned per tool invocation.",
    },
    "remote_jobs_root": {
        "type": "str",
        "env": "COLAB_MCP_REMOTE_JOBS_ROOT",
        "description": "Remote directory on Colab VM storing detached background job metadata/logs.",
    },
    "auto_detect_system_proxy": {
        "type": "bool",
        "env": "COLAB_MCP_AUTO_PROXY",
        "description": "Automatically mirror macOS system proxy settings into HTTP_PROXY/HTTPS_PROXY.",
    },
    "http_proxy": {
        "type": "optional_str",
        "env": None,
        "description": "Optional explicit HTTP proxy URL applied when HTTP_PROXY env var is unset.",
    },
    "https_proxy": {
        "type": "optional_str",
        "env": None,
        "description": "Optional explicit HTTPS proxy URL applied when HTTPS_PROXY env var is unset.",
    },
    "default_exec_timeout_s": {
        "type": "optional_float",
        "env": "COLAB_MCP_EXEC_TIMEOUT_S",
        "description": "Optional default timeout in seconds for `colab_exec` / `colab_exec_file` / `colab_install` (null = no timeout cap).",
    },
    "drive_mount_timeout_s": {
        "type": "optional_float",
        "env": "COLAB_MCP_DRIVE_MOUNT_TIMEOUT_S",
        "description": "Optional timeout in seconds waiting for interactive Google Drive / GCP consent (null = no timeout cap).",
    },
    "token_refresh_margin_minutes": {
        "type": "float",
        "env": "COLAB_MCP_TOKEN_REFRESH_MARGIN_MIN",
        "description": "Refresh Colab runtime proxy token when remaining TTL <= this many minutes.",
    },
}


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    if config_path is not None and str(config_path).strip():
        return Path(config_path).expanduser()
    env_cfg = os.environ.get("COLAB_MCP_CONFIG", "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser()
    return Path.home() / ".config" / "colab-local-mcp" / "config.json"


def _parse_bool(raw: Any, name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}")


def _parse_positive_float(raw: Any, name: str) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be a number, got {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number, got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {raw!r}")
    return val


def _parse_optional_positive_float(raw: Any, name: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().lower() in ("", "null", "none", "unlimited", "off"):
        return None
    return _parse_positive_float(raw, name)


def _parse_positive_int(raw: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}")
    return val


def _read_config_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a JSON object")
    return raw


@dataclass(frozen=True)
class ColabMcpConfig:
    """Resolved runtime configuration for colab-local-mcp."""

    auth_provider: str = "oauth2"
    oauth_config_path: str | None = None
    colab_host: str = DEFAULT_COLAB_HOST
    drive_mount_path: str = DEFAULT_DRIVE_MOUNT_PATH
    drive_allowed_prefix: str | None = None
    plots_dir: str = os.path.expanduser(DEFAULT_PLOTS_DIR)
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    remote_jobs_root: str = DEFAULT_REMOTE_JOBS_ROOT
    auto_detect_system_proxy: bool = True
    http_proxy: str | None = None
    https_proxy: str | None = None
    default_exec_timeout_s: float | None = DEFAULT_EXEC_TIMEOUT_S
    drive_mount_timeout_s: float | None = DEFAULT_DRIVE_MOUNT_TIMEOUT_S
    token_refresh_margin_minutes: float = DEFAULT_TOKEN_REFRESH_MARGIN_MIN
    config_file: Path = DEFAULT_CONFIG_PATH

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_file": str(self.config_file),
            "config_file_exists": self.config_file.is_file(),
            "auth_provider": self.auth_provider,
            "oauth_config_path": self.oauth_config_path,
            "colab_host": self.colab_host,
            "drive_mount_path": self.drive_mount_path,
            "drive_allowed_prefix": self.drive_allowed_prefix,
            "plots_dir": self.plots_dir,
            "max_output_chars": self.max_output_chars,
            "remote_jobs_root": self.remote_jobs_root,
            "auto_detect_system_proxy": self.auto_detect_system_proxy,
            "http_proxy": self.http_proxy,
            "https_proxy": self.https_proxy,
            "default_exec_timeout_s": self.default_exec_timeout_s,
            "drive_mount_timeout_s": self.drive_mount_timeout_s,
            "token_refresh_margin_minutes": self.token_refresh_margin_minutes,
        }


def default_config_template() -> dict[str, Any]:
    return {
        "auth_provider": "oauth2",
        "oauth_config_path": None,
        "colab_host": DEFAULT_COLAB_HOST,
        "drive_mount_path": DEFAULT_DRIVE_MOUNT_PATH,
        "drive_allowed_prefix": None,
        "plots_dir": DEFAULT_PLOTS_DIR,
        "max_output_chars": DEFAULT_MAX_OUTPUT_CHARS,
        "remote_jobs_root": DEFAULT_REMOTE_JOBS_ROOT,
        "auto_detect_system_proxy": True,
        "http_proxy": None,
        "https_proxy": None,
        "default_exec_timeout_s": DEFAULT_EXEC_TIMEOUT_S,
        "drive_mount_timeout_s": DEFAULT_DRIVE_MOUNT_TIMEOUT_S,
        "token_refresh_margin_minutes": DEFAULT_TOKEN_REFRESH_MARGIN_MIN,
    }


def load_config(
    config_path: str | Path | None = None,
    **overrides: Any,
) -> ColabMcpConfig:
    """Load merged ColabMcpConfig from defaults < config.json < env vars < overrides."""
    cfg_path = resolve_config_path(config_path)
    file_data = _read_config_file(cfg_path)

    def _pick(key: str, env_name: str | None, default: Any = None, *, allow_null: bool = False) -> Any:
        if key in overrides:
            if overrides[key] is not None or allow_null:
                return overrides[key]
        if env_name:
            env_val = os.environ.get(env_name)
            if env_val is not None and env_val.strip():
                stripped = env_val.strip()
                if allow_null and stripped.lower() in ("null", "none", "unlimited", "off"):
                    return None
                return stripped
        if key in file_data:
            val = file_data[key]
            if val is None:
                if allow_null:
                    return None
            elif not isinstance(val, str) or val.strip():
                return val
        return default

    auth_provider = str(_pick("auth_provider", "COLAB_MCP_AUTH_PROVIDER", "oauth2")).strip().lower()
    if auth_provider not in ("oauth2", "adc"):
        raise ValueError(f"auth_provider must be 'oauth2' or 'adc', got {auth_provider!r}")

    oauth_cfg_raw = _pick("oauth_config_path", "COLAB_MCP_OAUTH_CONFIG_PATH", None)
    oauth_config_path = os.path.expanduser(str(oauth_cfg_raw)) if oauth_cfg_raw else None

    colab_host = str(_pick("colab_host", "COLAB_MCP_HOST", DEFAULT_COLAB_HOST)).strip().rstrip("/")
    drive_mount_path = str(_pick("drive_mount_path", "COLAB_MCP_DRIVE_MOUNT_PATH", DEFAULT_DRIVE_MOUNT_PATH)).strip()
    drive_allowed_raw = _pick("drive_allowed_prefix", "COLAB_MCP_DRIVE_ALLOWED_PREFIX", None)
    drive_allowed_prefix = str(drive_allowed_raw).strip() if drive_allowed_raw else None

    plots_dir = os.path.expanduser(str(_pick("plots_dir", "COLAB_MCP_PLOTS_DIR", DEFAULT_PLOTS_DIR)).strip())
    max_output_chars = _parse_positive_int(
        _pick("max_output_chars", "COLAB_MCP_MAX_OUTPUT", DEFAULT_MAX_OUTPUT_CHARS),
        "max_output_chars",
        minimum=256,
    )
    remote_jobs_root = str(_pick("remote_jobs_root", "COLAB_MCP_REMOTE_JOBS_ROOT", DEFAULT_REMOTE_JOBS_ROOT)).strip()
    auto_proxy = _parse_bool(
        _pick("auto_detect_system_proxy", "COLAB_MCP_AUTO_PROXY", True),
        "auto_detect_system_proxy",
    )
    http_proxy_raw = _pick("http_proxy", None, None)
    https_proxy_raw = _pick("https_proxy", None, None)
    http_proxy = str(http_proxy_raw).strip() if http_proxy_raw else None
    https_proxy = str(https_proxy_raw).strip() if https_proxy_raw else None

    default_exec_timeout_s = _parse_optional_positive_float(
        _pick(
            "default_exec_timeout_s",
            "COLAB_MCP_EXEC_TIMEOUT_S",
            DEFAULT_EXEC_TIMEOUT_S,
            allow_null=True,
        ),
        "default_exec_timeout_s",
    )
    drive_mount_timeout_s = _parse_optional_positive_float(
        _pick(
            "drive_mount_timeout_s",
            "COLAB_MCP_DRIVE_MOUNT_TIMEOUT_S",
            DEFAULT_DRIVE_MOUNT_TIMEOUT_S,
            allow_null=True,
        ),
        "drive_mount_timeout_s",
    )
    token_refresh_margin_minutes = _parse_positive_float(
        _pick(
            "token_refresh_margin_minutes",
            "COLAB_MCP_TOKEN_REFRESH_MARGIN_MIN",
            DEFAULT_TOKEN_REFRESH_MARGIN_MIN,
        ),
        "token_refresh_margin_minutes",
    )

    return ColabMcpConfig(
        auth_provider=auth_provider,
        oauth_config_path=oauth_config_path,
        colab_host=colab_host,
        drive_mount_path=drive_mount_path,
        drive_allowed_prefix=drive_allowed_prefix,
        plots_dir=plots_dir,
        max_output_chars=max_output_chars,
        remote_jobs_root=remote_jobs_root,
        auto_detect_system_proxy=auto_proxy,
        http_proxy=http_proxy,
        https_proxy=https_proxy,
        default_exec_timeout_s=default_exec_timeout_s,
        drive_mount_timeout_s=drive_mount_timeout_s,
        token_refresh_margin_minutes=token_refresh_margin_minutes,
        config_file=cfg_path,
    )


def save_config_dict(data: dict[str, Any], config_path: str | Path | None = None) -> Path:
    path = resolve_config_path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def init_config(config_path: str | Path | None = None, *, force: bool = False) -> Path:
    path = resolve_config_path(config_path)
    if path.exists() and not force:
        raise FileExistsError(f"Config file already exists at {path} (pass --force to overwrite)")
    return save_config_dict(default_config_template(), path)


def parse_config_value(key: str, raw_value: str) -> Any:
    if key not in CONFIG_SCHEMA:
        valid = ", ".join(sorted(CONFIG_SCHEMA))
        raise ValueError(f"Unknown config key {key!r}. Valid keys: {valid}")
    kind = CONFIG_SCHEMA[key]["type"]
    stripped = raw_value.strip()
    if kind in ("optional_path", "optional_str") and stripped.lower() in ("", "null", "none"):
        return None
    if kind == "optional_float":
        return _parse_optional_positive_float(stripped, key)
    if kind == "enum(oauth2|adc)":
        low = stripped.lower()
        if low not in ("oauth2", "adc"):
            raise ValueError(f"auth_provider must be 'oauth2' or 'adc', got {raw_value!r}")
        return low
    if kind == "bool":
        return _parse_bool(stripped, key)
    if kind == "int":
        return _parse_positive_int(stripped, key, minimum=256)
    if kind == "float":
        return _parse_positive_float(stripped, key)
    if not stripped:
        raise ValueError(f"{key!r} cannot be empty")
    return stripped


def set_config_value(key: str, raw_value: str, config_path: str | Path | None = None) -> tuple[Path, Any]:
    parsed = parse_config_value(key, raw_value)
    path = resolve_config_path(config_path)
    data = _read_config_file(path) if path.is_file() else default_config_template()
    data[key] = parsed
    save_config_dict(data, path)
    load_config(path)
    return path, parsed


def unset_config_value(key: str, config_path: str | Path | None = None) -> Path:
    if key not in CONFIG_SCHEMA:
        valid = ", ".join(sorted(CONFIG_SCHEMA))
        raise ValueError(f"Unknown config key {key!r}. Valid keys: {valid}")
    path = resolve_config_path(config_path)
    data = _read_config_file(path) if path.is_file() else {}
    data.pop(key, None)
    return save_config_dict(data, path)
