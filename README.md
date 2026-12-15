<!-- mcp-name: io.github.Zhenqiang-Weng/colab-local-mcp -->

# colab-local-mcp

[English](README.md) | [中文](README_zh.md)

[![CI](https://github.com/Zhenqiang-Weng/colab-local-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Zhenqiang-Weng/colab-local-mcp/actions/workflows/ci.yml) [![colab-local-mcp MCP server](https://glama.ai/mcp/servers/Zhenqiang-Weng/colab-local-mcp/badges/score.svg)](https://glama.ai/mcp/servers/Zhenqiang-Weng/colab-local-mcp)

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-zhenqiang-weng-colab-local-mcp-a5515a2d/badge.svg)](https://www.tensorblock.co/mcp/servers/github-zhenqiang-weng-colab-local-mcp-a5515a2d)

![colab-local-mcp](docs/social-preview.png)

**Give any AI coding agent direct access to Google Colab GPUs/TPUs (`T4`, `L4`, `G4`, `A100`, `H100`, `v5e1`, `v6e1`), live browser Colab UI, native Google Drive mounting, VM GCP auth, and detached long-running jobs — in 60 seconds.**

28 MCP tools built on [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) and the official [`mcp`](https://pypi.org/project/mcp/) Python SDK (supports both `mcp` 2.x `MCPServer` and `mcp` 1.x `FastMCP`). Works with **Antigravity**, **Codex CLI**, **Claude Code**, **Cursor**, and **OpenCode**.

## 60-Second Quick Start

Requires **Python `>= 3.12`** (macOS or Linux) and a Google account with Google Colab access.

### 1. Install

```bash
uv tool install git+https://github.com/Zhenqiang-Weng/colab-local-mcp.git
```

### 2. Sign In & Verify

```bash
colab-local-mcp auth login
colab-local-mcp doctor
```

`doctor` checks Python, MCP SDK, `google-colab-cli`, proxy settings, OAuth/ADC credentials, and live Google Colab API connectivity (run `colab-local-mcp doctor --offline` to test locally without network calls).

### 3. Register in Your MCP Client

One-command safe registration (creates an automatic `0600` backup and never overwrites unrelated servers or TOML comments; pass `--dry-run` to preview first):

```bash
colab-local-mcp install-mcp --client antigravity   # ~/.gemini/config/mcp_config.json
colab-local-mcp install-mcp --client codex         # ~/.codex/config.toml (sets tool_timeout_sec = 3600)
colab-local-mcp install-mcp --client claude        # ~/.claude.json
colab-local-mcp install-mcp --client cursor        # ~/.cursor/mcp.json
colab-local-mcp install-mcp --client opencode      # ~/.config/opencode/opencode.json
```

Prefer to paste manually? Run `colab-local-mcp mcp-config --client <client>`. To undo cleanly, run `colab-local-mcp uninstall-mcp --client <client>`.

### 4. Ask Your Agent

> *"Check my Colab quota, spin up a T4 session named `dev`, mount my Google Drive, and run `nvidia-smi`."*

## Why `colab-local-mcp`?

- **Bidirectional Local MCP <-> Browser Colab Bridge**
  - **MCP -> Browser**: Call `colab_session_url(open_browser=True)` to open the exact same live VM in your browser (`?dbu=...#datalabBackendUrl=...`) without allocating a second runtime.
  - **Browser -> MCP**: Call `colab_session_list` to discover live runtimes started in browser Colab and adopt them with `colab_session_attach`.
- **Native Google Drive Mounting (Zero PTY Fragility)**
  - Intercepts Colab's `dfs_ephemeral` credentials-propagation handshake directly via `ColabRuntime.colab_request_hook`:
    - **One-step auto mount** when already authorized (`colab_drive_mount_start`).
    - **Non-blocking two-step consent** on first mount (returns consent URL -> click Allow -> call `colab_drive_mount_complete`).
    - Optional path boundary guardrail via `drive_allowed_prefix` / `COLAB_MCP_DRIVE_ALLOWED_PREFIX`.
- **Safe Billing & Reliability Guarantees**
  - **Never drops track of billable VMs**: If remote `unassign()` fails (network/5xx), `colab_session_stop` preserves local session state and returns `{"ok": false, "status": "stop_unconfirmed"}` instead of silently deleting the record.
  - **No forced timeout caps by default**: Code execution, notebook runs, package installs, and Drive/GCP consent default to unlimited (`null`), with optional per-call or config overrides.
  - **macOS system proxy auto-bridge**: Bundles `pysocks` + `python-socks` and mirrors active macOS system proxy settings into `HTTP_PROXY`/`HTTPS_PROXY` so GUI-launched MCP servers reach Colab HTTP and Jupyter `wss://` endpoints reliably.
- **Persistent Jupyter Kernel + Detached Background Jobs**
  - Run Python/IPython/notebooks (`colab_exec`, `colab_exec_file`, `colab_install`) or launch detached shell jobs (`colab_job_start`, `colab_job_status`, `colab_job_logs`, `colab_job_cancel`) for multi-hour GPU training.

## Tool Catalog (28 Tools)

| Category | Tools |
| :--- | :--- |
| **Auth & Quota** | `colab_auth_status`, `colab_auth_login_start`, `colab_auth_login_complete`, `colab_usage` |
| **Sessions & Web Bridge** | `colab_session_list`, `colab_session_create`, `colab_session_attach`, `colab_session_status`, `colab_session_url`, `colab_session_restart_kernel`, `colab_session_stop` |
| **Google Drive Mount** | `colab_drive_status`, `colab_drive_mount_start`, `colab_drive_mount_complete`, `colab_drive_mount_cancel` |
| **VM GCP / GCS Auth** | `colab_gcp_auth_start`, `colab_gcp_auth_complete` |
| **Code / Notebook / Packages** | `colab_exec`, `colab_exec_file`, `colab_install` |
| **Background Long Jobs** | `colab_job_start`, `colab_job_status`, `colab_job_logs`, `colab_job_cancel` |
| **Remote File Transfer** | `colab_ls`, `colab_upload`, `colab_download`, `colab_rm` |

## CLI Reference

```bash
colab-local-mcp --version
colab-local-mcp doctor [--offline] [--json]
colab-local-mcp auth status
colab-local-mcp auth login [--no-browser]
colab-local-mcp sessions list
colab-local-mcp usage
colab-local-mcp serve [--config /path/to/config.json]
colab-local-mcp install-mcp --client <antigravity|codex|claude|cursor|opencode> [--dry-run] [--replace]
colab-local-mcp uninstall-mcp --client <antigravity|codex|claude|cursor|opencode> [--dry-run]
colab-local-mcp mcp-config --client <antigravity|codex|claude|cursor|opencode>
colab-local-mcp config init | show | path | keys | set <key> <value> | unset <key>
```

> Both `colab-local-mcp --config FILE <cmd>` and `colab-local-mcp <cmd> --config FILE` work identically. Invoking `colab-local-mcp` with no arguments starts the stdio MCP server directly.

## Configuration

Precedence (highest to lowest): **Environment variables (`COLAB_MCP_*`) > `~/.config/colab-local-mcp/config.json` > Built-in defaults**.

| Config Key | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `auth_provider` | `COLAB_MCP_AUTH_PROVIDER` | `oauth2` | `oauth2` (OS Keychain) or `adc` (Application Default Credentials) |
| `oauth_config_path` | `COLAB_MCP_OAUTH_CONFIG_PATH` | `null` | Optional custom OAuth client JSON path |
| `colab_host` | `COLAB_MCP_HOST` | `https://colab.research.google.com` | Google Colab base URL |
| `drive_mount_path` | `COLAB_MCP_DRIVE_MOUNT_PATH` | `/content/drive` | Default Google Drive mount path on VM |
| `drive_allowed_prefix` | `COLAB_MCP_DRIVE_ALLOWED_PREFIX` | `null` | Optional Drive directory boundary guardrail |
| `plots_dir` | `COLAB_MCP_PLOTS_DIR` | `~/.config/colab-local-mcp/plots` | Local directory for captured Matplotlib plots |
| `max_output_chars` | `COLAB_MCP_MAX_OUTPUT` | `30000` | Max characters returned per tool response |
| `remote_jobs_root` | `COLAB_MCP_REMOTE_JOBS_ROOT` | `/content/.colab_mcp_jobs` | Remote directory storing background job logs/metadata |
| `auto_detect_system_proxy` | `COLAB_MCP_AUTO_PROXY` | `true` | Auto-mirror macOS system proxy settings |
| `http_proxy` / `https_proxy` | `HTTP_PROXY` / `HTTPS_PROXY` | `null` | Optional explicit proxy URLs |
| `default_exec_timeout_s` | `COLAB_MCP_EXEC_TIMEOUT_S` | `null` | Optional default timeout (seconds) for code/file/install (`null` = unlimited) |
| `drive_mount_timeout_s` | `COLAB_MCP_DRIVE_MOUNT_TIMEOUT_S` | `null` | Optional timeout waiting for interactive Drive/GCP auth (`null` = unlimited) |
| `token_refresh_margin_minutes` | `COLAB_MCP_TOKEN_REFRESH_MARGIN_MIN` | `5.0` | Refresh proxy token when remaining TTL <= margin |

See [examples/config.example.json](examples/config.example.json) for a full template.

## Companion Project: `compute-sched`

Use `colab-local-mcp` directly when you want interactive kernel execution, notebooks, Drive mounting, or browser Colab handoff. When you also want **multi-agent GPU queueing, automatic GPU tier fallback (`L4 -> T4 -> G4 -> H100 -> A100`), idle VM auto-stop, and Kaggle GPU/CPU batch scheduling**, pair it with [`compute-sched`](https://github.com/Zhenqiang-Weng/compute-sched).

## Development & Testing

```bash
uv sync --python 3.12
uv run pytest -v                          # Offline unit + stdio MCP suite (CI-safe)
COLAB_MCP_LIVE_TESTS=1 uv run pytest -v   # Includes live Google Colab read-only checks
```

## Inspect on Glama

View `colab-local-mcp` on the [Glama MCP Server Directory](https://glama.ai/mcp/servers/Zhenqiang-Weng/colab-local-mcp) to:

- browse the server's tools and check its quality score
- test the server online using [MCP Inspector](https://glama.ai/mcp/inspector)

## License

MIT — see [LICENSE](LICENSE).
