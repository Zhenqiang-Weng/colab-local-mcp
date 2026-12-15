# colab-local-mcp

[English](README.md) | [中文](README_zh.md)

A local macOS / Linux **Google Colab + Native Google Drive Mounting MCP Server** (`28` tools) built on the official [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) Python runtime and [`mcp`](https://pypi.org/project/mcp/) Python SDK.

Connects AI coding agents (**Antigravity**, **Codex CLI**, **OpenCode**, **Claude Code**, **Cursor**) directly to Google Colab CPU/GPU/TPU VMs (`T4`, `L4`, `G4`, `A100`, `H100`, `v5e1`, `v6e1`), browser Colab UI, Google Drive, VM-side GCP auth, and detached long-running background jobs.

## Key Capabilities

- **Bidirectional Local MCP <-> Browser Google Colab Bridge**
  - **Local MCP -> Browser Colab**: Call `colab_session_url(open_browser=True)` to open the exact same live VM in your browser (`?dbu=...#datalabBackendUrl=...`) without allocating a second runtime.
  - **Browser Colab -> Local MCP**: Call `colab_session_list` to discover live runtimes started in your browser and adopt them via `colab_session_attach`.
- **Native Google Drive Mounting (No Fragile PTY Scraping)**
  - Hooks `ColabRuntime.colab_request_hook` directly to intercept Colab's `dfs_ephemeral` credentials-propagation handshake:
    - **One-step auto mount** when your account is already authorized (`colab_drive_mount_start`).
    - **Non-blocking two-step consent** on first mount (opens consent URL in browser -> click Allow -> call `colab_drive_mount_complete`).
    - Optional path boundary guardrail via `drive_allowed_prefix` / `COLAB_MCP_DRIVE_ALLOWED_PREFIX`.
- **VM-Side GCP / GCS Auth**
  - Built-in `colab_gcp_auth_start` / `colab_gcp_auth_complete` wraps `google.colab.auth.authenticate_user()` so VM code can access `gs://` buckets or BigQuery.
- **Persistent Jupyter Kernel & Detached Background Jobs**
  - Run synchronous Python/IPython/shell/notebooks (`colab_exec`, `colab_exec_file`, `colab_install`) or launch detached background jobs (`colab_job_start`, `colab_job_status`, `colab_job_logs`, `colab_job_cancel`) that survive MCP timeouts.
- **macOS System Proxy Auto-Bridge**
  - Bundles `pysocks` + `python-socks` and mirrors active macOS system proxy settings into `HTTP_PROXY`/`HTTPS_PROXY` (or uses explicit proxy URLs from config) so GUI-launched MCP servers reach Colab HTTP and Jupyter `wss://` endpoints reliably.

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

## Quick Start

### 1. Install

Requires **Python `>= 3.12`**.

```bash
# With uv (recommended)
uv sync --python 3.12
# Or install globally as a tool
uv tool install .
```

### 2. Configure MCP Client

Print a ready-to-paste client snippet:

```bash
colab-local-mcp mcp-config --client antigravity
colab-local-mcp mcp-config --client codex
colab-local-mcp mcp-config --client opencode
colab-local-mcp mcp-config --client claude
```

Example for `~/.gemini/config/mcp_config.json` / Claude Code / Cursor:

```json
{
  "mcpServers": {
    "colab-local": {
      "command": "colab-local-mcp",
      "args": []
    }
  }
}
```

> Invoking `colab-local-mcp` with **no arguments** starts the stdio MCP server immediately (or run `colab-local-mcp serve --config /path/to/config.json`).

## Configuration

Precedence (highest to lowest): **Environment variables (`COLAB_MCP_*`) > `~/.config/colab-local-mcp/config.json` > Built-in defaults**.

Manage settings interactively via CLI:

```bash
colab-local-mcp config init
colab-local-mcp config show
colab-local-mcp config set max_output_chars 50000
colab-local-mcp config set drive_allowed_prefix /content/drive/MyDrive/my-project
colab-local-mcp config set auth_provider adc
colab-local-mcp config keys
```

### Supported Configuration Keys & Environment Variables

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
| `default_exec_timeout_s` | `COLAB_MCP_EXEC_TIMEOUT_S` | `120.0` | Default timeout (seconds) for code execution |
| `drive_mount_timeout_s` | `COLAB_MCP_DRIVE_MOUNT_TIMEOUT_S` | `600.0` | Timeout waiting for interactive Drive/GCP auth |
| `token_refresh_margin_minutes` | `COLAB_MCP_TOKEN_REFRESH_MARGIN_MIN` | `5.0` | Refresh proxy token when remaining TTL <= margin |

Point to a custom config file via `COLAB_MCP_CONFIG=/path/to/config.json` or `--config`.

## Pair with `compute-sched`

For multi-agent concurrent GPU queueing, automatic GPU tier fallback (`L4 -> T4 -> G4 -> H100 -> A100`), idle auto-stop, and Kaggle integration on top of `colab-local-mcp`, see [`compute-sched`](https://github.com/Zhenqiang-Weng/compute-sched).

## Development & Testing

```bash
uv sync --python 3.12
.venv/bin/pytest -v
```

## License

[MIT](LICENSE)
