# colab-local-mcp

[English](README.md) | [中文](README_zh.md)

面向本机 macOS / Linux 的本地 **Google Colab + 原生 Google Drive 挂载 MCP Server**（共 **28 个工具**），基于官方 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) Python 内核与 [`mcp`](https://pypi.org/project/mcp/) Python SDK 构建。

支持将 **Antigravity**、**Codex CLI**、**OpenCode**、**Claude Code**、**Cursor** 等 AI Agent 直接连接到 Google Colab 云端 CPU/GPU/TPU 实例（`T4`、`L4`、`G4`、`A100`、`H100`、`v5e1`、`v6e1`）、网页端 Colab UI、Google Drive、VM 端 GCP 鉴权以及后台长任务。

## 核心能力

- **本地 MCP 与网页 Google Colab 双向桥接**
  - **Local MCP → Google Colab Web**：调用 `colab_session_url(open_browser=True)`，直接在浏览器中打开当前同一台云端 VM（带 `?dbu=` 与 `#datalabBackendUrl=`），不重复分配新实例。
  - **Google Colab Web → Local MCP**：调用 `colab_session_list` 自动发现已在运行的 Colab Runtime（包括网页里开的实例），并通过 `colab_session_attach` 直接接管。
- **原生级 Google Drive 挂载（不依赖脆弱的 PTY 抓屏）**
  - 直接挂接 `ColabRuntime.colab_request_hook` 拦截 `dfs_ephemeral` 凭证下发协议：
    - 账号已授权过时，`colab_drive_mount_start` **一步自动秒挂**；
    - 首次需授权时自动打开浏览器授权页，点“允许”后调用 `colab_drive_mount_complete` 即可完成挂载；
    - 可通过 `drive_allowed_prefix` / `COLAB_MCP_DRIVE_ALLOWED_PREFIX` 按需限制 Drive 访问目录边界。
- **VM 端 GCP / GCS 鉴权**
  - 内置 `colab_gcp_auth_start` / `colab_gcp_auth_complete`，在 VM 内跑通 `google.colab.auth.authenticate_user()`，方便直接访问 `gs://` Bucket 或 BigQuery。
- **持久化 Kernel 与后台长任务**
  - 支持同步执行 Python/Shell/Notebook（`colab_exec`、`colab_exec_file`、`colab_install`），以及后台 detached 长任务（`colab_job_start` / `colab_job_status` / `colab_job_logs` / `colab_job_cancel`），长时间训练或采集不触发 MCP 超时。
- **macOS 代理环境自动适配**
  - 集成 `pysocks` + `python-socks`，启动时自动同步 macOS 系统代理（也支持配置文件显式指定代理），保证 GUI 启动的 MCP 进程稳定直通 Google Colab HTTP 与 Jupyter WebSocket (`wss://`)。

## 工具清单（28 个工具）

| 分组 | 工具 |
| :--- | :--- |
| **鉴权与额度** | `colab_auth_status`, `colab_auth_login_start`, `colab_auth_login_complete`, `colab_usage` |
| **会话与网页桥接** | `colab_session_list`, `colab_session_create`, `colab_session_attach`, `colab_session_status`, `colab_session_url`, `colab_session_restart_kernel`, `colab_session_stop` |
| **Google Drive 挂载** | `colab_drive_status`, `colab_drive_mount_start`, `colab_drive_mount_complete`, `colab_drive_mount_cancel` |
| **VM 端 GCP/GCS 鉴权** | `colab_gcp_auth_start`, `colab_gcp_auth_complete` |
| **代码 / Notebook / 装包** | `colab_exec`, `colab_exec_file`, `colab_install` |
| **后台长任务** | `colab_job_start`, `colab_job_status`, `colab_job_logs`, `colab_job_cancel` |
| **远程文件传输** | `colab_ls`, `colab_upload`, `colab_download`, `colab_rm` |

## 快速上手

### 1. 安装（需要 Python `>= 3.12`）

```bash
uv sync --python 3.12
# 或全局安装
uv tool install .
```

### 2. 配置管理与客户端接入

```bash
# 初始化与修改配置文件（~/.config/colab-local-mcp/config.json）
colab-local-mcp config init
colab-local-mcp config show
colab-local-mcp config set max_output_chars 50000
colab-local-mcp config set drive_allowed_prefix /content/drive/MyDrive/my-project
colab-local-mcp config keys

# 打印各客户端 MCP 配置片段
colab-local-mcp mcp-config --client antigravity
colab-local-mcp mcp-config --client codex
colab-local-mcp mcp-config --client opencode
```

> 直接无参运行 `colab-local-mcp` 会立即启动 stdio MCP Server（完全兼容各类 MCP 客户端）。

## 搭配 `compute-sched`

如果你需要多 Agent 并发排队、GPU 自动回退（`L4 -> T4 -> G4 -> H100 -> A100`）、空闲自动关机与 Kaggle 统一调度，可搭配 [`compute-sched`](https://github.com/Zhenqiang-Weng/compute-sched) 使用。

## 本地开发与测试

```bash
uv sync --python 3.12
.venv/bin/pytest -v
```

## 开源协议

[MIT](LICENSE)
