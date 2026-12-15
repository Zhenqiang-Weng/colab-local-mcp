<!-- mcp-name: io.github.Zhenqiang-Weng/colab-local-mcp -->

# colab-local-mcp

[English](README.md) | [中文](README_zh.md)

[![CI](https://github.com/Zhenqiang-Weng/colab-local-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Zhenqiang-Weng/colab-local-mcp/actions/workflows/ci.yml) [![colab-local-mcp MCP server](https://glama.ai/mcp/servers/Zhenqiang-Weng/colab-local-mcp/badges/score.svg)](https://glama.ai/mcp/servers/Zhenqiang-Weng/colab-local-mcp)

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-zhenqiang-weng-colab-local-mcp-a5515a2d/badge.svg)](https://www.tensorblock.co/mcp/servers/github-zhenqiang-weng-colab-local-mcp-a5515a2d)

![colab-local-mcp](docs/social-preview.png)

**60 秒让任意 AI 编程 Agent 直连 Google Colab GPU/TPU（`T4`、`L4`、`G4`、`A100`、`H100`、`v5e1`、`v6e1`）、浏览器 Colab 界面、原生 Google Drive 挂载、VM 内 GCP 认证与后台长任务。**

内置 `28` 个 MCP 工具，基于官方 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) 与 [`mcp`](https://pypi.org/project/mcp/) Python SDK 构建（同时兼容 `mcp` 2.x `MCPServer` 与 1.x `FastMCP`）。开箱支持 **Antigravity**、**Codex CLI**、**Claude Code**、**Cursor** 和 **OpenCode**。

## 60 秒快速上手

环境要求：**Python `>= 3.12`**（macOS / Linux）与可访问 Google Colab 的 Google 账号。

### 1. 安装

```bash
uv tool install git+https://github.com/Zhenqiang-Weng/colab-local-mcp.git
```

### 2. 登录并自检

```bash
colab-local-mcp auth login
colab-local-mcp doctor
```

`doctor` 会自动检查 Python、MCP SDK、`google-colab-cli`、系统代理、OAuth/ADC 凭据以及实时 Colab API 连通性（可加 `--offline` 跳过联网检查）。

### 3. 一键注册到 MCP 客户端

自动创建 `0600` 备份、原子写入、绝不破坏其他服务器配置或 TOML 注释（可先加 `--dry-run` 预览）：

```bash
colab-local-mcp install-mcp --client antigravity   # ~/.gemini/config/mcp_config.json
colab-local-mcp install-mcp --client codex         # ~/.codex/config.toml（自动配置 tool_timeout_sec = 3600）
colab-local-mcp install-mcp --client claude        # ~/.claude.json
colab-local-mcp install-mcp --client cursor        # ~/.cursor/mcp.json
colab-local-mcp install-mcp --client opencode      # ~/.config/opencode/opencode.json
```

如需手动粘贴配置片段，可运行 `colab-local-mcp mcp-config --client <client>`；卸载注册可运行 `colab-local-mcp uninstall-mcp --client <client>`。

### 4. 在 Agent 中直接开用

> *「帮我查一下 Colab 算力余额，创建一个名为 `dev` 的 T4 会话，挂载 Google Drive，然后跑一下 `nvidia-smi`。」*

## 核心特性

- **本地 MCP <-> 浏览器 Google Colab 双向互通**
  - **MCP -> 浏览器**：调用 `colab_session_url(open_browser=True)` 直接在浏览器 Colab UI 打开同一个运行中的 VM，不重复消耗配额。
  - **浏览器 -> MCP**：调用 `colab_session_list` 发现浏览器里已启动的 Colab 运行时，并通过 `colab_session_attach` 接管。
- **原生 Google Drive 挂载（告别脆弱 PTY 抓取）**
  - 直接挂钩 `ColabRuntime.colab_request_hook` 拦截 Colab 原生 `dfs_ephemeral` 凭据传播握手：
    - 已授权账号**一步自动挂载**（`colab_drive_mount_start`）；
    - 首次挂载走**非阻塞两步授权**（返回授权链接 -> 浏览器点击允许 -> 调用 `colab_drive_mount_complete`）；
    - 支持 `drive_allowed_prefix` / `COLAB_MCP_DRIVE_ALLOWED_PREFIX` 目录边界护栏。
- **计费安全与可靠性保障**
  - **绝不静默丢失计费中的 VM**：若远端 `unassign()` 调用失败（网络或 5xx 异常），`colab_session_stop` 会保留本地会话记录并返回 `{"ok": false, "status": "stop_unconfirmed"}`，防止出现后台漏关机持续扣费。
  - **默认不设任务超时上限**：代码执行、Notebook 运行、装包、Drive/GCP 授权默认均为 `null`（不限时），仍支持在配置或单次调用中按需传入正数秒数。
  - **macOS 系统代理自动桥接**：内置 `pysocks` + `python-socks`，自动将 macOS 系统代理同步到 `HTTP_PROXY`/`HTTPS_PROXY`，确保 GUI 启动的 MCP 服务稳定连接 Colab HTTP 与 Jupyter `wss://`。
- **持久化 Jupyter 内核 + 后台长任务**
  - 支持同步执行代码/脚本/Notebook（`colab_exec`、`colab_exec_file`、`colab_install`），也支持完全脱离 MCP 请求生命周期的后台训练任务（`colab_job_start` / `status` / `logs` / `cancel`）。

## 工具清单（28 个工具）

| 分类 | 工具 |
| :--- | :--- |
| **认证与算力** | `colab_auth_status`, `colab_auth_login_start`, `colab_auth_login_complete`, `colab_usage` |
| **会话与浏览器互通** | `colab_session_list`, `colab_session_create`, `colab_session_attach`, `colab_session_status`, `colab_session_url`, `colab_session_restart_kernel`, `colab_session_stop` |
| **Google Drive 挂载** | `colab_drive_status`, `colab_drive_mount_start`, `colab_drive_mount_complete`, `colab_drive_mount_cancel` |
| **VM 内 GCP / GCS 认证** | `colab_gcp_auth_start`, `colab_gcp_auth_complete` |
| **代码 / Notebook / 装包** | `colab_exec`, `colab_exec_file`, `colab_install` |
| **后台长任务** | `colab_job_start`, `colab_job_status`, `colab_job_logs`, `colab_job_cancel` |
| **远程文件管理** | `colab_ls`, `colab_upload`, `colab_download`, `colab_rm` |

## 常用 CLI 命令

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

> `--config` 放在子命令前或后均有效；不带任何参数直接运行 `colab-local-mcp` 会立即以 stdio MCP 服务器模式启动。

## 配置说明

优先级（从高到低）：**环境变量（`COLAB_MCP_*`） > `~/.config/colab-local-mcp/config.json` > 内置默认值**。

| 配置项 | 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `auth_provider` | `COLAB_MCP_AUTH_PROVIDER` | `oauth2` | `oauth2`（系统钥匙串）或 `adc`（Application Default Credentials） |
| `oauth_config_path` | `COLAB_MCP_OAUTH_CONFIG_PATH` | `null` | 可选自定义 OAuth 客户端 JSON 路径 |
| `colab_host` | `COLAB_MCP_HOST` | `https://colab.research.google.com` | Google Colab 服务地址 |
| `drive_mount_path` | `COLAB_MCP_DRIVE_MOUNT_PATH` | `/content/drive` | VM 中默认 Google Drive 挂载点 |
| `drive_allowed_prefix` | `COLAB_MCP_DRIVE_ALLOWED_PREFIX` | `null` | 可选 Drive 路径访问边界护栏 |
| `plots_dir` | `COLAB_MCP_PLOTS_DIR` | `~/.config/colab-local-mcp/plots` | 本地保存 Matplotlib 图像的目录 |
| `max_output_chars` | `COLAB_MCP_MAX_OUTPUT` | `30000` | 单次工具返回的最大文本字符数 |
| `remote_jobs_root` | `COLAB_MCP_REMOTE_JOBS_ROOT` | `/content/.colab_mcp_jobs` | VM 上存放后台任务日志/元数据的目录 |
| `auto_detect_system_proxy` | `COLAB_MCP_AUTO_PROXY` | `true` | 是否自动同步 macOS 系统代理 |
| `http_proxy` / `https_proxy` | `HTTP_PROXY` / `HTTPS_PROXY` | `null` | 可选显式代理 URL |
| `default_exec_timeout_s` | `COLAB_MCP_EXEC_TIMEOUT_S` | `null` | 可选代码/文件/装包默认超时秒数（`null` = 不限时） |
| `drive_mount_timeout_s` | `COLAB_MCP_DRIVE_MOUNT_TIMEOUT_S` | `null` | 可选 Drive/GCP 授权等待超时秒数（`null` = 不限时） |
| `token_refresh_margin_minutes` | `COLAB_MCP_TOKEN_REFRESH_MARGIN_MIN` | `5.0` | 代理令牌剩余有效期小于该分钟数时自动刷新 |

完整配置示例见 [examples/config.example.json](examples/config.example.json)。

## 搭配 `compute-sched` 使用

当你希望交互式操控 Colab 内核、运行 Notebook、挂载 Drive 或与浏览器 Colab 双向互通时，直接使用 `colab-local-mcp` 即可。如果需要**多 Agent 并发排队、GPU 档位自动降级（`L4 -> T4 -> G4 -> H100 -> A100`）、空闲自动关机以及 Kaggle 2×T4 批量调度**，可搭配使用 [`compute-sched`](https://github.com/Zhenqiang-Weng/compute-sched)。

## 开发与测试

```bash
uv sync --python 3.12
uv run pytest -v                          # 离线单元测试 + MCP stdio 协议测试（CI 安全）
COLAB_MCP_LIVE_TESTS=1 uv run pytest -v   # 附加真实 Google Colab 只读联调测试
```

## 在 Glama 上浏览与测试

访问 [Glama MCP 服务器页面](https://glama.ai/mcp/servers/Zhenqiang-Weng/colab-local-mcp) 即可：

- 浏览全部工具定义并查看质量评分
- 使用 [MCP Inspector](https://glama.ai/mcp/inspector) 在线检查工具结构

## 许可证

MIT — 详见 [LICENSE](LICENSE)。
