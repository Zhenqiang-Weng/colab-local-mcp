"""Unit tests for ColabManager sessions, execution, jobs, and file operations."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import nbformat
import pytest

from colab_cli.client import (
    Accelerator,
    AssignmentVariant,
    ListedAssignment,
    RuntimeProxyInfo,
    Shape,
)
from colab_cli.state import StateStore

from colab_local_mcp.manager import (
    ColabManager,
    build_colab_browser_url,
    normalize_remote_path,
    to_contents_api_path,
)


@dataclass
class FakeAssignResponse:
    endpoint: str
    runtime_proxy_info: RuntimeProxyInfo


class FakeColabClient:
    def __init__(self) -> None:
        self.assignments: List[ListedAssignment] = []
        self.unassigned: List[str] = []

    def list_assignments(self) -> List[ListedAssignment]:
        return list(self.assignments)

    def assign(self, notebook_hash, variant=None, accelerator=None, shape=None):
        ep = f"m-s-{len(self.assignments) + 1}"
        proxy = RuntimeProxyInfo(
            token="tok-new",
            tokenExpiresInSeconds=3600,
            url=f"https://{ep}.colab.runtime",
        )
        listed = ListedAssignment(
            accelerator=accelerator or Accelerator.NONE,
            endpoint=ep,
            variant=AssignmentVariant.GPU if str(variant) == "Variant.GPU" else AssignmentVariant.DEFAULT,
            machineShape=shape or Shape.STANDARD,
            runtimeProxyInfo=proxy,
        )
        self.assignments.append(listed)
        return FakeAssignResponse(endpoint=ep, runtime_proxy_info=proxy)

    def unassign(self, endpoint: str) -> None:
        self.unassigned.append(endpoint)
        self.assignments = [a for a in self.assignments if a.endpoint != endpoint]

    def get_consumption_user_info(self) -> Dict[str, Any]:
        return {"paid_compute_units_balance": 123.45, "consumption_rate_hourly": 0.5}


class FakeRuntime:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.stopped = False
        self.shutdown_called = False

    def execute_code(self, code: str, allow_stdin: bool = False, timeout=None):
        return self._handler(code)

    def stop(self, shutdown_kernel: bool = False) -> None:
        self.stopped = True
        self.shutdown_called = shutdown_kernel


class FakeContentsClient:
    def __init__(self) -> None:
        self.files: Dict[str, bytes] = {}
        self.deleted: List[str] = []

    def list_dir(self, path: str) -> Dict[str, Any]:
        return {
            "type": "directory",
            "content": [
                {"name": "data.txt", "type": "file", "size": 12, "path": f"{path}/data.txt"}
            ],
        }

    def upload(self, local_path: str, remote_path: str) -> Dict[str, Any]:
        self.files[remote_path] = Path(local_path).read_bytes()
        return {"path": remote_path}

    def download(self, remote_path: str, local_path: str) -> None:
        Path(local_path).write_bytes(self.files[remote_path])

    def rm(self, remote_path: str) -> None:
        self.deleted.append(remote_path)


def test_url_and_path_helpers():
    url = build_colab_browser_url("m-s-xyz")
    assert "?dbu=%2Ftun%2Fm%2Fm-s-xyz" in url
    assert "#datalabBackendUrl=https://colab.research.google.com/tun/m/m-s-xyz" in url
    assert normalize_remote_path("/content/drive/../drive/MyDrive/") == "/content/drive/MyDrive"
    assert to_contents_api_path("/content/drive/MyDrive/foo.txt") == "content/drive/MyDrive/foo.txt"


def test_session_lifecycle_and_attach_web_runtime(tmp_path):
    store = StateStore(str(tmp_path / "sessions.json"))
    client = FakeColabClient()

    # Pre-seed an existing "browser Colab" assignment
    web_proxy = RuntimeProxyInfo(
        token="web-tok",
        tokenExpiresInSeconds=3600,
        url="https://web.colab.runtime",
    )
    client.assignments.append(
        ListedAssignment(
            accelerator=Accelerator.T4,
            endpoint="m-s-web",
            variant=AssignmentVariant.GPU,
            machineShape=Shape.HIGH_RAM,
            runtimeProxyInfo=web_proxy,
        )
    )

    mgr = ColabManager(
        state_store=store,
        client_factory=lambda: client,
        runtime_factory=lambda _s: FakeRuntime(lambda _c: []),
        plots_dir=str(tmp_path / "plots"),
    )

    listed = mgr.list_sessions()
    assert listed["sessions"] == []
    assert len(listed["unattached_remote_assignments"]) == 1
    assert listed["unattached_remote_assignments"][0]["endpoint"] == "m-s-web"

    attached = mgr.attach_session("m-s-web", name="browser-t4")
    assert attached["status"] == "attached"
    assert attached["hardware"] == "T4"

    # Ensure reuses existing live session
    reused = mgr.ensure_session("browser-t4", gpu="T4")
    assert reused["status"] == "reused"
    assert reused["endpoint"] == "m-s-web"

    # Create second session
    created = mgr.create_session("worker", gpu="L4", high_mem=True)
    assert created["status"] == "ready"
    assert created["hardware"] == "L4"
    assert any("--high-mem ignored" in n for n in created["notes"])

    url_res = mgr.session_url("worker", open_browser=False)
    assert "#datalabBackendUrl=" in url_res["browser_url"]

    stop_res = mgr.stop_session("worker")
    assert stop_res["status"] == "stopped"
    assert created["endpoint"] in client.unassigned


def test_exec_code_and_notebook_and_image_saving(tmp_path):
    store = StateStore(str(tmp_path / "sessions.json"))
    client = FakeColabClient()

    png_bytes = b"\x89PNG\r\n\x1a\nfakepng"
    png_b64 = base64.b64encode(png_bytes).decode("ascii")

    executed_codes: List[str] = []

    def handler(code: str):
        executed_codes.append(code)
        return [
            {"output_type": "stream", "name": "stdout", "text": "\x1b[32mhello\x1b[0m\n"},
            {"output_type": "display_data", "data": {"text/plain": "<Figure>", "image/png": png_b64}},
        ]

    mgr = ColabManager(
        state_store=store,
        client_factory=lambda: client,
        runtime_factory=lambda _s: FakeRuntime(handler),
        plots_dir=str(tmp_path / "plots"),
    )
    mgr.create_session("dev")

    res = mgr.exec_code("print('hi')", session="dev", env={"FOO": "bar"})
    assert res["ok"] is True
    assert res["stdout"] == "hello\n"
    assert len(res["saved_images"]) == 1
    assert Path(res["saved_images"][0]).read_bytes() == png_bytes
    assert "os.environ['FOO'] = 'bar'" in executed_codes[-1]

    # Notebook execution with output writeback
    nb_path = tmp_path / "demo.ipynb"
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("x = 1\nprint(x)")])
    nbformat.write(nb, str(nb_path))

    nb_res = mgr.exec_file(str(nb_path), session="dev", save_notebook_outputs=True)
    assert nb_res["ok"] is True
    assert nb_res["executed_cells"] == 1
    reloaded = nbformat.read(str(nb_path), as_version=4)
    assert len(reloaded.cells[0].outputs) == 2


def test_file_ops_directory_upload_and_safety_guards(tmp_path, monkeypatch):
    store = StateStore(str(tmp_path / "sessions.json"))
    client = FakeColabClient()
    contents = FakeContentsClient()
    exec_calls: List[str] = []

    def handler(code: str):
        exec_calls.append(code)
        return [{"output_type": "stream", "name": "stdout", "text": "UNPACK_OK\n"}]

    mgr = ColabManager(
        state_store=store,
        client_factory=lambda: client,
        runtime_factory=lambda _s: FakeRuntime(handler),
        contents_factory=lambda _s: contents,
        plots_dir=str(tmp_path / "plots"),
    )
    mgr.create_session("fs")

    # Single file upload + download
    local_file = tmp_path / "sample.txt"
    local_file.write_text("hello colab", encoding="utf-8")
    up = mgr.upload_file(str(local_file), "/content/sub/sample.txt", session="fs")
    assert up["status"] == "uploaded"
    assert contents.files["content/sub/sample.txt"] == b"hello colab"

    dl_dest = tmp_path / "out" / "sample.txt"
    dl = mgr.download_file("/content/sub/sample.txt", str(dl_dest), session="fs")
    assert dl["status"] == "downloaded"
    assert dl_dest.read_text(encoding="utf-8") == "hello colab"

    # Directory upload skips .git and .env secrets
    proj = tmp_path / "proj"
    (proj / ".git").mkdir(parents=True)
    (proj / ".git" / "config").write_text("secret")
    (proj / ".env").write_text("API_KEY=123")
    (proj / "main.py").write_text("print(1)")

    dir_up = mgr.upload_file(str(proj), "/content/proj", session="fs")
    assert dir_up["status"] == "uploaded_directory"
    assert dir_up["files_uploaded"] == 1
    assert dir_up["files_skipped"] == 1

    # Protected rm paths are refused
    with pytest.raises(PermissionError):
        mgr.remove_path("/content/drive/MyDrive", session="fs")

    # Optional Drive prefix guardrail
    monkeypatch.setenv("COLAB_MCP_DRIVE_ALLOWED_PREFIX", "/content/drive/MyDrive/my-project")
    with pytest.raises(PermissionError):
        mgr.list_files("/content/drive/MyDrive/Private", session="fs")
    ok_ls = mgr.list_files("/content/drive/MyDrive/my-project/data", session="fs")
    assert ok_ls["type"] == "directory"


def test_background_job_runner_executes_locally_in_sandbox(tmp_path, monkeypatch):
    """Execute the generated background job runner scripts for real in a temp dir."""
    import io as _io
    import contextlib as _ctx
    import time as _time
    import colab_local_mcp.manager as mgr_mod

    monkeypatch.setattr(mgr_mod, "REMOTE_JOBS_ROOT", str(tmp_path / "jobs"))
    store = StateStore(str(tmp_path / "sessions.json"))
    client = FakeColabClient()

    def local_exec(code: str):
        buf = _io.StringIO()
        ns: Dict[str, Any] = {}
        with _ctx.redirect_stdout(buf):
            exec(compile(code, "<remote>", "exec"), ns, ns)
        return [{"output_type": "stream", "name": "stdout", "text": buf.getvalue()}]

    mgr = ColabManager(
        state_store=store,
        client_factory=lambda: client,
        runtime_factory=lambda _s: FakeRuntime(local_exec),
        plots_dir=str(tmp_path / "plots"),
    )
    mgr.create_session("jobsess")

    started = mgr.job_start(
        "echo hello_job_1 && echo hello_job_2",
        session="jobsess",
        job_name="quick-echo",
        workdir=str(tmp_path),
    )
    assert started["job_id"] == "quick-echo"

    # Wait briefly for short echo command to finish
    for _ in range(30):
        st = mgr.job_status("quick-echo", session="jobsess")
        if st["job"]["status"] in ("succeeded", "failed"):
            break
        _time.sleep(0.1)

    assert st["job"]["status"] == "succeeded"
    assert st["job"]["exit_code"] == 0

    logs = mgr.job_logs("quick-echo", session="jobsess", tail_lines=10)
    assert logs["exists"] is True
    assert "hello_job_1" in logs["text"]
    assert "hello_job_2" in logs["text"]

    # Also test cancelling a sleeping job
    sleeper = mgr.job_start("sleep 30", session="jobsess", job_name="sleeper", workdir=str(tmp_path))
    assert sleeper["job_id"] == "sleeper"
    cancelled = mgr.job_cancel("sleeper", session="jobsess")
    assert cancelled["status"] == "cancelled"


def test_stop_session_preserves_state_when_unassign_fails(tmp_path):
    store = StateStore(str(tmp_path / "sessions.json"))
    client = FakeColabClient()

    def failing_unassign(_endpoint: str) -> None:
        raise RuntimeError("HTTP 503 temporary backend failure")

    client.unassign = failing_unassign  # type: ignore[method-assign]

    mgr = ColabManager(
        state_store=store,
        client_factory=lambda: client,
        runtime_factory=lambda _s: FakeRuntime(lambda _c: []),
        plots_dir=str(tmp_path / "plots"),
    )
    mgr.create_session("billable")
    assert store.get("billable") is not None

    res = mgr.stop_session("billable")
    assert res["ok"] is False
    assert res["status"] == "stop_unconfirmed"
    # Local state must NOT be deleted when remote termination failed
    assert store.get("billable") is not None

    # A 404 / not-found response confirms the remote VM is already gone and prunes local state
    def gone_unassign(_endpoint: str) -> None:
        raise RuntimeError("HTTP 404 assignment not found")

    client.unassign = gone_unassign  # type: ignore[method-assign]
    res2 = mgr.stop_session("billable")
    assert res2["ok"] is True
    assert res2["status"] == "stopped"
    assert store.get("billable") is None


def test_duplicate_session_error_and_config_defaults(tmp_path):
    from colab_local_mcp.config import ColabMcpConfig

    store = StateStore(str(tmp_path / "sessions.json"))
    client = FakeColabClient()
    observed_timeouts: List[Any] = []

    class CapturingRuntime(FakeRuntime):
        def execute_code(self, code: str, allow_stdin: bool = False, timeout=None):
            observed_timeouts.append(timeout)
            return self._handler(code)

    cfg = ColabMcpConfig(
        drive_mount_path="/content/custom-drive",
        default_exec_timeout_s=None,
        auto_detect_system_proxy=False,
    )
    mgr = ColabManager(
        config=cfg,
        state_store=store,
        client_factory=lambda: client,
        runtime_factory=lambda _s: CapturingRuntime(lambda _c: []),
        plots_dir=str(tmp_path / "plots"),
    )
    mgr.create_session("dup")
    with pytest.raises(ValueError) as exc_info:
        mgr.create_session("dup")
    assert "reuse_if_exists=True" in str(exc_info.value)
    assert "colab_session_ensure" not in str(exc_info.value)

    # Default exec timeout is None (unlimited)
    mgr.exec_code("print(1)", session="dup")
    assert observed_timeouts[-1] is None

    # Explicit numeric timeout is forwarded
    mgr.exec_code("print(2)", session="dup", timeout_seconds=42.0)
    assert observed_timeouts[-1] == 42.0


