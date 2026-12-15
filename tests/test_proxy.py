"""Tests for macOS/Linux system proxy environment propagation."""

from __future__ import annotations

import os

from colab_local_mcp import proxy


def test_ensure_proxy_env_populates_from_system(monkeypatch):
    for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(
        proxy,
        "detect_system_proxies",
        lambda: {"http": "http://127.0.0.1:10808", "https": "http://127.0.0.1:10808"},
    )

    added = proxy.ensure_proxy_env()
    assert added == {
        "HTTPS_PROXY": "http://127.0.0.1:10808",
        "HTTP_PROXY": "http://127.0.0.1:10808",
    }
    assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:10808"
    assert os.environ["HTTP_PROXY"] == "http://127.0.0.1:10808"


def test_ensure_proxy_env_respects_explicit_env(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://10.0.0.1:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://10.0.0.1:8080")
    monkeypatch.setattr(
        proxy,
        "detect_system_proxies",
        lambda: {"http": "http://127.0.0.1:10808", "https": "http://127.0.0.1:10808"},
    )

    added = proxy.ensure_proxy_env()
    assert added == {}
    assert os.environ["HTTPS_PROXY"] == "http://10.0.0.1:8080"


def test_ensure_proxy_env_mirrors_http_all_proxy(monkeypatch):
    for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setattr(proxy, "detect_system_proxies", lambda: {})

    added = proxy.ensure_proxy_env()
    assert added == {
        "HTTPS_PROXY": "http://127.0.0.1:7890",
        "HTTP_PROXY": "http://127.0.0.1:7890",
    }
