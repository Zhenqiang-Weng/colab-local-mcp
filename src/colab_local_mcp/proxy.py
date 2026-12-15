"""System proxy propagation helpers for macOS/Linux HTTP and WebSocket clients.

`requests` respects `ALL_PROXY=socks5://...` (when `pysocks` is installed),
whereas `websocket-client` (used by `jupyter-kernel-client` to talk to Colab's
Jupyter kernel WebSocket) only consults `HTTPS_PROXY` / `HTTP_PROXY`.
Additionally, GUI-launched MCP servers on macOS often do not inherit shell
proxy variables even when a macOS system proxy is active.

`ensure_proxy_env()` bridges this gap safely without overriding explicit user
environment configuration.
"""

from __future__ import annotations

import logging
import os
import sys
import urllib.request
from typing import Dict

logger = logging.getLogger(__name__)


def detect_system_proxies() -> Dict[str, str]:
    """Return active system proxy settings without touching environment vars."""
    if sys.platform == "darwin":
        getter = getattr(urllib.request, "getproxies_macosx_sysconf", None)
        if callable(getter):
            try:
                return dict(getter() or {})
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("Failed reading macOS sysconf proxies: %s", exc)
    return {}


def ensure_proxy_env(
    *,
    http_proxy: str | None = None,
    https_proxy: str | None = None,
    auto_detect: bool = True,
) -> Dict[str, str]:
    """Ensure `HTTP_PROXY` / `HTTPS_PROXY` are populated from config or active system proxy.

    Never overrides explicit HTTP_PROXY / HTTPS_PROXY environment variables.
    Returns a dict of proxy variables that were added (empty if none changed).
    """
    added: Dict[str, str] = {}
    has_https = bool(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"))
    has_http = bool(os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy"))

    if not has_https and https_proxy:
        os.environ["HTTPS_PROXY"] = https_proxy
        added["HTTPS_PROXY"] = https_proxy
        has_https = True
    if not has_http and http_proxy:
        os.environ["HTTP_PROXY"] = http_proxy
        added["HTTP_PROXY"] = http_proxy
        has_http = True

    if has_https and has_http:
        return added

    if auto_detect:
        sys_proxies = detect_system_proxies()
        if not has_https and sys_proxies.get("https"):
            os.environ["HTTPS_PROXY"] = sys_proxies["https"]
            added["HTTPS_PROXY"] = sys_proxies["https"]
        if not has_http and sys_proxies.get("http"):
            os.environ["HTTP_PROXY"] = sys_proxies["http"]
            added["HTTP_PROXY"] = sys_proxies["http"]

    # If still unset and ALL_PROXY is a local HTTP/HTTPS proxy, mirror it.
    all_proxy = os.environ.get("ALL_PROXY") or os.environ.get("all_proxy") or ""
    if all_proxy and all_proxy.startswith(("http://", "https://")):
        if not (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")):
            os.environ["HTTPS_PROXY"] = all_proxy
            added["HTTPS_PROXY"] = all_proxy
        if not (os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")):
            os.environ["HTTP_PROXY"] = all_proxy
            added["HTTP_PROXY"] = all_proxy

    if added:
        logger.info("Configured proxy environment from settings: %s", added)
    return added
