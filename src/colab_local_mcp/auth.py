"""Non-blocking Google Colab OAuth2 / ADC credential management.

Crucial invariant: an MCP server communicates over stdio JSON-RPC, so it must
NEVER fall into `colab_cli.auth._run_remote_flow()` (which blocks on `input()`).
Instead, this module loads and refreshes cached tokens cleanly, surfaces
structured `AuthRequiredError` when login is needed, and supports an explicit
two-step browser login flow (`start_login` / `complete_login`).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import webbrowser
from dataclasses import dataclass
from importlib import resources
from typing import Any, Dict, Optional

import google.auth
import requests
from google.auth.transport import requests as auth_requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from colab_cli.auth import (
    AuthProvider,
    LEGACY_TOKEN_PATH,
    PUBLIC_SCOPES,
    REMOTE_REDIRECT_URI,
    _get_token_from_keyring,
    _remove_legacy_token,
    _save_token_to_keyring,
)
from colab_local_mcp.config import ColabMcpConfig, load_config

logger = logging.getLogger(__name__)

LOGIN_TTL_SECONDS: Optional[float] = None


class AuthRequiredError(RuntimeError):
    """Raised when no valid cached Colab credentials exist."""


def load_client_oauth_config(
    config_path: Optional[str] = None,
    *,
    config: Optional[ColabMcpConfig] = None,
) -> Dict[str, Any]:
    """Load user OAuth config if present, falling back to google-colab-cli's bundled config."""
    configured = config_path or (config.oauth_config_path if config is not None else load_config().oauth_config_path)
    path = os.path.expanduser(configured or "~/.colab-cli-oauth-config.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    config_resource = resources.files("colab_cli").joinpath("oauth_config.json")
    if config_resource.is_file():
        return json.loads(config_resource.read_text(encoding="utf-8"))

    raise FileNotFoundError(
        f"OAuth client config not found at {path} and bundled config unavailable."
    )


def get_auth_provider(config: Optional[ColabMcpConfig] = None) -> AuthProvider:
    raw = config.auth_provider if config is not None else load_config().auth_provider
    if raw == "adc":
        return AuthProvider.ADC
    return AuthProvider.OAUTH2


def load_raw_credentials_non_interactive(
    provider: Optional[AuthProvider] = None,
    *,
    config: Optional[ColabMcpConfig] = None,
) -> Credentials:
    """Load and refresh Google credentials without ever prompting stdin."""
    active_provider = provider or get_auth_provider(config=config)

    if active_provider == AuthProvider.ADC:
        try:
            creds, _ = google.auth.default(scopes=PUBLIC_SCOPES)
            if not creds.valid:
                creds.refresh(Request())
            return creds
        except Exception as exc:
            raise AuthRequiredError(
                f"ADC credentials unavailable or invalid: {exc}. "
                "Run `gcloud auth application-default login "
                "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
                "https://www.googleapis.com/auth/userinfo.email,"
                "https://www.googleapis.com/auth/colaboratory` "
                "or switch to oauth2."
            ) from exc

    creds: Optional[Credentials] = None
    needs_save = False

    try:
        token_json = _get_token_from_keyring()
        if token_json:
            creds = Credentials.from_authorized_user_info(
                json.loads(token_json), PUBLIC_SCOPES
            )
    except Exception as exc:
        logger.warning("Failed reading OAuth token from keyring: %s", exc)

    if creds is None and os.path.exists(LEGACY_TOKEN_PATH):
        try:
            creds = Credentials.from_authorized_user_file(
                LEGACY_TOKEN_PATH, PUBLIC_SCOPES
            )
            needs_save = True
        except Exception as exc:
            logger.warning("Failed reading legacy token %s: %s", LEGACY_TOKEN_PATH, exc)

    if creds is None:
        raise AuthRequiredError(
            "No cached Google Colab OAuth token found. "
            "Call `colab_auth_login_start` to sign in via browser, or run "
            "`colab sessions` once in your terminal."
        )

    if not creds.valid:
        if creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                needs_save = True
            except Exception as exc:
                raise AuthRequiredError(
                    f"Cached Colab OAuth token could not be refreshed ({exc}). "
                    "Call `colab_auth_login_start` to re-authenticate."
                ) from exc
        else:
            raise AuthRequiredError(
                "Cached Colab OAuth token is invalid and has no refresh token. "
                "Call `colab_auth_login_start` to re-authenticate."
            )

    if needs_save:
        try:
            _save_token_to_keyring(creds.to_json())
            _remove_legacy_token()
        except Exception as exc:
            logger.warning("Failed saving refreshed OAuth token to keyring: %s", exc)

    return creds


def get_authorized_session(
    provider: Optional[AuthProvider] = None,
    *,
    config: Optional[ColabMcpConfig] = None,
) -> auth_requests.AuthorizedSession:
    """Return a google-auth AuthorizedSession ready for Colab API requests."""
    creds = load_raw_credentials_non_interactive(provider=provider, config=config)
    return auth_requests.AuthorizedSession(creds)


def inspect_auth_status(
    provider: Optional[AuthProvider] = None,
    *,
    config: Optional[ColabMcpConfig] = None,
) -> Dict[str, Any]:
    """Inspect current Colab authentication status and query Google tokeninfo."""
    active_provider = provider or get_auth_provider(config=config)
    try:
        creds = load_raw_credentials_non_interactive(provider=active_provider, config=config)
    except AuthRequiredError as exc:
        return {
            "authenticated": False,
            "provider": active_provider.value,
            "error": str(exc),
        }

    info: Dict[str, Any] = {
        "authenticated": True,
        "provider": active_provider.value,
        "expiry_utc": creds.expiry.isoformat() if getattr(creds, "expiry", None) else None,
        "scopes": list(creds.scopes) if getattr(creds, "scopes", None) else [],
    }

    try:
        resp = requests.get(
            "https://oauth2.googleapis.com/tokeninfo",
            params={"access_token": creds.token},
            timeout=15,
        )
        if resp.status_code == 200:
            payload = resp.json()
            info["email"] = payload.get("email")
            info["expires_in_seconds"] = int(payload["expires_in"]) if "expires_in" in payload else None
            if payload.get("scope"):
                info["scopes"] = payload["scope"].split()
        else:
            info["tokeninfo_warning"] = f"HTTP {resp.status_code}: {resp.text[:200]}"
    except Exception as exc:
        info["tokeninfo_warning"] = str(exc)

    return info


@dataclass
class _PendingLogin:
    flow: InstalledAppFlow
    auth_url: str
    created_at: float


class OAuthLoginManager:
    """Manages non-blocking two-step OAuth2 sign-in for Colab CLI credentials."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        *,
        config: Optional[ColabMcpConfig] = None,
        login_ttl_seconds: Optional[float] = LOGIN_TTL_SECONDS,
    ) -> None:
        self._config_path = config_path
        self._config = config
        self._login_ttl_seconds = login_ttl_seconds
        self._lock = threading.Lock()
        self._pending: Optional[_PendingLogin] = None

    def start_login(self, open_browser: bool = True) -> Dict[str, Any]:
        client_config = load_client_oauth_config(self._config_path, config=self._config)
        flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
        flow.redirect_uri = REMOTE_REDIRECT_URI
        auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")

        with self._lock:
            self._pending = _PendingLogin(
                flow=flow,
                auth_url=auth_url,
                created_at=time.monotonic(),
            )

        browser_opened = False
        if open_browser:
            try:
                browser_opened = bool(webbrowser.open(auth_url))
            except Exception:
                browser_opened = False

        return {
            "status": "authorization_required",
            "auth_url": auth_url,
            "browser_opened": browser_opened,
            "next_step": (
                "Sign in with your Google account in the browser, copy the "
                "authorization code displayed on the page, and call "
                "`colab_auth_login_complete(authorization_code=...)`."
            ),
        }

    def complete_login(self, authorization_code: str) -> Dict[str, Any]:
        code = authorization_code.strip()
        if not code:
            raise ValueError("authorization_code must not be empty.")

        with self._lock:
            pending = self._pending
            if pending is None:
                raise RuntimeError(
                    "No pending login flow. Call `colab_auth_login_start` first."
                )
            if (
                self._login_ttl_seconds is not None
                and time.monotonic() - pending.created_at > self._login_ttl_seconds
            ):
                self._pending = None
                raise TimeoutError(
                    f"Pending login flow expired (>{int(self._login_ttl_seconds)}s). "
                    "Call `colab_auth_login_start` again."
                )
            self._pending = None

        pending.flow.fetch_token(code=code)
        creds = pending.flow.credentials
        _save_token_to_keyring(creds.to_json())
        _remove_legacy_token()

        status = inspect_auth_status(provider=AuthProvider.OAUTH2, config=self._config)
        status["status"] = "authenticated"
        return status
