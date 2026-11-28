"""
Dashboard Security — authentication, CSRF protection and Telegram Mini App
verification for the FastAPI dashboard.

Model
-----
* Browser dashboard: username/password login → HMAC-signed session cookie
  (HttpOnly, SameSite=Strict). Cookies are never sent on cross-site requests,
  so a malicious web page cannot drive the API (CSRF).
* Every state-changing request additionally needs the ``X-Requested-With``
  header (forces a CORS pre-flight for cross-origin callers, which is refused)
  and a same-origin ``Origin``/``Referer`` when present.
* Telegram Mini App: requests carry ``X-Telegram-Init-Data``; its HMAC is
  verified with the bot token per Telegram's spec and the user must be in the
  authorized chat/user whitelist.
* If DASHBOARD_PASSWORD is empty, a random one-time password is generated at
  start-up and printed to the console — the API is never left open.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from collections import defaultdict, deque
from typing import Optional
from urllib.parse import parse_qsl, urlparse

from loguru import logger

from config.settings import get_settings

SESSION_COOKIE = "xau_session"
SESSION_TTL_SECONDS = 12 * 3600
TELEGRAM_INIT_MAX_AGE = 24 * 3600

_LOGIN_WINDOW_SECONDS = 300
_LOGIN_MAX_ATTEMPTS = 5


class DashboardAuth:
    def __init__(self):
        settings = get_settings()
        self.username = settings.dashboard.username or "admin"
        password = settings.dashboard.password or ""
        self.generated_password = False
        if not password:
            password = secrets.token_urlsafe(12)
            self.generated_password = True
            msg = (
                "\n" + "=" * 70 + "\n"
                "🔐 DASHBOARD_PASSWORD is not set — generated a one-time password:\n"
                f"     username: {self.username}\n"
                f"     password: {password}\n"
                "   Set DASHBOARD_PASSWORD in config/.env to choose your own.\n"
                + "=" * 70
            )
            print(msg, flush=True)
        self._password = password

        secret = settings.dashboard.secret_key or ""
        if not secret or secret == "change-me-in-production":
            # Per-process secret: sessions simply expire when the dashboard restarts.
            secret = secrets.token_hex(32)
        self._secret = secret.encode("utf-8")

        self._bot_token = settings.telegram.bot_token or ""
        raw_ids = str(settings.telegram.chat_id or "")
        self._telegram_ids = {c.strip() for c in raw_ids.split(",") if c.strip() and c.strip() != "0"}

        self._login_attempts: dict[str, deque] = defaultdict(deque)

    # ── Credentials ──────────────────────────────────────────────────────

    def check_credentials(self, username: str, password: str) -> bool:
        user_ok = hmac.compare_digest(str(username or "").encode(), self.username.encode())
        pass_ok = hmac.compare_digest(str(password or "").encode(), self._password.encode())
        return user_ok and pass_ok

    def login_rate_limited(self, client_ip: str) -> bool:
        now = time.time()
        q = self._login_attempts[client_ip]
        while q and now - q[0] > _LOGIN_WINDOW_SECONDS:
            q.popleft()
        return len(q) >= _LOGIN_MAX_ATTEMPTS

    def record_failed_login(self, client_ip: str):
        self._login_attempts[client_ip].append(time.time())
        logger.warning(f"⛔ Failed dashboard login from {client_ip}")

    def clear_failed_logins(self, client_ip: str):
        self._login_attempts.pop(client_ip, None)

    # ── Session tokens ───────────────────────────────────────────────────

    def _sign(self, payload: str) -> str:
        return hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    def issue_session(self, username: str) -> str:
        expires = int(time.time()) + SESSION_TTL_SECONDS
        nonce = secrets.token_hex(8)
        payload = f"{username}|{expires}|{nonce}"
        return f"{payload}|{self._sign(payload)}"

    def verify_session(self, token: Optional[str]) -> bool:
        if not token or token.count("|") != 3:
            return False
        payload, sig = token.rsplit("|", 1)
        if not hmac.compare_digest(sig, self._sign(payload)):
            return False
        try:
            _, expires, _ = payload.split("|")
            return int(expires) > time.time()
        except ValueError:
            return False

    # ── Telegram Mini App ────────────────────────────────────────────────

    def verify_telegram_init_data(self, init_data: Optional[str]) -> bool:
        """Validate Telegram WebApp initData (https://core.telegram.org/bots/webapps)."""
        if not init_data or not self._bot_token or not self._telegram_ids:
            return False
        try:
            pairs = dict(parse_qsl(init_data, keep_blank_values=True, strict_parsing=True))
        except ValueError:
            return False
        received_hash = pairs.pop("hash", "")
        if not received_hash:
            return False
        check_string = "\n".join(f"{k}={pairs[k]}" for k in sorted(pairs))
        secret_key = hmac.new(b"WebAppData", self._bot_token.encode("utf-8"), hashlib.sha256).digest()
        expected = hmac.new(secret_key, check_string.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, received_hash):
            return False
        try:
            if time.time() - int(pairs.get("auth_date", "0")) > TELEGRAM_INIT_MAX_AGE:
                return False
            user = json.loads(pairs.get("user", "{}"))
            return str(user.get("id", "")) in self._telegram_ids
        except (ValueError, TypeError):
            return False


def same_origin(origin_or_referer: Optional[str], host_header: Optional[str]) -> bool:
    """True if the Origin/Referer header points at the same host:port as the request."""
    if not origin_or_referer:
        return True  # header absent (same-origin fetches may omit it); cookie + custom header still required
    try:
        parsed = urlparse(origin_or_referer)
    except ValueError:
        return False
    return bool(host_header) and parsed.netloc.lower() == str(host_header).lower()


_auth: Optional[DashboardAuth] = None


def get_auth() -> DashboardAuth:
    global _auth
    if _auth is None:
        _auth = DashboardAuth()
    return _auth


def reset_auth():
    """Testing helper — rebuild auth from current settings."""
    global _auth
    _auth = None
