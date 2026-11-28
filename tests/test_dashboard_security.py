"""Security tests for the FastAPI dashboard (auth, CSRF, Telegram Mini App)."""

import hashlib
import hmac
import json
import time
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from dashboard import security
from dashboard.app import app

XRW = {"X-Requested-With": "XMLHttpRequest"}


@pytest.fixture
def client():
    security.reset_auth()
    with TestClient(app, base_url="http://127.0.0.1:8080") as c:
        yield c
    security.reset_auth()


def _login(c, password="test-password-for-suite"):
    return c.post("/api/login", json={"username": "admin", "password": password}, headers=XRW)


def test_api_requires_authentication(client):
    assert client.get("/api/stats").status_code == 401
    assert client.get("/api/health").status_code == 401


def test_dashboard_page_redirects_to_login(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert client.get("/login").status_code == 200


def test_mutations_without_csrf_header_are_refused(client):
    assert client.post("/api/close-all").status_code == 403
    assert client.post("/api/login", json={"username": "admin", "password": "x"}).status_code == 403


def test_cross_origin_post_is_refused_even_with_header(client):
    _login(client)
    r = client.post("/api/close-all", headers={**XRW, "Origin": "https://evil.example"})
    assert r.status_code == 403


def test_wrong_password_and_rate_limit(client):
    for _ in range(5):
        assert _login(client, "nope").status_code == 401
    assert _login(client, "nope").status_code == 429
    # even the right password is throttled during the window
    assert _login(client).status_code == 429


def test_successful_login_grants_access_and_logout_revokes(client):
    r = _login(client)
    assert r.status_code == 200
    cookie = r.headers.get("set-cookie", "")
    assert "httponly" in cookie.lower() and "samesite=strict" in cookie.lower()
    assert client.get("/api/stats").status_code == 200
    health = client.get("/api/health").json()
    assert "kill_switch" in health and "bot_alive" in health
    client.post("/api/logout", headers=XRW)
    assert client.get("/api/stats").status_code == 401


def test_security_headers(client):
    r = client.get("/login")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"


def test_forged_session_cookie_rejected(client):
    client.cookies.set(security.SESSION_COOKIE, "admin|9999999999|abcd|deadbeef")
    assert client.get("/api/stats").status_code == 401


def test_order_volume_bounds_validated(client):
    _login(client)
    r = client.post("/api/order", json={"action": "BUY", "volume": -1}, headers=XRW)
    assert r.status_code == 422


def test_websocket_rejected_without_session(client):
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws") as ws:
            ws.receive_text()


# ── Telegram Mini App initData ───────────────────────────────────────────

def _signed_init_data(bot_token: str, user_id: int, auth_date: int | None = None) -> str:
    fields = {
        "auth_date": str(auth_date or int(time.time())),
        "query_id": "AAHdF6IQAAAAAN0XohDhrOrc",
        "user": json.dumps({"id": user_id, "first_name": "Op"}, separators=(",", ":")),
    }
    check = "\n".join(f"{k}={fields[k]}" for k in sorted(fields))
    secret = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    fields["hash"] = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    return urlencode(fields)


def _auth_with_bot(token="123:ABC", ids="42"):
    a = security.DashboardAuth()
    a._bot_token = token
    a._telegram_ids = {ids}
    return a


def test_telegram_init_data_valid():
    a = _auth_with_bot()
    assert a.verify_telegram_init_data(_signed_init_data("123:ABC", 42))


def test_telegram_init_data_wrong_user_or_token_or_stale():
    a = _auth_with_bot()
    assert not a.verify_telegram_init_data(_signed_init_data("123:ABC", 999))       # not whitelisted
    assert not a.verify_telegram_init_data(_signed_init_data("999:XYZ", 42))        # signed by other bot
    old = int(time.time()) - 3 * 24 * 3600
    assert not a.verify_telegram_init_data(_signed_init_data("123:ABC", 42, old))   # replayed / stale
    assert not a.verify_telegram_init_data("garbage")
    assert not a.verify_telegram_init_data("")


def test_session_token_tamper_and_expiry():
    a = security.DashboardAuth()
    tok = a.issue_session("admin")
    assert a.verify_session(tok)
    user, exp, nonce, sig = tok.split("|")
    assert not a.verify_session(f"root|{exp}|{nonce}|{sig}")
    expired_payload = f"admin|{int(time.time()) - 1}|{nonce}"
    assert not a.verify_session(f"{expired_payload}|{a._sign(expired_payload)}")


def test_generated_password_when_unset(monkeypatch, capsys):
    from config import settings as s
    monkeypatch.setattr(s.get_settings().dashboard, "password", "")
    a = security.DashboardAuth()
    assert a.generated_password
    assert "one-time password" in capsys.readouterr().out
    assert not a.check_credentials("admin", "")
