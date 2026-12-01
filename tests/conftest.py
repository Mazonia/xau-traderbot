"""
Pytest configuration — fully isolates the test run from the live bot.

Before ANY project module is imported we:
* point DATABASE_URL at a throw-away SQLite file (tests used to write into the
  live data/trading_bot.db while the bot was running),
* copy trading_params.yaml into a temp dir (mode-switch tests used to rewrite
  the live config file),
* blank every credential (Telegram, MT5, Gemini, news APIs, federated hub) so
  no test can message the real chat, hit paid APIs or touch the real account.
"""

import os
import shutil
import tempfile
from pathlib import Path

import pytest

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="xau_tests_"))
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

os.environ.update({
    "DATABASE_URL": f"sqlite:///{(_TEST_ROOT / 'test_trading_bot.db').as_posix()}",
    "FEDERATED_POOL_FILE": str(_TEST_ROOT / "federated_sync_pool.json"),
    "LEARNER_STATE_FILE": str(_TEST_ROOT / "learner_state.json"),
    "FEDERATED_SYNC_URL": "",
    "FEDERATED_SYNC_KEY": "",
    "TELEGRAM_BOT_TOKEN": "",
    "TELEGRAM_CHAT_ID": "",
    "TELEGRAM_WEBAPP_URL": "",
    "GEMINI_API_KEY": "",
    "FINNHUB_API_KEY": "",
    "ALPHA_VANTAGE_API_KEY": "",
    "MT5_LOGIN": "0",
    "MT5_PASSWORD": "",
    "MT5_PATH": str(_TEST_ROOT / "no_terminal" / "terminal64.exe"),
    "DASHBOARD_USERNAME": "admin",
    "DASHBOARD_PASSWORD": "test-password-for-suite",
    "DASHBOARD_SECRET_KEY": "test-secret-key-for-suite-only",
})

# Isolated copy of the trading parameters
_TEST_CONFIG = _TEST_ROOT / "config"
_TEST_CONFIG.mkdir(parents=True, exist_ok=True)
shutil.copy2(_PROJECT_ROOT / "config" / "trading_params.yaml", _TEST_CONFIG / "trading_params.yaml")

import config.settings as _settings_module  # noqa: E402

_settings_module.CONFIG_DIR = _TEST_CONFIG
_settings_module._settings = None

from database.models import init_database  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def setup_test_database():
    """Ensure database tables exist in the isolated test database."""
    init_database()
    yield
    shutil.rmtree(_TEST_ROOT, ignore_errors=True)


@pytest.fixture
def test_root() -> Path:
    return _TEST_ROOT
