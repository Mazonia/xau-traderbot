"""
XAUUSD AI Trading Bot - Settings Configuration

Centralized configuration using Pydantic Settings.
Loads from .env file and trading_params.yaml.
"""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


# ── Project Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "ai" / "models"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Magic number stamped on every order the bot opens (used to tell bot trades
# apart from manual trades or other EAs on the same account).
BOT_MAGIC_NUMBER = 123456

# Common env_file config for all sub-settings
_ENV_FILE = str(CONFIG_DIR / ".env")
_COMMON_CONFIG = {
    "env_file": _ENV_FILE,
    "env_file_encoding": "utf-8",
    "extra": "ignore",
}


def load_trading_params() -> dict:
    """Load trading parameters from YAML config file."""
    params_path = CONFIG_DIR / "trading_params.yaml"
    if params_path.exists():
        with open(params_path, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


class MT5Settings(BaseSettings):
    """MetaTrader 5 connection settings."""

    login: int = Field(default=0, alias="MT5_LOGIN")
    password: str = Field(default="", alias="MT5_PASSWORD")
    server: str = Field(default="Exness-MT5Real", alias="MT5_SERVER")
    path: str = Field(
        default=r"C:\Program Files\MetaTrader 5\terminal64.exe",
        alias="MT5_PATH",
    )
    timeout: int = 60_000  # Connection timeout in ms
    hide_terminal: bool = Field(default=True, alias="MT5_HIDE_TERMINAL")

    @field_validator("login", mode="before")
    @classmethod
    def parse_login(cls, v: Any) -> int:
        if isinstance(v, str):
            v = v.strip()
            if not v.isdigit():
                return 0
            return int(v)
        return int(v) if v else 0

    model_config = _COMMON_CONFIG


class GeminiSettings(BaseSettings):
    """Google Gemini AI settings."""

    api_key: str = Field(default="", alias="GEMINI_API_KEY")
    model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    max_tokens: int = 2048
    temperature: float = 0.3  # Low temp for factual analysis

    model_config = _COMMON_CONFIG


class NewsSettings(BaseSettings):
    """News API settings."""

    finnhub_api_key: str = Field(default="", alias="FINNHUB_API_KEY")
    alpha_vantage_api_key: str = Field(default="", alias="ALPHA_VANTAGE_API_KEY")

    model_config = _COMMON_CONFIG


class TelegramSettings(BaseSettings):
    """Telegram bot settings."""

    bot_token: str = Field(default="", alias="TELEGRAM_BOT_TOKEN")
    chat_id: str = Field(default="", alias="TELEGRAM_CHAT_ID")
    webapp_url: str = Field(default="", alias="TELEGRAM_WEBAPP_URL")

    model_config = _COMMON_CONFIG


class DashboardSettings(BaseSettings):
    """Web dashboard settings."""

    secret_key: str = Field(default="change-me-in-production", alias="DASHBOARD_SECRET_KEY")
    username: str = Field(default="admin", alias="DASHBOARD_USERNAME")
    password: str = Field(default="", alias="DASHBOARD_PASSWORD")
    host: str = Field(default="127.0.0.1", alias="DASHBOARD_HOST")
    port: int = 8080

    model_config = _COMMON_CONFIG


class DatabaseSettings(BaseSettings):
    """Database settings."""

    url: str = Field(
        default=f"sqlite:///{DATA_DIR / 'trading_bot.db'}",
        alias="DATABASE_URL",
    )
    echo: bool = False  # Set True for SQL debug logging

    model_config = _COMMON_CONFIG


class FederatedSyncSettings(BaseSettings):
    """Federated learning & multi-tenant cross-user sync settings."""

    enabled: bool = Field(default=True, alias="FEDERATED_SYNC_ENABLED")
    sync_url: str = Field(default="", alias="FEDERATED_SYNC_URL")
    api_key: str = Field(default="", alias="FEDERATED_SYNC_KEY")
    sync_interval_minutes: int = Field(default=30, alias="FEDERATED_SYNC_INTERVAL")
    global_blend_ratio: float = Field(default=0.70, alias="FEDERATED_GLOBAL_BLEND_RATIO")  # 70% global, 30% local
    client_id: str = Field(default="", alias="FEDERATED_CLIENT_ID")
    pool_file: str = Field(
        default=str(DATA_DIR / "federated_sync_pool.json"),
        alias="FEDERATED_POOL_FILE",
    )

    model_config = _COMMON_CONFIG


class Settings(BaseSettings):
    """Master settings — aggregates all sub-settings."""

    # Sub-settings
    mt5: MT5Settings = MT5Settings()
    gemini: GeminiSettings = GeminiSettings()
    news: NewsSettings = NewsSettings()
    telegram: TelegramSettings = TelegramSettings()
    dashboard: DashboardSettings = DashboardSettings()
    database: DatabaseSettings = DatabaseSettings()
    federated_sync: FederatedSyncSettings = FederatedSyncSettings()

    # Trading parameters (loaded from YAML)
    trading_params: dict[str, Any] = Field(default_factory=load_trading_params)

    # Global flags
    demo_mode: bool = True  # Start in demo mode for safety
    log_level: str = "INFO"

    model_config = {
        "env_file": _ENV_FILE,
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    # ── Trading Modes ────────────────────────────────────────────────────
    @property
    def active_mode(self) -> str:
        """Get the current active trading mode (safe, moderate, aggressive)."""
        return str(self.trading_params.get("active_mode", "moderate")).lower().strip()

    @property
    def trading_modes(self) -> dict:
        """Get all defined trading mode presets."""
        return self.trading_params.get("trading_modes", {})

    @property
    def active_mode_config(self) -> dict:
        """Get the configuration dictionary for the currently active mode."""
        modes = self.trading_modes
        return modes.get(self.active_mode, modes.get("moderate", {}))

    def set_active_mode(self, mode_name: str) -> bool:
        """
        Switch active trading mode and persist to trading_params.yaml.
        Valid modes: 'safe', 'moderate', 'aggressive'.
        """
        clean_name = mode_name.lower().strip()
        modes = self.trading_modes
        if clean_name not in modes:
            return False

        self.trading_params["active_mode"] = clean_name

        # Persist to YAML file
        params_path = CONFIG_DIR / "trading_params.yaml"
        if params_path.exists():
            try:
                update_yaml_scalar(params_path, None, "active_mode", clean_name)
            except Exception as e:
                import logging
                logging.getLogger("Settings").error(f"Failed to persist active mode to YAML: {e}")

        return True

    # ── Convenience accessors ────────────────────────────────────────────

    @property
    def symbol(self) -> str:
        suffix = self.trading_params.get("symbol_suffix", "")
        return self.trading_params.get("symbol", "XAUUSD") + suffix

    @property
    def risk_params(self) -> dict:
        params = dict(self.trading_params.get("risk", {}))
        mode_cfg = self.active_mode_config
        if mode_cfg:
            if "max_risk_per_trade_pct" in mode_cfg:
                params["max_risk_per_trade_pct"] = mode_cfg["max_risk_per_trade_pct"]
            if "max_daily_loss_pct" in mode_cfg:
                params["max_daily_loss_pct"] = mode_cfg["max_daily_loss_pct"]
            if "max_concurrent_trades" in mode_cfg:
                params["max_concurrent_trades"] = mode_cfg["max_concurrent_trades"]
            if "max_spread_points" in mode_cfg:
                params["max_spread_points"] = mode_cfg["max_spread_points"]
            if "default_lot_size" in mode_cfg:
                params["default_lot_size"] = mode_cfg["default_lot_size"]
            if "max_lot_size" in mode_cfg:
                params["max_lot_size"] = mode_cfg["max_lot_size"]
            if "max_slippage_points" in mode_cfg:
                params["max_slippage_points"] = mode_cfg["max_slippage_points"]
            for key in ("max_positions_per_direction", "max_total_risk_pct", "max_lot_per_10k"):
                if key in mode_cfg:
                    params[key] = mode_cfg[key]
        return params

    @property
    def scalping_params(self) -> dict:
        params = dict(self.trading_params.get("scalping", {}))
        mode_cfg = self.active_mode_config
        if mode_cfg:
            if "scalping_min_confluence" in mode_cfg:
                params["min_confluence_score"] = mode_cfg["scalping_min_confluence"]
            if "pullback_tolerance_pct" in mode_cfg:
                params["pullback_tolerance_pct"] = mode_cfg["pullback_tolerance_pct"]
            if "min_technical_score" in mode_cfg:
                params["min_technical_score"] = mode_cfg["min_technical_score"]
            if "allow_counter_trend" in mode_cfg:
                params["allow_counter_trend"] = mode_cfg["allow_counter_trend"]
            if "active_sessions" in mode_cfg:
                params["active_sessions"] = mode_cfg["active_sessions"]
        return params

    @property
    def day_trading_params(self) -> dict:
        params = dict(self.trading_params.get("day_trading", {}))
        mode_cfg = self.active_mode_config
        if mode_cfg:
            if "day_trading_min_confluence" in mode_cfg:
                params["min_confluence_score"] = mode_cfg["day_trading_min_confluence"]
            if "min_technical_score" in mode_cfg:
                params["min_technical_score"] = mode_cfg["min_technical_score"]
            if "allow_counter_trend" in mode_cfg:
                params["allow_counter_trend"] = mode_cfg["allow_counter_trend"]
            if "active_sessions" in mode_cfg:
                params["active_sessions"] = mode_cfg["active_sessions"]
        return params

    @property
    def swing_trading_params(self) -> dict:
        params = dict(self.trading_params.get("swing_trading", {}))
        mode_cfg = self.active_mode_config
        if mode_cfg:
            if "swing_trading_min_confluence" in mode_cfg:
                params["min_confluence_score"] = mode_cfg["swing_trading_min_confluence"]
            if "min_technical_score" in mode_cfg:
                params["min_technical_score"] = mode_cfg["min_technical_score"]
            if "allow_counter_trend" in mode_cfg:
                params["allow_counter_trend"] = mode_cfg["allow_counter_trend"]
            if "active_sessions" in mode_cfg:
                params["active_sessions"] = mode_cfg["active_sessions"]
        return params

    @property
    def regime_params(self) -> dict:
        params = dict(self.trading_params.get("regime", {}))
        mode_cfg = self.active_mode_config
        if mode_cfg and "regime_strictness" in mode_cfg:
            params["regime_strictness"] = mode_cfg["regime_strictness"]
        return params

    @property
    def ai_params(self) -> dict:
        params = dict(self.trading_params.get("ai", {}))
        mode_cfg = self.active_mode_config
        if mode_cfg and "min_ai_confidence" in mode_cfg:
            params["prediction_confidence_threshold"] = mode_cfg["min_ai_confidence"]
        return params

    @property
    def news_params(self) -> dict:
        return self.trading_params.get("news", {})

    @property
    def confluence_weights(self) -> dict:
        return self.trading_params.get("confluence", {})

    @property
    def trailing_stop_params(self) -> dict:
        return self.trading_params.get("trailing_stop", {})

    def trailing_params_for(self, strategy: str | None) -> dict:
        """Trailing/breakeven rules for one strategy: global block + per_strategy overrides."""
        base = dict(self.trailing_stop_params or {})
        per = (base.pop("per_strategy", {}) or {}).get(str(strategy or ""), {}) or {}
        base.update(per)
        return base

    @property
    def session_config(self) -> dict:
        return self.trading_params.get("sessions", {})

    @property
    def guardian_params(self) -> dict:
        """Account-level safety rules (kill switch, rollover, loss streak, drawdown)."""
        params = dict(self.trading_params.get("guardian", {}) or {})
        mode_cfg = self.active_mode_config
        if mode_cfg and "max_consecutive_losses" in mode_cfg:
            params["max_consecutive_losses"] = mode_cfg["max_consecutive_losses"]
        return params

    @property
    def execution_params(self) -> dict:
        """Order execution behaviour (closed-bar signals, drift guard, ownership)."""
        defaults = {
            "magic_number": BOT_MAGIC_NUMBER,
            "use_closed_bars": True,
            "max_entry_drift_sl_fraction": 0.35,
            "max_min_lot_risk_multiple": 2.0,
            "manage_external_positions": False,
            "loop_interval_seconds": 30,
        }
        defaults.update(self.trading_params.get("execution", {}) or {})
        return defaults

    @property
    def magic_number(self) -> int:
        try:
            return int(self.execution_params.get("magic_number", BOT_MAGIC_NUMBER))
        except (TypeError, ValueError):
            return BOT_MAGIC_NUMBER


def update_yaml_scalar(path: Path, section: str | None, key: str, value) -> None:
    """
    Set ``section.key: value`` (or top-level ``key`` when section is None) in a
    YAML file by editing that one line, so comments and layout survive. A full
    ``yaml.safe_dump`` round-trip used to strip every comment from the config.
    """
    import re

    text = Path(path).read_text(encoding="utf-8")
    rendered = yaml.safe_dump(value, default_flow_style=True).strip()
    if rendered.endswith("\n..."):
        rendered = rendered[:-4].strip()
    if rendered.endswith("..."):
        rendered = rendered[:-3].strip()
    lines = text.splitlines(keepends=True)

    def _set(idx: int, indent: str):
        comment = ""
        m = re.search(r"\s+#.*$", lines[idx].rstrip("\n"))
        if m:
            comment = m.group(0)
        lines[idx] = f"{indent}{key}: {rendered}{comment}\n"

    if section is None:
        for i, line in enumerate(lines):
            if re.match(rf"^{re.escape(key)}:", line):
                _set(i, "")
                break
        else:
            lines.insert(0, f"{key}: {rendered}\n")
    else:
        start = next((i for i, line in enumerate(lines) if re.match(rf"^{re.escape(section)}:\s*(#.*)?$", line)), None)
        if start is None:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines += [f"{section}:\n", f"  {key}: {rendered}\n"]
        else:
            end = next((i for i in range(start + 1, len(lines))
                        if lines[i].strip() and not lines[i].startswith((" ", "\t", "#"))), len(lines))
            for i in range(start + 1, end):
                if re.match(rf"^  {re.escape(key)}:", lines[i]):
                    _set(i, "  ")
                    break
            else:
                lines.insert(start + 1, f"  {key}: {rendered}\n")

    new_text = "".join(lines)
    yaml.safe_load(new_text)  # never write a file that no longer parses
    tmp = Path(path).with_suffix(".yaml.tmp")
    tmp.write_text(new_text, encoding="utf-8")
    os.replace(tmp, path)


# ── Singleton ──────────────────────────────────────────────────────────────
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get or create the singleton settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _validate_security(_settings)
    return _settings


def _validate_security(settings: Settings):
    """Emit warnings for insecure default credentials (non-breaking)."""
    import warnings

    if settings.dashboard.secret_key == "change-me-in-production":
        warnings.warn(
            "⚠️ SECURITY: Dashboard secret_key is still the default. "
            "Set DASHBOARD_SECRET_KEY in your .env for production use.",
            stacklevel=2,
        )
    if is_weak_password(settings.dashboard.password):
        warnings.warn(
            "⚠️ SECURITY: Dashboard password is weak/default. "
            "Set a strong DASHBOARD_PASSWORD (12+ chars) in your .env.",
            stacklevel=2,
        )


_COMMON_WEAK_PASSWORDS = {
    "", "admin", "admin123", "password", "password123", "123456", "12345678",
    "qwerty", "letmein", "changeme", "trading", "xauusd", "gold",
}


def is_weak_password(password: str) -> bool:
    """Heuristic weak-password check used for dashboard credentials."""
    pw = str(password or "")
    return pw.lower() in _COMMON_WEAK_PASSWORDS or len(pw) < 12
