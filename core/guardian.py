"""
Trading Guardian — account-level safety layer (persisted across restarts).

Every new entry must pass ``TradingGuardian.entry_block_reason()``. The
guardian owns the safety rules that previously lived only in memory (and were
silently reset on every restart):

* Kill switch            — create ``data/KILL_SWITCH`` to block all new entries
* Market-closed detection — stale ticks / weekend → no entries, no churn
* Rollover shield         — configurable UTC window (spread blow-out)
* Friday cut-off          — no fresh entries right before the weekend gap
* Equity daily loss       — includes FLOATING P&L, measured from day-start equity
* Peak-equity drawdown    — reduce size at X %, suspend entries at Y %
* Loss-streak breaker     — N consecutive losses → cool-down for M minutes
* Timed entry pauses      — e.g. high-impact news (deadline based, never "un-paused" early)

All thresholds live in ``trading_params.yaml → guardian``.
"""

from __future__ import annotations

from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from core.state_store import StateStore

DEFAULT_GUARDIAN_PARAMS: dict[str, Any] = {
    "kill_switch_file": "KILL_SWITCH",
    "max_tick_age_seconds": 300,
    "rollover_start_utc": "21:00",
    "rollover_end_utc": "22:00",
    "friday_entry_cutoff_utc": "20:00",
    "drawdown_reduce_pct": 5.0,
    "drawdown_suspend_pct": 10.0,
    "max_consecutive_losses": 3,
    "consecutive_loss_pause_minutes": 90,
}


def _parse_hhmm(value: Any, fallback: str) -> dtime:
    raw = str(value if value not in (None, "") else fallback).strip()
    try:
        hh, mm = raw.split(":")[:2]
        return dtime(int(hh) % 24, int(mm) % 60)
    except Exception:
        hh, mm = fallback.split(":")
        return dtime(int(hh), int(mm))


def _in_window(now_t: dtime, start: dtime, end: dtime) -> bool:
    """True if ``now_t`` lies in [start, end), supporting windows that wrap midnight."""
    if start == end:
        return False
    if start < end:
        return start <= now_t < end
    return now_t >= start or now_t < end


def active_sessions(now: datetime, session_config: dict | None) -> list[str]:
    """
    Resolve which trading sessions are active at ``now`` (UTC) using the
    ``sessions`` block of trading_params.yaml (falls back to standard hours).
    """
    defaults = {
        "asian": ("00:00", "08:00"),
        "london": ("08:00", "16:00"),
        "new_york": ("13:00", "21:00"),
        "london_ny_overlap": ("13:00", "16:00"),
    }
    cfg = session_config or {}
    now_t = now.astimezone(timezone.utc).time()
    result = []
    names = list(dict.fromkeys(list(defaults.keys()) + list(cfg.keys())))
    for name in names:
        entry = cfg.get(name, {}) if isinstance(cfg.get(name, {}), dict) else {}
        if entry.get("enabled", True) is False:
            continue
        d_start, d_end = defaults.get(name, ("00:00", "00:00"))
        start = _parse_hhmm(entry.get("start"), d_start)
        end = _parse_hhmm(entry.get("end"), d_end)
        if _in_window(now_t, start, end):
            result.append(name)
    return result


class TradingGuardian:
    """Account-level safety gate with crash-safe persisted state."""

    def __init__(
        self,
        state: Optional[StateStore] = None,
        params: Optional[dict] = None,
        data_dir: Optional[Path] = None,
    ):
        self.params = dict(DEFAULT_GUARDIAN_PARAMS)
        if params:
            self.params.update({k: v for k, v in params.items() if v is not None})
        self.state = state if state is not None else StateStore(None)
        self.data_dir = Path(data_dir) if data_dir else None

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _equity(account: dict) -> float:
        """Account equity, falling back to balance when equity is not reported."""
        eq = account.get("equity")
        if eq is None:
            eq = account.get("balance", 0.0)
        try:
            return float(eq or 0.0)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _now(now: Optional[datetime]) -> datetime:
        return (now or datetime.now(timezone.utc)).astimezone(timezone.utc)

    def _p(self, key: str) -> Any:
        return self.params.get(key, DEFAULT_GUARDIAN_PARAMS.get(key))

    # ── Kill switch ──────────────────────────────────────────────────────

    @property
    def kill_switch_path(self) -> Optional[Path]:
        if not self.data_dir:
            return None
        return self.data_dir / str(self._p("kill_switch_file"))

    def is_kill_switch_active(self) -> bool:
        path = self.kill_switch_path
        return bool(path and path.exists())

    def set_kill_switch(self, active: bool, reason: str = "") -> bool:
        path = self.kill_switch_path
        if not path:
            return False
        try:
            if active:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    f"Kill switch engaged {datetime.now(timezone.utc).isoformat()} {reason}\n",
                    encoding="utf-8",
                )
                logger.critical(f"🛑 KILL SWITCH ENGAGED — all new entries blocked. {reason}")
            elif path.exists():
                path.unlink()
                logger.warning("✅ Kill switch released — new entries allowed again")
            return True
        except Exception as e:
            logger.error(f"Could not toggle kill switch: {e}")
            return False

    # ── Market hours ─────────────────────────────────────────────────────

    def in_rollover(self, now: Optional[datetime] = None) -> bool:
        now = self._now(now)
        start = _parse_hhmm(self._p("rollover_start_utc"), "21:00")
        end = _parse_hhmm(self._p("rollover_end_utc"), "22:00")
        return _in_window(now.time(), start, end)

    def past_friday_cutoff(self, now: Optional[datetime] = None) -> bool:
        now = self._now(now)
        cutoff_raw = self._p("friday_entry_cutoff_utc")
        if not cutoff_raw:
            return False
        cutoff = _parse_hhmm(cutoff_raw, "20:00")
        return now.weekday() == 4 and now.time() >= cutoff

    def is_market_open(self, tick: Optional[dict], now: Optional[datetime] = None) -> tuple[bool, str]:
        """Market is considered closed on Saturday or when the last tick is stale."""
        now = self._now(now)
        if now.weekday() == 5:
            return False, "Weekend — gold market closed (Saturday)"
        if not tick:
            return False, "No live tick available"
        tick_time = tick.get("time")
        if isinstance(tick_time, datetime):
            if tick_time.tzinfo is None:
                tick_time = tick_time.replace(tzinfo=timezone.utc)
            age = (now - tick_time).total_seconds()
            max_age = float(self._p("max_tick_age_seconds") or 300)
            if age > max_age:
                return False, f"Price feed stale for {age / 60:.0f} min — market closed or feed down"
        return True, "Market open"

    # ── Equity tracking ──────────────────────────────────────────────────

    def update_equity(self, account: Optional[dict], now: Optional[datetime] = None) -> None:
        """Track day-start equity (UTC day) and all-time peak equity."""
        if not account:
            return
        now = self._now(now)
        equity = self._equity(account)
        balance = float(account.get("balance", equity) or equity)
        if equity <= 0:
            return
        today = now.date().isoformat()
        updates: dict[str, Any] = {}
        if self.state.get("day") != today:
            updates["day"] = today
            updates["day_start_equity"] = equity
            updates["daily_loss_locked"] = False
        peak = float(self.state.get("peak_equity", 0.0) or 0.0)
        # Peak follows realized balance (not transient floating spikes)
        if balance > peak:
            updates["peak_equity"] = balance
        if updates:
            self.state.update(updates)

    def daily_equity_change_pct(self, account: Optional[dict]) -> float:
        if not account:
            return 0.0
        start = float(self.state.get("day_start_equity", 0.0) or 0.0)
        if start <= 0:
            return 0.0
        equity = self._equity(account)
        return (equity - start) / start * 100.0

    def drawdown_pct(self, account: Optional[dict]) -> float:
        if not account:
            return 0.0
        peak = float(self.state.get("peak_equity", 0.0) or 0.0)
        if peak <= 0:
            return 0.0
        equity = self._equity(account)
        return max(0.0, (peak - equity) / peak * 100.0)

    def drawdown_size_modifier(self, account: Optional[dict]) -> float:
        dd = self.drawdown_pct(account)
        if dd >= float(self._p("drawdown_reduce_pct")):
            return 0.5
        return 1.0

    # ── Loss streak circuit breaker ──────────────────────────────────────

    def record_trade_result(self, profit: float, now: Optional[datetime] = None) -> None:
        now = self._now(now)
        streak = int(self.state.get("consecutive_losses", 0) or 0)
        if profit < 0:
            streak += 1
        elif profit > 0:
            streak = 0
        updates: dict[str, Any] = {"consecutive_losses": streak}
        limit = int(self._p("max_consecutive_losses") or 0)
        if limit > 0 and streak >= limit:
            minutes = int(self._p("consecutive_loss_pause_minutes") or 60)
            until = now + timedelta(minutes=minutes)
            updates["streak_pause_until"] = until.isoformat()
            updates["consecutive_losses"] = 0  # reset counter once the breaker trips
            logger.critical(
                f"⛔ LOSS-STREAK BREAKER: {streak} consecutive losses — new entries paused "
                f"for {minutes} min (until {until:%H:%M} UTC)"
            )
        self.state.update(updates)

    # ── Timed pauses (news etc.) ─────────────────────────────────────────

    def pause_entries(self, minutes: float, reason: str, now: Optional[datetime] = None) -> None:
        """Pause entries until now+minutes. Never shortens an existing longer pause."""
        now = self._now(now)
        until = now + timedelta(minutes=minutes)
        current = self._parse_iso(self.state.get("pause_until"))
        if current and current >= until:
            return
        self.state.update({"pause_until": until.isoformat(), "pause_reason": reason})
        logger.warning(f"⏸️ Entries paused for {minutes:.0f} min — {reason}")

    def clear_pause(self) -> None:
        self.state.update({"pause_until": None, "pause_reason": "", "streak_pause_until": None})

    @staticmethod
    def _parse_iso(value: Any) -> Optional[datetime]:
        if not value:
            return None
        try:
            dt = datetime.fromisoformat(str(value))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            return None

    # ── The gate ─────────────────────────────────────────────────────────

    def entry_block_reason(
        self,
        account: Optional[dict] = None,
        tick: Optional[dict] = None,
        now: Optional[datetime] = None,
        max_daily_loss_pct: Optional[float] = None,
        check_market: bool = True,
    ) -> Optional[str]:
        """Return a human-readable reason if new entries must be blocked, else None."""
        now = self._now(now)

        if self.is_kill_switch_active():
            return "Kill switch engaged (delete data/KILL_SWITCH or use /killswitch off)"

        if check_market:
            is_open, why = self.is_market_open(tick, now)
            if not is_open:
                return why

        if self.in_rollover(now):
            return "Daily rollover window — spread blow-out shield active"

        if self.past_friday_cutoff(now):
            return "Friday cut-off — no new entries before the weekend gap"

        pause_until = self._parse_iso(self.state.get("pause_until"))
        if pause_until and now < pause_until:
            reason = self.state.get("pause_reason", "timed pause")
            return f"Entries paused until {pause_until:%H:%M} UTC ({reason})"

        streak_until = self._parse_iso(self.state.get("streak_pause_until"))
        if streak_until and now < streak_until:
            return f"Loss-streak cool-down until {streak_until:%H:%M} UTC"

        if account:
            self.update_equity(account, now)
            if self.state.get("daily_loss_locked"):
                return "Daily equity loss limit reached — locked until next UTC day"
            if max_daily_loss_pct:
                change = self.daily_equity_change_pct(account)
                if change <= -abs(float(max_daily_loss_pct)):
                    self.state.set("daily_loss_locked", True)
                    logger.critical(
                        f"⛔ DAILY EQUITY LOSS LIMIT: {change:.2f}% (limit -{abs(max_daily_loss_pct):.2f}%) "
                        f"— entries locked until next UTC day"
                    )
                    return f"Daily equity loss {change:.2f}% hit limit (-{abs(max_daily_loss_pct):.1f}%)"
            dd = self.drawdown_pct(account)
            suspend = float(self._p("drawdown_suspend_pct"))
            if dd >= suspend:
                return f"Account drawdown {dd:.1f}% ≥ {suspend:.0f}% from peak — entries suspended"

        return None

    def status(self, account: Optional[dict] = None, tick: Optional[dict] = None) -> dict:
        now = self._now(None)
        is_open, market_msg = self.is_market_open(tick, now) if tick is not None else (None, "unknown")
        return {
            "kill_switch": self.is_kill_switch_active(),
            "market_open": is_open,
            "market_status": market_msg,
            "rollover": self.in_rollover(now),
            "friday_cutoff": self.past_friday_cutoff(now),
            "pause_until": self.state.get("pause_until"),
            "pause_reason": self.state.get("pause_reason", ""),
            "streak_pause_until": self.state.get("streak_pause_until"),
            "consecutive_losses": int(self.state.get("consecutive_losses", 0) or 0),
            "day_start_equity": self.state.get("day_start_equity"),
            "daily_change_pct": round(self.daily_equity_change_pct(account), 2) if account else None,
            "daily_loss_locked": bool(self.state.get("daily_loss_locked", False)),
            "peak_equity": self.state.get("peak_equity"),
            "drawdown_pct": round(self.drawdown_pct(account), 2) if account else None,
        }
