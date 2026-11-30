"""
Trailing Stop Manager (v3)

Dynamic stop-loss management for open positions:
- Breakeven trigger (move SL to entry + spread after reaching N x initial risk)
- Partial close at the breakeven trigger (TP1)
- ATR-based trailing stop that only starts once the trade is risk-free, so it
  never tightens a fresh swing trade's stop on the very first cycle
- Per-strategy ATR (scalps trail on M5 volatility, swings on H4 volatility)
- Restart-safe: initial risk / partial-close bookkeeping is persisted, and a
  stop already at/beyond entry is recognised as "breakeven done" — the bot no
  longer re-partial-closes positions every time it restarts
- Broker-safe: respects the minimum stop distance and skips micro-modifications
"""

from __future__ import annotations

from typing import Optional

from loguru import logger

from config.settings import get_settings, DATA_DIR
from core.mt5_connector import MT5Connector
from core.state_store import StateStore


def strategy_from_comment(comment: str) -> str:
    """Best-effort strategy attribution from an MT5 order comment."""
    c = str(comment or "").lower()
    if "trend" in c:
        return "trend_pullback"
    if "swing" in c:
        return "swing_trading"
    if "day" in c:
        return "day_trading"
    if "scalp" in c:
        return "scalping"
    return "unknown"


class TrailingStopManager:
    """
    Manages trailing stops for all bot-owned open positions.

    Called periodically by the main bot loop to adjust SL levels.
    """

    def __init__(self, mt5: MT5Connector, state: Optional[StateStore] = None):
        self.mt5 = mt5
        settings = get_settings()
        params = settings.trailing_stop_params

        self.enabled = params.get("enabled", True)
        self.breakeven_rr = params.get("breakeven_trigger_rr", 1.0)
        self.partial_close_pct = params.get("partial_close_pct", 50)
        self.atr_trail_multiplier = params.get("atr_trail_multiplier", 2.0)
        self.trail_only_after_breakeven = params.get("trail_only_after_breakeven", True)
        self.min_step_atr_fraction = float(params.get("min_step_atr_fraction", 0.1) or 0.0)

        # Persisted per-ticket bookkeeping: {"risk": float, "partial": bool, "be": bool}
        self._state = state if state is not None else StateStore(None)

        # Kept for backwards compatibility / introspection
        self._breakeven_applied: set[int] = set()
        self._partial_closed: set[int] = set()
        for key, rec in (self._state.get("positions", {}) or {}).items():
            try:
                t = int(key)
            except (TypeError, ValueError):
                continue
            if rec.get("be"):
                self._breakeven_applied.add(t)
            if rec.get("partial"):
                self._partial_closed.add(t)

    @classmethod
    def persistent(cls, mt5: MT5Connector) -> "TrailingStopManager":
        return cls(mt5, state=StateStore(DATA_DIR / "trailing_state.json"))

    # ── Bookkeeping ──────────────────────────────────────────────────────

    def _records(self) -> dict:
        return dict(self._state.get("positions", {}) or {})

    def _save_record(self, ticket: int, **fields):
        recs = self._records()
        rec = dict(recs.get(str(ticket), {}))
        rec.update(fields)
        recs[str(ticket)] = rec
        self._state.set("positions", recs)

    def _initial_risk(self, position: dict, fallback_atr: float) -> tuple[float, bool]:
        """
        Return (initial_risk_distance, already_risk_free).

        The first time a ticket is seen its stop distance is recorded. After a
        restart, a stop that is already at/beyond entry means breakeven (and
        any partial) already happened.
        """
        ticket = position["ticket"]
        entry = position["price_open"]
        sl = position["sl"]
        is_buy = position["type"] == "BUY"
        sl_on_loss_side = (sl < entry) if is_buy else (sl > entry)

        rec = self._records().get(str(ticket))
        if rec and rec.get("risk"):
            return float(rec["risk"]), bool(rec.get("be")) or not sl_on_loss_side

        if sl_on_loss_side:
            risk = abs(entry - sl)
            self._save_record(ticket, risk=risk, partial=False, be=False)
            return risk, False

        # Stop already protects the entry and we have no record → treat as done
        risk = max(abs(entry - sl), fallback_atr * 1.5, 0.01)
        self._save_record(ticket, risk=risk, partial=True, be=True)
        self._partial_closed.add(ticket)
        self._breakeven_applied.add(ticket)
        return risk, True

    # ── Main entry ───────────────────────────────────────────────────────

    def update_all_positions(self, current_atr: float, atr_by_strategy: Optional[dict] = None):
        """
        Update trailing stops for all bot-managed open positions.

        Args:
            current_atr: Fallback ATR (H1) for positions whose strategy is unknown.
            atr_by_strategy: Optional {"scalping": atr_m5, "day_trading": atr_h1, ...}
        """
        if not self.enabled:
            return

        positions = self.mt5.get_open_positions()
        open_tickets = {p["ticket"] for p in positions}
        self.cleanup_closed(open_tickets)

        for pos in positions:
            is_managed = getattr(self.mt5, "is_managed", None)
            if callable(is_managed) and not is_managed(pos):
                continue
            atr = current_atr
            strat = strategy_from_comment(pos.get("comment", ""))
            if atr_by_strategy:
                atr = atr_by_strategy.get(strat) or current_atr
            try:
                self._update_position(pos, float(atr), rules=self._rules_for(strat))
            except Exception as e:
                logger.error(f"Trailing stop update failed for #{pos.get('ticket')}: {e}")

    def _min_stop_distance(self) -> float:
        try:
            info = self.mt5.get_symbol_info()
            if isinstance(info, dict):
                level = float(info.get("trade_stops_level", 0) or 0)
                point = float(info.get("point", 0.01) or 0.01)
                return level * point
        except Exception:
            pass
        return 0.0

    def _rules_for(self, strategy: str) -> dict:
        """Per-strategy overrides (trailing_stop.per_strategy.<name>) on top of the defaults."""
        per = (get_settings().trailing_stop_params.get("per_strategy", {}) or {}).get(strategy, {}) or {}
        return {
            "breakeven_rr": float(per.get("breakeven_trigger_rr", self.breakeven_rr)),
            "partial_close_pct": float(per.get("partial_close_pct", self.partial_close_pct)),
            "atr_trail_multiplier": float(per.get("atr_trail_multiplier", self.atr_trail_multiplier)),
            "trail_only_after_breakeven": bool(per.get("trail_only_after_breakeven", self.trail_only_after_breakeven)),
        }

    def _update_position(self, position: dict, current_atr: float, rules: Optional[dict] = None):
        """Update trailing stop for a single position."""
        rules = rules or {}
        breakeven_rr = rules.get("breakeven_rr", self.breakeven_rr)
        partial_close_pct = rules.get("partial_close_pct", self.partial_close_pct)
        atr_trail_multiplier = rules.get("atr_trail_multiplier", self.atr_trail_multiplier)
        trail_only_after_breakeven = rules.get("trail_only_after_breakeven", self.trail_only_after_breakeven)
        ticket = position["ticket"]
        entry_price = position["price_open"]
        current_price = position["price_current"]
        current_sl = position["sl"]
        current_tp = position["tp"]
        pos_type = position["type"]
        volume = position["volume"]

        if current_sl == 0 or current_tp == 0:
            return  # Skip positions without SL/TP

        is_buy = pos_type == "BUY"
        initial_risk, risk_free = self._initial_risk(position, current_atr)
        profit_distance = (current_price - entry_price) if is_buy else (entry_price - current_price)

        # ── 1. Breakeven & Partial Close ─────────────────────────────────
        if not risk_free and ticket not in self._breakeven_applied:
            breakeven_target = initial_risk * breakeven_rr
            if profit_distance >= breakeven_target:
                # 1a. Lock in partial profit if configured and position is large enough
                if ticket not in self._partial_closed and volume > 0.01 and partial_close_pct > 0:
                    close_vol = round(volume * (partial_close_pct / 100.0), 2)
                    rem_vol = round(volume - close_vol, 2)
                    if close_vol >= 0.01 and rem_vol >= 0.01:
                        if self.mt5.close_position(ticket, volume=close_vol, comment="tp1_partial"):
                            self._partial_closed.add(ticket)
                            self._save_record(ticket, partial=True)
                            logger.success(
                                f"💰 TP1 Partial Profit Secured on #{ticket} | "
                                f"Closed {close_vol} lots ({partial_close_pct}%) @ {current_price:.2f}"
                            )

                # 1b. Move SL to breakeven (entry ± spread buffer)
                tick = self.mt5.get_current_tick()
                spread = tick["spread"] / 100 if isinstance(tick, dict) and "spread" in tick else 0.5
                new_sl = round(entry_price + spread, 2) if is_buy else round(entry_price - spread, 2)
                improves = new_sl > current_sl if is_buy else new_sl < current_sl
                valid_side = new_sl < current_price if is_buy else new_sl > current_price

                if improves and valid_side:
                    if self.mt5.modify_position(ticket, sl=new_sl, tp=current_tp):
                        self._breakeven_applied.add(ticket)
                        self._save_record(ticket, be=True)
                        risk_free = True
                        current_sl = new_sl
                        logger.info(f"🔒 Breakeven applied to #{ticket} | SL moved → {new_sl}")
                elif not improves:
                    # Stop is already better than breakeven
                    self._breakeven_applied.add(ticket)
                    self._save_record(ticket, be=True)
                    risk_free = True

        if ticket in self._breakeven_applied:
            risk_free = True

        # ── 2. ATR Trailing Stop ─────────────────────────────────────────
        if trail_only_after_breakeven and not risk_free:
            return
        if current_atr <= 0:
            return

        trail_distance = max(current_atr * atr_trail_multiplier, self._min_stop_distance())
        min_step = current_atr * self.min_step_atr_fraction

        if is_buy:
            proposed_sl = round(current_price - trail_distance, 2)
            locks_profit = proposed_sl >= entry_price or not trail_only_after_breakeven
            if proposed_sl > current_sl + min_step and proposed_sl < current_price and locks_profit:
                if self.mt5.modify_position(ticket, sl=proposed_sl, tp=current_tp):
                    logger.debug(
                        f"📈 Trailing stop updated #{ticket} | SL: {current_sl} → {proposed_sl} "
                        f"(price: {current_price}, ATR trail: {trail_distance:.2f})"
                    )
        else:
            proposed_sl = round(current_price + trail_distance, 2)
            locks_profit = proposed_sl <= entry_price or not trail_only_after_breakeven
            if proposed_sl < current_sl - min_step and proposed_sl > current_price and locks_profit:
                if self.mt5.modify_position(ticket, sl=proposed_sl, tp=current_tp):
                    logger.debug(
                        f"📉 Trailing stop updated #{ticket} | SL: {current_sl} → {proposed_sl}"
                    )

    def cleanup_closed(self, open_tickets: set[int]):
        """Remove closed tickets from tracking sets and persisted state."""
        self._breakeven_applied -= (self._breakeven_applied - open_tickets)
        self._partial_closed -= (self._partial_closed - open_tickets)
        recs = self._records()
        stale = [k for k in recs if _safe_int(k) not in open_tickets]
        if stale:
            for k in stale:
                recs.pop(k, None)
            self._state.set("positions", recs)


def _safe_int(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
