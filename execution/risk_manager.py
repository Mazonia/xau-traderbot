"""
Risk Manager — Position Sizing & Safety Controls (v2 — Oct 2026)

Enforces:
- Max risk per trade (2-5% of account)
- Daily loss limit (stop trading if exceeded)
- Max concurrent open trades
- Minimum free margin
- Spread filter
- Correlation checks
- Account drawdown scaling (equity vs peak balance)
- Strategy suspension integration (win-rate gating & loss-streak cooldowns)
"""

from datetime import datetime, timezone
from typing import Any, Optional

from loguru import logger

from config.settings import get_settings
from core.guardian import TradingGuardian
from core.mt5_connector import MT5Connector
from database import crud


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class RiskManager:
    """
    Controls position sizing and enforces risk limits.

    This is the safety layer between signal generation and trade execution.
    Every trade must pass through the risk manager before being placed.
    """

    def __init__(
        self,
        mt5: MT5Connector,
        trade_learner: Optional[Any] = None,
        guardian: Optional[TradingGuardian] = None,
    ):
        self.mt5 = mt5
        self.trade_learner = trade_learner
        # Account-level safety state. The live bot injects a persisted guardian;
        # standalone/test usage gets an in-memory one.
        self.guardian = guardian or TradingGuardian(params=get_settings().guardian_params)
        self._last_active_mode: Optional[str] = get_settings().active_mode
        self._max_risk_pct_override: Optional[float] = None
        self._default_lot_override: Optional[float] = None
        self._max_spread_override: Optional[float] = None
        self._max_concurrent_override: Optional[int] = None
        self._daily_loss_triggered = False
        self._last_reset_date = None
        self._last_trade_times: dict[str, datetime] = {}
        self._global_last_trade_time: Optional[datetime] = None
        self._global_last_strategy: Optional[str] = None
        # 2-minute pause after a trade for the SAME strategy family is covered by the
        # per-strategy cooldown; the global one only stops back-to-back fills of
        # one strategy (different strategies are independent, validated edges and
        # are already limited by the exposure caps).
        self.min_cooldown_seconds: int = 120
        self.strategy_cooldown_seconds: int = 300  # 5 minutes per-strategy cooldown

        self._drawdown_suspend = False

    # Peak balance is persisted by the guardian so drawdown protection
    # survives restarts (it used to silently reset to 0 on every launch).
    @property
    def _peak_balance(self) -> float:
        return float(self.guardian.state.get("peak_equity", 0.0) or 0.0)

    @_peak_balance.setter
    def _peak_balance(self, value: float):
        self.guardian.state.set("peak_equity", float(value))

    def _check_mode_sync(self):
        """Ensure overrides are reset if the trading mode changes."""
        current_mode = get_settings().active_mode
        if getattr(self, "_last_active_mode", None) != current_mode:
            self._last_active_mode = current_mode
            self._max_risk_pct_override = None
            self._default_lot_override = None
            self._max_spread_override = None
            self._max_concurrent_override = None

    def clear_overrides(self):
        """Explicitly clear all temporary runtime overrides."""
        self._max_risk_pct_override = None
        self._default_lot_override = None
        self._max_spread_override = None
        self._max_concurrent_override = None

    @property
    def max_risk_pct(self) -> float:
        self._check_mode_sync()
        if self._max_risk_pct_override is not None:
            return self._max_risk_pct_override
        return float(get_settings().risk_params.get("max_risk_per_trade_pct", 2.5))

    @max_risk_pct.setter
    def max_risk_pct(self, val: float):
        self._max_risk_pct_override = val

    @property
    def max_daily_loss_pct(self) -> float:
        return float(get_settings().risk_params.get("max_daily_loss_pct", 5.0))

    @property
    def max_concurrent(self) -> int:
        self._check_mode_sync()
        if self._max_concurrent_override is not None:
            return self._max_concurrent_override
        return int(get_settings().risk_params.get("max_concurrent_trades", 4))

    @max_concurrent.setter
    def max_concurrent(self, val: int):
        self._max_concurrent_override = val

    @property
    def min_free_margin_pct(self) -> float:
        return float(get_settings().risk_params.get("min_free_margin_pct", 50.0))

    @property
    def max_spread(self) -> float:
        self._check_mode_sync()
        if self._max_spread_override is not None:
            return self._max_spread_override
        return float(get_settings().risk_params.get("max_spread_points", 70.0))

    @max_spread.setter
    def max_spread(self, val: float):
        self._max_spread_override = val

    @property
    def default_lot(self) -> float:
        self._check_mode_sync()
        if self._default_lot_override is not None:
            return self._default_lot_override
        return float(get_settings().risk_params.get("default_lot_size", 0.02))

    @default_lot.setter
    def default_lot(self, val: float):
        self._default_lot_override = val

    @property
    def max_lot(self) -> float:
        return float(get_settings().risk_params.get("max_lot_size", 0.10))

    def effective_max_lot(self, balance: Optional[float] = None) -> float:
        """
        Lot cap for this account: the fixed ``max_lot_size`` floor, raised in
        proportion to balance by ``max_lot_per_10k`` when set. A fixed cap meant
        a $95k account in aggressive mode risked ~0.65% instead of 1.5%: the cap,
        not the risk budget, was sizing every trade. Scaled, the cap only binds
        when a stop is unusually tight — its real job.
        """
        cap = self.max_lot
        try:
            per_10k = float(get_settings().risk_params.get("max_lot_per_10k", 0) or 0)
        except (TypeError, ValueError):
            per_10k = 0.0
        if per_10k > 0:
            if balance is None:
                account = self.mt5.get_account_info() or {}
                balance = float(account.get("balance", 0.0) or 0.0)
            cap = max(cap, int(per_10k * balance / 10000.0 * 100) / 100.0)
        return cap

    def record_trade_execution(self, strategy: str = "scalping"):
        """Record trade execution timestamp for cooldown enforcement."""
        now = datetime.now(timezone.utc)
        self._global_last_trade_time = now
        self._global_last_strategy = strategy.lower()
        self._last_trade_times[strategy.lower()] = now

    def check_duplicate_strategy(self, strategy: str, symbol: str | None = None) -> tuple[bool, str]:
        """
        Check if there is already an active open position for this strategy.
        Prevents rapid-fire stacking of duplicate positions.
        """
        clean_strat = strategy.lower().strip()
        # 1. Check MT5 open positions comments
        open_positions = self.mt5.get_open_positions(symbol)
        for pos in open_positions:
            comment = str(pos.get("comment", "")).lower()
            if clean_strat in comment:
                return True, f"Strategy '{strategy}' already has an active open position (ticket #{pos.get('ticket')})"

        # 2. Check Database open trades for this strategy
        try:
            open_trades = crud.get_open_trades()
            for t in open_trades:
                if t.strategy.lower() == clean_strat:
                    return True, f"Strategy '{strategy}' already has an active open position in DB (ticket #{t.ticket})"
        except Exception:
            pass

        return False, ""

    def check_cooldown(self, strategy: str) -> tuple[bool, str]:
        """Check if trading cooldown is active."""
        now = datetime.now(timezone.utc)
        same_strategy = self._global_last_strategy in (None, strategy.lower())
        if self._global_last_trade_time is not None and same_strategy:
            elapsed_global = (now - self._global_last_trade_time).total_seconds()
            if elapsed_global < self.min_cooldown_seconds:
                remaining = int(self.min_cooldown_seconds - elapsed_global)
                return True, f"Global trading cooldown active ({remaining}s remaining)"

        strat_time = self._last_trade_times.get(strategy.lower())
        if strat_time is not None:
            elapsed_strat = (now - strat_time).total_seconds()
            if elapsed_strat < self.strategy_cooldown_seconds:
                remaining = int(self.strategy_cooldown_seconds - elapsed_strat)
                return True, f"Strategy '{strategy}' cooldown active ({remaining}s remaining)"

        return False, ""

    def can_trade(self, symbol: str | None = None, strategy: str | None = None) -> tuple[bool, str]:
        """
        Check if trading is currently allowed.

        Args:
            symbol: Trading symbol (optional)
            strategy: Strategy name (optional) - if provided, checks per-strategy limits and cooldowns

        Returns:
            Tuple of (can_trade: bool, reason: str)
        """
        # Reset daily loss trigger at start of new day
        today = datetime.now(timezone.utc).date()
        if self._last_reset_date != today:
            self._daily_loss_triggered = False
            self._last_reset_date = today

        # 1. Daily loss limit check
        if self._daily_loss_triggered:
            return False, "Daily loss limit already triggered — trading paused"

        daily_pnl = crud.get_daily_pnl()
        account = self.mt5.get_account_info()
        if not account:
            return False, "Cannot retrieve account info"

        balance = account["balance"]
        max_daily_loss = balance * (self.max_daily_loss_pct / 100)

        if abs(daily_pnl) >= max_daily_loss and daily_pnl < 0:
            self._daily_loss_triggered = True
            logger.critical(
                f"⛔ DAILY LOSS LIMIT HIT: ${daily_pnl:.2f} "
                f"(limit: -${max_daily_loss:.2f}) — TRADING PAUSED"
            )
            return False, f"Daily loss limit hit (${daily_pnl:.2f})"

        # 2. Max concurrent trades
        open_positions = self.mt5.get_open_positions(symbol)
        if len(open_positions) >= self.max_concurrent:
            return False, f"Max concurrent trades reached ({len(open_positions)}/{self.max_concurrent})"

        # 3. Strategy Isolation & Duplicate Protection
        if strategy:
            is_dup, dup_reason = self.check_duplicate_strategy(strategy, symbol)
            if is_dup:
                return False, dup_reason

            is_cool, cool_reason = self.check_cooldown(strategy)
            if is_cool:
                return False, cool_reason

        # 4. Free margin check
        margin = float(account.get("margin", 0.0) or 0.0)
        margin_level = account.get("margin_level")
        # In MetaTrader 5, margin_level is 0.0 when no positions are open (margin == 0).
        # Only evaluate margin_level if margin > 0.
        if margin > 0 and margin_level is not None and margin_level < self.min_free_margin_pct:
            return False, f"Margin level too low ({margin_level:.1f}% < {self.min_free_margin_pct}%)"

        free_margin = account.get("free_margin", account.get("margin_free", balance))
        free_margin_pct = (free_margin / balance * 100) if balance > 0 else 0
        if free_margin_pct < self.min_free_margin_pct:
            return False, f"Free margin too low ({free_margin_pct:.1f}%)"

        # 5. Spread check
        tick = self.mt5.get_current_tick(symbol)
        if tick and tick["spread"] > self.max_spread:
            return False, f"Spread too wide ({tick['spread']:.1f} > {self.max_spread} points)"

        # 6. Trading allowed on account
        if not account.get("trade_allowed", True):
            return False, "Trading not allowed on this account"

        # ── 7. Account-level guardian (kill switch, pauses, equity loss, drawdown) ──
        block = self.guardian.entry_block_reason(
            account=account,
            tick=tick,
            max_daily_loss_pct=self.max_daily_loss_pct,
            check_market=False,  # market hours / rollover are enforced by the bot loop
        )
        if block:
            self._drawdown_suspend = "drawdown" in block.lower()
            if self._drawdown_suspend:
                logger.critical(f"⛔ DRAWDOWN SUSPEND: {block}")
            return False, block
        dd_pct = self.guardian.drawdown_pct(account)
        if dd_pct >= float(self.guardian.params.get("drawdown_reduce_pct", 5.0)):
            logger.warning(f"⚠️ DRAWDOWN WARNING: {dd_pct:.1f}% below peak — position sizes will be halved")

        # ── 8. Strategy Suspension Check (Win-Rate Gating & Loss-Streak Cooldowns) ──
        from strategies.decision import learner_gating_enabled
        if strategy and self.trade_learner is not None and learner_gating_enabled(strategy):
            try:
                if self.trade_learner.is_strategy_suspended(strategy):
                    return False, f"Strategy '{strategy}' is SUSPENDED by win-rate gating (rolling win rate < 30%)"
            except Exception:
                pass

        return True, "All risk checks passed"

    def calculate_lot_size(
        self,
        entry_price: float,
        stop_loss: float,
        symbol: str | None = None,
        risk_modifier: float = 1.0,
        direction: str | None = None,
    ) -> float:
        """
        Calculate lot size so that hitting the stop loses at most
        ``balance * risk% * modifiers``.

        * Uses the broker's own profit calculator (``order_calc_profit``) when
          available, so contract size / tick value / account currency are exact.
        * Floors to the broker volume step (never rounds UP past the risk budget).
        * Returns 0.0 (trade rejected) when even the minimum lot would risk more
          than ``execution.max_min_lot_risk_multiple`` x the budget — this stops
          small accounts from silently over-leveraging.
        """
        account = self.mt5.get_account_info()
        if not account:
            logger.warning("Cannot get account info — using default lot size")
            return self.default_lot

        balance = float(account["balance"])
        risk_modifier = max(0.0, min(float(risk_modifier or 1.0), 1.5))

        # Risk amount in account currency
        risk_amount = balance * (self.max_risk_pct / 100) * risk_modifier

        # ── Account Drawdown Scaling (persisted peak) ────────────────
        drawdown_modifier = self.guardian.drawdown_size_modifier(account)
        if drawdown_modifier < 1.0:
            logger.info(
                f"Drawdown scaling active: {self.guardian.drawdown_pct(account):.1f}% drawdown "
                f"→ {int((1 - drawdown_modifier) * 100)}% position size reduction"
            )
        risk_amount *= drawdown_modifier

        # SL distance in price
        sl_distance = abs(entry_price - stop_loss)
        if sl_distance == 0:
            logger.warning("SL distance is 0 — using default lot size")
            return self.default_lot

        # Get symbol info for contract size and pip value
        symbol_info = self.mt5.get_symbol_info(symbol)
        if not symbol_info:
            return self.default_lot

        contract_size = symbol_info.get("trade_contract_size", 100)
        point = symbol_info.get("point", 0.01)
        volume_step = symbol_info.get("volume_step", 0.01) or 0.01
        volume_min = symbol_info.get("volume_min", 0.01) or 0.01
        volume_max = symbol_info.get("volume_max", 100)

        # Money lost per 1.0 lot at the stop — broker-exact if possible
        loss_per_lot = None
        if direction:
            exact = self.mt5.calc_loss_for_volume(direction, 1.0, entry_price, stop_loss, symbol)
            if _is_number(exact) and exact > 0:
                loss_per_lot = float(exact)
        if loss_per_lot is None:
            pip_value_per_lot = contract_size * point
            if pip_value_per_lot == 0:
                return self.default_lot
            loss_per_lot = (sl_distance / point) * pip_value_per_lot

        raw_lot = risk_amount / loss_per_lot

        # Minimum-lot over-risk guard
        max_multiple = float(get_settings().execution_params.get("max_min_lot_risk_multiple", 2.0) or 0)
        if raw_lot < volume_min and max_multiple > 0 and risk_amount > 0:
            min_lot_risk = loss_per_lot * volume_min
            if min_lot_risk > risk_amount * max_multiple:
                logger.warning(
                    f"Position sizing: minimum lot {volume_min} would risk ${min_lot_risk:.2f}, "
                    f"{min_lot_risk / risk_amount:.1f}x the ${risk_amount:.2f} budget — trade skipped"
                )
                return 0.0

        # Apply constraints
        account_max_lot = self.effective_max_lot(balance)
        effective_max_lot = account_max_lot
        if drawdown_modifier < 1.0:
            effective_max_lot = max(volume_min, round(account_max_lot * drawdown_modifier, 2))

        lot_size = max(volume_min, raw_lot)
        lot_size = min(volume_max, lot_size)
        lot_size = min(effective_max_lot, lot_size)

        # Floor to volume step (rounding up could exceed the risk budget)
        steps = int((lot_size + 1e-9) / volume_step)
        lot_size = round(max(volume_min, steps * volume_step), 2)

        logger.info(
            f"Position sizing: balance=${balance:.2f} risk={self.max_risk_pct}% "
            f"SL_dist={sl_distance:.2f} → {lot_size} lots "
            f"(budget=${risk_amount:.2f}, at-risk=${loss_per_lot * lot_size:.2f}, modifier={risk_modifier:.2f})"
        )

        return lot_size

    def validate_trade(
        self,
        direction: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        lot_size: float,
        symbol: str | None = None,
    ) -> tuple[bool, str]:
        """
        Final validation before executing a trade.

        Args:
            direction: BUY or SELL
            entry_price: Expected entry price
            stop_loss: Stop loss price
            take_profit: Take profit price
            lot_size: Proposed lot size
            symbol: Trading symbol

        Returns:
            Tuple of (valid: bool, reason: str)
        """
        # 1. SL and TP must be set
        if stop_loss == 0:
            return False, "Stop loss must be set"

        if take_profit == 0:
            return False, "Take profit must be set"

        # 2. SL must be on correct side
        if direction == "BUY":
            if stop_loss >= entry_price:
                return False, f"BUY SL ({stop_loss}) must be below entry ({entry_price})"
            if take_profit <= entry_price:
                return False, f"BUY TP ({take_profit}) must be above entry ({entry_price})"
        elif direction == "SELL":
            if stop_loss <= entry_price:
                return False, f"SELL SL ({stop_loss}) must be above entry ({entry_price})"
            if take_profit >= entry_price:
                return False, f"SELL TP ({take_profit}) must be below entry ({entry_price})"

        # 3. Risk-reward ratio must be at least 1:1
        sl_distance = abs(entry_price - stop_loss)
        tp_distance = abs(entry_price - take_profit)
        rr_ratio = tp_distance / sl_distance if sl_distance > 0 else 0

        if rr_ratio < 1.0:
            return False, f"Risk-reward ratio too low ({rr_ratio:.2f} < 1.0)"

        # 4. Lot size must be valid
        if lot_size <= 0:
            return False, "Lot size must be positive"
        max_allowed = self.effective_max_lot()
        if lot_size > max_allowed + 1e-9:
            return False, f"Lot size ({lot_size}) exceeds max ({max_allowed})"

        # 5. Check minimum stops level
        symbol_info = self.mt5.get_symbol_info(symbol)
        if symbol_info:
            stops_level = symbol_info.get("trade_stops_level", 0) * symbol_info.get("point", 0.01)
            if sl_distance < stops_level:
                return False, f"SL distance ({sl_distance:.2f}) below broker minimum ({stops_level:.2f})"

        return True, "Trade validated successfully"

    # ── Portfolio exposure ──────────────────────────────────────────────
    #
    # Every strategy trades the same instrument, so a scalp, a day trade and a
    # swing all long gold are ONE bet sized three times. The live record showed
    # exactly this: 101 of 132 trades were same-direction re-entries within an
    # hour, and they produced ~90% of the losses.

    @property
    def max_positions_per_direction(self) -> int:
        return int(get_settings().risk_params.get("max_positions_per_direction", 2))

    @property
    def max_total_risk_pct(self) -> float:
        return float(get_settings().risk_params.get("max_total_risk_pct", 4.0))

    def position_risk_amount(self, pos: dict) -> float:
        """Money lost if this position's stop is hit (0 once the stop protects entry)."""
        entry = float(pos.get("price_open", 0.0) or 0.0)
        sl = float(pos.get("sl", 0.0) or 0.0)
        direction = pos.get("type", "BUY")
        volume = float(pos.get("volume", 0.0) or 0.0)
        if not sl or not entry or volume <= 0:
            # No stop = unbounded risk; count it as a full per-trade budget
            account = self.mt5.get_account_info() or {}
            return float(account.get("balance", 0.0)) * self.max_risk_pct / 100
        if (direction == "BUY" and sl >= entry) or (direction == "SELL" and sl <= entry):
            return 0.0
        exact = None
        try:
            exact = self.mt5.calc_loss_for_volume(direction, volume, entry, sl)
        except Exception:
            pass
        if _is_number(exact) and exact > 0:
            return float(exact)
        info = self.mt5.get_symbol_info() or {}
        return abs(entry - sl) * float(info.get("trade_contract_size", 100) or 100) * volume

    def _own_positions(self, symbol: str | None = None) -> list[dict]:
        getter = getattr(self.mt5, "get_managed_positions", None)
        try:
            positions = getter() if callable(getter) else self.mt5.get_open_positions(symbol)
        except Exception:
            positions = self.mt5.get_open_positions(symbol)
        return positions if isinstance(positions, list) else []

    def check_exposure(self, direction: str, new_risk_amount: float, symbol: str | None = None) -> tuple[bool, str]:
        """Reject entries that would stack the same bet or exceed the total open-risk budget."""
        positions = self._own_positions(symbol)
        same_side = [p for p in positions if p.get("type") == direction]
        if len(same_side) >= self.max_positions_per_direction:
            return False, (f"Exposure cap: {len(same_side)} {direction} position(s) already open "
                           f"(max {self.max_positions_per_direction} per direction)")

        account = self.mt5.get_account_info() or {}
        balance = float(account.get("balance", 0.0) or 0.0)
        if balance <= 0:
            return True, ""
        open_risk = sum(self.position_risk_amount(p) for p in positions)
        budget = balance * self.max_total_risk_pct / 100
        if open_risk + max(0.0, new_risk_amount) > budget:
            return False, (f"Exposure cap: open risk ${open_risk:,.2f} + new ${new_risk_amount:,.2f} "
                           f"> {self.max_total_risk_pct}% budget (${budget:,.2f})")
        return True, ""

    def check_conflicting_positions(
        self,
        direction: str,
        symbol: str | None = None,
    ) -> bool:
        """Check if there's already an opposing position open."""
        positions = self.mt5.get_open_positions(symbol)
        for pos in positions:
            if pos["type"] != direction:
                logger.warning(
                    f"Conflicting position found: existing {pos['type']} "
                    f"vs proposed {direction}"
                )
                return True
        return False
