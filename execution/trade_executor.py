"""
Trade Executor — MT5 Order Management

Handles the full lifecycle of trade execution:
- Opening trades with proper SL/TP (re-anchored to the live price at send time)
- Partial closes
- Position modifications
- Order logging to database
- Feeding closed-trade results into the account guardian (loss-streak breaker)
"""

import re
from datetime import datetime, timezone
from typing import Optional

from loguru import logger

from core.mt5_connector import MT5Connector
from config.settings import get_settings
from database import crud
from execution.risk_manager import RiskManager
from strategies.base_strategy import TradingSignal, SignalDirection

# How many sync cycles to wait for MT5 deal history before giving up and
# recording an externally-closed trade with best-effort data.
_MAX_DEAL_LOOKUP_ATTEMPTS = 6


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class TradeExecutor:
    """
    Executes trades through MT5 with full risk management validation.

    Every trade passes through: Risk Check → Price Re-anchor → Sizing →
    Validation → Execution → Logging.
    """

    def __init__(self, mt5: MT5Connector, risk_manager: RiskManager):
        self.mt5 = mt5
        self.risk = risk_manager
        self._magic_number = get_settings().magic_number  # Bot identifier for MT5 orders
        self._deal_lookup_attempts: dict[int, int] = {}

    # ── Helpers ──────────────────────────────────────────────────────────

    def _record_rejection(self, signal: TradingSignal, direction: str, reason: str,
                          confluence_score: float, sentiment_score: float, price: float | None = None):
        try:
            crud.create_signal(
                direction=direction,
                strategy=signal.strategy,
                timeframe=signal.timeframe,
                confluence_score=confluence_score,
                technical_score=signal.technical_score,
                sentiment_score=sentiment_score,
                was_executed=False,
                rejection_reason=reason,
                price_at_signal=price if price is not None else signal.entry_price,
            )
        except Exception as e:
            logger.debug(f"Could not journal rejected signal: {e}")

    def _record_guardian_result(self, profit: float):
        guardian = getattr(self.risk, "guardian", None)
        record = getattr(guardian, "record_trade_result", None)
        if callable(record) and _is_number(profit):
            try:
                record(float(profit))
            except Exception as e:
                logger.debug(f"Guardian result hook failed: {e}")

    def reanchor_to_market(self, signal: TradingSignal, tick: Optional[dict]) -> tuple[bool, str, float, float, float]:
        """
        Strategies compute SL/TP from the last candle close, but a market order
        fills at the live ask/bid. Shift SL/TP so the *distances* (and so the
        risk:reward) are preserved relative to the real fill price, and refuse
        the trade if price has already run away from the setup.

        Returns (ok, reason, entry, stop_loss, take_profit).
        """
        entry, sl, tp = signal.entry_price, signal.stop_loss, signal.take_profit
        if not tick or not _is_number(tick.get("ask")) or not _is_number(tick.get("bid")):
            return True, "no live tick — using signal prices", entry, sl, tp

        direction = signal.direction.value
        live = float(tick["ask"]) if direction == "BUY" else float(tick["bid"])
        sl_dist = abs(entry - sl)
        tp_dist = abs(tp - entry)
        if sl_dist <= 0 or tp_dist <= 0:
            return True, "signal has no SL/TP distance", entry, sl, tp

        drift = live - entry
        adverse_or_chasing = abs(drift)
        max_frac = float(get_settings().execution_params.get("max_entry_drift_sl_fraction", 0.35) or 0)
        if max_frac > 0 and adverse_or_chasing > max_frac * sl_dist:
            return (
                False,
                f"Price drifted {adverse_or_chasing:.2f} from setup ({adverse_or_chasing / sl_dist:.0%} of SL distance)",
                entry, sl, tp,
            )

        if direction == "BUY":
            new_sl, new_tp = live - sl_dist, live + tp_dist
        else:
            new_sl, new_tp = live + sl_dist, live - tp_dist
        return True, "re-anchored to live price", round(live, 2), round(new_sl, 2), round(new_tp, 2)

    # ── Entry ────────────────────────────────────────────────────────────

    def execute_signal(
        self,
        signal: TradingSignal,
        confluence_score: float = 0.0,
        sentiment_score: float = 0.0,
        ai_prediction: str = "",
        ai_confidence: float = 0.0,
        regime: str = "",
        risk_modifier: float = 1.0,
    ) -> Optional[dict]:
        """
        Execute a trading signal after full risk validation.

        Returns:
            Trade result dict or None if rejected.
        """
        if signal.direction == SignalDirection.HOLD:
            logger.debug("Signal is HOLD — skipping execution")
            return None

        direction = signal.direction.value  # "BUY" or "SELL"
        symbol = None  # Uses default from settings

        # ── 1. Risk Check ────────────────────────────────────────────────
        can_trade, reason = self.risk.can_trade(symbol, strategy=signal.strategy)
        if not can_trade:
            logger.warning(f"Risk check failed: {reason}")
            self._record_rejection(signal, direction, reason, confluence_score, sentiment_score)
            return None

        # ── 2. Check Conflicting Positions ───────────────────────────────
        if self.risk.check_conflicting_positions(direction, symbol):
            reason = f"Conflicting {direction} position already open"
            logger.warning(reason)
            self._record_rejection(signal, direction, reason, confluence_score, sentiment_score)
            return None

        # ── 3. Re-anchor SL/TP to the live price ─────────────────────────
        tick = self.mt5.get_current_tick(symbol)
        ok, anchor_reason, entry_price, stop_loss, take_profit = self.reanchor_to_market(signal, tick)
        if not ok:
            logger.warning(f"Entry skipped: {anchor_reason}")
            self._record_rejection(signal, direction, anchor_reason, confluence_score, sentiment_score)
            return None

        # ── 4. Calculate Position Size ───────────────────────────────────
        lot_size = self.risk.calculate_lot_size(
            entry_price=entry_price,
            stop_loss=stop_loss,
            symbol=symbol,
            risk_modifier=risk_modifier,
            direction=direction,
        )

        # ── 5. Validate Trade ────────────────────────────────────────────
        valid, validation_reason = self.risk.validate_trade(
            direction=direction,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            lot_size=lot_size,
            symbol=symbol,
        )

        if not valid:
            logger.warning(f"Trade validation failed: {validation_reason}")
            self._record_rejection(signal, direction, validation_reason, confluence_score, sentiment_score, entry_price)
            return None

        # ── 5b. Portfolio exposure (same-direction stacking / total open risk) ──
        ok_exposure, exposure_reason = True, ""
        if isinstance(self.risk, RiskManager):
            new_risk = self.risk.position_risk_amount({
                "price_open": entry_price, "sl": stop_loss, "type": direction, "volume": lot_size,
            })
            ok_exposure, exposure_reason = self.risk.check_exposure(direction, new_risk, symbol)
        if not ok_exposure:
            logger.warning(exposure_reason)
            self._record_rejection(signal, direction, exposure_reason, confluence_score, sentiment_score, entry_price)
            return None

        # ── 6. Execute Trade ─────────────────────────────────────────────
        comment = f"{signal.strategy}|conf={confluence_score:.0f}"

        result = self.mt5.send_market_order(
            order_type=direction,
            symbol=symbol,
            volume=lot_size,
            sl=stop_loss,
            tp=take_profit,
            comment=comment,
            magic=self._magic_number,
        )

        if result is None or result.get("retcode") != 10009:  # TRADE_RETCODE_DONE
            error_msg = result.get("comment", "Unknown error") if result else "No response"
            logger.error(f"Trade execution failed: {error_msg}")
            self._record_rejection(signal, direction, f"Execution error: {error_msg}",
                                   confluence_score, sentiment_score, entry_price)
            return None

        # ── 7. Record Trade ──────────────────────────────────────────────
        actual_price = result.get("price") or entry_price
        ticket = result.get("order", 0)
        slippage = round(float(actual_price) - float(entry_price), 2) if _is_number(actual_price) else 0.0

        crud.create_trade(
            ticket=ticket,
            order_type=direction,
            strategy=signal.strategy,
            volume=lot_size,
            entry_price=actual_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confluence_score=confluence_score,
            sentiment_score=sentiment_score,
            ai_prediction=ai_prediction,
            ai_confidence=ai_confidence,
            regime=regime,
            comment=comment,
        )

        crud.create_signal(
            direction=direction,
            strategy=signal.strategy,
            timeframe=signal.timeframe,
            confluence_score=confluence_score,
            technical_score=signal.technical_score,
            sentiment_score=sentiment_score,
            was_executed=True,
            price_at_signal=actual_price,
        )

        # Record trade timestamp for cooldown tracking
        self.risk.record_trade_execution(strategy=signal.strategy)

        logger.success(
            f"🎯 TRADE EXECUTED | {direction} {lot_size} lots @ {actual_price} | "
            f"SL: {stop_loss} | TP: {take_profit} | "
            f"Strategy: {signal.strategy} | Confluence: {confluence_score:.0f} | Slippage: {slippage:+.2f}"
        )

        return {
            "ticket": ticket,
            "direction": direction,
            "volume": lot_size,
            "entry_price": actual_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "strategy": signal.strategy,
            "confluence_score": confluence_score,
            "slippage": slippage,
        }

    # ── Exits ────────────────────────────────────────────────────────────

    def close_trade(self, ticket: int, reason: str = "manual") -> bool:
        """Close a specific trade and update records."""
        positions = self.mt5.get_open_positions()
        position = next((p for p in positions if p["ticket"] == ticket), None)

        if not position:
            logger.warning(f"Position {ticket} not found")
            return False

        clean_reason = re.sub(r'[^a-zA-Z0-9_]', '_', str(reason))[:20]
        success = self.mt5.close_position(ticket, comment=f"c_{clean_reason}")

        if success:
            deal_info = self.mt5.get_closed_deal_info(ticket)
            if deal_info:
                exit_price = deal_info["exit_price"]
                profit = deal_info["profit"]
                swap = deal_info["swap"]
                commission = deal_info.get("commission", 0.0)
                closed_at = deal_info.get("time")
            else:
                exit_price = position["price_current"]
                profit = position["profit"]
                swap = position["swap"]
                commission = 0.0
                closed_at = None

            crud.close_trade(
                ticket=ticket,
                exit_price=exit_price,
                profit=profit,
                swap=swap,
                commission=commission,
                closed_at=closed_at,
            )
            logger.info(
                f"Trade {ticket} closed | P&L: ${profit:+.2f} | Reason: {reason}"
            )
            self._record_guardian_result(float(profit) + float(swap or 0) + float(commission or 0))
            try:
                from ai.trade_learner import trade_learner
                trade_obj = crud.get_trade_by_ticket(ticket)
                resolved_strat = trade_obj.strategy if (trade_obj and getattr(trade_obj, "strategy", None)) else None
                if not resolved_strat:
                    raw_comment = position.get("comment", "")
                    resolved_strat = raw_comment.split("|")[0].replace("c_", "").replace("close_", "") if raw_comment else "scalping"
                for s_valid in ("trend_pullback", "scalping", "day_trading", "swing_trading"):
                    if s_valid in resolved_strat:
                        resolved_strat = s_valid
                        break
                else:
                    resolved_strat = "scalping"

                account_info = self.mt5.get_account_info() or {}
                trade_learner.on_trade_closed({
                    "ticket": ticket,
                    "strategy": resolved_strat,
                    "direction": position.get("type", "BUY"),
                    "profit": profit,
                    "swap": swap,
                    "commission": commission,
                    "reason": reason,
                    "opened_at": getattr(trade_obj, "opened_at", None) if trade_obj else None,
                    "closed_at": closed_at,
                    "volume": getattr(trade_obj, "volume", None) or position.get("volume", 0.01),
                    "entry_price": position.get("price_open") or getattr(trade_obj, "entry_price", 0.0),
                    "exit_price": exit_price,
                    "stop_loss": getattr(trade_obj, "stop_loss", None) or position.get("sl", 0.0),
                    "take_profit": getattr(trade_obj, "take_profit", None) or position.get("tp", 0.0),
                    "balance": float(account_info.get("balance", 1000.0)),
                    "equity": float(account_info.get("equity", 1000.0)),
                    "regime": getattr(trade_obj, "regime", "RANGING") if trade_obj else "RANGING",
                    "confluence_score": getattr(trade_obj, "confluence_score", 75.0) if trade_obj else 75.0,
                    "sentiment_score": getattr(trade_obj, "sentiment_score", 0.0) if trade_obj else 0.0,
                    "ai_prediction": getattr(trade_obj, "ai_prediction", "") if trade_obj else "",
                    "user_mode": get_settings().active_mode,
                })
            except Exception as e:
                logger.warning(f"TradeLearner hook warning for #{ticket}: {e}")

        return success

    def close_partial(self, ticket: int, close_pct: float = 50.0) -> bool:
        """Close a percentage of a position."""
        positions = self.mt5.get_open_positions()
        position = next((p for p in positions if p["ticket"] == ticket), None)

        if not position:
            return False

        close_volume = round(position["volume"] * (close_pct / 100), 2)
        if close_volume < 0.01:
            close_volume = 0.01

        return self.mt5.close_position(
            ticket,
            volume=close_volume,
            comment=f"partial_{close_pct:.0f}pct",
        )

    def sync_positions(self) -> list[dict]:
        """
        Sync open MT5 positions with database records.
        Detect externally closed positions, fetch exact deal history, and return closed events.

        If MT5 has not yet published the closing deal, the trade stays open in
        the DB and is retried on the next cycles (instead of being recorded as
        a fake $0 / entry-price close that corrupted stats and learning).
        """
        db_open_trades = crud.get_open_trades()
        mt5_positions = self.mt5.get_open_positions()
        mt5_tickets = {p["ticket"] for p in mt5_positions}

        closed_events = []
        for trade in db_open_trades:
            if trade.ticket in mt5_tickets:
                self._deal_lookup_attempts.pop(trade.ticket, None)
                continue

            try:
                deal_info = self.mt5.get_closed_deal_info(trade.ticket)
                if deal_info:
                    exit_price = deal_info["exit_price"]
                    profit = deal_info["profit"]
                    swap = deal_info["swap"]
                    commission = deal_info.get("commission", 0.0)
                    reason = deal_info.get("comment", "SL/TP hit") or "SL/TP hit"
                    closed_at = deal_info.get("time")
                else:
                    attempts = self._deal_lookup_attempts.get(trade.ticket, 0) + 1
                    self._deal_lookup_attempts[trade.ticket] = attempts
                    if attempts < _MAX_DEAL_LOOKUP_ATTEMPTS:
                        logger.debug(
                            f"Position {trade.ticket} closed but deal history not available yet "
                            f"(attempt {attempts}/{_MAX_DEAL_LOOKUP_ATTEMPTS})"
                        )
                        continue
                    logger.warning(
                        f"Position {trade.ticket} closed externally and no deal history found — "
                        f"recording with unknown P&L"
                    )
                    exit_price = trade.entry_price
                    profit = 0.0
                    swap = 0.0
                    commission = 0.0
                    reason = "Closed externally (deal history unavailable)"
                    closed_at = None

                logger.info(f"Position {trade.ticket} closed externally — {reason}")
                self._deal_lookup_attempts.pop(trade.ticket, None)
                crud.close_trade(
                    ticket=trade.ticket,
                    exit_price=exit_price,
                    profit=profit,
                    swap=swap,
                    commission=commission,
                    closed_at=closed_at,
                )
                if deal_info:
                    self._record_guardian_result(float(profit) + float(swap or 0) + float(commission or 0))
                account_info = self.mt5.get_account_info() or {}
                closed_events.append({
                    "ticket": trade.ticket,
                    "symbol": getattr(trade, "symbol", "XAUUSD"),
                    "strategy": getattr(trade, "strategy", "scalping"),
                    "direction": trade.order_type,
                    "volume": getattr(trade, "volume", 0.01),
                    "entry_price": trade.entry_price,
                    "exit_price": exit_price,
                    "stop_loss": getattr(trade, "stop_loss", 0.0),
                    "take_profit": getattr(trade, "take_profit", 0.0),
                    "profit": profit,
                    "swap": swap,
                    "commission": commission,
                    "balance": float(account_info.get("balance", 1000.0)),
                    "equity": float(account_info.get("equity", 1000.0)),
                    "reason": reason,
                    "regime": getattr(trade, "regime", "RANGING"),
                    "confluence_score": getattr(trade, "confluence_score", 70.0),
                    "sentiment_score": getattr(trade, "sentiment_score", 0.0),
                    "ai_prediction": getattr(trade, "ai_prediction", ""),
                    "opened_at": getattr(trade, "opened_at", None),
                    "closed_at": closed_at,
                    "user_mode": get_settings().active_mode,
                })
            except Exception as e:
                logger.error(f"Failed to process externally closed position #{trade.ticket}: {e}")

        # Also sync any closed deals directly from MT5 broker history
        try:
            historical_deals = self.mt5.get_historical_trades(days=7)
            if historical_deals:
                crud.sync_mt5_deals(historical_deals)
        except Exception as e:
            logger.debug(f"Error syncing historical deals in sync_positions: {e}")

        return closed_events

    def close_position(self, ticket: int, comment: str = "manual") -> bool:
        """Alias for close_trade for compatibility."""
        return self.close_trade(ticket=ticket, reason=comment)

    def close_all_positions(self, symbol: str | None = None) -> int:
        """Close all open positions and update database records immediately."""
        positions = self.mt5.get_open_positions(symbol)
        closed_count = 0
        for pos in positions:
            if self.close_trade(pos["ticket"], reason="emergency_closeall"):
                closed_count += 1
        return closed_count
