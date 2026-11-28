"""
XAUUSD AI Trading Bot — Entry Point

Usage:
    python main.py              # Start the trading bot
    python main.py --train      # Train AI models first, then start
    python main.py --backtest   # Run backtesting only
    python main.py --dashboard  # Start web dashboard only
    python main.py --healthcheck  # Print live bot heartbeat & safety status (exit 1 if stale)
"""

import argparse
import asyncio
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from loguru import logger



_INSTANCE_SOCKET = None

def ensure_single_instance(port: int = 9015):
    """Ensure only one instance of the trading bot runs at a time."""
    global _INSTANCE_SOCKET
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(('127.0.0.1', port))
        _INSTANCE_SOCKET = s
        return s
    except OSError:
        logger.warning(
            "\n" + "=" * 70 + "\n"
            "⚠️  XAUUSD Trading Bot is ALREADY RUNNING in the background!\n"
            "    To prevent duplicate trades and Telegram conflicts, this new\n"
            "    instance will safely exit.\n"
            "    To restart cleanly, run 'stop_bot.bat' first, then 'run.bat'.\n"
            + "=" * 70
        )
        sys.exit(0)

def parse_args():
    parser = argparse.ArgumentParser(
        description="XAUUSD AI Trading Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train AI models before starting the bot",
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Train AI models and exit without starting the bot",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run backtesting only (no live trading)",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Start web dashboard only (no trading)",
    )
    parser.add_argument(
        "--telegram",
        action="store_true",
        help="Start interactive Telegram Command Center only (in standby mode)",
    )
    parser.add_argument(
        "--standby",
        action="store_true",
        help="Start bot in standby mode (Telegram active, trading paused until started via Telegram)",
    )
    parser.add_argument(
        "--healthcheck",
        action="store_true",
        help="Print the running bot's heartbeat and guardian status, exit 1 if stale",
    )
    return parser.parse_args()


def run_healthcheck(max_age_seconds: int = 180) -> int:
    """Read data/heartbeat.json written by the live bot. Exit code 0 = healthy."""
    import json
    from datetime import datetime, timezone
    from config.settings import DATA_DIR

    hb_path = DATA_DIR / "heartbeat.json"
    if not hb_path.exists():
        print("❌ No heartbeat file — the bot has not run yet (or data/ was cleared).")
        return 1
    try:
        hb = json.loads(hb_path.read_text(encoding="utf-8"))
        ts = datetime.fromisoformat(hb["time"])
        age = (datetime.now(timezone.utc) - ts).total_seconds()
    except Exception as e:
        print(f"❌ Heartbeat unreadable: {e}")
        return 1
    healthy = age <= max_age_seconds and hb.get("status") not in ("STOPPED", "ERROR")
    print(f"{'✅' if healthy else '❌'} status={hb.get('status')} cycle={hb.get('cycle')} age={age:.0f}s mode={hb.get('mode')}")
    if hb.get("block_reason"):
        print(f"   entries blocked: {hb['block_reason']}")
    guardian_file = DATA_DIR / "guardian_state.json"
    if guardian_file.exists():
        print(f"   guardian: {guardian_file.read_text(encoding='utf-8').strip()}")
    return 0 if healthy else 1


async def train_models():
    """Train AI models using historical data."""
    from core.mt5_connector import MT5Connector
    from ai.price_predictor import PricePredictor
    from ai.signal_classifier import SignalClassifier

    logger.info("=" * 60)
    logger.info("  Training AI Models")
    logger.info("=" * 60)

    mt5 = MT5Connector()
    if not mt5.connect():
        logger.error("Cannot connect to MT5 for training data")
        return

    try:
        from scripts.train_ai import run_training_pipeline
        # Reuse this connector — the training pipeline must not shut it down
        run_training_pipeline(count=10000, connector=mt5)

        # Optional LSTM if TensorFlow is installed
        try:
            import tensorflow
            df = mt5.get_rates(timeframe="H1", count=2000)
            if df is not None:
                lstm = PricePredictor()
                lstm.train(df, epochs=10)
        except Exception:
            pass

        logger.success("✅ AI models trained and ready for live execution")

    finally:
        mt5.disconnect()


def start_dashboard():
    """Start the web dashboard server."""
    import socket
    import uvicorn
    from config.settings import get_settings

    settings = get_settings()
    host = settings.dashboard.host
    port = settings.dashboard.port

    # Check if dashboard is already running
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        if s.connect_ex((host, port)) == 0:
            logger.warning(f"⚠️ Dashboard is already running on http://{host}:{port}! Opening browser or keeping existing instance.")
            return

    logger.info(f"Starting dashboard on http://{host}:{port}")

    uvicorn.run(
        "dashboard.app:app",
        host=host,
        port=port,
        reload=False,
    )


def run_telegram():
    """Start the full Trading Bot in Standby Mode with 2-way Telegram Command Center active."""
    ensure_single_instance()
    from core.bot import TradingBot

    logger.info("=" * 60)
    logger.info("  Starting XAUUSD Bot in Standby Mode (Telegram Controlled)")
    logger.info("=" * 60)

    bot = TradingBot(start_paused=True)
    asyncio.run(bot.start())


def run_backtest():
    """Run historical backtesting simulation."""
    from backtesting.backtester import Backtester
    from core.mt5_connector import MT5Connector

    logger.info("=" * 60)
    logger.info("  Starting XAUUSD Multi-Strategy Backtester")
    logger.info("=" * 60)

    bt = Backtester(initial_balance=10_000.0, lot_size=0.02)
    df = None

    # Try fetching real data from MT5 first if available
    try:
        mt5 = MT5Connector()
        if mt5.connect(max_retries=1, retry_delay=1):
            logger.info("Fetching real historical H1 data from MT5...")
            df = mt5.get_rates(timeframe="H1", count=2000)
            mt5.disconnect()
    except Exception as e:
        logger.debug(f"MT5 historical data fetch skipped: {e}")

    if df is None or len(df) < 500:
        logger.info("Using high-fidelity synthetic Gold benchmark data (1,500 candles)...")
        df = bt.generate_benchmark_data(bars=1500)

    bt.run(df)


def main():
    args = parse_args()

    if args.healthcheck:
        sys.exit(run_healthcheck())

    if args.dashboard:
        start_dashboard()
        return

    if args.telegram:
        run_telegram()
        return

    if args.backtest:
        run_backtest()
        return

    if args.train_only:
        asyncio.run(train_models())
        return

    if args.train:
        asyncio.run(train_models())

    # Start the live trading bot
    ensure_single_instance()
    from core.bot import TradingBot

    start_paused = getattr(args, "standby", False)
    bot = TradingBot(start_paused=start_paused)
    asyncio.run(bot.start())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Bot terminated by user")
        sys.exit(0)
