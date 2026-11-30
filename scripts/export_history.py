"""
Export MT5 candle history to CSV for offline backtesting.

Read-only: attaches to the already-running (already logged-in) terminal,
copies candles, and disconnects this process only. It never sends orders and
does not interfere with a live bot running in another process.

Usage:
    python scripts/export_history.py                 # M5/M15/H1/H4/D1, max bars
    python scripts/export_history.py --bars 50000
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import MetaTrader5 as mt5  # noqa: E402
import pandas as pd  # noqa: E402

from config.settings import get_settings, DATA_DIR  # noqa: E402

HISTORY_DIR = DATA_DIR / "history"

TF = {
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", type=int, default=200_000)
    ap.add_argument("--timeframes", default="M5,M15,H1,H4,D1")
    args = ap.parse_args()

    settings = get_settings()
    kwargs = {"path": settings.mt5.path} if settings.mt5.path else {}
    if not mt5.initialize(**kwargs):
        print(f"MT5 initialize failed: {mt5.last_error()}")
        return 1
    try:
        symbol = settings.symbol
        mt5.symbol_select(symbol, True)
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        for name in [t.strip().upper() for t in args.timeframes.split(",") if t.strip()]:
            rates = None
            # Terminals cap history at "Max bars in chart"; step down until it answers.
            for n in (args.bars, 100_000, 50_000, 20_000):
                if n > args.bars:
                    continue
                rates = mt5.copy_rates_from_pos(symbol, TF[name], 0, n)
                if rates is not None and len(rates):
                    break
            if rates is None or not len(rates):
                print(f"{name}: no data ({mt5.last_error()})")
                continue
            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
            df = df.rename(columns={"tick_volume": "volume"})
            out = HISTORY_DIR / f"{symbol}_{name}.csv"
            df.to_csv(out, index=False)
            print(f"{name}: {len(df):>7} bars  {df['time'].iloc[0]} -> {df['time'].iloc[-1]}  -> {out.name}")
    finally:
        mt5.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
