"""
Backtest the live strategies on exported MT5 history (see backtesting/engine.py).

    python scripts/export_history.py                       # once, to get data
    python scripts/backtest.py                             # all strategies, active mode
    python scripts/backtest.py --strategies scalping --mode safe
    python scripts/backtest.py --start 2025-01-01 --set day_trading.risk_reward_ratio=2.5

``--set section.key=value`` overrides trading_params.yaml IN MEMORY only (the
file is never written), so variants can be compared without touching the
live configuration. Results (trades CSV + JSON summary) go to data/backtests/.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from loguru import logger  # noqa: E402

from config.settings import DATA_DIR, get_settings  # noqa: E402

OUT_DIR = DATA_DIR / "backtests"

# Default look-back per strategy (bounded by available history)
DEFAULT_START = {"scalping": None, "day_trading": "2023-01-01", "swing_trading": "2016-01-01",
                 "trend_pullback": "2005-01-01", "trend_pullback_fast": "2018-07-01",
                 "sr_retest": "2018-07-01", "icc": "2018-07-01"}


def _apply_overrides(mode: str | None, sets: list[str]):
    s = get_settings()
    if mode:
        s.trading_params["active_mode"] = mode
    for item in sets:
        key, _, raw = item.partition("=")
        path = key.strip().split(".")
        node = s.trading_params
        for p in path[:-1]:
            node = node.setdefault(p, {})
        node[path[-1]] = yaml.safe_load(raw)


def _worker(args: tuple) -> tuple[str, list[dict]]:
    name, start, end, mode, sets, spread, attention = args
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    _apply_overrides(mode, sets)

    from backtesting.engine import BacktestConfig, load_history, run_strategy
    from strategies.decision import CONTEXT_FRAMES, STRATEGY_FRAMES

    symbol = get_settings().symbol
    tf, htf = STRATEGY_FRAMES[name]
    frames = {t: load_history(symbol, t) for t in {tf, htf, "H1", "H4", *CONTEXT_FRAMES.get(name, ())}}
    trades = run_strategy(
        name, frames,
        start=pd.Timestamp(start, tz="UTC") if start else None,
        end=pd.Timestamp(end, tz="UTC") if end else None,
        config=BacktestConfig(spread=spread),
        use_attention=attention,
    )
    from dataclasses import asdict
    return name, [asdict(t) for t in trades]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategies", default="scalping,trend_pullback,trend_pullback_fast")
    ap.add_argument("--start", default=None, help="UTC date; default depends on strategy")
    ap.add_argument("--end", default=None)
    ap.add_argument("--mode", default=None, help="safe | moderate | aggressive (default: active mode)")
    ap.add_argument("--set", action="append", default=[], help="section.key=value (in-memory override)")
    ap.add_argument("--spread", type=float, default=0.30, help="round-trip spread in $ (default 0.30)")
    ap.add_argument("--no-attention", action="store_true")
    ap.add_argument("--tag", default="", help="label for the output files")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    _apply_overrides(args.mode, args.set)
    mode = get_settings().active_mode

    names = [n.strip() for n in args.strategies.split(",") if n.strip()]
    jobs = [(n, args.start or DEFAULT_START.get(n), args.end, args.mode, args.set, args.spread, not args.no_attention)
            for n in names]

    from backtesting.engine import SimTrade, split_in_out_of_sample, summarize, summarize_by

    t0 = time.time()
    results: dict[str, list[SimTrade]] = {}
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        for name, rows in ex.map(_worker, jobs):
            results[name] = [SimTrade(**r) for r in rows]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    report = {"mode": mode, "overrides": args.set, "spread": args.spread, "strategies": {}}

    print(f"\n=== Backtest | mode={mode} | spread=${args.spread} | overrides={args.set or 'none'} ===")
    hdr = f"{'strategy':<14}{'period':<25}{'n':>5}{'win%':>7}{'avgW':>7}{'avgL':>7}{'E[R]':>8}{'totR':>8}{'PF':>6}{'maxDD':>7}{'t':>6}"
    print(hdr)
    print("-" * len(hdr))
    for name in names:
        trades = results.get(name, [])
        ins, oos = split_in_out_of_sample(trades)
        rep = {
            "all": summarize(trades),
            "in_sample": summarize(ins),
            "out_of_sample": summarize(oos),
            "by_year": summarize_by(trades, lambda t: t.entry_time[:4]),
            "by_direction": summarize_by(trades, lambda t: t.direction),
            "by_exit": summarize_by(trades, lambda t: t.exit_reason),
        }
        report["strategies"][name] = rep
        period = f"{trades[0].entry_time[:10]}..{trades[-1].entry_time[:10]}" if trades else "-"
        for label, s in (("ALL", rep["all"]), ("  in-sample", rep["in_sample"]), ("  out-of-sample", rep["out_of_sample"])):
            if not s.get("trades"):
                print(f"{name if label == 'ALL' else label:<14}{'(no trades)':<25}")
                continue
            print(f"{(name if label == 'ALL' else label):<14}{(period if label == 'ALL' else ''):<25}"
                  f"{s['trades']:>5}{s['win_rate']:>7}{s['avg_win_r']:>7}{s['avg_loss_r']:>7}"
                  f"{s['expectancy_r']:>8}{s['total_r']:>8}{s['profit_factor']:>6}{s['max_drawdown_r']:>7}{s['t_stat']:>6}")
        if trades:
            pd.DataFrame([t.__dict__ for t in trades]).to_csv(OUT_DIR / f"{stamp}{tag}_{name}.csv", index=False)

    with open(OUT_DIR / f"{stamp}{tag}_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nE[R] = average trade in risk units (must be > 0 after costs). t > 2 ≈ unlikely to be luck.")
    print(f"Saved to {OUT_DIR} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
