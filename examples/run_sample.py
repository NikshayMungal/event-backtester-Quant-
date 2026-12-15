"""Run an SMA crossover backtest and print metrics next to buy-and-hold.

Usage:
    python examples/run_sample.py              # SPY daily data via yfinance (cached)
    python examples/run_sample.py --synthetic  # seeded random-walk data, no network
"""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtester import metrics  # noqa: E402
from backtester.data_handler import HistoricalDataHandler  # noqa: E402
from backtester.engine import Engine  # noqa: E402
from backtester.execution import CostModel, ExecutionHandler  # noqa: E402
from backtester.portfolio import Portfolio  # noqa: E402
from backtester.strategy import SmaCrossover  # noqa: E402

HERE = Path(__file__).parent
CACHE_DIR = HERE / "data"
COLS = ["open", "high", "low", "close", "volume"]
INITIAL_CASH = 100_000.0


def synthetic_data(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Seeded geometric random walk with overnight gaps. Not real prices."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    prev = np.concatenate([[100.0], close[:-1]])
    open_ = prev * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    volume = rng.integers(5_000_000, 20_000_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def load_yfinance(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Adjusted OHLCV from Yahoo, cached to examples/data/ after the first download."""
    cache = CACHE_DIR / f"{symbol}_{start}_{end}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    import yfinance as yf

    # auto_adjust=True adjusts open/high/low/close consistently for splits and dividends
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"no data returned for {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[COLS].dropna()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    CACHE_DIR.mkdir(exist_ok=True)
    df.to_csv(cache)
    return df


def get_data(args) -> tuple[str, pd.DataFrame]:
    if not args.synthetic:
        try:
            return args.symbol, load_yfinance(args.symbol, args.start, args.end)
        except Exception as exc:  # network, missing package, empty result
            print(f"!! Could not load real data ({exc}). Using synthetic data instead.\n")
    return "SYNTH", synthetic_data()


def run_backtest(symbol: str, df: pd.DataFrame, fast: int, slow: int) -> dict:
    events: deque = deque()
    data = HistoricalDataHandler({symbol: df}, events)
    strategy = SmaCrossover(data, events, fast=fast, slow=slow, long_only=True)
    # 0.5 keeps cash positive when the next open gaps up (see README limitations)
    portfolio = Portfolio(events, initial_cash=INITIAL_CASH, position_fraction=0.5)
    costs = CostModel(
        commission_per_share=0.005, min_commission=1.0,
        spread_bps=2.0, slippage_bps=1.0, impact_coeff=0.1,
    )
    execution = ExecutionHandler(events, costs=costs, fill_on="next_open",
                                 participation_limit=0.05)
    return Engine(data, strategy, portfolio, execution, events).run()


def fmt(x: float, pct: bool = False) -> str:
    if x != x:  # NaN
        return "n/a"
    return f"{x:.2%}" if pct else f"{x:,.2f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default="SPY")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()

    symbol, df = get_data(args)
    print(f"Data: {symbol}, {len(df)} bars, {df.index[0].date()} to {df.index[-1].date()}")
    print(f"Strategy: SMA crossover fast={args.fast} slow={args.slow}, long-only\n")

    res = run_backtest(symbol, df, args.fast, args.slow)
    strat = metrics.summary(res)

    # Buy-and-hold benchmark: fully invested from the first close, no costs
    bh_curve = INITIAL_CASH * df["close"] / df["close"].iloc[0]
    bench = metrics.summary({"equity_curve": bh_curve, "trade_log": None})

    rows = [
        ("Total return", "total_return", True),
        ("Annualized return", "annualized_return", True),
        ("Annualized volatility", "annualized_volatility", True),
        ("Sharpe (rf=0)", "sharpe", False),
        ("Sortino (rf=0)", "sortino", False),
        ("Max drawdown", "max_drawdown", True),
        ("Max drawdown (bars)", "max_drawdown_bars", False),
        ("Win rate", "win_rate", True),
        ("Profit factor", "profit_factor", False),
        ("Turnover (x avg equity)", "turnover", False),
        ("Fills", "num_fills", False),
    ]
    print(f"{'Metric':<26}{'Strategy':>14}{'Buy & hold':>14}")
    print("-" * 54)
    for label, key, pct in rows:
        print(f"{label:<26}{fmt(strat[key], pct):>14}{fmt(bench[key], pct):>14}")
    print(f"\nCommissions paid: ${res['total_commissions']:,.2f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    res["equity_curve"].plot(ax=ax, label="SMA crossover (after costs)")
    bh_curve.plot(ax=ax, label="Buy & hold (no costs)", alpha=0.7)
    ax.set_title(f"{symbol}: SMA({args.fast}/{args.slow}) vs buy & hold")
    ax.set_ylabel("Equity ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    out = HERE / "equity_curve.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved plot to {out}")


if __name__ == "__main__":
    main()