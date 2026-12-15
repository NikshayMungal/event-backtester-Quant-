from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAN = float("nan")


def returns(equity: pd.Series) -> pd.Series:
    """Simple per-bar returns."""
    return equity.pct_change().dropna()


def total_return(equity: pd.Series) -> float:
    return float(equity.iloc[-1] / equity.iloc[0] - 1)


def annualized_return(equity: pd.Series, periods_per_year: int = 252) -> float:
    """Compound growth rate, scaled from bars to years."""
    n = len(equity) - 1
    if n < 1:
        return 0.0
    growth = equity.iloc[-1] / equity.iloc[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (periods_per_year / n) - 1)


def annualized_volatility(rets: pd.Series, periods_per_year: int = 252) -> float:
    if len(rets) < 2:
        return 0.0
    return float(rets.std(ddof=1) * math.sqrt(periods_per_year))


def sharpe(rets: pd.Series, periods_per_year: int = 252, risk_free: float = 0.0) -> float:
    """Annualized Sharpe. risk_free is an annual rate. NaN if volatility is zero."""
    if len(rets) < 2:
        return NAN
    excess = rets - risk_free / periods_per_year
    sd = excess.std(ddof=1)
    if sd < 1e-12:
        return NAN
    return float(excess.mean() / sd * math.sqrt(periods_per_year))


def sortino(rets: pd.Series, periods_per_year: int = 252, risk_free: float = 0.0) -> float:
    """Like Sharpe, but divides by downside deviation. NaN if there is no downside."""
    if len(rets) < 2:
        return NAN
    excess = (rets - risk_free / periods_per_year).to_numpy()
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if downside < 1e-12:
        return NAN
    return float(excess.mean() / downside * math.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> tuple[float, int]:
    """(deepest peak-to-trough fall as a negative fraction, longest stretch in bars below a peak)."""
    dd = equity / equity.cummax() - 1
    longest = current = 0
    for v in dd.to_numpy():
        if v < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(dd.min()), longest


def _closed_pnls(trade_log: pd.DataFrame) -> pd.Series:
    """Realized PnL of fills that closed (part of) a position."""
    if trade_log is None or trade_log.empty or "realized_pnl" not in trade_log:
        return pd.Series(dtype=float)
    pnl = trade_log["realized_pnl"]
    return pnl[pnl != 0]


def win_rate(trade_log: pd.DataFrame) -> float:
    pnl = _closed_pnls(trade_log)
    if pnl.empty:
        return NAN
    return float((pnl > 0).mean())


def profit_factor(trade_log: pd.DataFrame) -> float:
    pnl = _closed_pnls(trade_log)
    profit = pnl[pnl > 0].sum()
    loss = -pnl[pnl < 0].sum()
    if loss == 0:
        return math.inf if profit > 0 else NAN
    return float(profit / loss)


def turnover(trade_log: pd.DataFrame, equity: pd.Series) -> float:
    """Total traded notional divided by average equity, over the whole run."""
    if trade_log is None or trade_log.empty:
        return 0.0
    notional = (trade_log["quantity"] * trade_log["price"]).sum()
    return float(notional / equity.mean())


def summary(results: dict, periods_per_year: int = 252, risk_free: float = 0.0) -> dict:
    """All headline numbers from Portfolio.results()."""
    equity = results["equity_curve"]
    trades = results["trade_log"]
    rets = returns(equity)
    mdd, mdd_bars = max_drawdown(equity)
    return {
        "total_return": total_return(equity),
        "annualized_return": annualized_return(equity, periods_per_year),
        "annualized_volatility": annualized_volatility(rets, periods_per_year),
        "sharpe": sharpe(rets, periods_per_year, risk_free),
        "sortino": sortino(rets, periods_per_year, risk_free),
        "max_drawdown": mdd,
        "max_drawdown_bars": mdd_bars,
        "win_rate": win_rate(trades),
        "profit_factor": profit_factor(trades),
        "turnover": turnover(trades, equity),
        "num_fills": 0 if trades is None else len(trades),
    }