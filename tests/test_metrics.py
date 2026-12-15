import math

import pandas as pd
import pytest

from backtester import metrics


def eq(values):
    idx = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=idx, dtype=float)


def test_total_return():
    assert metrics.total_return(eq([100, 110, 121])) == pytest.approx(0.21)


def test_annualized_return():
    # 100 -> 121 over 2 bars; with 1 bar per year that is 10% a year
    assert metrics.annualized_return(eq([100, 110, 121]), periods_per_year=1) == pytest.approx(0.10)


def test_annualized_volatility_known_value():
    rets = pd.Series([0.02, 0.0, 0.02, 0.0])
    # sample std = 0.02 / sqrt(3); times sqrt(4) = 2
    assert metrics.annualized_volatility(rets, 4) == pytest.approx(0.04 / math.sqrt(3))


def test_sharpe_of_flat_equity_is_undefined():
    assert math.isnan(metrics.sharpe(metrics.returns(eq([100, 100, 100, 100]))))


def test_sharpe_known_value():
    rets = pd.Series([0.02, 0.0, 0.02, 0.0])
    assert metrics.sharpe(rets, periods_per_year=4) == pytest.approx(math.sqrt(3))


def test_sortino_known_value():
    rets = pd.Series([0.02, -0.01, 0.02, -0.01])
    assert metrics.sortino(rets, periods_per_year=4) == pytest.approx(math.sqrt(2))


def test_sortino_without_downside_is_undefined():
    assert math.isnan(metrics.sortino(pd.Series([0.01, 0.02, 0.01])))


def test_max_drawdown_and_duration():
    mdd, bars = metrics.max_drawdown(eq([100, 110, 99, 105, 120]))
    assert mdd == pytest.approx(99 / 110 - 1)
    assert bars == 2  # below the 110 peak for two bars (99 and 105)


def test_monotonic_rise_has_no_drawdown():
    mdd, bars = metrics.max_drawdown(eq([100, 101, 102, 103]))
    assert mdd == pytest.approx(0.0)
    assert bars == 0


def test_win_rate_and_profit_factor_use_only_closing_fills():
    log = pd.DataFrame({"realized_pnl": [0, 100, 0, -50, 0, 50]})
    assert metrics.win_rate(log) == pytest.approx(2 / 3)
    assert metrics.profit_factor(log) == pytest.approx(3.0)  # 150 profit / 50 loss


def test_win_rate_with_no_trades_is_undefined():
    assert math.isnan(metrics.win_rate(pd.DataFrame()))


def test_turnover():
    log = pd.DataFrame({"quantity": [10, 10], "price": [100.0, 110.0]})
    # traded notional 2,100 / average equity 1,000
    assert metrics.turnover(log, eq([1000, 1100, 900])) == pytest.approx(2.1)


def test_summary_has_all_headline_numbers():
    results = {
        "equity_curve": eq([100, 110, 99, 105, 120]),
        "trade_log": pd.DataFrame({
            "quantity": [10, 10], "price": [100.0, 110.0],
            "realized_pnl": [0.0, 100.0],
        }),
    }
    s = metrics.summary(results)
    assert s["total_return"] == pytest.approx(0.20)
    assert s["num_fills"] == 2
    assert s["win_rate"] == pytest.approx(1.0)
    for key in ("sharpe", "sortino", "max_drawdown", "max_drawdown_bars",
                "profit_factor", "turnover", "annualized_return",
                "annualized_volatility"):
        assert key in s