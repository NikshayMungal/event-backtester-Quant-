from collections import deque

import pandas as pd
import pytest

from backtester.data_handler import HistoricalDataHandler
from backtester.engine import Engine
from backtester.events import SignalEvent
from backtester.execution import ExecutionHandler
from backtester.portfolio import Portfolio
from backtester.strategy import SmaCrossover, Strategy

CLOSES = [10, 9, 8, 7, 6, 7, 8, 9, 10, 11, 10, 9, 8, 7, 6]
CASH = 100_000.0


def make_df(closes, opens=None):
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    c = pd.Series(closes, index=idx, dtype=float)
    o = c if opens is None else pd.Series(opens, index=idx, dtype=float)
    both = pd.concat([o, c], axis=1)
    return pd.DataFrame(
        {"open": o, "high": both.max(axis=1), "low": both.min(axis=1),
         "close": c, "volume": 1_000_000.0}
    )


class BuyOnFirstBar(Strategy):
    def __init__(self, data, events):
        super().__init__(data, events)
        self._done = False

    def on_market(self, event):
        if not self._done:
            self._done = True
            self.events.append(SignalEvent(event.timestamp, event.symbol, 1))


class LoopingPortfolio(Portfolio):
    def on_signal(self, event):
        self.events.append(event)  # re-queues itself forever


def build(frames, strategy_factory, portfolio_cls=Portfolio, **pf_kw):
    events = deque()
    data = HistoricalDataHandler(frames, events)
    strategy = strategy_factory(data, events)
    pf = portfolio_cls(events, initial_cash=CASH, **pf_kw)
    ex = ExecutionHandler(events)
    return Engine(data, strategy, pf, ex, events), pf, events


def check_identity(pf):
    expected = (pf.initial_cash + pf.realized_pnl
                + pf.unrealized_pnl() - pf.total_commissions)
    assert pf.equity() == pytest.approx(expected)


def test_sma_run_fills_on_next_open_and_round_trips():
    idx = make_df(CLOSES).index
    engine, pf, events = build(
        {"A": make_df(CLOSES)},
        lambda d, e: SmaCrossover(d, e, fast=2, slow=4),
        position_fraction=0.5,
    )
    res = engine.run()
    log = res["trade_log"]
    # Signals fire on idx 6 (buy) and idx 11 (exit); fills land one bar later.
    assert list(log["side"]) == ["BUY", "SELL"]
    assert list(log["quantity"]) == [6250, 6250]
    assert list(log["price"]) == [9.0, 8.0]
    assert log["timestamp"].iloc[0] == idx[7]
    assert log["timestamp"].iloc[1] == idx[12]
    assert res["realized_pnl"] == pytest.approx(-6250)
    assert res["final_equity"] == pytest.approx(93_750)
    assert len(res["equity_curve"]) == len(CLOSES)
    assert not events
    check_identity(pf)


def test_equity_includes_fill_made_at_this_bars_open():
    df = make_df(closes=[100, 110, 120], opens=[100, 100, 110])
    engine, pf, _ = build({"A": df}, BuyOnFirstBar, position_fraction=0.5)
    curve = engine.run()["equity_curve"]
    assert curve.iloc[0] == pytest.approx(100_000)
    assert curve.iloc[1] == pytest.approx(105_000)  # 500 shares bought at 100, marked at 110
    assert curve.iloc[2] == pytest.approx(110_000)
    check_identity(pf)


def test_multi_symbol_run_has_one_equity_point_per_timestamp():
    frames = {"A": make_df(CLOSES), "B": make_df(CLOSES)}
    engine, pf, _ = build(
        frames,
        lambda d, e: SmaCrossover(d, e, fast=2, slow=4),
        position_fraction=0.4,
    )
    res = engine.run()
    assert len(res["equity_curve"]) == len(CLOSES)
    assert set(res["trade_log"]["symbol"]) == {"A", "B"}
    check_identity(pf)


def test_runaway_event_loop_is_caught():
    engine, _, _ = build(
        {"A": make_df(CLOSES)}, BuyOnFirstBar, portfolio_cls=LoopingPortfolio
    )
    with pytest.raises(RuntimeError, match="runaway event loop"):
        engine.run()