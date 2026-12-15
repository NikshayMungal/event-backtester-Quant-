from collections import deque

import pandas as pd
import pytest

from backtester.data_handler import HistoricalDataHandler
from backtester.events import MarketEvent, SignalEvent
from backtester.strategy import SmaCrossover

# Falls, rises, then falls again, so we get a cross up and a cross down.
CLOSES = [10, 9, 8, 7, 6, 7, 8, 9, 10, 11, 10, 9, 8, 7, 6]


def make_df(closes):
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame(
        {"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1000.0}
    )


def run(closes, **kwargs):
    events = deque()
    dh = HistoricalDataHandler({"AAPL": make_df(closes)}, events)
    strat = SmaCrossover(dh, events, fast=2, slow=4, **kwargs)
    signals = []
    while dh.has_next():
        dh.update()
        while events:
            ev = events.popleft()
            if isinstance(ev, MarketEvent):
                strat.on_market(ev)
            elif isinstance(ev, SignalEvent):
                signals.append(ev)
    return signals


def test_long_only_signals_only_on_state_change():
    signals = run(CLOSES)
    assert [s.direction for s in signals] == [1, 0]
    idx = make_df(CLOSES).index
    assert signals[0].timestamp == idx[6].to_pydatetime()
    assert signals[1].timestamp == idx[11].to_pydatetime()


def test_long_short_signals():
    signals = run(CLOSES, long_only=False)
    assert [s.direction for s in signals] == [-1, 1, -1]
    # first signal appears exactly when warm-up ends (slow=4 -> 4th bar)
    assert signals[0].timestamp == make_df(CLOSES).index[3].to_pydatetime()


def test_flat_prices_emit_nothing():
    assert run([10.0] * 15) == []


def test_invalid_parameters_rejected():
    dh = HistoricalDataHandler({"AAPL": make_df(CLOSES)}, deque())
    with pytest.raises(ValueError):
        SmaCrossover(dh, deque(), fast=5, slow=5)