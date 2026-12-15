from collections import deque

import numpy as np
import pandas as pd
import pytest

from backtester.data_handler import HistoricalDataHandler


def make_df(n=10, start="2024-01-01"):
    idx = pd.date_range(start, periods=n, freq="D")
    base = np.arange(n, dtype=float) + 100
    return pd.DataFrame(
        {"open": base, "high": base + 1, "low": base - 1,
         "close": base + 0.5, "volume": 1000.0},
        index=idx,
    )


def test_history_never_exceeds_current_timestamp():
    events = deque()
    dh = HistoricalDataHandler({"AAPL": make_df()}, events)
    while dh.has_next():
        dh.update()
        current = events[-1].timestamp
        hist = dh.history("AAPL", 100)
        assert hist.index.max() <= pd.Timestamp(current)


def test_mutating_history_does_not_change_internal_data():
    dh = HistoricalDataHandler({"AAPL": make_df()}, deque())
    dh.update()
    dh.update()
    h = dh.history("AAPL", 5)
    h.loc[:, "close"] = -999.0
    assert (dh.history("AAPL", 5)["close"] > 0).all()


def test_update_emits_one_event_per_symbol_in_sorted_order():
    events = deque()
    dh = HistoricalDataHandler({"MSFT": make_df(), "AAPL": make_df()}, events)
    dh.update()
    assert [e.symbol for e in events] == ["AAPL", "MSFT"]


def test_symbol_without_bar_is_skipped():
    events = deque()
    a = make_df(5, "2024-01-01")
    b = make_df(5, "2024-01-03")  # starts 2 days later
    dh = HistoricalDataHandler({"A": a, "B": b}, events)
    dh.update()  # 2024-01-01: only A has a bar
    assert [e.symbol for e in events] == ["A"]


def test_history_before_update_raises():
    dh = HistoricalDataHandler({"AAPL": make_df()}, deque())
    with pytest.raises(RuntimeError):
        dh.history("AAPL", 5)


def test_duplicate_timestamps_rejected():
    df = make_df()
    df = pd.concat([df, df.iloc[[0]]]).sort_index()
    with pytest.raises(ValueError):
        HistoricalDataHandler({"AAPL": df}, deque())


def test_nan_rejected():
    df = make_df()
    df.iloc[3, 0] = np.nan
    with pytest.raises(ValueError):
        HistoricalDataHandler({"AAPL": df}, deque())