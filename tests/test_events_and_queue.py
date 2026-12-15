from collections import deque
from dataclasses import FrozenInstanceError
from datetime import datetime

import pytest

from backtester.events import Bar, MarketEvent, OrderEvent, Side, SignalEvent

TS = datetime(2024, 1, 2, 9, 30)
BAR = Bar(open=100.0, high=101.0, low=99.0, close=100.5, volume=1_000)


def test_events_are_immutable():
    ev = MarketEvent(TS, "AAPL", BAR)
    with pytest.raises(FrozenInstanceError):
        ev.symbol = "MSFT"  # type: ignore[misc]


def test_queue_is_fifo():
    q: deque = deque()
    first = SignalEvent(TS, "AAPL", 1)
    second = OrderEvent(TS, "AAPL", Side.BUY, 10, order_id=1)
    q.append(first)
    q.append(second)
    assert q.popleft() is first
    assert q.popleft() is second


def test_same_timestamp_preserves_insertion_order():
    q: deque = deque()
    symbols = ["MSFT", "AAPL", "GOOG"]
    for s in symbols:
        q.append(MarketEvent(TS, s, BAR))
    assert [q.popleft().symbol for _ in symbols] == symbols