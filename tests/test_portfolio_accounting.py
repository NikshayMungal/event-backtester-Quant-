from collections import deque
from datetime import datetime

import pytest

from backtester.events import Bar, FillEvent, MarketEvent, Side, SignalEvent
from backtester.portfolio import Portfolio

TS = datetime(2024, 1, 2, 16, 0)
CASH = 100_000.0


def mark(pf, price, symbol="A", ts=TS):
    bar = Bar(price, price, price, price, 1_000)
    pf.on_market(MarketEvent(ts, symbol, bar))


def fill(pf, side, qty, price, comm=0.0, symbol="A", oid=1):
    pf.on_fill(FillEvent(TS, symbol, side, qty, price, comm, 0.0, oid))


def new_pf(**kw):
    events = deque()
    return Portfolio(events, initial_cash=CASH, **kw), events


def check_identity(pf):
    expected = (pf.initial_cash + pf.realized_pnl
                + pf.unrealized_pnl() - pf.total_commissions)
    assert pf.equity() == pytest.approx(expected)


def test_long_round_trip():
    pf, _ = new_pf()
    mark(pf, 100)
    fill(pf, Side.BUY, 10, 100, comm=1)
    fill(pf, Side.SELL, 10, 110, comm=1)
    assert pf.realized_pnl == pytest.approx(100)
    assert pf.total_commissions == pytest.approx(2)
    assert pf.cash == pytest.approx(CASH + 100 - 2)
    assert pf.positions["A"].quantity == 0
    check_identity(pf)


def test_adding_to_position_blends_average_cost():
    pf, _ = new_pf()
    mark(pf, 100)
    fill(pf, Side.BUY, 10, 100)
    fill(pf, Side.BUY, 10, 110)
    assert pf.positions["A"].quantity == 20
    assert pf.positions["A"].avg_cost == pytest.approx(105)


def test_partial_reduce_keeps_average_cost():
    pf, _ = new_pf()
    mark(pf, 100)
    fill(pf, Side.BUY, 10, 100)
    fill(pf, Side.SELL, 4, 110)
    assert pf.positions["A"].quantity == 6
    assert pf.positions["A"].avg_cost == pytest.approx(100)
    assert pf.realized_pnl == pytest.approx(40)


def test_flip_long_to_short_and_back():
    pf, _ = new_pf()
    mark(pf, 100)
    fill(pf, Side.BUY, 10, 100)
    fill(pf, Side.SELL, 15, 110)  # close 10 (+100), open short 5 @ 110
    assert pf.positions["A"].quantity == -5
    assert pf.positions["A"].avg_cost == pytest.approx(110)
    assert pf.realized_pnl == pytest.approx(100)
    fill(pf, Side.BUY, 5, 100)  # cover: short gains (110 - 100) * 5 = 50
    assert pf.positions["A"].quantity == 0
    assert pf.realized_pnl == pytest.approx(150)


def test_short_unrealized_pnl():
    pf, _ = new_pf()
    mark(pf, 100)
    fill(pf, Side.SELL, 10, 100)
    mark(pf, 90)
    assert pf.unrealized_pnl() == pytest.approx(100)
    check_identity(pf)


def test_identity_holds_at_every_step():
    pf, _ = new_pf()
    mark(pf, 100)
    check_identity(pf)
    fill(pf, Side.BUY, 10, 100.5, comm=1)
    check_identity(pf)
    mark(pf, 105)
    check_identity(pf)
    fill(pf, Side.BUY, 5, 106, comm=1)
    check_identity(pf)
    mark(pf, 103)
    check_identity(pf)
    fill(pf, Side.SELL, 20, 104, comm=1.5)  # flips to short 5
    check_identity(pf)
    mark(pf, 99)
    check_identity(pf)
    fill(pf, Side.BUY, 5, 98, comm=1)
    mark(pf, 101)
    check_identity(pf)


def test_signal_sizing_uses_position_fraction():
    pf, events = new_pf(position_fraction=0.5)
    mark(pf, 100)
    pf.on_signal(SignalEvent(TS, "A", 1))
    order = events.popleft()
    assert order.side is Side.BUY
    assert order.quantity == 500  # 50% of 100,000 at $100


def test_cash_limit_caps_order_size():
    pf, events = new_pf(position_fraction=1.0)
    mark(pf, 100)
    pf.on_signal(SignalEvent(TS, "A", 1))
    order = events.popleft()
    assert order.quantity == 999  # 1,000 would leave no room for costs
    assert order.quantity * 100 <= CASH


def test_short_signal_is_flat_when_shorting_disabled():
    pf, events = new_pf()
    mark(pf, 100)
    pf.on_signal(SignalEvent(TS, "A", -1))
    assert len(events) == 0


def test_short_signal_sells_when_shorting_enabled():
    pf, events = new_pf(allow_short=True)
    mark(pf, 100)
    pf.on_signal(SignalEvent(TS, "A", -1))
    order = events.popleft()
    assert order.side is Side.SELL
    assert order.quantity == 1000


def test_flat_signal_closes_position():
    pf, events = new_pf(position_fraction=0.5)
    mark(pf, 100)
    fill(pf, Side.BUY, 500, 100)
    pf.on_signal(SignalEvent(TS, "A", 0))
    order = events.popleft()
    assert order.side is Side.SELL
    assert order.quantity == 500


def test_signal_without_a_price_is_ignored():
    pf, events = new_pf()
    pf.on_signal(SignalEvent(TS, "A", 1))
    assert len(events) == 0


def test_one_equity_point_per_timestamp():
    pf, _ = new_pf()
    mark(pf, 100, "A")
    mark(pf, 50, "B")
    assert len(pf.equity_curve) == 1
    assert pf.equity_curve[0][1] == pytest.approx(CASH)