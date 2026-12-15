from collections import deque
from datetime import datetime

import pytest

from backtester.events import Bar, MarketEvent, OrderEvent, Side
from backtester.execution import CostModel, ExecutionHandler

T0, T1, T2, T3 = (datetime(2024, 1, d) for d in (2, 3, 4, 5))


def bar(o=100.0, c=100.0, v=10_000.0):
    return Bar(o, max(o, c), min(o, c), c, v)


def order(side, qty, ts=T0, symbol="A", oid=1):
    return OrderEvent(ts, symbol, side, qty, oid)


def mkt(ex, ts, b, symbol="A"):
    ex.on_market(MarketEvent(ts, symbol, b))


def setup(**kw):
    events = deque()
    return ExecutionHandler(events, **kw), events


def test_zero_cost_fills_at_open():
    ex, events = setup()
    ex.on_order(order(Side.BUY, 10))
    mkt(ex, T1, bar(o=101, c=105))
    f = events.popleft()
    assert f.fill_price == 101
    assert f.commission == 0
    assert f.quantity == 10
    assert f.timestamp == T1


def test_costs_are_always_adverse():
    costs = CostModel(spread_bps=10, slippage_bps=5, impact_coeff=0.1)
    ex, events = setup(costs=costs)
    ex.on_order(order(Side.BUY, 10, oid=1))
    ex.on_order(order(Side.SELL, 10, oid=2))
    mkt(ex, T1, bar(o=100))
    buy, sell = events.popleft(), events.popleft()
    assert buy.fill_price > 100
    assert sell.fill_price < 100


def test_exact_price_with_spread_and_slippage():
    ex, events = setup(costs=CostModel(spread_bps=10, slippage_bps=5))
    ex.on_order(order(Side.BUY, 10, oid=1))
    ex.on_order(order(Side.SELL, 10, oid=2))
    mkt(ex, T1, bar(o=100))
    assert events.popleft().fill_price == pytest.approx(100.10)  # 5 bps half-spread + 5 bps slippage
    assert events.popleft().fill_price == pytest.approx(99.90)


def test_commission_per_share_with_minimum():
    costs = CostModel(commission_per_share=0.005, min_commission=1.0)
    assert costs.commission(10, 100) == pytest.approx(1.0)      # minimum applies
    assert costs.commission(1000, 100) == pytest.approx(5.0)    # per-share applies
    assert costs.commission(0, 100) == 0


def test_commission_bps():
    costs = CostModel(commission_bps=10)
    assert costs.commission(100, 100) == pytest.approx(10.0)    # 10 bps of 10,000


def test_no_fill_on_same_bar_by_default():
    ex, events = setup()
    ex.on_order(order(Side.BUY, 10, ts=T0))
    mkt(ex, T0, bar())  # same timestamp as the signal
    assert len(events) == 0
    mkt(ex, T1, bar())
    assert len(events) == 1


def test_same_close_mode_fills_at_close():
    ex, events = setup(fill_on="same_close")
    mkt(ex, T0, bar(o=100, c=102))
    ex.on_order(order(Side.BUY, 10, ts=T0))
    f = events.popleft()
    assert f.fill_price == 102
    assert f.timestamp == T0


def test_participation_limit_gives_partial_fills():
    ex, events = setup(participation_limit=0.1)
    ex.on_order(order(Side.BUY, 250))
    for ts in (T1, T2, T3):
        mkt(ex, ts, bar(v=1_000))  # cap is 100 shares per bar
    assert [f.quantity for f in events] == [100, 100, 50]
    assert ex.pending == []


def test_impact_scales_with_participation():
    ex, events = setup(costs=CostModel(impact_coeff=0.1))
    ex.on_order(order(Side.BUY, 100))
    mkt(ex, T1, bar(o=100, v=1_000))  # 10% participation -> +1%
    assert events.popleft().fill_price == pytest.approx(101.0)


def test_slippage_field_is_cost_in_currency():
    ex, events = setup(costs=CostModel(spread_bps=10, slippage_bps=5))
    ex.on_order(order(Side.BUY, 10))
    mkt(ex, T1, bar(o=100))
    assert events.popleft().slippage == pytest.approx(0.10 * 10)  # 10 cents per share x 10 shares


def test_other_symbols_are_untouched():
    ex, events = setup()
    ex.on_order(order(Side.BUY, 10, symbol="A"))
    mkt(ex, T1, bar(), symbol="B")
    assert len(events) == 0
    assert len(ex.pending) == 1


def test_invalid_fill_on_rejected():
    with pytest.raises(ValueError):
        ExecutionHandler(deque(), fill_on="whenever")