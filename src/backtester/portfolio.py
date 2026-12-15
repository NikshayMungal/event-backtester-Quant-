from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import pandas as pd

from .events import FillEvent, MarketEvent, OrderEvent, Side, SignalEvent


@dataclass(slots=True)
class Position:
    quantity: float = 0.0  # signed: + long, - short
    avg_cost: float = 0.0


class Portfolio:
    """Cash, positions, PnL and the equity curve.

    Accounting identity (checked in the tests, at every step):
        equity == initial_cash + realized_pnl + unrealized_pnl - total_commissions
    Fill prices already include spread and slippage, so those costs show up in
    realized/unrealized PnL. Commissions are tracked separately.
    """

    def __init__(
        self,
        events: deque,
        initial_cash: float = 100_000.0,
        position_fraction: float = 1.0,  # target position value / equity, per symbol
        allow_short: bool = False,
        cash_buffer: float = 0.001,  # headroom for costs when checking cash
    ):
        self.events = events
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.position_fraction = position_fraction
        self.allow_short = allow_short
        self.cash_buffer = cash_buffer

        self.positions: dict[str, Position] = {}
        self.last_price: dict[str, float] = {}
        self.realized_pnl = 0.0
        self.total_commissions = 0.0
        self.equity_curve: list[tuple] = []
        self.trade_log: list[dict] = []
        self._next_order_id = 1

    # ---- state ----
    def _pos(self, symbol: str) -> Position:
        return self.positions.setdefault(symbol, Position())

    def unrealized_pnl(self) -> float:
        return sum(
            p.quantity * (self.last_price[s] - p.avg_cost)
            for s, p in self.positions.items()
            if p.quantity != 0
        )

    def equity(self) -> float:
        return self.cash + sum(
            p.quantity * self.last_price[s]
            for s, p in self.positions.items()
            if p.quantity != 0
        )

    # ---- handlers ----
    def on_market(self, event: MarketEvent) -> None:
        self.last_price[event.symbol] = event.bar.close
        eq = self.equity()
        # Several symbols share one timestamp: keep one equity point per timestamp.
        if self.equity_curve and self.equity_curve[-1][0] == event.timestamp:
            self.equity_curve[-1] = (event.timestamp, eq)
        else:
            self.equity_curve.append((event.timestamp, eq))

    def on_signal(self, event: SignalEvent) -> None:
        price = self.last_price.get(event.symbol)
        if price is None or price <= 0:
            return

        direction = event.direction
        if direction < 0 and not self.allow_short:
            direction = 0  # shorting disabled: treat as "go flat"

        strength = min(max(event.strength, 0.0), 1.0)
        notional = self.equity() * self.position_fraction * strength
        target = direction * math.floor(notional / price)  # whole shares
        delta = target - self._pos(event.symbol).quantity
        if delta == 0:
            return

        if delta > 0:  # buying needs cash
            affordable = math.floor(self.cash / (price * (1 + self.cash_buffer)))
            delta = min(delta, affordable)
            if delta <= 0:
                return

        side = Side.BUY if delta > 0 else Side.SELL
        self.events.append(
            OrderEvent(event.timestamp, event.symbol, side, abs(delta),
                       order_id=self._next_order_id)
        )
        self._next_order_id += 1

    def on_fill(self, fill: FillEvent) -> None:
        signed = fill.quantity if fill.side is Side.BUY else -fill.quantity
        pos = self._pos(fill.symbol)
        q, a, price = pos.quantity, pos.avg_cost, fill.fill_price

        self.cash -= signed * price + fill.commission
        self.total_commissions += fill.commission

        realized = 0.0
        new_q = q + signed
        if q == 0 or (q > 0) == (signed > 0):
            # opening or increasing: blend the average cost
            pos.avg_cost = (abs(q) * a + abs(signed) * price) / abs(new_q)
        else:
            # reducing, closing or flipping
            closed = min(abs(signed), abs(q))
            sign = 1 if q > 0 else -1
            realized = closed * (price - a) * sign
            if abs(signed) > abs(q):
                pos.avg_cost = price  # flipped: remainder opens at the fill price
            elif new_q == 0:
                pos.avg_cost = 0.0
        pos.quantity = new_q
        self.realized_pnl += realized

        self.trade_log.append({
            "timestamp": fill.timestamp, "symbol": fill.symbol,
            "side": fill.side.value, "quantity": fill.quantity,
            "price": price, "commission": fill.commission,
            "realized_pnl": realized,
        })

    def results(self) -> dict:
        curve = pd.Series(
            [v for _, v in self.equity_curve],
            index=pd.DatetimeIndex([t for t, _ in self.equity_curve]),
            name="equity",
        )
        return {
            "equity_curve": curve,
            "trade_log": pd.DataFrame(self.trade_log),
            "realized_pnl": self.realized_pnl,
            "total_commissions": self.total_commissions,
            "final_equity": self.equity(),
        }