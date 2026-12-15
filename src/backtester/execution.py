from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from .events import Bar, FillEvent, MarketEvent, OrderEvent, Side


@dataclass(frozen=True, slots=True)
class CostModel:
    """All costs default to zero, so tests can switch on one at a time."""

    commission_per_share: float = 0.0
    min_commission: float = 0.0
    commission_bps: float = 0.0   # of notional
    spread_bps: float = 0.0       # full spread; half is paid on each side
    slippage_bps: float = 0.0     # fixed slippage
    impact_coeff: float = 0.0     # price moves by coeff * (qty / bar volume)

    def commission(self, qty: float, price: float) -> float:
        if qty <= 0:
            return 0.0
        per_share = max(self.min_commission, self.commission_per_share * qty)
        return per_share + self.commission_bps / 1e4 * qty * price

    def fill_price(self, side: Side, ref_price: float, qty: float, volume: float) -> float:
        sign = 1 if side is Side.BUY else -1  # always adverse
        participation = qty / volume if volume > 0 else 0.0
        adj = (self.spread_bps / 2 + self.slippage_bps) / 1e4
        adj += self.impact_coeff * participation
        return ref_price * (1 + sign * adj)


class ExecutionHandler:
    """Simulates fills for market orders.

    fill_on="next_open"  (default): orders fill at the open of a LATER bar.
    fill_on="same_close" (opt-in, optimistic): fill at the close of the current bar.
    participation_limit: max fraction of a bar's volume one fill may take;
    the rest of the order stays pending and retries on the next bar.
    """

    def __init__(
        self,
        events: deque,
        costs: CostModel | None = None,
        fill_on: str = "next_open",
        participation_limit: float | None = None,
    ):
        if fill_on not in ("next_open", "same_close"):
            raise ValueError("fill_on must be 'next_open' or 'same_close'")
        self.events = events
        self.costs = costs or CostModel()
        self.fill_on = fill_on
        self.participation_limit = participation_limit
        self.pending: list[OrderEvent] = []
        self._last_bar: dict[str, Bar] = {}

    def on_order(self, order: OrderEvent) -> None:
        bar = self._last_bar.get(order.symbol)
        if self.fill_on == "same_close" and bar is not None:
            remainder = self._execute(order, bar.close, bar, order.timestamp)
            if remainder is not None:
                self.pending.append(remainder)
        else:
            self.pending.append(order)

    def on_market(self, event: MarketEvent) -> None:
        self._last_bar[event.symbol] = event.bar
        still_pending: list[OrderEvent] = []
        for order in self.pending:
            # Only fill this symbol's orders, and only on a later bar than the signal.
            if order.symbol != event.symbol or order.timestamp >= event.timestamp:
                still_pending.append(order)
                continue
            remainder = self._execute(order, event.bar.open, event.bar, event.timestamp)
            if remainder is not None:
                still_pending.append(remainder)
        self.pending = still_pending

    def _execute(self, order: OrderEvent, ref_price: float, bar: Bar, ts) -> OrderEvent | None:
        qty = order.quantity
        if self.participation_limit is not None:
            qty = min(qty, math.floor(self.participation_limit * bar.volume))
        if qty <= 0:
            return order  # nothing can fill on this bar

        price = self.costs.fill_price(order.side, ref_price, qty, bar.volume)
        self.events.append(
            FillEvent(
                timestamp=ts,
                symbol=order.symbol,
                side=order.side,
                quantity=qty,
                fill_price=price,
                commission=self.costs.commission(qty, price),
                slippage=abs(price - ref_price) * qty,  # spread + slippage + impact, in currency
                order_id=order.order_id,
            )
        )
        remaining = order.quantity - qty
        return replace(order, quantity=remaining) if remaining > 0 else None