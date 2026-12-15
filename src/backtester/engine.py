from __future__ import annotations

import logging
from collections import deque

from .data_handler import HistoricalDataHandler
from .events import FillEvent, MarketEvent, OrderEvent, SignalEvent
from .execution import ExecutionHandler
from .portfolio import Portfolio
from .strategy import Strategy

log = logging.getLogger(__name__)


class Engine:
    """Runs the backtest one timestamp at a time, in four phases.

    1. Execution fills orders left over from earlier bars at this bar's open,
       and the portfolio books those fills.
    2. Portfolio marks to market at this bar's close.
    3. Strategy sees history up to now and may emit signals.
       Signals -> orders -> (queued for the next bar's open).
    4. Equity for this timestamp is refreshed, so it also includes any fill
       made during phase 3 (only happens in the optimistic "same_close" mode).

    The shared queue is drained between phases, so every component sees
    up-to-date cash and positions before it acts.
    """

    def __init__(
        self,
        data: HistoricalDataHandler,
        strategy: Strategy,
        portfolio: Portfolio,
        execution: ExecutionHandler,
        events: deque,
        max_events_per_bar: int = 10_000,
    ):
        self.data = data
        self.strategy = strategy
        self.portfolio = portfolio
        self.execution = execution
        self.events = events
        self.max_events_per_bar = max_events_per_bar

    def run(self) -> dict:
        while self.data.has_next():
            self.data.update()
            markets = self._take_market_events()

            for m in markets:                  # phase 1: fills at the open
                self.execution.on_market(m)
            self._drain()

            for m in markets:                  # phase 2: mark at the close
                self.portfolio.on_market(m)

            for m in markets:                  # phase 3: strategy decides
                self.strategy.on_market(m)
            self._drain()

            for m in markets:                  # phase 4: refresh this bar's equity
                self.portfolio.on_market(m)
        return self.portfolio.results()

    def _take_market_events(self) -> list[MarketEvent]:
        markets: list[MarketEvent] = []
        while self.events:
            ev = self.events.popleft()
            if not isinstance(ev, MarketEvent):
                raise RuntimeError(f"expected only MarketEvents after update(), got {ev!r}")
            markets.append(ev)
        return markets

    def _drain(self) -> None:
        processed = 0
        while self.events:
            processed += 1
            if processed > self.max_events_per_bar:
                raise RuntimeError(
                    f"runaway event loop: more than {self.max_events_per_bar} events in one bar"
                )
            ev = self.events.popleft()
            log.debug("%s", ev)
            match ev:
                case SignalEvent():
                    self.portfolio.on_signal(ev)
                case OrderEvent():
                    self.execution.on_order(ev)
                case FillEvent():
                    self.portfolio.on_fill(ev)
                case _:
                    raise RuntimeError(f"unexpected event during drain: {ev!r}")