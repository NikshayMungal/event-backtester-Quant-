from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque

from .data_handler import HistoricalDataHandler
from .events import MarketEvent, SignalEvent


class Strategy(ABC):
    """Base class. Strategies read history from the data handler and emit signals."""

    def __init__(self, data: HistoricalDataHandler, events: deque):
        self.data = data
        self.events = events

    @abstractmethod
    def on_market(self, event: MarketEvent) -> None: ...


class SmaCrossover(Strategy):
    """Signals only when the fast/slow SMA relationship changes (not every bar).

    long_only=True:  +1 when fast > slow, otherwise 0 (flat).
    long_only=False: +1 when fast > slow, otherwise -1 (short).
    """

    def __init__(self, data, events, fast: int = 10, slow: int = 30,
                 long_only: bool = True):
        super().__init__(data, events)
        if fast < 1 or fast >= slow:
            raise ValueError("need 1 <= fast < slow")
        self.fast = fast
        self.slow = slow
        self.long_only = long_only
        self._state: dict[str, int] = {}  # last emitted direction per symbol

    def on_market(self, event: MarketEvent) -> None:
        hist = self.data.history(event.symbol, self.slow)
        if len(hist) < self.slow:  # warm-up: not enough bars yet
            return

        close = hist["close"]
        fast_ma = close.tail(self.fast).mean()
        slow_ma = close.mean()

        if fast_ma > slow_ma:
            state = 1
        else:
            state = 0 if self.long_only else -1

        if state != self._state.get(event.symbol, 0):
            self._state[event.symbol] = state
            self.events.append(SignalEvent(event.timestamp, event.symbol, state))