from __future__ import annotations

from collections import deque

import pandas as pd

from .events import Bar, MarketEvent

COLUMNS = ["open", "high", "low", "close", "volume"]


class HistoricalDataHandler:
    """Streams bars in time order and only exposes history up to the current bar."""

    def __init__(self, data: dict[str, pd.DataFrame], events: deque):
        self._events = events
        self._data = {s: self._validate(s, df) for s, df in data.items()}
        all_ts = set().union(*(df.index for df in self._data.values()))
        self._timestamps = sorted(all_ts)
        self._pos = -1
        self._current: pd.Timestamp | None = None

    @staticmethod
    def _validate(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError(f"{symbol}: index must be a DatetimeIndex")
        if not df.index.is_monotonic_increasing:
            raise ValueError(f"{symbol}: index must be sorted ascending")
        if df.index.has_duplicates:
            raise ValueError(f"{symbol}: duplicate timestamps")
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{symbol}: missing columns {missing}")
        if df[COLUMNS].isna().any().any():
            raise ValueError(f"{symbol}: NaN values found")
        return df[COLUMNS].copy()

    def has_next(self) -> bool:
        return self._pos + 1 < len(self._timestamps)

    def update(self) -> None:
        """Advance one timestamp and push a MarketEvent per symbol that has a bar."""
        self._pos += 1
        ts = self._timestamps[self._pos]
        self._current = ts
        for symbol in sorted(self._data):  # deterministic order across symbols
            df = self._data[symbol]
            if ts in df.index:
                r = df.loc[ts]
                bar = Bar(r["open"], r["high"], r["low"], r["close"], r["volume"])
                self._events.append(MarketEvent(ts.to_pydatetime(), symbol, bar))

    def history(self, symbol: str, n: int) -> pd.DataFrame:
        """Last n bars for symbol, ending at the current bar. Always a copy."""
        if self._current is None:
            raise RuntimeError("call update() before history()")
        return self._data[symbol].loc[: self._current].tail(n).copy()