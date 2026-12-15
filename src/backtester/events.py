from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True, slots=True)
class Bar:
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True, slots=True)
class MarketEvent:
    timestamp: datetime
    symbol: str
    bar: Bar


@dataclass(frozen=True, slots=True)
class SignalEvent:
    timestamp: datetime
    symbol: str
    direction: int  # +1 long, -1 short, 0 flat
    strength: float = 1.0


@dataclass(frozen=True, slots=True)
class OrderEvent:
    timestamp: datetime
    symbol: str
    side: Side
    quantity: float
    order_id: int
    order_type: str = "MKT"


@dataclass(frozen=True, slots=True)
class FillEvent:
    timestamp: datetime
    symbol: str
    side: Side
    quantity: float
    fill_price: float
    commission: float
    slippage: float
    order_id: int