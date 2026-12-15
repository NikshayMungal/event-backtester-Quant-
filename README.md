# event-backtester

[![CI](https://github.com/NikshayMungal/event-backtester-Quant-/actions/workflows/ci.yml/badge.svg)](https://github.com/NikshayMungal/event-backtester-Quant-/actions/workflows/ci.yml)

An event-driven backtesting engine in Python. Components talk only through an
event queue, lookahead is structurally impossible, and fills are simulated with
commission, spread, slippage and volume-based impact.

## Quickstart

```bash
git clone https://github.com/NikshayMungal/event-backtester-Quant-.git
cd event-backtester-Quant-
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,examples]"
pytest
python examples/run_sample.py --synthetic   # no network needed
python examples/run_sample.py               # SPY daily data via yfinance
```

## Architecture

```
DataHandler --MarketEvent--> Engine
  Phase 1: Execution fills orders from earlier bars at this bar's OPEN -> FillEvent -> Portfolio
  Phase 2: Portfolio marks positions to market at this bar's CLOSE
  Phase 3: Strategy sees history <= now -> SignalEvent -> Portfolio sizes -> OrderEvent -> Execution (pending)
  Phase 4: Portfolio refreshes this bar's equity point
```

| Module | Responsibility |
|---|---|
| `events.py` | Immutable `MarketEvent`, `SignalEvent`, `OrderEvent`, `FillEvent` |
| `data_handler.py` | Validated, chronological bar stream; `history()` returns a copy ending at the current bar |
| `strategy.py` | `Strategy` base class and `SmaCrossover` (signals only on state change) |
| `portfolio.py` | Cash, positions, average cost, realized/unrealized PnL, position limits, equity curve |
| `execution.py` | Market-order fills with commission, half-spread, slippage, impact, participation cap |
| `metrics.py` | Sharpe, Sortino, max drawdown, win rate, profit factor, turnover |
| `engine.py` | Four-phase loop that drains the queue between phases |

## Design guarantees

- **No lookahead.** Signals use data up to bar `t`; orders fill no earlier than the
  open of bar `t+1`. Same-bar fills exist (`fill_on="same_close"`) but are an
  explicit, optimistic opt-in. Tests enforce both.
- **Accounting identity**, checked at every step in the tests:
  `equity == initial_cash + realized_pnl + unrealized_pnl - total_commissions`
- **Costs are always adverse.** Buys pay more, sells receive less.
- **Reproducible.** No wall-clock calls; the synthetic example is seeded.

## Assumptions

- Daily metrics use `periods_per_year=252` and `risk_free=0`; both are parameters.
- Prices should be split- and dividend-adjusted consistently (the example uses
  `auto_adjust=True`).
- Undefined statistics (for example Sharpe of a flat curve) return `nan`, not 0.

## Limitations

- Market orders only; no limit or stop orders; fills are bar-level (no intrabar path).
- Orders are sized from the signal bar's close but fill at the next open. A gap up
  can overspend cash with a 100% position, so the examples use 50% sizing.
- A partially filled order is not tracked by the portfolio, so a new signal could
  duplicate its remainder.
- Shorts ignore margin and borrow costs.
- Win rate and profit factor use realized PnL before commissions.
- Whole shares only; one equity point per timestamp.
- No survivorship-free universe, point-in-time data or delisting returns.
- No statistical validation layer (walk-forward splits, bootstrap confidence
  intervals, deflated Sharpe). A single backtest path is weak evidence.
- Not investment advice.

## Roadmap

Walk-forward validation and bootstrap confidence intervals, limit/stop orders,
borrow costs, parameter-sweep runner, multi-asset cross-sectional strategies.

## Tested with

Python 3.14.7 locally; CI runs Python 3.10, 3.11 and 3.12.
Library versions: see the output of `pip list` (pandas, numpy).

## License

MIT, see [LICENSE](LICENSE).
