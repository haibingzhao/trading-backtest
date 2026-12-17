"""Deterministic next-open execution and reconciliation for frozen ETF runs.

Only unleveraged, long-only portfolios enter this path. Prior-close orders
expire after a single open. We never infer the order of intraday high/low
touches from a daily bar, or fund purchases from hypothetical future sales.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from backtest.engines.base import BaseEngine

_FILL_COLUMNS = (
    "fill_id", "timestamp", "code", "side", "requested_qty", "qty", "price",
    "notional", "fee", "cash_after", "reason", "status",
)


def _tick(market: str, price: Decimal) -> Decimal:
    if market == "CN_A":
        return Decimal("0.001")
    if market == "US":
        return Decimal("0.0001") if price < 1 else Decimal("0.01")
    from backtest.engines.global_equity import _HK_ETF_TICKS

    return next((tick for upper, tick in _HK_ETF_TICKS if price <= upper), _HK_ETF_TICKS[-1][1])


def _snap(market: str, raw: Decimal, rounding: str) -> float:
    tick = _tick(market, raw)
    return float((raw / tick).to_integral_value(rounding=rounding) * tick)


@dataclass(frozen=True)
class _Order:
    symbol: str
    delta: float
    weight: float
    price: float
    limit: float


class EtfLedger:
    """Calculate fills through the engine and independently replay them against each NAV."""

    def __init__(self, config: dict):
        self.market = config["market"]
        self.slip = Decimal(config.get("etf_max_slippage_bps", 50)) / 10000
        self.interval = config.get("etf_rebalance_interval", 1)
        self.reduce_only = frozenset(config.get("etf_reduce_only_dates", []))
        self.first_target: int | None = None
        self.previous_nav = self.cash = float(config["initial_cash"])
        self.positions: dict[str, float] = {}
        self.holdings: list[dict[str, Any]] = []
        self.fills: list[tuple] = []
        self.turnover = self.fees = 0.0
        self.gross: list[float] = []
        self.counts: list[int] = []

    def _record(
        self, engine: BaseEngine, ts: pd.Timestamp, symbol: str, delta: float, reason: str,
        *, qty: float = 0, price: float = 0, technical: bool = False,
    ) -> None:
        buy = delta > 0
        value = price * qty
        fee = engine.calc_commission(qty, price, 1, buy, symbol=symbol) if qty else 0.0
        self.cash += (-value if buy else value) - fee
        self.positions[symbol] = self.positions.get(symbol, 0.0) + (qty if buy else -qty)
        if not math.isclose(self.cash, engine.capital, rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError(f"ETF cash reconciliation failed on {ts} for {symbol}")
        if not technical:
            self.turnover += value / self.previous_nav
            self.fees += fee
        status = "REJECTED" if not qty else "FILLED" if qty == abs(delta) else "PARTIAL"
        self.fills.append((
            len(self.fills) + 1, ts.date().isoformat(), symbol, "buy" if buy else "sell",
            abs(delta), qty, price, value, fee, self.cash, reason, "TECHNICAL" if technical else status,
        ))

    def _order(
        self, engine: BaseEngine, symbol: str, weight: float, ts: pd.Timestamp, bar: pd.Series,
        reduce_only: bool,
    ) -> _Order | None:
        pos = engine.positions.get(symbol)
        if not pos and weight == 0:
            return None
        ref = float(bar["pre_close"])
        if not math.isfinite(ref):
            # Listing-day first bar has no prior close (the ETF did not exist
            # before). Size the opening order at the listing-day open instead.
            ref = float(bar["open"])
        target = engine.round_size(weight * self.previous_nav / ref, ref, symbol=symbol)
        delta = target - (pos.size if pos else 0)
        if delta > 0 and reduce_only:
            self._record(engine, ts, symbol, delta, "reduce_only")
            return None
        if not delta:
            if not pos and weight > 0:
                engine._record_lot_order(symbol, ts, ref, 0)
                self._record(engine, ts, symbol, weight * self.previous_nav / ref, "opening_below_lot")
            return None
        if pos and target:
            band = engine._no_trade_band(self.previous_nav, symbol, ref)
            value = abs(delta) * ref
            at_band = math.isclose(value, band, rel_tol=1e-12)
            if (at_band and self.market != "US") or (not at_band and value < band):
                self._record(engine, ts, symbol, delta, "within_no_trade_band")
                return None
        direction = 1 if delta > 0 else -1
        limit = _snap(
            self.market, Decimal(str(ref)) * (1 + direction * self.slip),
            ROUND_CEILING if delta > 0 else ROUND_FLOOR,
        )
        if bar["volume"] == 0:
            self._record(engine, ts, symbol, delta, "suspended")
            return None
        if not engine.can_execute(symbol, 1 if delta > 0 else 0, bar):
            self._record(engine, ts, symbol, delta, "market_rule")
            return None
        if limit <= 0 or (bar["open"] - limit) * direction > 0:
            self._record(engine, ts, symbol, delta, "opening_gap")
            return None
        raw = engine._execution_price(symbol, bar, direction)
        price = _snap(self.market, Decimal(str(raw)), ROUND_HALF_UP)
        price = min(price, limit) if delta > 0 else max(price, limit)
        if price <= 0:
            raise ValueError(f"invalid ETF fill price for {symbol} on {ts}")
        return _Order(symbol, delta, weight, price, limit)

    def execute(
        self, engine: BaseEngine, ts: pd.Timestamp, target: pd.Series, frames: dict[str, pd.DataFrame],
        signal_date: pd.Timestamp,
    ) -> None:
        # _align has already shifted the prior close's targets onto this open.
        # Count trading sessions from the first positive signal, even if its
        # order is rejected. On intervening days, carry shares and mark NAV.
        # Pre-listing sessions are calendar facts, independent of the
        # rebalance-interval phase. A positive intent whose execution open
        # has no bar yet (the session before listing) is rejected as
        # not_listed; without an intent the symbol stays out of the ledger.
        for symbol in target.index:
            if ts not in frames[symbol].index:
                if engine.positions.get(symbol):
                    raise ValueError(
                        f"ETF position before listing for {symbol} on {ts}"
                    )
                weight = float(target.get(symbol, 0.0))
                if weight > 0:
                    self._record(engine, ts, symbol, weight, "not_listed")
        if self.first_target is None:
            if not (target > 0).any():
                return
            self.first_target = engine._bar_idx
        if (engine._bar_idx - self.first_target) % self.interval:
            return
        reduce_only = signal_date.date().isoformat() in self.reduce_only
        orders = []
        for symbol, weight in target.items():
            if ts not in frames[symbol].index:
                # Pre-listing intent already recorded above. Zero the aligned
                # target so mark() books a 0 target weight (not NaN) and no
                # order is ever sized on a missing bar.
                target[symbol] = 0.0
                continue
            order = self._order(engine, symbol, weight, ts, frames[symbol].loc[ts], reduce_only)
            if order is not None:
                orders.append(order)
        for order in orders:
            if order.delta >= 0:
                continue
            symbol, qty, price = order.symbol, -order.delta, order.price
            if qty == engine.positions[symbol].size:
                engine._close_position(symbol, price, ts, "signal")
                reason = "close"
            else:
                engine._partial_reduce(symbol, qty, price, ts)
                reason = "reduce"
            engine._record_rebalance_event(symbol, "sell", qty, price, ts, order.weight)
            self._record(engine, ts, symbol, order.delta, reason, qty=qty, price=price)

        # Pro-rate the requested basket once if its limit-price reserve would
        # exceed available cash. The engine still checks minimum fees on fills.
        buys = [order for order in orders if order.delta > 0]
        reserve = sum(order.delta * order.limit for order in buys)
        scale = min(1.0, engine.capital / reserve) if reserve else 1.0
        for order in buys:
            symbol, price = order.symbol, order.price
            qty = engine.round_size(order.delta * scale, price, symbol=symbol)
            if symbol in engine.positions:
                qty = engine._partial_increase(symbol, qty, price, ts)
                reason = "increase"
            else:
                qty = engine._open_position(symbol, 1, qty, price, ts) if qty else 0
                reason = "open"
            if qty:
                engine._record_rebalance_event(symbol, "buy", qty, price, ts, order.weight)
            self._record(
                engine, ts, symbol, order.delta, reason if qty == order.delta else "cash_limited",
                qty=qty, price=price,
            )

    def mark(
        self, engine: BaseEngine, ts: pd.Timestamp, target: pd.Series, close: pd.Series, nav: float,
    ) -> None:
        if not math.isfinite(nav) or nav <= 0 or self.cash < -1e-6:
            raise ValueError(f"invalid frozen ETF cash or NAV on {ts}")
        gross = 0.0
        for symbol, weight in target.items():
            qty = self.positions.get(symbol, 0.0)
            actual = engine.positions.get(symbol)
            if qty != (actual.size if actual else 0) or qty < 0:
                raise ValueError(f"ETF share reconciliation failed on {ts} for {symbol}")
            price = float(close[symbol])
            if not math.isfinite(price):
                if qty:
                    raise ValueError(f"ETF missing close for held {symbol} on {ts}")
                # Not listed yet: zero valuation contribution, never NaN NAV.
                price = 0.0
            value = qty * price
            gross += value
            self.holdings.append({
                "timestamp": ts.date().isoformat(), "code": symbol, "qty": qty, "close": price,
                "market_value": value, "weight": value / nav, "target_weight": weight,
                "cash": self.cash, "equity": nav,
            })
        if not math.isclose(self.cash + gross, nav, rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError(f"ETF NAV reconciliation failed on {ts}")
        self.gross.append(gross / nav)
        self.counts.append(len(engine.positions))
        self.previous_nav = nav

    def technical_exit(
        self, engine: BaseEngine, ts: pd.Timestamp, symbol: str, price: float,
    ) -> None:
        qty = self.positions[symbol]
        self._record(engine, ts, symbol, -qty, "end_of_backtest", qty=qty, price=price, technical=True)

    def metrics(self, equity: pd.Series, targets: pd.DataFrame) -> dict[str, Any]:
        trough = (equity / equity.cummax()).idxmin()
        through_trough = equity.loc[:trough]
        peak = through_trough[through_trough == through_trough.max()].index[-1]
        recovered = equity.loc[trough:]
        recovered = recovered[recovered >= equity.loc[peak]]
        mean = sum(self.gross) / len(self.gross)
        return {
            "etf_reconciled": True, "etf_turnover": self.turnover,
            "etf_turnover_one_way": self.turnover / 2, "etf_fees": self.fees,
            "etf_fill_count": sum(row[-1] in ("FILLED", "PARTIAL") for row in self.fills),
            "etf_rejected_count": sum(row[-1] == "REJECTED" for row in self.fills),
            "etf_partial_count": sum(row[-1] == "PARTIAL" for row in self.fills),
            "etf_target_gross_mean": float(targets.sum(axis=1).mean()),
            "etf_actual_gross_mean": mean, "etf_cash_ratio_mean": 1 - mean,
            "etf_positions_mean": sum(self.counts) / len(self.counts),
            "etf_peak_date": peak.date().isoformat(), "etf_trough_date": trough.date().isoformat(),
            "etf_recovery_days": (recovered.index[0] - trough).days if len(recovered) else None,
        }

    def write(self, out: Path) -> None:
        pd.DataFrame(self.holdings).to_csv(out / "actual_positions.csv", index=False)
        pd.DataFrame(self.fills, columns=_FILL_COLUMNS).to_csv(out / "fills.csv", index=False)
