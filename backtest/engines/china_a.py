"""A-share (China mainland) backtest engine.

Market rules:
  - T+1 unless the caller explicitly specifies T+0
  - No short selling for retail investors
  - Board defaults and per-instrument price-limit overrides
  - Minimum lot: 100 shares (odd lots can only be sold, not bought)
  - Commission: ¥5 minimum, 0.025% bilateral
  - Stamp tax: 0.05% sell-side only
  - Transfer fee: 0.001% bilateral
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from numbers import Real

import pandas as pd

from backtest.engines._market_hooks import normalize_rule_map
from backtest.engines.base import BaseEngine, floor_to_lot
from backtest.loaders.base import is_etf_listed


class ChinaAEngine(BaseEngine):
    """A-share market engine.

    Config keys:
      - commission_rate: default 0.00025 (万2.5)
      - commission_min: default 5.0 (RMB)
      - stamp_tax: default 0.0005 (万5, sell-only)
      - transfer_fee: default 0.00001 (万0.1)
      - slippage: default 0.001
      - t0_symbols: explicit same-day resale whitelist
      - price_limits: {symbol: limit fraction or None to skip}
    """

    def __init__(self, config: dict):
        config = {**config, "leverage": 1.0}  # A-shares: no leverage
        super().__init__(config)
        self.commission_rate: float = config.get("commission_rate", 0.00025)
        self.commission_min: float = config.get("commission_min", 5.0)
        self.stamp_tax: float = config.get("stamp_tax", 0.0005)
        self.transfer_fee: float = config.get("transfer_fee", 0.00001)
        self.slippage_rate: float = config.get("slippage", 0.001)
        self.t0_symbols = frozenset(s.upper() for s in config.get("t0_symbols", ()))
        self.price_limits = normalize_rule_map(config.get("price_limits", {}), "price_limits")

    def can_execute(self, symbol: str, direction: int, bar: pd.Series) -> bool:
        """A-share execution rules.

        Args:
            symbol: Stock code (e.g. 000001.SZ).
            direction: 1 (buy), -1 (short — always blocked), 0 (sell/close).
            bar: Execution bar with open and pre_close, or a fallback change.

        Returns:
            True if the trade is allowed.
        """
        # 1. No short selling
        if direction == -1:
            return False

        # 2. T+1: can't sell shares bought today
        if direction == 0 and symbol.upper() not in self.t0_symbols:
            pos = self.positions.get(symbol)
            if pos is not None:
                bar_date = _bar_date(bar)
                entry_date = pos.entry_time.date() if hasattr(pos.entry_time, "date") else None
                if bar_date is None or pd.isna(entry_date) or bar_date <= entry_date:
                    return False

        # 3. A T+0 instrument is still subject to exchange price limits.
        limit = self.price_limits.get(symbol.upper(), _price_limit(symbol))
        if limit is None:
            return True

        # ETF orders fill at the open. Today's closing change would introduce
        # look-ahead, and a fixed percentage tolerance can span multiple ticks.
        if is_etf_listed(symbol):
            price = bar.get("open", bar.get("close"))
            bounds = _etf_price_bounds(bar.get("pre_close"), limit)
            if pd.notna(price) and bounds is not None:
                lower, upper = bounds
                return float(price) < upper if direction == 1 else float(price) > lower
            if "open" in bar.index:
                # A missing reference cannot be supplied by today's pct_chg.
                return pd.notna(price) and float(price) > 0

        pct_chg = _calc_pct_change(bar)
        if pct_chg is not None:
            if direction == 1 and pct_chg >= limit - 0.001:
                return False  # limit-up: can't buy
            if direction == 0 and pct_chg <= -limit + 0.001:
                return False  # limit-down: can't sell

        return True

    def _execution_price(self, symbol: str, bar: pd.Series, direction: int) -> float:
        """Limit ETF slippage to the same daily bounds used for order admission."""
        price = super()._execution_price(symbol, bar, direction)
        if is_etf_listed(symbol):
            limit = self.price_limits.get(symbol.upper(), _price_limit(symbol))
            bounds = _etf_price_bounds(bar.get("pre_close"), limit)
            if bounds is not None:
                lower, upper = bounds
                return min(upper, max(lower, price))
        return price

    def round_size(self, raw_size: float, price: float, *, symbol: str = "") -> float:
        """Round down to 100-share lots."""
        return floor_to_lot(raw_size, 100)

    def min_lot(self, symbol: str, price: float) -> float:
        """A-share minimum lot: 100 shares (odd lots can only be sold)."""
        return 100.0

    def calc_commission(
        self, size: float, price: float, _direction: int, is_open: bool, *, symbol: str = "",
    ) -> float:
        """A-share fee structure: commission + stamp tax (sell) + transfer fee.

        ``_direction`` is unused today — reserved for future asymmetric
        long/short fee schedules (margin trading, securities lending).
        """
        notional = size * price
        # Commission: 万2.5, min ¥5
        comm = max(notional * self.commission_rate, self.commission_min)
        # Transfer fee: 万0.1 bilateral
        comm += notional * self.transfer_fee
        # Stamp tax: 万5 sell-only
        if not is_open:
            comm += notional * self.stamp_tax
        return comm

    def apply_slippage(self, price: float, direction: int, *, symbol: str = "") -> float:
        """A-share slippage (relatively small due to tick size)."""
        return price * (1 + direction * self.slippage_rate)


# ── Helpers ──


def _bar_date(bar: pd.Series) -> date | None:
    """Prefer the execution timestamp, which also supplies entry_time."""
    if isinstance(bar.name, date) and pd.notna(bar.name):
        return pd.Timestamp(bar.name).date()
    for col in ("trade_date", "date"):
        value = bar.get(col)
        if pd.isna(value):
            continue
        if isinstance(value, Real):
            # A numeric YYYYMMDD can be upcast to float in a heterogeneous row.
            # Passing it directly to Timestamp interprets it as nanoseconds.
            value = str(value).removesuffix(".0")
            if len(value) != 8 or not value.isdigit():
                continue
        ts = pd.to_datetime(value, errors="coerce")
        if pd.notna(ts):
            return ts.date()
    return None


def _etf_price_bounds(reference: float | None, limit: float | None) -> tuple[float, float] | None:
    """Round the lower and upper limits independently to the ETF's 0.001 tick."""
    if limit is None or pd.isna(reference):
        return None
    previous = Decimal(str(reference))
    if not previous.is_finite() or previous <= 0:
        return None
    pct = Decimal(str(limit))
    tick = Decimal("0.001")
    lower = (previous * (1 - pct)).quantize(tick, rounding=ROUND_HALF_UP)
    upper = (previous * (1 + pct)).quantize(tick, rounding=ROUND_HALF_UP)
    return float(lower), float(upper)


# Note: china_futures and global_futures have variants that prioritise
# settle/pre_settle (futures-native); see those modules for the
# futures-specific logic.
def _calc_pct_change(bar: pd.Series):
    """Calculate price change percentage from bar data."""
    if "pct_chg" in bar.index:
        val = bar["pct_chg"]
        if pd.notna(val):
            return float(val) / 100.0  # tushare pct_chg is in percentage points

    close = bar.get("close")
    pre_close = bar.get("pre_close")
    if close is not None and pre_close is not None and pre_close > 0:
        return (float(close) - float(pre_close)) / float(pre_close)
    return None


# SZSE's initial 20% ETF list (2020-08-24). Other 159xxx products include
# broad indices and gold. New listings can use the price_limits override.
_CHINEXT_ETFS = frozenset({
    "159804", "159810", "159814", "159908", "159915", "159948", "159949",
    "159952", "159955", "159956", "159957", "159958", "159964", "159966",
    "159967", "159971", "159977", "159991",
})


def _price_limit(symbol: str) -> float | None:
    """Default modelled limit as a fraction. None disables the price check."""
    code = symbol.partition(".")[0]
    # ETF_ALLOCATION approximation for bond / money-market funds. Independent
    # of settlement, and overridable for funds with a published daily limit.
    if code.startswith("511"):
        return None
    if code.startswith(("300", "688", "588")) or code in _CHINEXT_ETFS:
        return 0.20
    # Beijing exchange (8xxxxx): ±30% — simplified to 0.30
    if code.startswith("8") and len(code) == 6:
        return 0.30
    # Main board: ±10%
    return 0.10
