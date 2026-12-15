"""Global equity (US / HK) backtest engine.

Market rules:
  US:
    - T+0, long/short allowed
    - Zero commission (retail brokers)
    - Fractional shares supported (round to 0.01)
    - Low slippage (high liquidity)
  HK:
    - T+0, long/short allowed
    - Bilateral stamp duty rounded up to HKD 1, with configurable exemptions
    - Per-symbol board lots and ETF ticks
    - Higher slippage than US
"""

from __future__ import annotations

import logging
import math
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from backtest.engines._market_hooks import normalize_rule_map, rule_symbol
from backtest.engines.base import BaseEngine, floor_to_lot

logger = logging.getLogger(__name__)

# HKEX Second Schedule, Part D. Upper bounds are inclusive, as in EtfMarketRules.
_HK_ETF_TICKS = (
    (1, Decimal("0.001")), (5, Decimal("0.002")), (10, Decimal("0.005")),
    (20, Decimal("0.010")), (100, Decimal("0.020")), (200, Decimal("0.050")),
    (500, Decimal("0.100")), (1000, Decimal("0.200")), (2000, Decimal("0.500")),
    (9999, Decimal("1.000")),
)


class GlobalEquityEngine(BaseEngine):
    """US / HK equity engine, selected by *market* parameter.

    Config keys:
      - slippage_us: default 0.0005
      - us_commission: default 0.0 (e.g. 0.00005 for $0.005/share)
      - slippage_hk: default 0.001
      - hk_stamp_tax: default 0.001 (0.1% bilateral)
      - hk_commission: default 0.00015 (万1.5)
      - hk_levy: default 0.0000565 (SFC + FRC)
      - hk_settlement: default 0.00002 (CCASS)
      - lot_sizes: {symbol: shares per board lot}, fallback 100
      - hk_etf_symbols: Part D ticks and stamp duty exemption
      - stamp_tax_exempt_symbols: additional HK exemptions, without tick changes
    """

    def __init__(self, config: dict, market: str = "us"):
        config = {**config, "leverage": config.get("leverage", 1.0)}
        super().__init__(config)
        self.market = market

        # US defaults
        self.slippage_us: float = config.get("slippage_us", 0.0005)
        self.us_commission: float = config.get("us_commission", 0.0)  # per-share or notional rate
        # HK defaults
        self.slippage_hk: float = config.get("slippage_hk", 0.001)
        self.hk_stamp_tax: float = config.get("hk_stamp_tax", 0.001)
        self.hk_commission: float = config.get("hk_commission", 0.00015)
        self.hk_commission_min: float = config.get("hk_commission_min", 0.0)
        self.hk_levy: float = config.get("hk_levy", 0.0000565)
        self.hk_settlement: float = config.get("hk_settlement", 0.00002)
        self.lot_sizes = normalize_rule_map(config.get("lot_sizes", {}), "lot_sizes")
        if any(type(lot) is not int or lot <= 0 for lot in self.lot_sizes.values()):
            raise ValueError("lot_sizes must contain positive integer board lots")
        self._missing_lots: set[str] = set()
        self.hk_etf_symbols = frozenset(rule_symbol(s) for s in config.get("hk_etf_symbols", ()))
        self.stamp_tax_exempt_symbols = self.hk_etf_symbols.union(
            rule_symbol(s) for s in config.get("stamp_tax_exempt_symbols", ())
        )

    def _hk_symbol(self, symbol: str) -> str:
        """Support legacy calls without a symbol only when unambiguous."""
        if symbol or self._active_symbol:
            return rule_symbol(symbol or self._active_symbol)
        codes = self.config.get("codes") or self.lot_sizes
        return rule_symbol(next(iter(codes))) if len(codes) == 1 else ""

    def can_execute(self, symbol: str, direction: int, bar: pd.Series) -> bool:
        """US/HK: T+0, both directions allowed."""
        return True

    def round_size(self, raw_size: float, price: float, *, symbol: str = "") -> float:
        """Use the same board lot for fills, cash scaling and the delta band."""
        if self.market == "hk":
            lot = int(self.min_lot(symbol, price))
            return floor_to_lot(raw_size, lot)
        if "etf_frozen_bars" in self.config:
            return floor_to_lot(raw_size, 1)
        return round(max(raw_size, 0.0), 2)

    def min_lot(self, symbol: str, price: float) -> float:
        """Warn at most once per missing symbol per run."""
        if self.market != "hk":
            return 1 if "etf_frozen_bars" in self.config else 0.01
        code = self._hk_symbol(symbol)
        if code in self.lot_sizes:
            return self.lot_sizes[code]
        if code not in self._missing_lots:
            logger.warning("Missing lot_sizes for %s, using 100 shares", code or "<unknown HK symbol>")
            self._missing_lots.add(code)
        return 100

    def calc_commission(
        self, size: float, price: float, _direction: int, is_open: bool, *, symbol: str = "",
    ) -> float:
        """US: configurable commission. HK: stamp tax + levies.

        ``_direction`` is unused — reserved for future short-borrow fees
        (US Reg-T margin, HK SBL costs).
        """
        if self.market == "hk":
            notional = size * price
            comm = max(notional * self.hk_commission, self.hk_commission_min)
            if self.hk_stamp_tax and self._hk_symbol(symbol) not in self.stamp_tax_exempt_symbols:
                # Multiply decimals before rounding: a binary-float overshoot
                # at an exact HKD boundary would charge an extra dollar.
                comm += math.ceil(Decimal(str(size)) * Decimal(str(price)) * Decimal(str(self.hk_stamp_tax)))
            comm += notional * self.hk_levy            # SFC + FRC levies
            comm += notional * self.hk_settlement      # CCASS settlement
            return comm
        # US: configurable commission (default zero)
        return size * price * self.us_commission

    def apply_slippage(self, price: float, direction: int, *, symbol: str = "") -> float:
        """Snap only identified HK ETFs to the nearest valid spread."""
        if self.market != "hk":
            return price * (1 + direction * self.slippage_us)
        # Keep exact duty boundaries even for shares without ETF tick snapping.
        slipped = Decimal(str(price)) * (1 + direction * Decimal(str(self.slippage_hk)))
        if self._hk_symbol(symbol) in self.hk_etf_symbols:
            tick = next((t for upper, t in _HK_ETF_TICKS if slipped <= upper), _HK_ETF_TICKS[-1][1])
            slipped = (slipped / tick).to_integral_value(rounding=ROUND_HALF_UP) * tick
        return float(slipped)
