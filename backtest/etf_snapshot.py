"""Offline, content-addressed OHLCV contract for ETF stress portfolios."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import date
from decimal import Decimal
from typing import Any

import pandas as pd

from backtest.loaders.base import validate_ohlc, with_pre_close
from backtest.run_card import ETF_MARKET_RULES

COLUMNS = ("open", "high", "low", "close", "volume")


def _number(value: Any) -> str:
    """Match BigDecimal.stripTrailingZeros().toPlainString(), including negative zero."""
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("expected finite numeric OHLCV value")
    if value == 0:
        return "0"
    plain = format(Decimal(str(value)), "f")
    return plain.rstrip("0").rstrip(".") if "." in plain else plain


def _day(value: Any) -> str:
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("expected ISO calendar day")
    return value


def _validate_execution(config: dict) -> None:
    market = config.get("market")
    if market not in ("CN_A", "US", "HK"):
        raise ValueError("frozen ETF bars require an explicit market")
    if (config.get("source"), config.get("engine", "daily"), config.get("interval", "1D"),
            config.get("rebalance_mode")) != ("auto", "daily", "1D", "delta"):
        raise ValueError("frozen ETF bars require auto/daily/1D/delta")
    codes = config["codes"]
    if len(codes) != len(set(codes)):
        raise ValueError("duplicate ETF codes")
    if market == "US":
        if config.get("currency") != "USD" or any(not re.fullmatch(r"[A-Z]+\.US", c) for c in codes):
            raise ValueError("frozen US ETFs require USD and canonical .US symbols")
    elif config.get("etf_market_rules") != ETF_MARKET_RULES:
        raise ValueError("missing ETF market rules")
    if market == "CN_A" and config.get("commission_rate") != 0.005:
        raise ValueError("frozen CN_A ETFs require explicit commission_rate=0.005")
    cash = config.get("initial_cash")
    if type(cash) not in (int, float) or not math.isfinite(cash) or cash <= 0:
        raise ValueError("frozen ETF initial_cash must be positive and finite")
    if config.get("leverage", 1) != 1 or any(config.get(k) for k in (
        "optimizer", "fundamental_fields", "event_feeds", "stop_rules", "validation", "benchmark_comparison",
    )):
        raise ValueError("frozen ETFs require unleveraged, unmodified targets and offline inputs")
    for field in ("commission_rate", "commission_min", "us_commission", "hk_commission",
                  "hk_commission_min", "hk_levy", "hk_settlement", "slippage", "slippage_us",
                  "slippage_hk", "no_trade_band_pct", "no_trade_band_max_pct"):
        value = config.get(field, 0)
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (not field.endswith("_min") and value > 1)):
            raise ValueError(f"invalid frozen ETF execution parameter {field}")
    bps = config.get("etf_max_slippage_bps", 50)
    if type(bps) is not int or not 0 <= bps < 10000:
        raise ValueError("etf_max_slippage_bps must be an integer in [0,10000)")
    interval = config.get("etf_rebalance_interval", 1)
    if type(interval) is not int or interval < 1:
        raise ValueError("etf_rebalance_interval must be a positive integer")
    restrictions = config.get("etf_reduce_only_dates", [])
    if (not isinstance(restrictions, list) or any(not isinstance(day, str) for day in restrictions)
            or restrictions != sorted(set(restrictions))):
        raise ValueError("etf_reduce_only_dates must be sorted, unique signal days")


def frozen_frames(config: dict) -> dict[str, pd.DataFrame]:
    """Check the entire frozen pool, then expose only tradable dates for this scenario.

    Hash lines include warm-up dates and unused securities. Separate scenarios may
    choose different symbols, but all must pin the same panel. Never fall back to
    external providers or forward-fill missing sessions on this path.
    """
    _validate_execution(config)
    pool = config.get("etf_frozen_bars")
    digest = hashlib.sha256()
    if not isinstance(pool, dict) or not pool:
        raise ValueError("missing etf_frozen_bars")
    start, end = _day(config["start_date"]), _day(config["end_date"])
    required = set(config["codes"])
    benchmark = config.get("benchmark")
    if benchmark:
        if not isinstance(benchmark, str) or benchmark == "auto":
            raise ValueError("frozen ETF benchmark must be explicit or omitted")
        required.add(benchmark)
    if missing := required - pool.keys():
        raise ValueError(f"frozen ETF symbols missing: {sorted(missing)}")
    result: dict[str, pd.DataFrame] = {}
    for symbol, rows in sorted(pool.items()):
        if not re.fullmatch(r"[A-Za-z0-9.^_-]+", symbol) or not isinstance(rows, list) or not rows:
            raise ValueError(f"invalid frozen ETF series: {symbol}")
        previous = ""
        for row in rows:
            try:
                day = _day(row["date"])
                if day <= previous or day > end:
                    raise ValueError(f"duplicate, unordered or future date {day}")
                fields = [_number(row[column]) for column in COLUMNS]
                if row["volume"] < 0:
                    raise ValueError("negative volume")
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid bar for {symbol} after {previous}: {exc}") from exc
            digest.update(("|".join([symbol, day, *fields]) + "\n").encode("utf-8"))
            previous = day

        frame = pd.DataFrame(rows, columns=["date", *COLUMNS]).set_index("date").astype(float)
        frame.index = pd.DatetimeIndex(frame.index)
        try:
            validate_ohlc(frame, strategy="raise")
        except ValueError as exc:
            raise ValueError(f"invalid OHLC for {symbol}: {exc}") from exc
        if symbol in required:
            # Previous close may come from a warm-up bar. The signal engine
            # itself receives only the dates in the requested test window.
            frame = with_pre_close(frame).loc[start:end]
            if len(frame) < 2:
                raise ValueError(f"insufficient frozen sessions for {symbol}")
            if result:
                expected = next(iter(result.values())).index
                if not frame.index.equals(expected):
                    mismatch = expected.symmetric_difference(frame.index)[0]
                    raise ValueError(f"frozen ETF calendar mismatch for {symbol} on {mismatch.date()}")
            result[symbol] = frame
    if digest.hexdigest() != config.get("etf_data_hash"):
        raise ValueError("etf_data_hash mismatch")
    days = next(iter(result.values())).index.strftime("%Y-%m-%d")
    if set(config.get("etf_reduce_only_dates", [])) - set(days):
        raise ValueError("etf_reduce_only_dates contain days outside the signal calendar")
    return result


def validate_targets(signals: dict[str, pd.Series], frames: dict[str, pd.DataFrame]) -> None:
    """Reject bad signals *before* the generic aligner can normalize or zero-fill them."""
    if signals.keys() != frames.keys():
        raise ValueError("frozen ETF target symbols do not match the selected pool")
    for symbol, series in signals.items():
        if (not series.index.equals(frames[symbol].index)
                or not pd.api.types.is_numeric_dtype(series)
                or series.isna().any() or not series.between(0, 1).all()):
            raise ValueError(f"invalid frozen ETF target weights or dates for {symbol}")
    if (pd.DataFrame(signals).sum(axis=1) > 1.0 + 1e-12).any():
        raise ValueError("frozen ETF portfolio exceeds 100% gross")
