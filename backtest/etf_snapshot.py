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


def _listed_from(config: dict, required: set[str], start: str, end: str) -> dict[str, str]:
    """Parse the explicit late-listing declarations (never inferred from the panel).

    Only symbols declared here may carry a tail-subset calendar. The declared day
    must lie strictly after start_date and within the window; anything earlier
    must go through the full-equality path instead.
    """
    listed = config.get("etf_listed_from") or {}
    if not isinstance(listed, dict):
        raise ValueError("etf_listed_from must map symbols to ISO listing days")
    if unknown := listed.keys() - required:
        raise ValueError(f"etf_listed_from symbols outside the frozen pool: {sorted(unknown)}")
    for symbol, day in listed.items():
        _day(day)
        if day <= start:
            raise ValueError(
                f"etf_listed_from for {symbol} must be after start_date; "
                "earlier listings use the full-calendar path"
            )
        if day > end:
            raise ValueError(f"etf_listed_from for {symbol} is outside the backtest window")
    return listed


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
    listed = _listed_from(config, required, start, end)
    result: dict[str, pd.DataFrame] = {}
    required_frames: dict[str, pd.DataFrame] = {}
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
            required_frames[symbol] = frame
            result[symbol] = frame

    # The base calendar comes from a full-window (undeclared) required symbol,
    # never from a late-listed one, regardless of sort order.
    base_index: pd.DatetimeIndex | None = None
    for symbol in sorted(required_frames):
        if symbol not in listed:
            base_index = required_frames[symbol].index
            break
    if base_index is None:
        # Every required symbol is late-listed: use the longest calendar.
        base_index = max((f.index for f in required_frames.values()), key=len)
    for symbol in sorted(required_frames):
        frame = required_frames[symbol]
        if symbol in listed:
            # Late-listed symbol: its calendar must be exactly the base
            # calendar's tail from the declared listing day. Holes after
            # listing, tail truncation and declaration drift all fail here.
            expected = base_index[base_index >= pd.Timestamp(listed[symbol])]
            if len(expected) < 2:
                raise ValueError(f"insufficient frozen sessions for {symbol}")
            if not frame.index.equals(expected):
                mismatch = expected.symmetric_difference(frame.index)
                day = mismatch[0] if len(mismatch) else frame.index[0]
                raise ValueError(
                    f"frozen ETF calendar mismatch for {symbol} on {day.date()} "
                    f"(declared listed_from {listed[symbol]})"
                )
        elif not frame.index.equals(base_index):
            mismatch = base_index.symmetric_difference(frame.index)[0]
            raise ValueError(f"frozen ETF calendar mismatch for {symbol} on {mismatch.date()}")
    if digest.hexdigest() != config.get("etf_data_hash"):
        raise ValueError("etf_data_hash mismatch")
    days = next(iter(result.values())).index.strftime("%Y-%m-%d")
    if set(config.get("etf_reduce_only_dates", [])) - set(days):
        raise ValueError("etf_reduce_only_dates contain days outside the signal calendar")
    return result


def validate_targets(
    signals: dict[str, pd.Series], frames: dict[str, pd.DataFrame],
    listed_from: dict[str, str] | None = None,
) -> None:
    """Reject bad signals *before* the generic aligner can normalize or zero-fill them."""
    if signals.keys() != frames.keys():
        raise ValueError("frozen ETF target symbols do not match the selected pool")
    for symbol, series in signals.items():
        if (not series.index.equals(frames[symbol].index)
                or not pd.api.types.is_numeric_dtype(series)
                or series.isna().any() or not series.between(0, 1).all()):
            raise ValueError(f"invalid frozen ETF target weights or dates for {symbol}")
    # Late-listed symbols have no pre-listing weights; those days count as 0
    # in the gross check instead of poisoning the whole row with NaN.
    gross = pd.DataFrame(signals).fillna(0.0) if listed_from else pd.DataFrame(signals)
    if (gross.sum(axis=1) > 1.0 + 1e-12).any():
        raise ValueError("frozen ETF portfolio exceeds 100% gross")
