"""Base backtest engine with shared bar-by-bar execution loop.

All market engines inherit from BaseEngine and override market-rule methods.
The shared run_backtest() handles: data loading → signal generation →
pre-compute target weights (with optimizer) → bar-by-bar execution with
market rule enforcement → metrics → artifacts.

Rebalance semantics (config ``rebalance_mode``):
  - "signal" (default): a signal value only decides direction. Positions are
    opened on flat→non-zero, closed on non-zero→flat/flip; same-direction
    weight changes produce no trade.
  - "delta": the signal value is the target portfolio weight. Same-direction
    weight changes trade the share delta, subject to the no-trade band
    (``max(no_trade_band_pct * equity, one lot value)`` capped at
    ``no_trade_band_max_pct * equity``). Designed for target-weight
    portfolio strategies (e.g. ETF allocation) where weights are computed
    outside the engine.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import re as _re
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from backtest.engines._market_hooks import _detect_market
from backtest.engines.etf_execution import EtfLedger
from backtest.etf_snapshot import validate_targets
from backtest.loaders.base import is_etf_listed, with_pre_close
from backtest.loaders.rsshub_events import (
    FeedSpec,
    RSSHubEventProvider,
    enrich_price_frames_with_events,
    feed_specs_from_config,
)
from backtest.loaders.tushare_fundamentals import (
    TushareFundamentalProvider,
    enrich_price_frames_with_fundamentals,
)
from backtest.metrics import (
    by_exit_reason_stats,
    by_symbol_stats,
    calc_metrics,
)
from backtest.models import EquitySnapshot, Position, TradeRecord

logger = logging.getLogger(__name__)


def floor_to_lot(raw_size: float, lot: int) -> int:
    """Allow for floating-point error in weight × equity ÷ price at a lot boundary."""
    return max(0, math.floor(raw_size + 2 * math.ulp(raw_size)) // lot * lot)


def _run_card_data_sources(config: Dict[str, Any], loader: Any) -> List[str]:
    """Return source names for run-card evidence."""
    configured = config.get("_run_card_effective_sources")
    if isinstance(configured, list):
        return [str(source) for source in configured if str(source).strip()]
    if isinstance(configured, str) and configured.strip():
        return [configured.strip()]

    loader_name = getattr(loader, "name", None)
    if loader_name:
        return [str(loader_name)]

    source = config.get("source")
    return [str(source)] if source else []


# ─── Market detection (lightweight, for signal alignment only) ───

_CRYPTO_RE = _re.compile(r"^[A-Z]+-USDT$|^[A-Z]+/USDT$", _re.I)
_FOREX_RE = _re.compile(r"^[A-Z]{3}/[A-Z]{3}$|^[A-Z]{6}\.FX$")


def _detect_market_for_align(code: str) -> str:
    """Lightweight market detection for ffill_limit calculation."""
    if _CRYPTO_RE.match(code):
        return "crypto"
    if _FOREX_RE.match(code):
        return "forex"
    return "equity"


# ─── Signal alignment (reused from daily_portfolio logic) ───


def _align(
    data_map: Dict[str, pd.DataFrame],
    signal_map: Dict[str, pd.Series],
    codes: List[str],
    optimizer: Optional[Callable] = None,
    frozen: bool = False,
    listed_from: Optional[Dict[str, str]] = None,
) -> tuple:
    """Build aligned date index, close matrix, target-position matrix, return matrix.

    Signal is shifted by 1 bar (next-bar-open semantics) then normalised so
    ``sum(abs(weights)) <= 1.0``.

    Args:
        data_map: code -> OHLCV DataFrame.
        signal_map: code -> signal Series.
        codes: Valid instrument codes.
        optimizer: Optional weight optimiser ``(ret, pos, dates) -> pos``.

    Returns:
        (dates, close_df, positions_df, returns_df)
    """
    all_dates: set = set()
    for c in codes:
        all_dates.update(data_map[c].index)
    dates = pd.DatetimeIndex(sorted(all_dates))
    listed_from = listed_from or {}

    close = pd.DataFrame(index=dates, columns=codes, dtype=float)
    for c in codes:
        close[c] = data_map[c]["close"].reindex(dates)

    # ffill with limit to avoid masking long suspensions (e.g. 3-week halt)
    # Cross-market needs larger limit (Chinese New Year can be 9-10 bars)
    ffill_limit = 10 if len({_detect_market_for_align(c) for c in codes}) > 1 else 5
    close = close.ffill(limit=ffill_limit)

    # Drop symbols that are entirely NaN (no data overlap with date range)
    all_nan_cols = [c for c in codes if close[c].isna().all()]
    if all_nan_cols:
        logger.warning("Symbols dropped (no usable price data): %s", all_nan_cols)
        codes = [c for c in codes if c not in all_nan_cols]
        if not codes:
            raise ValueError("All symbols have no data in the requested date range")
        close = close[codes]

    pos = pd.DataFrame(0.0, index=dates, columns=codes)
    for c in codes:
        # Shift on each symbol's OWN trading calendar, then ffill to unified
        own_dates = data_map[c].index
        raw = signal_map[c].reindex(own_dates).fillna(0.0).clip(-1.0, 1.0)
        if frozen and listed_from:
            # Late-listed contract: targets execute at the next BASE-calendar
            # open. Shift on the symbol's own calendar, then place values on the
            # base calendar BY POSITION (label-aligned assignment would silently
            # re-align). Only active when a listing is declared, so legacy frozen
            # runs without etf_listed_from keep their exact prior alignment.
            shifted = raw.shift(1).fillna(0.0)
            values = [0.0] * len(dates)
            for slot, value in zip(dates.get_indexer(shifted.index), shifted.to_numpy()):
                if slot >= 0:
                    values[slot] = value
            if c in listed_from and len(raw):
                # Late-listed: the allocation intent is standing from the first
                # signal, so express it on the pre-listing base sessions AND on
                # the listing-day open itself (the own-calendar shift leaves
                # that first session at 0). The ledger rejects the pre-listing
                # opens as not_listed (no bar yet); the listing-day open fills.
                first_slot = int(dates.get_indexer(raw.index[:1])[0])
                if first_slot >= 0:
                    for i in range(first_slot + 1):
                        values[i] = float(raw.iloc[0])
            pos[c] = values
        else:
            shifted = raw.shift(1).fillna(0.0)
            pos[c] = shifted.reindex(dates).ffill(limit=ffill_limit).fillna(0.0)

    ret = close.pct_change().fillna(0.0)

    if optimizer is not None:
        pos = optimizer(ret, pos, dates)

    scale = pos.abs().sum(axis=1).clip(lower=1.0)
    pos = pos.div(scale, axis=0)

    return dates, close, pos, ret


def _load_optimizer(config: Dict[str, Any]) -> Optional[Callable]:
    """Dynamically load an optimizer function from config.

    Args:
        config: Backtest configuration.

    Returns:
        Optimizer callable, or None.
    """
    opt_name = config.get("optimizer")
    if not opt_name:
        return None
    opt_params = config.get("optimizer_params") or {}
    try:
        mod = importlib.import_module(f"backtest.optimizers.{opt_name}")
        return lambda ret, pos, dates: mod.optimize(ret, pos, dates, **opt_params)
    except (ImportError, AttributeError) as e:
        print(f"[WARN] Failed to load optimizer '{opt_name}': {e}, falling back to equal weight")
        return None


def _normalise_fundamental_fields(config: Dict[str, Any]) -> dict[str, list[str]]:
    """Read the optional statement-table field map from backtest config."""
    raw_fields = config.get("fundamental_fields")
    if raw_fields in (None, {}):
        return {}
    if not isinstance(raw_fields, dict):
        raise ValueError("fundamental_fields must map table names to field-name lists")

    normalized: dict[str, list[str]] = {}
    for table, fields in raw_fields.items():
        if not isinstance(table, str) or not table.strip():
            raise ValueError("fundamental_fields table names must be non-empty strings")
        if fields is None:
            continue
        if isinstance(fields, str) or not isinstance(fields, Iterable):
            raise ValueError(f"fundamental_fields[{table!r}] must be a list of field names")

        field_list = list(fields)
        if not field_list:
            continue
        invalid = [field for field in field_list if not isinstance(field, str) or not field.strip()]
        if invalid:
            raise ValueError(f"fundamental_fields[{table!r}] contains invalid field names")
        normalized[table.strip()] = field_list
    return normalized


def _maybe_enrich_fundamentals(
    data_map: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Dict[str, pd.DataFrame]:
    """Attach configured Tushare statement fields before signal generation."""
    fields_by_table = _normalise_fundamental_fields(config)
    if not fields_by_table:
        return data_map

    try:
        provider = TushareFundamentalProvider()
        return enrich_price_frames_with_fundamentals(
            data_map,
            provider,
            fields_by_table,
            as_of=config.get("end_date", ""),
            periods=config.get("fundamental_periods"),
        )
    except Exception as exc:
        raise RuntimeError(
            f"fundamental_fields requested but Tushare enrichment failed: {exc}"
        ) from exc


def _event_feed_specs(config: Dict[str, Any]) -> List[FeedSpec]:
    """Parse the optional ``event_feeds`` feed definitions from backtest config.

    ``event_feeds`` is a list of feed-definition dicts (there is no built-in
    catalogue) — each with ``name``/``route_template``/``event_type`` and an
    optional ``code_style``. An empty/absent value means "no event enrichment".
    """
    raw_feeds = config.get("event_feeds")
    if raw_feeds in (None, [], {}):
        return []
    if not isinstance(raw_feeds, (list, tuple)):
        raise ValueError("event_feeds must be a list of feed definitions")
    return feed_specs_from_config(raw_feeds)


def _maybe_enrich_events(
    data_map: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Dict[str, pd.DataFrame]:
    """Attach a point-in-time-safe ``event_score`` column before signal generation."""
    specs = _event_feed_specs(config)
    if not specs:
        return data_map

    try:
        provider = RSSHubEventProvider(feeds=specs)
        if not provider.is_available():
            raise RuntimeError(f"RSSHub base URL not configured (set ${'RSSHUB_BASE_URL'})")
        return enrich_price_frames_with_events(
            data_map,
            provider,
            as_of=config.get("end_date", ""),
            decay_lambda=float(config.get("event_decay_lambda", 0.1)),
            lookback=int(config.get("event_lookback", 30)),
        )
    except Exception as exc:
        raise RuntimeError(
            f"event_feeds requested but RSSHub enrichment failed: {exc}"
        ) from exc


# ─── Base Engine ───


class BaseEngine(ABC):
    """Abstract base for all market engines.

    Subclasses override market-rule methods:
      - can_execute: whether a trade is allowed by market rules
      - round_size: lot-size rounding
      - calc_commission: fee structure
      - apply_slippage: slippage model
      - on_bar: per-bar hooks (funding fees, liquidation, etc.)
    """

    def __init__(self, config: dict):
        self.config = config
        self.initial_capital: float = config.get("initial_cash", 1_000_000)
        self.default_leverage: float = config.get("leverage", 1.0)
        self.capital: float = self.initial_capital
        self._ledger = EtfLedger(config) if "etf_frozen_bars" in config else None
        self.positions: Dict[str, Position] = {}
        self.trades: List[TradeRecord] = []
        # Delta-mode adjustment events (both buys and sells). Kept separate
        # from `trades` because TradeRecord models a complete round trip: a
        # partial increase is folded into the weighted-average position and
        # therefore has no standalone trade row. Turnover / trade-count
        # metrics must read this list, not `trades`.
        self.rebalance_events: List[Dict[str, Any]] = []
        self._lot_orders: list[dict[str, Any]] | None = None
        self.equity_snapshots: List[EquitySnapshot] = []
        self._bar_idx: int = 0
        self._active_symbol: str = ""  # set by _rebalance/_close_position for subclass use

        # Engine-level stop rules (optional safety net)
        self._stop_rules = None
        stop_rules_cfg = config.get("stop_rules")
        if stop_rules_cfg:
            from backtest.stop_rules import parse_stop_rules_config
            self._stop_rules = parse_stop_rules_config(stop_rules_cfg)

        # Rebalance semantics:
        #   "signal" (default) — legacy behaviour: only open / close / flip.
        #     Same-direction weight changes produce no trade.
        #   "delta" — adjust an existing same-direction position toward the
        #     target weight, subject to the no-trade band below. Used by
        #     target-weight portfolio strategies (e.g. ETF allocation) where
        #     the signal value IS the desired portfolio weight.
        self.rebalance_mode: str = config.get("rebalance_mode", "signal")
        # No-trade band for delta mode, in notional terms:
        #   max(no_trade_band_pct * equity, one lot value),
        #   capped at no_trade_band_max_pct * equity.
        self.no_trade_band_pct: float = float(config.get("no_trade_band_pct", 0.02))
        self.no_trade_band_max_pct: float = float(config.get("no_trade_band_max_pct", 0.05))

    # ── Market rule interface (subclass must implement) ──

    @abstractmethod
    def can_execute(self, symbol: str, direction: int, bar: pd.Series) -> bool:
        """Whether market rules allow this trade.

        Args:
            symbol: Instrument identifier.
            direction: 1 (long), -1 (short), 0 (close).
            bar: Current bar data (OHLCV + extras).

        Returns:
            True if allowed.
        """

    @abstractmethod
    def round_size(self, raw_size: float, price: float, *, symbol: str = "") -> float:
        """Round position size per market lot rules.

        Args:
            raw_size: Desired size.
            price: Current price.
            symbol: Instrument whose lot rules apply.

        Returns:
            Rounded size.
        """

    def min_lot(self, symbol: str, price: float) -> float:
        """Smallest tradable size increment for this market.

        Used by the delta rebalance mode to derive the one-lot notional for
        the no-trade band. Markets with lot rounding (A-shares: 100 shares)
        override this.

        Args:
            symbol: Instrument identifier (routing key for composite engine).
            price: Current price.

        Returns:
            Minimum lot size in shares / contracts / units.
        """
        return 1.0

    @abstractmethod
    def calc_commission(
        self, size: float, price: float, direction: int, is_open: bool, *, symbol: str = "",
    ) -> float:
        """Calculate commission for a trade.

        Args:
            size: Trade size.
            price: Execution price.
            direction: 1 or -1.
            is_open: True for opening, False for closing.
            symbol: Instrument whose fees apply.

        Returns:
            Commission amount.
        """

    @abstractmethod
    def apply_slippage(self, price: float, direction: int, *, symbol: str = "") -> float:
        """Apply slippage to execution price.

        Args:
            price: Raw price.
            direction: 1 (buying / covering short) or -1 (selling / shorting).
            symbol: Instrument whose tick size and spread apply.

        Returns:
            Slipped price.
        """

    def _execution_price(self, symbol: str, bar: pd.Series, direction: int) -> float:
        """Apply slippage and any market-specific bounds at execution time."""
        price = float(bar.get("open", bar.get("close", 0)))
        return self.apply_slippage(price, direction, symbol=symbol)

    def on_bar(self, symbol: str, bar: pd.Series, timestamp: pd.Timestamp) -> None:
        """Per-bar market-rule hook (funding fees, liquidation, etc.).

        Default: no-op. Override in subclass as needed.
        """

    # ── PnL / margin calculation hooks ──
    # Override in FuturesBaseEngine to inject contract multiplier.

    def _calc_pnl(
        self, symbol: str, direction: int, size: float,
        entry_price: float, exit_price: float,
    ) -> float:
        """Realised PnL for a closed position."""
        return direction * size * (exit_price - entry_price)

    def _calc_margin(
        self, symbol: str, size: float, price: float, leverage: float,
    ) -> float:
        """Margin (collateral) required for a position."""
        return size * price / leverage

    def _calc_raw_size(
        self, symbol: str, target_notional: float, price: float,
    ) -> float:
        """Convert target notional exposure to number of units/contracts."""
        return target_notional / price

    # ── Main entry ──

    def run_backtest(
        self,
        config: Dict[str, Any],
        loader: Any,
        signal_engine: Any,
        run_dir: Path,
        bars_per_year: int = 252,
        *,
        write_artifacts: bool = True,
        artifact_dir: Path | None = None,
    ) -> Dict[str, Any]:
        """Full backtest pipeline.

        Signature matches ``daily_portfolio.run_backtest`` for drop-in replacement.

        Args:
            config: Backtest configuration dict.
            loader: DataLoader with ``fetch()`` method.
            signal_engine: SignalEngine with ``generate()`` method.
            run_dir: Artifacts output directory.
            bars_per_year: Annualisation factor.
            write_artifacts: If False, skip all file output (steps 8/8b/8c/9).
            artifact_dir: Custom artifact output directory. Defaults to run_dir/"artifacts".

        Returns:
            Metrics dictionary.
        """
        codes = config.get("codes", [])
        interval = config.get("interval", "1D")
        extra_fields = config.get("extra_fields") or None

        # 1. Load data
        data_map = loader.fetch(
            codes,
            config.get("start_date", ""),
            config.get("end_date", ""),
            fields=extra_fields,
            interval=interval,
        )
        if not data_map:
            print(json.dumps({"error": "No data fetched"}))
            sys.exit(1)
        # The auto chain can return OHLCV-only frames from several providers.
        # Never treat the previous intraday bar as the previous day's close.
        if interval == "1D":
            for code, frame in data_map.items():
                if is_etf_listed(code):
                    data_map[code] = with_pre_close(frame)
        data_map = _maybe_enrich_fundamentals(data_map, config)
        data_map = _maybe_enrich_events(data_map, config)

        # 2. Generate signals
        # Frozen execution always trades the checked frames, even if the
        # strategy computes derived fields or modifies its local input.
        signal_map = signal_engine.generate(
            {c: df.copy() for c, df in data_map.items()} if self._ledger else data_map
        )
        if not isinstance(signal_map, dict):
            print(json.dumps({"error": (
                f"SignalEngine.generate() must return Dict[str, pd.Series], "
                f"got {type(signal_map).__name__}. "
                "Return a dict mapping symbol codes to pandas Series of signals."
            )}))
            sys.exit(1)
        for _code, _sig in signal_map.items():
            if not isinstance(_sig, pd.Series):
                print(json.dumps({"error": (
                    f"SignalEngine.generate() returned {type(_sig).__name__} for '{_code}', "
                    "expected pd.Series. Each value must be a pandas Series with DatetimeIndex."
                )}))
                sys.exit(1)
        if self._ledger:
            validate_targets(signal_map, data_map, config.get("etf_listed_from"))
        valid_codes = sorted(c for c in signal_map if c in data_map)
        if not valid_codes:
            print(json.dumps({"error": "No valid signals generated"}))
            sys.exit(1)

        # 3. Pre-compute target weights (with optimizer)
        opt_fn = _load_optimizer(config)
        dates, close_df, target_pos, ret_df = _align(
            data_map, signal_map, valid_codes, optimizer=opt_fn, frozen=bool(self._ledger),
            listed_from=config.get("etf_listed_from"),
        )

        # Sync codes after _align may have dropped all-NaN symbols
        valid_codes = [c for c in valid_codes if c in target_pos.columns]

        # 4. Bar-by-bar execution
        analyze_lots = config.get("lot_size_analysis") or any(
            c.upper().endswith((".SH", ".SZ", ".BJ", ".HK")) for c in valid_codes
        )
        self._lot_orders = [] if write_artifacts and analyze_lots else None
        self._execute_bars(dates, data_map, close_df, target_pos, valid_codes)

        # 5. Build output series
        equity_series = pd.Series(
            [s.equity for s in self.equity_snapshots],
            index=[s.timestamp for s in self.equity_snapshots],
        )
        bench_ret = ret_df.mean(axis=1) if ret_df.shape[1] > 0 else pd.Series(0.0, index=dates)
        benchmark_metadata = {}

        # ── External benchmark fetch ──────────────────────────────────────────
        bench_ticker = config.get("benchmark")
        if self._ledger:
            # A per-scenario mean of selected symbols is not a shared benchmark.
            if bench_ticker:
                frame = loader.fetch([bench_ticker], config["start_date"], config["end_date"])[bench_ticker]
                bench_ret = frame["close"].pct_change().fillna(0.0)
                benchmark_metadata["benchmark_ticker"] = bench_ticker
            else:
                bench_ret = pd.Series(float("nan"), index=dates)
        elif bench_ticker and bench_ticker != "auto":
            from backtest.benchmark import resolve_benchmark
            bench_result = resolve_benchmark(
                strategy_codes=codes,
                source=config.get("source", "yfinance"),
                start_date=config.get("start_date", ""),
                end_date=config.get("end_date", ""),
                interval=interval,
                explicit=bench_ticker,
            )
            if bench_result is not None:
                bench_ret = bench_result.ret_series.reindex(dates).fillna(0.0)
                benchmark_metadata = {
                    "benchmark_ticker": bench_result.ticker,
                    "benchmark_return": bench_result.total_ret,
                }
        # ── External benchmark fetch ──────────────────────────────────────────

        bench_equity = self.initial_capital * (1 + bench_ret).cumprod()

        # 6. Metrics
        m = calc_metrics(equity_series, self.trades, self.initial_capital, bars_per_year, bench_ret)
        m.update(benchmark_metadata)
        if self._ledger:
            m.update(self._ledger.metrics(equity_series, target_pos))
            if not bench_ticker:
                m.update(benchmark_return=None, excess_return=None, information_ratio=None)
            m["etf_excess_return"] = m["excess_return"]
        m["by_symbol"] = by_symbol_stats(self.trades)
        m["by_exit_reason"] = by_exit_reason_stats(self.trades)

        # 6b. Enhanced benchmark comparison (optional)
        if config.get("benchmark_comparison"):
            from backtest.benchmark_comparison import detailed_benchmark_comparison
            m["comparison"] = detailed_benchmark_comparison(
                equity_series, bench_ret, self.initial_capital, bars_per_year,
            )

        # 6c. Periodic breakdown (default on)
        if config.get("periodic_report", True):
            try:
                from backtest.periodic_metrics import annual_metrics, monthly_summary
                m["by_year"] = annual_metrics(equity_series, self.trades, self.initial_capital, bars_per_year)
                m["by_month"] = monthly_summary(equity_series, self.trades)
            except Exception as exc:
                logger.warning("Periodic metrics failed: %s", exc)

        # 6d. Rolling monitor (opt-in); the JSON file is written in step 8 so
        # write_artifacts=False stays side-effect free and the stale-file
        # cleanup cannot delete the freshly written artifact.
        if config.get("rolling_monitor"):
            try:
                from backtest.rolling_monitor import generate_rolling_json
                m["rolling"] = generate_rolling_json(equity_series, bench_ret, bars_per_year)
            except Exception as exc:
                logger.warning("Rolling monitor failed: %s", exc)

        # 7. Validation (optional — triggered by config["validation"])
        if config.get("validation"):
            from backtest.validation import run_validation
            m["validation"] = run_validation(
                config, equity_series, self.trades, self.initial_capital, bars_per_year,
            )

        # 8. Artifacts
        if write_artifacts:
            _art_dir = artifact_dir or (run_dir / "artifacts")
            self._write_artifacts(
                run_dir, data_map, dates, equity_series, bench_equity, bench_ret,
                target_pos, m, valid_codes, artifact_dir=_art_dir,
            )

            # 7b/6d-bis. JSON artifacts computed above (after the stale-file
            # cleanup in _write_artifacts so they survive this run).
            if "rolling" in m:
                (_art_dir / "rolling_monitor.json").write_text(
                    json.dumps(m["rolling"], indent=2, ensure_ascii=False), encoding="utf-8")
            if "validation" in m:
                (_art_dir / "validation.json").write_text(
                    json.dumps(m["validation"], indent=2, ensure_ascii=False), encoding="utf-8")

            # 8b. Analyze actual entry orders. Round-trip trade rows split
            # entries on partial exits and merge multiple buys on increases.
            if self._lot_orders is not None:
                try:
                    from backtest.lot_size_analysis import quantify_lot_impact
                    trades_csv = _art_dir / "trades.csv"
                    if trades_csv.exists():
                        lot_impact = quantify_lot_impact(
                            trades_csv, self.initial_capital,
                            lot_sizes={c: self.min_lot(c, 0.0) for c in valid_codes},
                        )
                        m["lot_size_impact"] = lot_impact
                        lot_path = _art_dir / "lot_size_impact.json"
                        lot_path.write_text(json.dumps(lot_impact, indent=2, ensure_ascii=False), encoding="utf-8")
                except Exception as exc:
                    logger.warning("Lot-size analysis failed: %s", exc)

            # A counterfactual stress run has no actionable next order.
            next_order = None if self._ledger else self._compute_next_order(signal_map, data_map, valid_codes)
            if next_order:
                m["next_order"] = next_order
                no_path = _art_dir / "next_order.json"
                no_path.write_text(json.dumps(next_order, indent=2, ensure_ascii=False), encoding="utf-8")

            # 9. Trust Layer run card. With an explicit artifact_dir (e.g. the
            # structured export's train/test/full_period sub-runs) the card goes
            # there too — otherwise all sub-runs would clobber the same
            # run_card.json at the shared run_dir root.
            from backtest.run_card import write_run_card
            write_run_card(
                artifact_dir or run_dir,
                config,
                m,
                data_sources=_run_card_data_sources(config, loader),
                strategy_path=run_dir / "code" / "signal_engine.py",
            )

        # Print scalar metrics (skip nested dicts for JSON compat)
        print(json.dumps({k: v for k, v in m.items() if not isinstance(v, dict)}, indent=2))
        return m

    # ── Execution loop ──

    def _execute_bars(
        self,
        dates: pd.DatetimeIndex,
        data_map: Dict[str, pd.DataFrame],
        close_df: pd.DataFrame,
        target_pos: pd.DataFrame,
        codes: List[str],
    ) -> None:
        """Bar-by-bar execution with market rule enforcement."""
        # Opening decisions can only use marks known at the open. For a
        # closed market, carry its previous mark across the shared calendar.
        open_df = pd.DataFrame({
            c: data_map[c].get("open", data_map[c]["close"]) for c in codes
        }, index=dates).fillna(close_df.shift(1))
        for i, ts in enumerate(dates):
            self._bar_idx = i

            # a. Per-bar hooks (funding fees, liquidation checks)
            for c in codes:
                if ts in data_map[c].index:
                    self.on_bar(c, data_map[c].loc[ts], ts)

            # a2. Engine-level stop rules check (before rebalance)
            stopped = set()
            if self._stop_rules and self.positions:
                force_close = self._stop_rules.check_positions(
                    self.positions, open_df, ts
                )
                for sym, reason in force_close:
                    stopped.add(sym)
                    if ts not in data_map[sym].index:
                        continue
                    row = data_map[sym].loc[ts]
                    if self.can_execute(sym, 0, row):
                        price = self._execution_price(sym, row, -self.positions[sym].direction)
                        self._close_position(sym, price, ts, reason)

            # b. Rebalance each symbol to target weight
            if self._ledger:
                if i > 0:
                    self._ledger.execute(self, ts, target_pos.loc[ts], data_map, dates[i - 1])
            else:
                equity = self._calc_equity(open_df, ts)
                for c in codes:
                    if c in stopped:
                        continue  # no immediate re-entry or increase during a blocked exit
                    try:
                        target_w = float(target_pos.at[ts, c]) if ts in target_pos.index else 0.0
                        self._rebalance(c, target_w, data_map.get(c), ts, equity)
                    except Exception as exc:
                        logger.warning("Rebalance failed for %s at %s: %s", c, ts, exc)

            # c. Record equity snapshot
            snap_equity = self._calc_equity(close_df, ts)
            if self._ledger:
                self._ledger.mark(self, ts, target_pos.loc[ts], close_df.loc[ts], snap_equity)
            total_unrealized = 0.0
            for p in self.positions.values():
                cp = self._safe_price(close_df, ts, p.symbol, p.entry_price)
                total_unrealized += self._calc_pnl(p.symbol, p.direction, p.size, p.entry_price, cp)
            self.equity_snapshots.append(EquitySnapshot(
                timestamp=ts,
                capital=self.capital,
                unrealized=total_unrealized,
                equity=snap_equity,
                positions=len(self.positions),
            ))

        # d. Capture end-of-backtest positions (before force-close) for next_order
        self._end_positions: Dict[str, Position] = dict(self.positions)
        self._end_equity: float = self._calc_equity(close_df, dates[-1]) if len(dates) > 0 else self.capital

        # e. Force close all remaining positions
        if len(dates) > 0:
            last_ts = dates[-1]
            for c in list(self.positions.keys()):
                price = self._safe_price(close_df, last_ts, c, self.positions[c].entry_price)
                self._close_position(c, price, last_ts, "end_of_backtest")
                if self._ledger:
                    self._ledger.technical_exit(self, last_ts, c, price)

    def _calc_equity(self, close_df: pd.DataFrame, ts: pd.Timestamp) -> float:
        """Total equity = free cash + sum(margin + unrealised) per position."""
        equity = self.capital
        for sym, pos in self.positions.items():
            cp = self._safe_price(close_df, ts, sym, pos.entry_price)
            margin = self._calc_margin(sym, pos.size, pos.entry_price, pos.leverage)
            unrealized = self._calc_pnl(sym, pos.direction, pos.size, pos.entry_price, cp)
            equity += margin + unrealized
        return equity

    def _rebalance(
        self,
        symbol: str,
        target_weight: float,
        df: Optional[pd.DataFrame],
        ts: pd.Timestamp,
        equity: float,
    ) -> None:
        """Adjust position for *symbol* toward *target_weight*."""
        self._active_symbol = symbol
        target_dir = 1 if target_weight > 1e-9 else (-1 if target_weight < -1e-9 else 0)
        current_pos = self.positions.get(symbol)

        # Nothing to do
        if current_pos is None and target_dir == 0:
            return
        if df is None or ts not in df.index:
            return

        bar = df.loc[ts]

        # Close if target is flat or direction changed
        if current_pos is not None:
            need_close = target_dir == 0 or target_dir != current_pos.direction
            if need_close:
                if self.can_execute(symbol, 0, bar):
                    price = self._execution_price(symbol, bar, -current_pos.direction)
                    self._close_position(symbol, price, ts, "signal")
                else:
                    return  # blocked (e.g. limit-down can't sell)
            elif self.rebalance_mode == "delta":
                # Same direction: adjust position size toward the target weight.
                self._adjust_position(symbol, target_weight, bar, ts, equity)
                return

        # Open new if target non-zero and no remaining position
        if target_dir != 0 and symbol not in self.positions:
            if not self.can_execute(symbol, target_dir, bar):
                return  # blocked (e.g. A-share no-short)

            open_price = float(bar.get("open", bar.get("close", 0)))
            if open_price <= 0:
                return

            slipped = self._execution_price(symbol, bar, target_dir)
            if slipped <= 0:
                return
            leverage = self.default_leverage
            target_notional = abs(target_weight) * equity * leverage
            raw_size = self._calc_raw_size(symbol, target_notional, slipped)
            size = self.round_size(raw_size, slipped, symbol=symbol)
            if size <= 0:
                if target_dir == 1 and raw_size > 0:
                    self._record_lot_order(symbol, ts, slipped, 0)
                return
            self._open_position(symbol, target_dir, size, slipped, ts)

    def _open_position(
        self, symbol: str, direction: int, size: float, price: float, ts: pd.Timestamp,
    ) -> float:
        """Book an opening fill once, after market, limit, and lot checks."""
        size, comm = self._fund_entry(symbol, direction, size, price, ts)
        if size <= 0:
            return 0.0
        self.positions[symbol] = Position(
            symbol=symbol,
            direction=direction,
            entry_price=price,
            entry_time=ts,
            size=size,
            leverage=self.default_leverage,
            entry_bar_idx=self._bar_idx,
            entry_commission=comm,
        )
        return size

    def _trade_timestamp(self, ts: pd.Timestamp) -> str:
        """Keep daily CSVs date-only and retain execution times for intraday audits."""
        if self.config.get("interval", "1D") == "1D" and hasattr(ts, "date"):
            return str(ts.date())
        return str(ts)

    def _record_lot_order(
        self, symbol: str, ts: pd.Timestamp, price: float, size: float,
    ) -> None:
        if self._lot_orders is not None:
            self._lot_orders.append({
                "timestamp": self._trade_timestamp(ts), "code": symbol, "side": "buy", "price": price, "qty": size,
            })

    def _fund_entry(
        self, symbol: str, direction: int, size: float, price: float, ts: pd.Timestamp,
    ) -> tuple[float, float]:
        """Debit an open or increase, returning the actual quantity and commission."""
        leverage = self.default_leverage
        if self.capital <= 0:
            return 0.0, 0.0

        def cost(qty: float) -> tuple[float, float]:
            fee = self.calc_commission(qty, price, direction, is_open=True, symbol=symbol)
            return self._calc_margin(symbol, qty, price, leverage) + fee, fee

        total, comm = cost(size)
        budget = self.capital + 2 * math.ulp(self.capital)
        if total > budget:
            if self._ledger or _detect_market(symbol, default="") in {"a_share", "hk_equity"}:
                # Fees include minimums and rounded stamp duty. Reserving the
                # full requested fee can wrongly eliminate an affordable lot.
                lot = self.min_lot(symbol, price)
                low, high = 0, int(size // lot)
                while high - low > 1:
                    mid = (low + high) // 2
                    if cost(mid * lot)[0] <= budget:
                        low = mid
                    else:
                        high = mid
                size = low * lot
            else:
                available = max(self.capital - comm, 0.0)
                size = self.round_size(
                    self._calc_raw_size(symbol, available * leverage, price), price, symbol=symbol,
                )
            if size <= 0:
                return 0.0, 0.0
            total, comm = cost(size)

        self.capital -= total
        if -2 * math.ulp(budget) <= self.capital < 0:
            self.capital = 0.0
        if direction == 1:
            self._record_lot_order(symbol, ts, price, size)
        return size, comm

    # ── Delta rebalance (rebalance_mode="delta") ──

    def _no_trade_band(self, equity: float, symbol: str, price: float) -> float:
        """No-trade band in notional terms for delta rebalancing.

        ``max(no_trade_band_pct * equity, one lot value)`` capped at
        ``no_trade_band_max_pct * equity`` — an amount-based band, so it stays
        meaningful for small accounts where a single lot of a high-priced
        instrument can exceed a pure percentage threshold.

        Args:
            equity: Current total equity (pre-trade).
            symbol: Instrument identifier (lot-size routing).
            price: Current execution price.

        Returns:
            Band threshold in currency units. A size delta whose notional
            value is <= this threshold is not traded.
        """
        if equity <= 0 or price <= 0:
            return 0.0
        lot_value = self.min_lot(symbol, price) * price
        band = max(equity * self.no_trade_band_pct, lot_value)
        return min(band, equity * self.no_trade_band_max_pct)

    def _adjust_position(
        self,
        symbol: str,
        target_weight: float,
        bar: pd.Series,
        ts: pd.Timestamp,
        equity: float,
    ) -> None:
        """Delta mode: move a same-direction position toward *target_weight*.

        Trades only when the size delta exceeds the no-trade band (see
        :meth:`_no_trade_band`). Reductions (long sell / short cover) realise
        PnL and emit a TradeRecord with ``exit_reason="rebalance"``; increases
        grow the position at a weighted-average entry price.

        T+1 note: a partial increase keeps the position's original
        ``entry_time``, so shares added today inherit the original entry date
        for same-day sell checks. With the runner's next-bar-open semantics
        two target changes can never execute on the same bar, so this cannot
        occur in practice for daily rebalances.

        Args:
            symbol: Instrument identifier.
            target_weight: Desired portfolio weight for this symbol.
            bar: Current bar (execution price source).
            ts: Current bar timestamp.
            equity: Current total equity (pre-trade).
        """
        pos = self.positions.get(symbol)
        if pos is None or equity <= 0:
            return

        open_price = float(bar.get("open", bar.get("close", 0)))
        if open_price <= 0:
            return

        # Reductions execute against the close-side price, increases against
        # the open-side price (mirrors _rebalance's close/open paths).
        increase_price = self._execution_price(symbol, bar, pos.direction)
        if increase_price <= 0:
            return

        target_notional = abs(target_weight) * equity * self.default_leverage
        target_size = self.round_size(
            self._calc_raw_size(symbol, target_notional, increase_price), increase_price, symbol=symbol,
        )
        delta = target_size - pos.size

        lot = self.min_lot(symbol, open_price)
        if abs(delta) < lot:
            return
        if abs(delta) * open_price <= self._no_trade_band(equity, symbol, open_price):
            return

        if delta < 0:
            reduce_price = self._execution_price(symbol, bar, -pos.direction)
            size = self.round_size(-delta, reduce_price, symbol=symbol)
            if size <= 0:
                return
            if not self.can_execute(symbol, 0, bar):
                return  # blocked (e.g. limit-down can't sell)
            traded = self._partial_reduce(symbol, size, reduce_price, ts)
            side = "sell" if pos.direction == 1 else "buy"
            price = reduce_price
        else:
            size = self.round_size(delta, increase_price, symbol=symbol)
            if size <= 0:
                return
            if not self.can_execute(symbol, pos.direction, bar):
                return  # blocked (e.g. limit-up can't buy)
            traded = self._partial_increase(symbol, size, increase_price, ts)
            side = "buy" if pos.direction == 1 else "sell"
            price = increase_price

        if traded > 0:
            self._record_rebalance_event(
                symbol, side, traded, price, ts, abs(target_weight),
            )

    def _record_rebalance_event(
        self,
        symbol: str,
        side: str,
        size: float,
        price: float,
        ts: pd.Timestamp,
        target_weight: float,
    ) -> None:
        """Append one executed delta adjustment (buy OR sell).

        ``size`` is the *actually executed* size, after cash/lot scaling in
        :meth:`_partial_increase`. This is deliberately not a TradeRecord:
        trade rows carry realised PnL and would double count a partial buy.
        """
        self.rebalance_events.append({
            "timestamp": self._trade_timestamp(ts),
            "code": symbol,
            "side": side,
            "price": round(price, 4),
            "qty": round(size, 6),
            "notional": round(size * price, 2),
            "target_weight": round(target_weight, 6),
            "reason": "rebalance",
        })

    def _partial_reduce(
        self, symbol: str, size: float, price: float, ts: pd.Timestamp,
    ) -> float:
        """Reduce an open position by *size* units; realise PnL, record trade.

        Emits a TradeRecord covering only the reduced portion. Entry
        commission is pro-rated to the sold size; the remainder stays with
        the position so total commission is conserved across partial exits.

        Returns the executed size (0.0 if nothing was done).
        """
        pos = self.positions.get(symbol)
        if pos is None or size <= 0 or size > pos.size:
            return 0.0

        exit_comm = self.calc_commission(size, price, pos.direction, is_open=False, symbol=symbol)
        pnl = self._calc_pnl(symbol, pos.direction, size, pos.entry_price, price)
        margin_sold = self._calc_margin(symbol, size, pos.entry_price, pos.leverage)
        pnl_pct = pnl / margin_sold * 100 if margin_sold > 1e-9 else 0.0
        holding_bars = max(self._bar_idx - pos.entry_bar_idx, 0)
        entry_comm_sold = pos.entry_commission * (size / pos.size)

        self.capital += margin_sold + pnl - exit_comm

        remaining = pos.size - size
        if remaining > 1e-9:
            self.positions[symbol] = replace(
                pos,
                size=remaining,
                entry_commission=pos.entry_commission - entry_comm_sold,
            )
        else:
            self.positions.pop(symbol, None)
            if self._stop_rules:
                self._stop_rules.on_position_closed(symbol)

        self.trades.append(TradeRecord(
            symbol=symbol,
            direction=pos.direction,
            entry_price=pos.entry_price,
            exit_price=price,
            entry_time=pos.entry_time,
            exit_time=ts,
            size=size,
            leverage=pos.leverage,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason="rebalance",
            holding_bars=holding_bars,
            commission=entry_comm_sold + exit_comm,
        ))
        return size

    def _partial_increase(
        self, symbol: str, size: float, price: float, ts: pd.Timestamp,
    ) -> float:
        """Increase an open position by *size* units at a weighted-average entry.

        Capital check mirrors the open path: the size is scaled down to what
        free cash allows when margin + commission exceed it. Returns the
        actually executed size (0.0 if nothing was done).
        """
        pos = self.positions.get(symbol)
        if pos is None or size <= 0:
            return 0.0

        size, comm = self._fund_entry(symbol, pos.direction, size, price, ts)
        if size <= 0:
            return 0.0

        total_size = pos.size + size
        avg_entry = (pos.size * pos.entry_price + size * price) / total_size
        self.positions[symbol] = replace(
            pos,
            size=total_size,
            entry_price=avg_entry,
            entry_commission=pos.entry_commission + comm,
        )
        return size

    def _close_position(
        self,
        symbol: str,
        exit_price: float,
        exit_time: pd.Timestamp,
        reason: str,
    ) -> None:
        """Close position, record trade, return capital."""
        self._active_symbol = symbol
        pos = self.positions.pop(symbol, None)
        if pos is None:
            return
        if self._stop_rules:
            self._stop_rules.on_position_closed(symbol)

        pnl = self._calc_pnl(symbol, pos.direction, pos.size, pos.entry_price, exit_price)
        margin = self._calc_margin(symbol, pos.size, pos.entry_price, pos.leverage)
        pnl_pct = pnl / margin * 100 if margin > 1e-9 else 0.0
        exit_comm = self.calc_commission(pos.size, exit_price, pos.direction, is_open=False, symbol=symbol)

        self.capital += margin + pnl - exit_comm

        holding_bars = max(self._bar_idx - pos.entry_bar_idx, 0)

        self.trades.append(TradeRecord(
            symbol=symbol,
            direction=pos.direction,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            entry_time=pos.entry_time,
            exit_time=exit_time,
            size=pos.size,
            leverage=pos.leverage,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason=reason,
            holding_bars=holding_bars,
            commission=pos.entry_commission + exit_comm,
        ))

    # ── Next order computation ──

    def _compute_next_order(
        self,
        signal_map: Dict[str, pd.Series],
        data_map: Dict[str, pd.DataFrame],
        codes: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Compute the recommended next-day order based on latest signal vs current position.

        Compares the last bar's raw signal (unshifted) against the end-of-backtest
        position state to determine what action should be taken on the next trading day.

        Args:
            signal_map: Raw signal series per symbol (unshifted).
            data_map: OHLCV data per symbol.
            codes: Valid instrument codes.

        Returns:
            Next order dict, or None if no signal data available.
        """
        end_positions = getattr(self, "_end_positions", {})
        end_equity = getattr(self, "_end_equity", self.initial_capital)

        orders: List[Dict[str, Any]] = []
        last_date = None

        for code in codes:
            sig_series = signal_map.get(code)
            if sig_series is None or sig_series.empty:
                continue

            # Last raw signal value (unshifted) = target for next trading day
            last_signal = float(sig_series.iloc[-1])
            last_signal = max(-1.0, min(1.0, last_signal))

            if last_date is None and sig_series.index.size > 0:
                last_date = str(sig_series.index[-1].date()) if hasattr(sig_series.index[-1], "date") else str(sig_series.index[-1])

            # Reference price: last close
            df = data_map.get(code)
            ref_price = float(df["close"].iloc[-1]) if df is not None and not df.empty else 0.0

            # Current position state at end of backtest
            pos = end_positions.get(code)
            if pos is not None:
                current_dir = pos.direction
                current_size = pos.size
                current_notional = round(pos.size * pos.entry_price, 2)
            else:
                current_dir = 0
                current_size = 0.0
                current_notional = 0.0

            # Determine target direction
            target_dir = 1 if last_signal > 1e-9 else (-1 if last_signal < -1e-9 else 0)

            # Estimated target size (based on target weight and equity)
            target_notional = abs(last_signal) * end_equity * self.default_leverage
            est_size = self.round_size(
                self._calc_raw_size(code, target_notional, ref_price), ref_price, symbol=code,
            ) if ref_price > 0 and target_dir != 0 else 0.0

            # Determine action
            adjust_fields: Dict[str, Any] = {}
            if current_dir == 0 and est_size <= 0:
                action = "wait"  # includes nonzero weights worth less than one lot
            elif current_dir == 0:
                action = "open_long" if target_dir == 1 else "open_short"
            elif target_dir == 0 or (current_dir != target_dir and est_size <= 0):
                action = "close"
            elif current_dir == target_dir:
                action = "hold"  # same direction, maintain
                if self.rebalance_mode == "delta":
                    # Delta mode: same direction can still mean a size change.
                    delta_size = est_size - current_size
                    band = (
                        self._no_trade_band(end_equity, code, ref_price)
                        if ref_price > 0 else 0.0
                    )
                    if (
                        abs(delta_size) >= self.min_lot(code, ref_price)
                        and abs(delta_size) * ref_price > band
                    ):
                        action = "adjust"
                        adjust_fields = {
                            "delta_size": round(delta_size, 6),
                            "delta_notional": round(abs(delta_size) * ref_price, 2),
                        }
            else:
                action = "switch"  # direction reversal

            order_entry: Dict[str, Any] = {
                "symbol": code,
                "action": action,
                "signal": round(last_signal, 6),
                "target_direction": "long" if target_dir == 1 else ("short" if target_dir == -1 else "flat"),
                "current_direction": "long" if current_dir == 1 else ("short" if current_dir == -1 else "flat"),
                "current_size": round(current_size, 6),
                "current_notional": current_notional,
                "target_weight": round(abs(last_signal), 6),
                "estimated_size": round(est_size, 6),
                "reference_price": round(ref_price, 4),
            }
            order_entry.update(adjust_fields)
            orders.append(order_entry)

        if not orders:
            return None

        # Summary: has actionable order?
        actionable = [o for o in orders if o["action"] not in ("wait", "hold")]

        return {
            "as_of": last_date,
            "description": "下一交易日建议操作（基于回测最后一根 bar 的信号）",
            "has_action": len(actionable) > 0,
            "equity": round(end_equity, 2),
            "orders": orders,
        }

    # ── Artifacts ──

    def _write_artifacts(
        self,
        run_dir: Path,
        data_map: Dict[str, pd.DataFrame],
        dates: pd.DatetimeIndex,
        equity_series: pd.Series,
        bench_equity: pd.Series,
        bench_ret: pd.Series,
        target_pos: pd.DataFrame,
        metrics: dict,
        codes: List[str],
        artifact_dir: Path | None = None,
    ) -> None:
        """Write CSV artifacts compatible with daily_portfolio format."""
        out = artifact_dir if artifact_dir else (run_dir / "artifacts")
        out.mkdir(parents=True, exist_ok=True)
        # Clear stale artifacts from previous runs to avoid leftover files
        # (e.g. ohlcv for symbols no longer in the run, old validation.json).
        for f in out.glob("ohlcv_*.csv"):
            f.unlink()
        for name in ("equity.csv", "positions.csv", "trades.csv", "metrics.csv",
                     "chart_data.json", "report.html", "validation.json",
                     "rolling_monitor.json", "lot_size_impact.json", "lot_size_orders.csv",
                     "next_order.json", "rebalance_events.csv", "actual_positions.csv", "fills.csv"):
            (out / name).unlink(missing_ok=True)
        if self._ledger:
            self._ledger.write(out)

        # OHLCV per symbol
        for code, df in data_map.items():
            df.to_csv(out / f"ohlcv_{code}.csv")

        # Equity curve
        port_ret = equity_series.pct_change().fillna(0.0)
        peak = equity_series.cummax()
        dd = (equity_series - peak) / peak.replace(0, 1)
        eq_df = pd.DataFrame({
            "ret": port_ret,
            "equity": equity_series,
            "drawdown": dd,
            "benchmark_equity": bench_equity.reindex(dates),
            "active_ret": port_ret - (bench_ret if self._ledger else bench_ret.reindex(dates).fillna(0.0)),
        }, index=dates)
        eq_df.index.name = "timestamp"
        eq_df.to_csv(out / "equity.csv")

        # Position weights (target, for compatibility)
        target_pos.index.name = "timestamp"
        target_pos.to_csv(out / "positions.csv")

        # Trades (compatible format)
        trade_rows = []
        for t in self.trades:
            # Entry event
            trade_rows.append({
                "timestamp": self._trade_timestamp(t.entry_time),
                "code": t.symbol,
                "side": "buy" if t.direction == 1 else "sell",
                "price": round(t.entry_price, 4),
                "qty": round(t.size, 6),
                "reason": "signal",
                "pnl": 0.0,
                "holding_days": 0,
                "return_pct": 0.0,
            })
            # Count calendar changes, including an overnight hold under 24h.
            try:
                hold_days = (t.exit_time.date() - t.entry_time.date()).days
            except (AttributeError, TypeError):
                hold_days = 0
            trade_rows.append({
                "timestamp": self._trade_timestamp(t.exit_time),
                "code": t.symbol,
                "side": "sell" if t.direction == 1 else "buy",
                "price": round(t.exit_price, 4),
                "qty": round(t.size, 6),
                "reason": t.exit_reason,
                "pnl": round(t.pnl, 4),
                "holding_days": hold_days,
                "return_pct": round(t.pnl_pct, 2),
            })

        trade_cols = ["timestamp", "code", "side", "price", "qty", "reason", "pnl", "holding_days", "return_pct"]
        pd.DataFrame(trade_rows or [], columns=trade_cols).to_csv(out / "trades.csv", index=False)

        if self._lot_orders is not None:
            pd.DataFrame(
                self._lot_orders, columns=["timestamp", "code", "side", "price", "qty"],
            ).to_csv(out / "lot_size_orders.csv", index=False)

        # Delta-mode adjustment events (both sides, incl. partial increases
        # that have no standalone row in trades.csv). Written only when the
        # run actually executed adjustments; signal-mode runs leave no file.
        if self.rebalance_events:
            event_cols = ["timestamp", "code", "side", "price", "qty", "notional",
                          "target_weight", "reason"]
            pd.DataFrame(self.rebalance_events, columns=event_cols).to_csv(
                out / "rebalance_events.csv", index=False,
            )

        # Metrics
        flat_metrics = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
        pd.DataFrame([flat_metrics]).to_csv(out / "metrics.csv", index=False)

        # HTML visual report (chart_data.json + report.html)
        try:
            from backtest.report_generator import generate_html_report
            generate_html_report(
                out_dir=out,
                config=self.config,
                trades=self.trades,
                equity_snapshots=self.equity_snapshots,
                target_pos=target_pos,
                data_map=data_map,
                metrics=metrics,
                codes=codes,
            )
        except Exception as exc:
            logger.warning("HTML report generation failed: %s", exc)

    # ── Helpers ──

    @staticmethod
    def _safe_price(
        close_df: pd.DataFrame,
        ts: pd.Timestamp,
        symbol: str,
        fallback: float,
    ) -> float:
        """Get close price with fallback."""
        if ts in close_df.index and symbol in close_df.columns:
            val = close_df.at[ts, symbol]
            if pd.notna(val):
                return float(val)
        return fallback
