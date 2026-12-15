"""Fixed backtest entrypoint: read config.json, select loader by source, import signal_engine, run engine.

Supports ``source="auto"`` to route codes to loaders by symbol format.
Supports ``interval`` for bar size (1m/5m/15m/30m/1H/4H/1D, default 1D).
Supports ``engine`` for backtest engine (daily/options, default daily).

Usage: ``python -m backtest.runner <run_dir>``
"""

import ast
import importlib.util
import inspect
import json
import logging
import re
import sys
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from backtest.run_card import ETF_MARKET_RULES
from backtest.loaders.registry import (
    FALLBACK_CHAINS,
    LOADER_REGISTRY,
    VALID_SOURCES,
    _NO_NETWORK_FALLBACK_SOURCES,
    get_loader_cls_with_fallback,
    resolve_loader,
)
from backtest.loaders.base import NoAvailableSourceError, validate_ohlc
# Symbol classification lives in ``_market_hooks`` so runner.py and
# composite.py share a single source of truth (audit-2026-05-18 B1+C1+C2).
# ``_detect_market`` is also re-exported here for back-compat with
# ``agent/src/swarm/grounding.py`` and existing tests that import it
# from ``backtest.runner``.
from backtest.engines._market_hooks import (  # noqa: F401  (re-exported)
    _detect_market,
    _detect_submarket,
    _is_china_futures,
    normalize_rule_map,
)

logger = logging.getLogger(__name__)

_VALID_INTERVALS = {"1m", "5m", "15m", "30m", "1H", "4H", "1D"}
_VALID_ENGINES = {"daily", "options"}
_EQUITY_MARKETS = {"CN_A": "a_share", "HK": "hk_equity", "US": "us_equity"}
_Symbol = Annotated[str, Field(pattern=r"^\S+$")]
_Lot = Annotated[int, Field(strict=True, gt=0)]
_PriceLimit = Annotated[float, Field(strict=True, gt=0, lt=1)]


class BacktestConfigSchema(BaseModel):
    """Validates backtest config.json before execution."""

    model_config = ConfigDict(extra="allow")

    codes: List[str]
    start_date: str
    end_date: str
    source: str = "tushare"
    interval: str = "1D"
    engine: str = "daily"
    market: Optional[_Symbol] = None
    etf_market_rules: Optional[_Symbol] = None
    lot_sizes: dict[_Symbol, _Lot] = Field(default_factory=dict)
    t0_symbols: list[_Symbol] = Field(default_factory=list)
    stamp_tax_exempt_symbols: list[_Symbol] = Field(default_factory=list)
    hk_etf_symbols: list[_Symbol] = Field(default_factory=list)
    hk_stamp_tax: float = Field(default=0.001, strict=True, ge=0, le=1)
    price_limits: dict[_Symbol, _PriceLimit | None] = Field(default_factory=dict)
    rebalance_mode: Optional[str] = None
    no_trade_band_pct: Optional[float] = None
    no_trade_band_max_pct: Optional[float] = None
    fundamental_fields: Optional[Dict[str, List[str]]] = None
    event_feeds: Optional[List[Dict[str, Any]]] = None

    @field_validator("lot_sizes", "price_limits")
    @classmethod
    def check_rule_aliases(cls, v: dict, info: ValidationInfo) -> dict:
        normalize_rule_map(v, info.field_name)
        return v

    @field_validator("codes")
    @classmethod
    def codes_not_empty(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("codes must be a non-empty list")
        if any(not c.strip() for c in v):
            raise ValueError("codes must not contain empty strings")
        return v

    @field_validator("start_date", "end_date")
    @classmethod
    def valid_date(cls, v: str) -> str:
        try:
            pd.Timestamp(v)
        except Exception:
            raise ValueError(f"invalid date format: {v!r} (expected YYYY-MM-DD)")
        return v

    @field_validator("interval")
    @classmethod
    def valid_interval(cls, v: str) -> str:
        if v not in _VALID_INTERVALS:
            raise ValueError(f"unsupported interval {v!r}, must be one of {_VALID_INTERVALS}")
        return v

    @field_validator("engine")
    @classmethod
    def valid_engine(cls, v: str) -> str:
        if v not in _VALID_ENGINES:
            raise ValueError(f"unsupported engine {v!r}, must be one of {_VALID_ENGINES}")
        return v

    @field_validator("rebalance_mode")
    @classmethod
    def valid_rebalance_mode(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if v not in ("signal", "delta"):
            raise ValueError(
                f"unsupported rebalance_mode {v!r}, must be 'signal' or 'delta'"
            )
        return v

    @field_validator("no_trade_band_pct", "no_trade_band_max_pct")
    @classmethod
    def valid_band_pct(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        if not (0.0 <= v <= 1.0):
            raise ValueError(
                "no_trade_band_pct / no_trade_band_max_pct must be within [0, 1]"
            )
        return v

    @field_validator("source")
    @classmethod
    def valid_source(cls, v: str) -> str:
        if v not in VALID_SOURCES:
            raise ValueError(f"unsupported source {v!r}, must be one of {VALID_SOURCES}")
        return v

    @field_validator("fundamental_fields")
    @classmethod
    def valid_fundamental_fields(
        cls,
        v: Optional[Dict[str, List[str]]],
    ) -> Optional[Dict[str, List[str]]]:
        if v is None:
            return v
        for table, fields in v.items():
            if not table.strip():
                raise ValueError("fundamental_fields table names must be non-empty strings")
            if any(not field.strip() for field in fields):
                raise ValueError("fundamental_fields field names must be non-empty strings")
        return v

    @field_validator("event_feeds")
    @classmethod
    def valid_event_feeds(cls, v: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
        if v is None:
            return v
        for entry in v:
            if not isinstance(entry, dict):
                raise ValueError(
                    "each event_feeds entry must be an object with name/route_template/event_type"
                )
            for key in ("name", "route_template", "event_type"):
                if not str(entry.get(key, "")).strip():
                    raise ValueError(f"event_feeds entry missing required field: {key}")
        return v

    @model_validator(mode="after")
    def market_matches_codes(self) -> "BacktestConfigSchema":
        if self.market is not None:
            expected = _EQUITY_MARKETS.get(self.market.upper(), self.market.lower())
            mismatches = [c for c in self.codes if _detect_market(c, default="") != expected]
            if mismatches:
                raise ValueError(f"market={self.market!r} does not match codes {mismatches}")
        return self

    @model_validator(mode="after")
    def validate_etf_rules(self) -> "BacktestConfigSchema":
        """Opt-in daily ETF contract. Legacy and non-portfolio runs keep their defaults."""
        if "etf_market_rules" not in self.model_fields_set:
            return self
        if self.etf_market_rules != ETF_MARKET_RULES:
            raise ValueError("unsupported etf_market_rules version")
        if (self.source, self.engine, self.interval, self.rebalance_mode) != ("auto", "daily", "1D", "delta"):
            raise ValueError("ETF market rules require auto/daily/1D/delta")
        extra = self.model_extra or {}
        currencies = {"CN_A": "CNY", "HK": "HKD"}
        if self.market not in currencies or extra.get("currency") != currencies[self.market]:
            raise ValueError("invalid ETF market/currency")
        codes = set(self.codes)
        if len(codes) != len(self.codes):
            raise ValueError("duplicate ETF codes")
        if self.market == "CN_A":
            if not all(re.fullmatch(r"(?:(?:51|56|58)[0-9]{4}\.SH|15[0-9]{4}\.SZ)", c) for c in codes):
                raise ValueError("expected canonical CN_A ETF codes")
            if "t0_symbols" not in self.model_fields_set or not set(self.t0_symbols) <= codes:
                raise ValueError("explicit t0_symbols must be a subset of codes")
            if len(set(self.t0_symbols)) != len(self.t0_symbols) or not self.price_limits.keys() <= codes:
                raise ValueError("duplicate or unrelated CN_A rules")
            if self.model_fields_set & {"lot_sizes", "hk_etf_symbols", "hk_stamp_tax", "stamp_tax_exempt_symbols"}:
                raise ValueError("unexpected HK rules for CN_A")
            if any(type(extra.get(k)) not in (float, int) or extra[k] != 0 for k in ("stamp_tax", "transfer_fee")):
                raise ValueError("CN_A ETF contract requires explicit zero stamp_tax and transfer_fee")
        else:
            if not all(re.fullmatch(r"[0-9]{5}\.HK", c) for c in codes):
                raise ValueError("expected canonical HK ETF codes")
            if self.lot_sizes.keys() != codes or set(self.hk_etf_symbols) != codes or len(self.hk_etf_symbols) != len(codes):
                raise ValueError("lot_sizes and hk_etf_symbols must exactly cover codes")
            if "hk_stamp_tax" not in self.model_fields_set:
                raise ValueError("explicit hk_stamp_tax is required")
            if self.model_fields_set & {"t0_symbols", "price_limits", "stamp_tax_exempt_symbols", "stamp_tax", "transfer_fee"}:
                raise ValueError("unexpected rules for HK ETF portfolio")
        return self

    @model_validator(mode="after")
    def start_before_end(self) -> "BacktestConfigSchema":
        if pd.Timestamp(self.start_date) > pd.Timestamp(self.end_date):
            raise ValueError(
                f"start_date ({self.start_date}) must be <= end_date ({self.end_date})"
            )
        return self


def _load_module_from_file(file_path: Path, module_name: str):
    """Load a Python module from a file path via importlib.

    Args:
        file_path: Path to the ``.py`` file.
        module_name: Logical module name.

    Returns:
        Loaded module object.
    """
    _validate_signal_engine_source(file_path)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _is_literal_node(node: ast.AST) -> bool:
    """Return whether an AST node is made only from literal values."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_literal_node(item) for item in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (key is None or _is_literal_node(key)) and _is_literal_node(value)
            for key, value in zip(node.keys, node.values)
        )
    return False


def _is_safe_constant_assignment(node: ast.AST) -> bool:
    """Return whether a top-level assignment is literal-only."""
    if isinstance(node, ast.Assign):
        return _is_literal_node(node.value)
    if isinstance(node, ast.AnnAssign):
        return node.value is None or _is_literal_node(node.value)
    return False


def _is_safe_reference(node: ast.AST | None) -> bool:
    """Return whether an annotation/base expression cannot call code."""
    if node is None:
        return True
    if isinstance(node, (ast.Name, ast.Attribute, ast.Constant)):
        return True
    if isinstance(node, ast.Subscript):
        return _is_safe_reference(node.value) and _is_safe_reference(node.slice)
    if isinstance(node, ast.Tuple):
        return all(_is_safe_reference(item) for item in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _is_safe_reference(node.left) and _is_safe_reference(node.right)
    return False


def _validate_function_def(node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
    """Reject import-time execution in function definitions."""
    if node.decorator_list:
        raise ValueError(f"Decorators are not allowed on function {node.name!r}")
    for default in [*node.args.defaults, *[d for d in node.args.kw_defaults if d]]:
        if not _is_literal_node(default):
            raise ValueError(f"Non-literal default is not allowed on function {node.name!r}")
    annotations = [node.returns]
    annotations.extend(arg.annotation for arg in node.args.posonlyargs)
    annotations.extend(arg.annotation for arg in node.args.args)
    annotations.extend(arg.annotation for arg in node.args.kwonlyargs)
    annotations.append(node.args.vararg.annotation if node.args.vararg else None)
    annotations.append(node.args.kwarg.annotation if node.args.kwarg else None)
    for annotation in annotations:
        if not _is_safe_reference(annotation):
            raise ValueError(f"Unsafe annotation is not allowed on function {node.name!r}")


def _validate_class_body(node: ast.ClassDef) -> None:
    """Reject import-time execution inside class bodies."""
    if node.decorator_list:
        raise ValueError(f"Decorators are not allowed on class {node.name!r}")
    for base in node.bases:
        if not _is_safe_reference(base):
            raise ValueError(f"Unsafe base class is not allowed on class {node.name!r}")
    if node.keywords:
        raise ValueError(f"Class keywords are not allowed on class {node.name!r}")
    for child in node.body:
        if isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant):
            continue
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _validate_function_def(child)
            continue
        if _is_safe_constant_assignment(child):
            continue
        if isinstance(child, ast.Pass):
            continue
        raise ValueError(
            f"Executable class-level statement {type(child).__name__} is not allowed"
        )


def _validate_signal_engine_source(file_path: Path) -> None:
    """Reject import-time executable statements before loading signal_engine.py."""
    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    except SyntaxError as exc:
        raise ValueError(f"Invalid signal_engine.py syntax: {exc}") from exc

    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "signal_engine":
            raise ValueError(
                "Circular import: 'from signal_engine import ...' imports the file from itself. "
                "Remove this import — SignalEngine is defined in this same file."
            )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _validate_function_def(node)
            continue
        if isinstance(node, ast.ClassDef):
            _validate_class_body(node)
            continue
        if _is_safe_constant_assignment(node):
            continue
        raise ValueError(
            f"Executable top-level statement {type(node).__name__} is not allowed"
        )


def _validate_signal_engine_class(engine_cls) -> None:
    """Pre-flight check: SignalEngine can be instantiated with no args and has generate()."""
    sig = inspect.signature(engine_cls.__init__)
    required = [
        p.name for p in sig.parameters.values()
        if p.name != "self" and p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if required:
        raise ValueError(
            f"SignalEngine.__init__() has required arguments {required}. "
            "All parameters must have default values so the runner can call SignalEngine()."
        )
    if not callable(getattr(engine_cls, "generate", None)):
        raise ValueError(
            "SignalEngine must have a callable 'generate' method. "
            "Expected: def generate(self, data_map: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]"
        )


# --- Market detection ---
# ``_MARKET_PATTERNS``, ``_detect_market``, ``_is_china_futures``,
# ``_detect_submarket`` are imported from ``_market_hooks`` above and
# re-exported here for back-compat (swarm/grounding.py, tests).

# Back-compat: market type -> legacy source name (for engine selection & metrics)
_MARKET_TO_SOURCE = {
    "a_share": "tushare",
    "us_equity": "yfinance",
    "hk_equity": "yfinance",
    "crypto": "okx",
    "futures": "tushare",
    "fund": "tushare",
    "macro": "akshare",
    "forex": "akshare",
}


def _detect_source(code: str) -> str:
    """Infer legacy source name from symbol (back-compat for metrics/engine).

    Args:
        code: Ticker / symbol string.

    Returns:
        Source name (tushare/okx/yfinance/akshare).
    """
    market = _detect_market(code)
    return _MARKET_TO_SOURCE.get(market, "tushare")


def _group_codes_by_market(codes: List[str]) -> Dict[str, List[str]]:
    """Group symbols by detected market type.

    Args:
        codes: List of symbol strings.

    Returns:
        Mapping market_type -> list of codes.
    """
    groups: Dict[str, List[str]] = {}
    for code in codes:
        market = _detect_market(code)
        groups.setdefault(market, []).append(code)
    return groups


def _group_codes_by_source(codes: List[str]) -> Dict[str, List[str]]:
    """Group symbols by inferred source (back-compat).

    Args:
        codes: List of symbol strings.

    Returns:
        Mapping source -> list of codes.
    """
    groups: Dict[str, List[str]] = {}
    for code in codes:
        src = _detect_source(code)
        groups.setdefault(src, []).append(code)
    return groups


def _get_loader(source: str):
    """Return a DataLoader class for a source name, with fallback.

    Args:
        source: Source name (tushare/okx/yfinance/akshare/ccxt).

    Returns:
        DataLoader class.
    """
    try:
        return get_loader_cls_with_fallback(source)
    except NoAvailableSourceError:
        if source in _NO_NETWORK_FALLBACK_SOURCES:
            raise
        # Ultimate fallback for unknown sources
        if "tushare" in LOADER_REGISTRY:
            return LOADER_REGISTRY["tushare"]
        raise


def _normalize_codes(codes: List[str], source: str) -> List[str]:
    """Normalize symbol strings for a source.

    Args:
        codes: Raw code list.
        source: Data source.

    Returns:
        Normalized codes.
    """
    if source in ("okx", "ccxt"):
        return [c.replace("/", "-").upper() for c in codes]
    return codes


# --- Main entry ---

def main(run_dir: Path) -> None:
    """Load config, fetch data, run the selected backtest engine.

    With ``source="auto"``, routes each code through the appropriate loader.

    Args:
        run_dir: Run directory containing ``config.json`` and ``code/signal_engine.py``.
            The path is validated against the allowed run roots
            (``TRADING_BACKTEST_ALLOWED_RUN_ROOTS`` plus the defaults) before any
            file is read so an arbitrary filesystem location cannot be used
            to source ``code/signal_engine.py``.
    """
    # Guard the CLI entry point with the same root whitelist the MCP
    # ``backtest`` tool already uses (src/tools/backtest_tool.py:23). Without
    # this, ``python -m backtest.runner /tmp/attacker_path`` would happily
    # import ``signal_engine.py`` from anywhere on disk; the AST scrubber
    # below blocks executable top-level statements but a method body still
    # runs on instantiation. See ``safe_run_dir`` for the policy.
    from backtest._compat.path_utils import safe_run_dir
    try:
        run_dir = safe_run_dir(str(run_dir))
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(1)

    config_path = run_dir / "config.json"
    if not config_path.exists():
        print(json.dumps({"error": "config.json not found"}))
        sys.exit(1)

    raw_config = json.loads(config_path.read_text(encoding="utf-8"))

    # Counterfactuals use frozen account inputs and limit orders only. There
    # is no user signal code, strategy import or market-data fetch on this path.
    if isinstance(raw_config, dict) and raw_config.get("engine") == "ETF_SHADOW_REPLAY":
        from backtest.engines.etf_shadow import write_shadow_result
        try:
            write_shadow_result(run_dir, raw_config)
        except (TypeError, ValueError, KeyError, ArithmeticError):
            print(json.dumps({"error": "Invalid ETF shadow replay inputs"}))
            sys.exit(1)
        return

    # Validate config schema
    try:
        BacktestConfigSchema(**raw_config)
    except Exception as exc:
        errors = str(exc)
        print(json.dumps({"error": f"Invalid config: {errors}"}))
        sys.exit(1)

    config = raw_config
    source = config.get("source", "tushare")
    codes = config.get("codes", [])

    # Load signal engine
    signal_path = run_dir / "code" / "signal_engine.py"
    if not signal_path.exists():
        print(json.dumps({"error": "code/signal_engine.py not found"}))
        sys.exit(1)

    try:
        signal_module = _load_module_from_file(signal_path, "signal_engine")
    except ValueError as exc:
        # Source-level AST validation (circular self-import, unsafe imports,
        # decorators, top-level statements) raises ValueError. Surface it as a
        # clean JSON envelope instead of a raw traceback so the agent gets an
        # actionable message.
        print(json.dumps({"error": f"SignalEngine source error: {exc}"}))
        sys.exit(1)
    engine_cls = getattr(signal_module, "SignalEngine", None)
    if engine_cls is None:
        print(json.dumps({"error": "SignalEngine class not found in signal_engine.py"}))
        sys.exit(1)

    try:
        _validate_signal_engine_class(engine_cls)
    except ValueError as exc:
        print(json.dumps({"error": f"SignalEngine interface error: {exc}"}))
        sys.exit(1)

    # Data: auto split vs single loader
    interval = config.get("interval", "1D")

    if "etf_frozen_bars" in config or "etf_data_hash" in config:
        from backtest.etf_snapshot import frozen_frames
        try:
            data_map = frozen_frames(config)
        except (ValueError, TypeError, OverflowError) as exc:
            print(json.dumps({"error": f"Invalid frozen ETF inputs: {exc}"}))
            sys.exit(1)
        config["_run_card_effective_sources"] = ["etf_frozen_bars"]
    elif source == "auto":
        data_map = _fetch_auto(codes, config, interval)
    else:
        codes = _normalize_codes(codes, source)
        config["codes"] = codes
        try:
            loader = _get_loader(source)()
        except Exception as exc:
            if not _requires_complete_equities(config):
                raise
            logger.warning("Could not initialize %s: %s", source, exc)
            loader = None
        data_map, sources = _fetch_with_fallback(
            codes, config, interval, _detect_market(codes[0]), loader, source,
        )
        config["_run_card_effective_sources"] = sorted(sources)

    if _requires_complete_equities(config):
        missing = [code for code in codes if code not in data_map]
        if missing:
            print(json.dumps({"error": f"Missing market data for delta portfolio: {missing}"}))
            sys.exit(1)
    if not data_map:
        print(json.dumps({"error": "No data fetched"}))
        sys.exit(1)

    # Engine
    engine_type = config.get("engine", "daily")
    signal_params = config.get("signal_params", {})

    # === Config 参数校验 ===
    if signal_params:
        try:
            sig = inspect.signature(engine_cls.__init__)
            valid_params = set(sig.parameters.keys()) - {"self"}
            # 检查是否有 **kwargs 接收器
            has_var_keyword = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
            unknown_keys = set(signal_params.keys()) - valid_params
            if unknown_keys and not has_var_keyword:
                logger.warning(
                    "config.json signal_params 包含 SignalEngine 未定义的参数: %s。"
                    "这些参数将被忽略。", list(unknown_keys)
                )
            elif unknown_keys and has_var_keyword:
                # 有 **kwargs 但仍检查哪些参数可能是拼写错误
                logger.info(
                    "config.json signal_params 中以下参数通过 **kwargs 传递: %s",
                    list(unknown_keys)
                )
        except (ValueError, TypeError):
            pass  # 无法检查签名时跳过

    signal_engine = engine_cls(**signal_params) if signal_params else engine_cls()

    # Annualization bars
    effective_source = _detect_primary_source(codes, source)
    from backtest.metrics import calc_bars_per_year
    # Cross-market: use calendar-day annualization (bars_per_year=None)
    market_types = {_detect_market(c) for c in codes}
    if len(market_types) > 1:
        bars_per_year = None
    else:
        bars_per_year = calc_bars_per_year(interval, effective_source)

    # Execute on the exact frames already checked, even for explicit providers.
    # A fallback's name belongs in the run card, not in bare-ticker routing.
    providers = config.get("_run_card_effective_sources", [])
    loader = _AutoLoader(data_map, providers[0] if len(providers) == 1 else source)

    if engine_type == "options":
        from backtest.engines.options_portfolio import run_options_backtest
        run_options_backtest(config, loader, signal_engine, run_dir, bars_per_year=bars_per_year)
    else:
        market_engine = _create_market_engine(effective_source, config, codes)
        market_engine.run_backtest(config, loader, signal_engine, run_dir, bars_per_year=bars_per_year)

    # === 最小交易次数告警（基于年化频率） ===
    try:
        import os
        import csv
        from datetime import date as _date

        trades_path = os.path.join(str(run_dir), "artifacts", "trades.csv")
        if os.path.exists(trades_path):
            with open(trades_path, "r", encoding="utf-8") as f:
                trade_count = sum(1 for _ in csv.reader(f)) - 1  # 减去表头

            # 计算回测时长（年）
            start_str = config.get("start_date", "")
            end_str = config.get("end_date", "")
            backtest_years: float | None = None
            if start_str and end_str:
                try:
                    d0 = _date.fromisoformat(start_str[:10])
                    d1 = _date.fromisoformat(end_str[:10])
                    days = (d1 - d0).days
                    if days > 0:
                        backtest_years = days / 365.25
                except (ValueError, TypeError):
                    pass

            if trade_count < 20:
                if backtest_years is not None and backtest_years < 1.0:
                    # 回测不足 1 年，低交易数大概率正常，降级为 info
                    logger.info(
                        "提示: 回测产生 %d 笔交易（回测期 %.1f 个月），统计显著性有限。"
                        "若因市场无机会导致交易少则属正常。",
                        trade_count, backtest_years * 12,
                    )
                elif backtest_years is not None:
                    annual_trades = trade_count / backtest_years
                    if annual_trades >= 10:
                        # 年化频率正常，仅提示绝对数偏少
                        logger.info(
                            "提示: 回测产生 %d 笔交易（年化约 %.0f 笔），频率正常，"
                            "但绝对样本量有限，Sharpe/胜率等指标仅供参考。",
                            trade_count, annual_trades,
                        )
                    else:
                        logger.warning(
                            "⚠ 回测产生 %d 笔交易（%.1f 年，年化仅 %.1f 笔），"
                            "统计显著性有限。若因市场无机会导致交易少则属正常，"
                            "否则建议扩大回测时间窗口或多标的组合回测。",
                            trade_count, backtest_years, annual_trades,
                        )
                else:
                    # 无法计算时长，保留原逻辑但措辞调整
                    logger.warning(
                        "⚠ 回测仅产生 %d 笔交易，统计显著性有限，"
                        "Sharpe/胜率等指标参考价值有限。若因市场无机会导致交易少则属正常。",
                        trade_count,
                    )
    except Exception:
        pass  # 不影响主流程

    # === 规则负担(过拟合风险)告警 ===
    try:
        from backtest.rule_burden import (
            assess_overfit_risk, count_strategy_params, effective_degrees_of_freedom,
        )
        signal_params = config.get("signal_params", {})
        n_params = count_strategy_params(signal_params)
        eff_dof = effective_degrees_of_freedom(signal_params)
        trades_path = os.path.join(str(run_dir), "artifacts", "trades.csv")
        if os.path.exists(trades_path):
            with open(trades_path, "r", encoding="utf-8") as f:
                n_trades = (sum(1 for _ in csv.reader(f)) - 1) // 2  # round trips

            # 收集上下文: 回测时长、市场方向、是否可做空
            rb_backtest_years: float | None = None
            rb_market_return: float | None = None
            rb_allow_short = bool(signal_params.get("allow_short", False))

            start_str = config.get("start_date", "")
            end_str = config.get("end_date", "")
            if start_str and end_str:
                try:
                    from datetime import date as _date
                    d0 = _date.fromisoformat(start_str[:10])
                    d1 = _date.fromisoformat(end_str[:10])
                    days = (d1 - d0).days
                    if days > 0:
                        rb_backtest_years = days / 365.25
                except (ValueError, TypeError):
                    pass

            # 从 OHLCV 数据计算标的区间收益率
            try:
                if data_map:
                    first_df = next(iter(data_map.values()))
                    if first_df is not None and len(first_df) >= 2:
                        close_col = "close" if "close" in first_df.columns else "Close"
                        if close_col in first_df.columns:
                            p0 = float(first_df[close_col].iloc[0])
                            p1 = float(first_df[close_col].iloc[-1])
                            if p0 > 0:
                                rb_market_return = (p1 - p0) / p0
            except Exception:
                pass

            risk = assess_overfit_risk(
                n_params, n_trades,
                effective_dof=eff_dof,
                backtest_years=rb_backtest_years,
                market_return=rb_market_return,
                allow_short=rb_allow_short,
            )
            if risk["level"] in ("warning", "critical"):
                logger.warning(
                    "Rule burden: %d 非默认参数, %d 笔交易 → %s (%s)",
                    n_params, n_trades, risk["level"], risk["message"],
                )
            # Write rule_burden.json artifact
            artifacts_dir = os.path.join(str(run_dir), "artifacts")
            if os.path.isdir(artifacts_dir):
                import json as _json
                rb_path = os.path.join(artifacts_dir, "rule_burden.json")
                with open(rb_path, "w", encoding="utf-8") as f:
                    _json.dump(risk, f, indent=2, ensure_ascii=False)
    except Exception:
        pass  # 不影响主流程


def _create_market_engine(source: str, config: dict, codes: List[str]):
    """Create the appropriate market engine based on data source and market type.

    Routing priority:
      1. Detect market type from symbol patterns (futures, forex, etc.)
      2. Fall back to source-based routing (okx->crypto, tushare->china_a, etc.)

    Args:
        source: Data source (okx/ccxt/tushare/akshare/yfinance).
        config: Backtest configuration.
        codes: Instrument codes.

    Returns:
        BaseEngine subclass instance.
    """
    # Detect dominant market type from codes
    markets = {_detect_market(c) for c in codes} if codes else set()

    # Cross-market -> CompositeEngine
    if len(markets) > 1:
        from backtest.engines.composite import CompositeEngine
        return CompositeEngine(config, codes)

    # Futures routing (Wave 2)
    if "futures" in markets:
        # Distinguish China vs global futures by exchange suffix
        if any(_is_china_futures(c) for c in codes):
            from backtest.engines.china_futures import ChinaFuturesEngine
            return ChinaFuturesEngine(config)
        from backtest.engines.global_futures import GlobalFuturesEngine
        return GlobalFuturesEngine(config)

    # Forex routing (Wave 2)
    if "forex" in markets:
        from backtest.engines.forex import ForexEngine
        return ForexEngine(config)

    # Qualified equities always use their own rules, independent of provider.
    # Unknown codes also default to a_share in the legacy detector, so check
    # explicitly before overriding source-based routing for bare US tickers.
    if markets & {"us_equity", "hk_equity"}:
        from backtest.engines.global_equity import GlobalEquityEngine
        return GlobalEquityEngine(config, market=_detect_submarket(codes))
    if "a_share" in markets and all(_detect_market(c, default="") for c in codes):
        from backtest.engines.china_a import ChinaAEngine
        return ChinaAEngine(config)

    # Original routing (Wave 1)
    if source in ("okx", "ccxt"):
        from backtest.engines.crypto import CryptoEngine
        return CryptoEngine(config)
    elif source in ("tushare", "akshare", "futu"):
        from backtest.engines.china_a import ChinaAEngine
        return ChinaAEngine(config)
    elif source == "yfinance":
        from backtest.engines.global_equity import GlobalEquityEngine
        market = _detect_submarket(codes)
        return GlobalEquityEngine(config, market=market)
    else:
        from backtest.engines.crypto import CryptoEngine
        return CryptoEngine(config)


def _detect_primary_source(codes: List[str], source: str) -> str:
    """Pick primary source for annualization (e.g. bars per year).

    Args:
        codes: All symbols.
        source: Config ``source`` field.

    Returns:
        Dominant source name.
    """
    if source != "auto":
        return source
    groups = _group_codes_by_source(codes)
    if len(groups) == 1:
        return list(groups.keys())[0]
    # Mixed: use the source with the most symbols
    return max(groups, key=lambda s: len(groups[s]))


def _requires_complete_equities(config: dict) -> bool:
    """An explicit ETF allocation must not silently lose a portfolio member."""
    return (
        config.get("rebalance_mode") == "delta"
        and (config.get("market") or "").upper() in _EQUITY_MARKETS
    )


def _fetch_with_fallback(
    codes: List[str], config: dict, interval: str, market: str, loader: Any,
    source: str = "auto",
) -> tuple[dict, set[str]]:
    """Fetch and validate once, retaining each symbol's first usable provider."""
    primary = getattr(loader, "name", source)
    candidates = [primary] if loader is not None else []
    if source not in _NO_NETWORK_FALLBACK_SOURCES:
        candidates.extend(name for name in FALLBACK_CHAINS.get(market, []) if name != primary)
    fill_missing = _requires_complete_equities(config) or (
        source == "auto" and market in _EQUITY_MARKETS.values()
        and all(_detect_market(c, default="") for c in codes)
    )
    collected = {}
    sources = set()
    for name in candidates:
        pending = [c for c in codes if c not in collected]
        if not pending:
            break
        try:
            if name != primary:
                if name not in LOADER_REGISTRY:
                    continue
                loader = LOADER_REGISTRY[name]()
                if not loader.is_available():
                    continue
            requested = _normalize_codes(pending, name)
            pass_fields = name == "tushare" or (name == primary and source != "auto")
            fields = config.get("extra_fields") if pass_fields else None
            frames = loader.fetch(
                requested, config.get("start_date", ""), config.get("end_date", ""),
                interval=interval, **({"fields": fields} if fields else {}),
            )
            usable = _sanitize_data_map(
                {code: frames[key] for code, key in zip(pending, requested) if key in frames},
                interval,
            )
        except Exception as exc:
            if name == primary and source != "auto" and not fill_missing:
                raise
            logger.warning("Could not load %s via %s: %s", pending, name, exc)
            continue
        if usable:
            collected.update(usable)
            sources.add(name)
            if not fill_missing:
                break
    return collected, sources


def _fetch_auto(codes: List[str], config: dict, interval: str = "1D") -> dict:
    """Auto mode: route each market group through fallback chain.

    Args:
        codes: All symbols.
        config: Backtest config dict.
        interval: Bar interval string.

    Returns:
        Merged ``code -> DataFrame`` map.
    """
    market_groups = _group_codes_by_market(codes)
    merged = {}
    sources = set()

    for market, market_codes in market_groups.items():
        try:
            loader = resolve_loader(market)
        except NoAvailableSourceError as exc:
            if _requires_complete_equities(config):
                logger.warning("No available data source for %s: %s", market, exc)
                continue
            # Fallback: try legacy source mapping
            legacy_src = _MARKET_TO_SOURCE.get(market, "tushare")
            logger.warning("Fallback chain failed for %s: %s — trying %s", market, exc, legacy_src)
            LoaderCls = _get_loader(legacy_src)
            loader = LoaderCls()
        except Exception as exc:
            # An availability probe may fail before the resolver reaches
            # the remaining providers. Try each provider independently.
            logger.warning("Could not resolve loader for %s: %s", market, exc)
            loader = None

        result, providers = _fetch_with_fallback(market_codes, config, interval, market, loader)
        merged.update(result)
        sources.update(providers)

    config["_run_card_effective_sources"] = sorted(sources)
    return merged


def _sanitize_data_map(data_map: dict, interval: str = "1D") -> dict:
    """Drop structurally-invalid OHLC bars from every fetched frame.

    Each loader only drops NaN rows, so a bar that violates the OHLC
    invariants (``high < low``, a non-positive price, or a high/low that fails
    to bracket open/close) can still reach the backtest and surface as NaN/inf
    metrics. Applying :func:`validate_ohlc` here — the single point every
    fetched map converges through — guards every source uniformly (``auto``,
    single-source, runtime fallback, and any future loader), so the per-loader
    checks no longer have to be added one at a time.

    Args:
        data_map: ``code -> DataFrame`` map as returned by a loader fetch.
        interval: Requested bar interval, used to reject disguised daily bars.

    Returns:
        The same mapping with each frame's invalid bars removed.
    """
    result = {}
    for code, frame in data_map.items():
        if frame is None or frame.empty:
            continue
        is_cn_hk = _detect_market(code, default="") in {"a_share", "hk_equity"}
        if is_cn_hk:
            # A close-only provider cannot supply a next-open execution. Try
            # the next provider rather than using a close as the same day's open.
            if not {"open", "close"}.issubset(frame.columns):
                logger.warning("Missing open or close for %s", code)
                continue
            columns = [c for c in ("open", "high", "low", "close") if c in frame]
            prices = frame[columns].apply(pd.to_numeric, errors="coerce")
            valid = ((prices > 0) & (prices < float("inf"))).fillna(False).all(axis=1)
            frame = frame.loc[valid].copy()
            frame[columns] = prices.loc[valid]
        frame = validate_ohlc(frame)
        if frame.empty or ("close" in frame and frame["close"].isna().all()):
            continue
        # Some providers and older caches return daily bars for minute
        # requests. Mainland and HK sessions have no midnight-only series.
        if (
            interval.endswith(("m", "H"))
            and is_cn_hk
            and isinstance(frame.index, pd.DatetimeIndex)
            and frame.index.equals(frame.index.normalize())
        ):
            logger.warning("Ignoring daily bars for %s at requested interval %s", code, interval)
            continue
        result[code] = frame
    return result


class _AutoLoader:
    """Return the same sanitized data used for provider selection."""

    def __init__(self, data_map: dict, name: str = "auto"):
        self._data = data_map
        self.name = name

    def fetch(self, codes, start_date, end_date, fields=None, interval="1D"):
        """Return preloaded rows for requested codes."""
        return {c: df for c, df in self._data.items() if c in codes}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m backtest.runner <run_dir>")
        sys.exit(1)
    main(Path(sys.argv[1]))
