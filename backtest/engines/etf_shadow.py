"""One frozen ETF dispatch with an optional alternative.

The host supplies its verified session calendar, the end-labelled five-minute
bars from decision to close, and one mark per trading session. A daily proxy
uses a single subsequent open only. The proxy never produces risk labels.
Quantities are shares. No forced liquidation or automatic future rebalancing.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal, ROUND_UP
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.engines.etf_execution import _tick
from backtest.run_card import engine_build_sha256

_CONTRACT = "etf-shadow-v1"
_FIVE = 300_000
_MARKETS = {
    "CN_A": (r"(?:(?:51|56|58)\d{4}\.SH|15\d{4}\.SZ)", "Asia/Shanghai"),
    "HK": (r"\d{5}\.HK", "Asia/Hong_Kong"),
    "US": (r"[A-Z]+\.US", "America/New_York"),
}


def _check(condition: bool) -> None:
    if not condition:
        raise ValueError("invalid shadow contract")


def _amount(value: object, positive: bool = False) -> Decimal:
    d = Decimal(str(value))
    _check(d.is_finite() and 0 <= d < Decimal("1e18") and (not positive or d > 0))
    return d


def _shares(value: object) -> int:
    qty = _amount(value)
    _check(qty == int(qty))
    return int(qty)


@dataclass(frozen=True)
class _Fill:
    code: str
    signed: int
    price: Decimal
    fee: Decimal
    time: int


def _validate_clock(cfg: dict, raw: list) -> None:
    zone = ZoneInfo(_MARKETS[cfg["market"]][1])
    stamps = [datetime.fromtimestamp(t / 1000, zone) for t in raw]
    _check(raw and len(raw) <= 80 and raw == sorted(set(raw)))
    _check(raw[0] >= cfg["availableAt"] and cfg["availableAt"] < cfg["expiresAt"])
    first = date.fromisoformat(cfg["dates"][0])
    available = datetime.fromtimestamp(cfg["availableAt"] / 1000, zone).date()
    _check(all(t.date() == first and not t.second and not t.microsecond for t in stamps))
    if cfg["mode"] == "DAILY_PROXY":
        _check(first > available and len(raw) == 1 and stamps[0].time() == time(9, 30))
        return
    _check(cfg["mode"] == "INTRADAY" and first == available and raw[0] < cfg["expiresAt"])
    end = cfg["sessionClose"]
    _check(raw[-1] + _FIVE == end)
    expected = []
    for t in range(raw[0], end, _FIVE):
        local = datetime.fromtimestamp(t / 1000, zone).time()
        if cfg["market"] != "US":
            lunch = time(11, 30) if cfg["market"] == "CN_A" else time(12)
            if lunch <= local < time(13):
                continue
        _check(time(9, 30) <= local < time(16) and not local.minute % 5)
        expected.append(t)
    _check(raw == expected)


def _simulate(cfg: dict, plan: list, positions: dict[str, int], marks: dict, bars: dict) -> dict:
    cash = _amount(cfg["cash"])
    start = cash + sum(q * _amount(cfg["marks"][s], True) for s, q in positions.items())
    _check(start > 0)
    qty = positions.copy()
    commission = _amount(cfg["cost"]["rate"])
    minimum = _amount(cfg["cost"]["minimum"])
    levy = _amount(cfg["cost"]["levy"])
    _check(max(commission, levy) <= 1)
    sells, buys = [], []
    _check(len(plan) <= 128 and len({o["symbol"] for o in plan}) == len(plan))
    for o in plan:
        s = o["symbol"]
        limit = _amount(o["limit"], True)
        size = _shares(o["quantity"])
        lot = _shares(cfg["lots"][s])
        _check(s in bars and s in marks and lot > 0 and size > 0 and size % lot == 0)
        _check(limit % _tick(cfg["market"], limit) == 0)
        if o["side"] == "SELL":
            _check(size <= qty.get(s, 0) - _shares(cfg["locked"].get(s, 0)))
            sells.append((s, size, limit))
        else:
            _check(o["side"] == "BUY")
            buys.append((s, size, limit))

    def fee(value: Decimal) -> Decimal:
        return (max(commission * value, minimum) + levy * value).quantize(Decimal(".01"), rounding=ROUND_UP)

    fills: list[_Fill] = []
    earliest = cfg["starts"][0]
    for side, orders in ((-1, sells), (1, buys)):
        if side == 1:
            # The actual host will not launch the buy phase until all sells
            # settle. A partially filled sell basket therefore blocks buys.
            if len(fills) < len(sells):
                break
            if fills:
                earliest = max(f.time for f in fills)
                if earliest >= cfg["buyCutoff"]:
                    break
            _check(sum(q * p + fee(q * p) for _, q, p in orders) <= cash)
        for s, size, limit in orders:
            for t, (op, high, low, _) in zip(cfg["starts"], bars[s], strict=True):
                if t < earliest or (low > limit if side == 1 else high < limit):
                    continue
                # Better open or the crossed limit. Slippage is already in
                # the frozen limit and never appears as a second cash debit.
                price = min(op, limit) if side == 1 else max(op, limit)
                charge = fee(price * size)
                cash -= side * size * price + charge
                _check(cash >= 0)
                qty[s] = qty.get(s, 0) + side * size
                fills.append(_Fill(s, side * size, price, charge, t + _FIVE))
                break

    navs = [start]
    peak = start
    dd = Decimal(0)
    for index in range(len(cfg["dates"])):
        value = cash + sum(q * marks[s][index] for s, q in qty.items())
        _check(value >= 0)
        peak = max(peak, value)
        dd = max(dd, (peak - value) / peak)
        navs.append(value)
    _check(cash == _amount(cfg["cash"]) - sum(f.signed * f.price + f.fee for f in fills))
    return {
        "drawdown": str(dd), "netReturn": str((navs[-1] - start) / start),
        "fees": str(sum(f.fee for f in fills)), "unfilled": len(plan) - len(fills),
        "nav": [str(v) for v in navs],
        "fills": [{"symbol": f.code, "end": f.time, "signed": f.signed,
                   "price": str(f.price), "fee": str(f.fee)} for f in fills],
    }


def replay(cfg: dict) -> dict:
    _check(cfg["contract"] == _CONTRACT and cfg["engine"] == "ETF_SHADOW_REPLAY")
    _check(cfg["market"] in _MARKETS and not cfg["openOrders"] and not cfg["hedge"])
    dates = [date.fromisoformat(d) for d in cfg["dates"]]
    _check(dates == sorted(set(dates)) and len(dates) in (5, 20, 60))
    _validate_clock(cfg, cfg["starts"])
    held = {s: _shares(q) for s, q in cfg["positions"].items()}
    _check(all(_shares(q) <= held[s] for s, q in cfg["locked"].items()))
    marks, bars = {}, {}
    _check(0 < len(cfg["closes"]) <= 128 and held.keys() <= cfg["closes"].keys())
    for s, prices in cfg["closes"].items():
        _check(re.fullmatch(_MARKETS[cfg["market"]][0], s) and len(prices) == len(dates))
        marks[s] = [_amount(p, True) for p in prices]
        bars[s] = [tuple(_amount(p, True) for p in row) for row in cfg["bars"][s]]
        _check(len(bars[s]) == len(cfg["starts"]))
        for op, high, low, close in bars[s]:
            _check(low <= min(op, close) <= max(op, close) <= high)
            if cfg["mode"] == "DAILY_PROXY":
                _check(low == high)
    a = _simulate(cfg, cfg["a"], held, marks, bars)
    b = None
    if cfg.get("b") is not None:
        try:
            b = _simulate(cfg, cfg["b"], held, marks, bars)
        except (ValueError, ArithmeticError, KeyError, TypeError):
            # The original path remains eligible for the classification denominator.
            b = None
    return {"contract": _CONTRACT, "mode": cfg["mode"], "a": a, "b": b}


def write_shadow_result(run_dir: Path, cfg: dict) -> None:
    result = replay(cfg)
    result["engineHash"] = engine_build_sha256()
    result["configHash"] = hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest()
    dest = run_dir / "artifacts"
    dest.mkdir(exist_ok=True)
    (dest / "etf_shadow.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
