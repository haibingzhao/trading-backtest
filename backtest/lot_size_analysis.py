"""Lot-size constraint impact analysis.

Quantifies the capital efficiency loss caused by lot-size rounding
(e.g. A-share 100-share lots, HK per-symbol board lots).

Usage::

    python -m backtest.lot_size_analysis <run_dir>
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def quantify_lot_impact(
    trades_csv: Path,
    initial_cash: float,
    lot_size: int = 100,
    *,
    lot_sizes: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Analyze the impact of lot-size rounding on trading performance.

    Prefer actual entry and increase orders from ``lot_size_orders.csv``.
    Older runs only have round-trip rows in ``trades.csv``, which may split
    one entry across multiple reductions and omit unfilled attempts.
    Count zero-quantity attempts separately from the half-lot estimates.

    Args:
        trades_csv: Path to artifacts/trades.csv.
        initial_cash: Initial capital from config.
        lot_size: Default when there is no symbol-specific increment.
        lot_sizes: Per-symbol increments resolved by the market engine.

    Returns:
        Dict with impact metrics. The scalar lot_size is null for mixed lots.
    """
    orders_csv = trades_csv.with_name("lot_size_orders.csv")
    source = orders_csv if orders_csv.is_file() else trades_csv
    if not source.is_file():
        return {"error": "trades.csv not found"}

    df = pd.read_csv(source, dtype={"code": str})
    if df.empty:
        return {"error": "No trades found"}

    attempts = df[(df["side"] == "buy") & (df["price"] > 0) & (df["qty"] >= 0)]
    if attempts.empty:
        return {"n_trades": 0, "error": "No buy trades found"}

    buys = attempts[attempts["qty"] > 0]
    missed_trades = len(attempts) - len(buys)

    # Keep lot information even when every target was below one lot.
    observed = attempts if buys.empty else buys
    codes = observed["code"] if "code" in observed else pd.Series(index=observed.index, dtype=str)
    effective_lots = {code: (lot_sizes or {}).get(code, lot_size) for code in codes.dropna().unique()}
    increments = codes.map(effective_lots).fillna(lot_size)
    distinct_lots = set(increments)
    # Under a uniform remainder assumption, each filled buy leaves an
    # estimated half of its own board lot uninvested.
    avg_loss = increments.loc[buys.index] * buys["price"] / 2
    invested = buys["qty"] * buys["price"]
    loss_pct = (avg_loss / invested * 100).round(4)
    total_invested = float(invested.round(2).sum())
    capital_utilization = total_invested / initial_cash if initial_cash > 0 else 0

    return {
        "source_file": source.name,
        "lot_size": distinct_lots.pop() if len(distinct_lots) == 1 else None,
        "lot_sizes": effective_lots,
        "n_analyzed_trades": len(buys),
        "avg_rounding_loss_pct": round(float(loss_pct.mean()), 4) if not buys.empty else 0.0,
        "total_estimated_rounding_loss": round(float(avg_loss.round(2).sum()), 2),
        "total_invested_notional": round(total_invested, 2),
        "capital_utilization": round(capital_utilization * 100, 2),
        "missed_trades": missed_trades,
        "max_single_trade_loss_pct": float(loss_pct.max()) if not buys.empty else 0.0,
        "trades_with_high_loss": int((loss_pct > 5.0).sum()),
    }


def format_lot_impact_text(impact: dict[str, Any]) -> str:
    """Format lot-size impact as readable text."""
    if "error" in impact:
        return f"手数约束分析: {impact['error']}"

    if impact["lot_size"] is None:
        lots = "，".join(f"{code} {size:g} 股" for code, size in impact["lot_sizes"].items())
    else:
        lots = f"{impact['lot_size']:g} 股"
    lines = [
        "=" * 60,
        "手数约束影响分析",
        "=" * 60,
        f"整手大小: {lots}",
        f"分析交易数: {impact['n_analyzed_trades']}",
        "",
        f"平均取整损失: {impact['avg_rounding_loss_pct']:.4f}%",
        f"总估算取整损失: {impact['total_estimated_rounding_loss']:,.2f}",
        f"总投入金额: {impact['total_invested_notional']:,.2f}",
        f"资金利用率: {impact['capital_utilization']:.2f}%",
        f"错过交易数(取整为0): {impact['missed_trades']}",
        f"最大单笔损失: {impact['max_single_trade_loss_pct']:.4f}%",
        f"高损失交易(>5%): {impact['trades_with_high_loss']}",
        "=" * 60,
    ]
    if impact.get("source_file") == "trades.csv":
        lines.append("旧回测按往返交易记录估算，可能无法还原实际买单次数和未成交次数。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(run_dir: Path) -> None:
    """CLI entry: analyze lot-size impact from the run's order or trade records."""
    artifacts = run_dir / "artifacts"
    trades_csv = artifacts / "trades.csv"

    config_path = run_dir / "config.json"
    initial_cash = 1_000_000.0
    lot_sizes = {}

    if config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        initial_cash = cfg.get("initial_cash", initial_cash)
        codes = cfg.get("codes", [])
        if codes:
            from backtest.runner import _create_market_engine, _detect_primary_source

            source = _detect_primary_source(codes, cfg.get("source", "tushare"))
            engine = _create_market_engine(source, cfg, codes)
            lot_sizes = {code: engine.min_lot(code, 0.0) for code in codes}

    impact = quantify_lot_impact(trades_csv, initial_cash, lot_sizes=lot_sizes)

    out_path = artifacts / "lot_size_impact.json"
    out_path.write_text(json.dumps(impact, indent=2, ensure_ascii=False), encoding="utf-8")

    print(format_lot_impact_text(impact))
    print(f"\n结果已保存到: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m backtest.lot_size_analysis <run_dir>")
        sys.exit(1)
    main(Path(sys.argv[1]).expanduser())
