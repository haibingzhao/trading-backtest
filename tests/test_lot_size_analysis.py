"""Board-lot impact must use the increment of each traded symbol."""

import json

from backtest.lot_size_analysis import format_lot_impact_text, main, quantify_lot_impact


def test_estimate_uses_each_buy_lot_and_keeps_fallback(tmp_path):
    trades = tmp_path / "trades.csv"
    trades.write_text(
        "code,side,price,qty\n"
        "02800.HK,buy,20,1000\n"
        "03033.HK,buy,4,200\n"
        "03033.HK,sell,4,200\n"
        "510300.SH,buy,5,100\n"
        "03466.HK,buy,10,0\n"
    )
    result = quantify_lot_impact(
        trades, 100_000, lot_sizes={"02800.HK": 500, "03033.HK": 200},
    )
    assert result["source_file"] == "trades.csv"
    assert result["lot_size"] is None
    assert result["lot_sizes"] == {"02800.HK": 500, "03033.HK": 200, "510300.SH": 100}
    assert result["n_analyzed_trades"] == 3
    assert result["total_estimated_rounding_loss"] == 250 * 20 + 100 * 4 + 50 * 5
    assert result["avg_rounding_loss_pct"] == 41.6667
    assert result["missed_trades"] == 1
    assert "02800.HK 500 股" in format_lot_impact_text(result)


def test_order_log_counts_real_entries_and_increases_instead_of_exit_slices(tmp_path):
    # The same original position was realized across three reductions.
    trades = tmp_path / "trades.csv"
    trades.write_text("code,side,price,qty\n" + "02800.HK,buy,21,500\n" * 3)
    (tmp_path / "lot_size_orders.csv").write_text(
        "timestamp,code,side,price,qty\n"
        "2025-07-03,02800.HK,buy,20,1000\n"
        "2025-07-15,02800.HK,buy,23,500\n"
        "2025-07-19,02800.HK,buy,22,0\n"
    )
    result = quantify_lot_impact(trades, 100_000, lot_sizes={"02800.HK": 500})
    assert result["source_file"] == "lot_size_orders.csv"
    assert result["n_analyzed_trades"] == 2
    assert result["missed_trades"] == 1
    assert result["total_estimated_rounding_loss"] == 250 * (20 + 23)
    assert result["total_invested_notional"] == 31_500


def test_only_missed_orders_produce_finite_metrics_even_without_trades_csv(tmp_path):
    (tmp_path / "lot_size_orders.csv").write_text(
        "timestamp,code,side,price,qty\n"
        "2025-07-03,02800.HK,buy,20,0\n"
        "2025-07-03,03033.HK,buy,4,0\n"
    )
    lot_sizes = {"02800.HK": 500, "03033.HK": 200}
    result = quantify_lot_impact(tmp_path / "trades.csv", 5_000, lot_sizes=lot_sizes)
    assert result["missed_trades"] == 2
    assert result["n_analyzed_trades"] == 0
    assert result["lot_sizes"] == lot_sizes
    assert result["total_invested_notional"] == 0
    assert result["total_estimated_rounding_loss"] == 0
    assert "错过交易数(取整为0): 2" in format_lot_impact_text(result)
    json.dumps(result, allow_nan=False)


def test_uniform_lot_argument_is_compatible(tmp_path):
    trades = tmp_path / "trades.csv"
    trades.write_text("code,side,price,qty\n03110.HK,buy,10,100\n")
    result = quantify_lot_impact(trades, 100_000, 50)
    assert result["lot_size"] == 50
    assert result["total_estimated_rounding_loss"] == 250


def test_cli_resolves_configured_lots_via_market_engine(tmp_path):
    lot_sizes = {"02800.HK": 500, "03033.HK": 200}
    config = {"source": "auto", "codes": list(lot_sizes), "lot_sizes": lot_sizes}
    (tmp_path / "config.json").write_text(json.dumps(config))
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "trades.csv").write_text(
        "code,side,price,qty\n02800.HK,buy,20,1000\n03033.HK,buy,4,200\n"
    )
    main(tmp_path)
    result = json.loads((artifacts / "lot_size_impact.json").read_text())
    assert result["lot_sizes"] == lot_sizes
    assert result["total_estimated_rounding_loss"] == 5400
