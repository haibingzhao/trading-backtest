"""Exercise ETF contracts through the runner with deterministic, offline bars."""

import hashlib
import json
import sys

import pandas as pd

from backtest import runner


def _run_contract(tmp_path, monkeypatch, dates, weights, *, prices=20.0, **rules):
    monkeypatch.setenv("TRADING_BACKTEST_ALLOWED_RUN_ROOTS", str(tmp_path))
    # runner imports the strategy under this fixed name. Restore it after the test.
    monkeypatch.setitem(sys.modules, "signal_engine", None)
    bars = pd.DataFrame({col: prices for col in ("open", "high", "low", "close")}, index=dates)
    bars["volume"] = 100_000
    loader = runner._AutoLoader({code: bars.copy() for code in weights})
    monkeypatch.setattr(runner, "resolve_loader", lambda market: loader)

    config = {
        "codes": list(weights),
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "source": "auto",
        "initial_cash": 200_000,
        "rebalance_mode": "delta",
        **rules,
    }
    config_bytes = json.dumps(config).encode()
    (tmp_path / "config.json").write_bytes(config_bytes)
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "signal_engine.py").write_text(
        "import pandas as pd\n"
        f"WEIGHTS = {weights!r}\n"
        "class SignalEngine:\n"
        "    def generate(self, data_map):\n"
        "        return {code: pd.Series(WEIGHTS[code], index=df.index)\n"
        "                for code, df in data_map.items()}\n",
        encoding="utf-8",
    )

    runner.main(tmp_path)

    card = json.loads((tmp_path / "run_card.json").read_text(encoding="utf-8"))
    assert card["reproducibility"]["config_hash"] == hashlib.sha256(config_bytes).hexdigest()
    for key in ("lot_sizes", "t0_symbols", "hk_stamp_tax", "hk_etf_symbols", "price_limits"):
        if key in config:
            assert card["backtest"][key] == config[key]
    return tmp_path / "artifacts"


def test_cn_etf_intraday_sell_and_next_day_retry(tmp_path, monkeypatch):
    dates = pd.DatetimeIndex([
        "2024-01-02 10:00", "2024-01-02 10:05", "2024-01-02 10:10", "2024-01-03 10:00",
    ])
    # Both open at 10:05 and request a reduction at 10:10. Keep the lower
    # target through the following morning so a blocked sale can be retried.
    weights = {code: [0.305, 0.145, 0.145, 0.145] for code in ("518880.SH", "510300.SH")}
    artifacts = _run_contract(
        tmp_path, monkeypatch, dates, weights, market="CN_A", interval="5m",
        t0_symbols=["518880.SH"], commission=0.005, commission_rate=0.005, stamp_tax=0.0,
    )
    trades = pd.read_csv(artifacts / "trades.csv", parse_dates=["timestamp"])
    entries = trades[trades["side"] == "buy"]
    assert set(entries["code"]) == set(weights)
    assert (entries["timestamp"] == dates[1]).all()
    reductions = trades[trades["reason"] == "rebalance"].set_index("code")
    assert reductions["holding_days"].to_dict() == {"518880.SH": 0, "510300.SH": 1}
    events = pd.read_csv(artifacts / "rebalance_events.csv", parse_dates=["timestamp"])
    assert events["side"].tolist() == ["sell", "sell"]
    assert events["qty"].tolist() == [1600, 1600]
    assert events.set_index("code")["timestamp"].to_dict() == {
        "518880.SH": dates[2], "510300.SH": dates[3],
    }
    assert "pre_close" not in pd.read_csv(artifacts / "ohlcv_510300.SH.csv")


def test_auto_daily_ohlcv_only_uses_each_etf_limit(tmp_path, monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=4)
    weights = {code: [0.3, 0.3, 0, 0] for code in ("588000.SH", "510300.SH")}
    artifacts = _run_contract(
        tmp_path, monkeypatch, dates, weights, prices=[10, 11, 11, 11],
        market="CN_A", commission=0.005, commission_rate=0.005, stamp_tax=0.0,
    )
    trades = pd.read_csv(artifacts / "trades.csv", parse_dates=["timestamp"])
    buys = trades[trades["side"] == "buy"].set_index("code", verify_integrity=True)
    assert buys["timestamp"].to_dict() == {"588000.SH": dates[1], "510300.SH": dates[2]}


def test_us_delta_keeps_fractional_shares_and_costs(tmp_path, monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=4)
    artifacts = _run_contract(
        tmp_path, monkeypatch, dates, {"SPY.US": [0.123456, 0.321234, 0.321234, 0.0]},
        market="US", slippage_us=0, us_commission=0,
    )
    events = pd.read_csv(artifacts / "rebalance_events.csv")
    assert events["qty"].tolist() == [1977.78]
    trades = pd.read_csv(artifacts / "trades.csv")
    assert trades["qty"].tolist() == [3212.34, 3212.34]
    assert pd.read_csv(artifacts / "equity.csv")["equity"].eq(200_000).all()
    assert not (artifacts / "lot_size_orders.csv").exists()


def test_below_lot_targets_are_counted_even_without_a_filled_trade(tmp_path, monkeypatch):
    artifacts = _run_contract(
        tmp_path, monkeypatch, pd.bdate_range("2024-01-02", periods=3),
        {"2800.hk": [0.02, 0.02, 0.02]}, market="HK", lot_sizes={"02800.HK": 500},
    )
    impact = json.loads((artifacts / "lot_size_impact.json").read_text(encoding="utf-8"))
    assert impact["missed_trades"] == 2
    assert impact["n_analyzed_trades"] == 0
    assert impact["lot_sizes"] == {"2800.hk": 500}
    assert pd.read_csv(artifacts / "trades.csv").empty


def test_hk_etf_symbol_lots_for_fills_and_next_order(tmp_path, monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=3)
    # At a flat price of 20 each 1% of equity represents 100 shares before
    # rounding. The final signal goes to next_order only (one-bar lag).
    weights = {
        "02800.HK": [0.320, 0.115, 0.285],
        "03033.HK": [0.119, 0.269, 0.111],
        "03466.HK": [0.091, 0.166, 0.079],
    }
    lots = {"02800.HK": 500, "03033.HK": 200, "03466.HK": 50}
    artifacts = _run_contract(
        tmp_path, monkeypatch, dates, weights, market="HK",
        lot_sizes=lots, hk_etf_symbols=list(lots), slippage_hk=0.00001,
        hk_stamp_tax=0.0, hk_commission=0.0, hk_levy=0.0, hk_settlement=0.0,
    )
    events = pd.read_csv(artifacts / "rebalance_events.csv")
    events = events.set_index("code", verify_integrity=True)
    assert events["qty"].to_dict() == {"02800.HK": 2000, "03033.HK": 1600, "03466.HK": 750}
    assert events["side"].to_dict() == {"02800.HK": "sell", "03033.HK": "buy", "03466.HK": "buy"}
    # Sub-tick slippage (±0.0002) rounds back to 20 on both sides.
    assert (events["price"] == 20.0).all()
    trades = pd.read_csv(artifacts / "trades.csv")
    assert (trades["qty"] % trades["code"].map(lots) == 0).all()
    impact = json.loads((artifacts / "lot_size_impact.json").read_text(encoding="utf-8"))
    assert impact["lot_sizes"] == lots
    assert impact["source_file"] == "lot_size_orders.csv"
    assert impact["n_analyzed_trades"] == 5
    buys = pd.read_csv(artifacts / "lot_size_orders.csv")
    assert buys.groupby("code")["qty"].sum().to_dict() == {
        "02800.HK": 3000, "03033.HK": 2600, "03466.HK": 1650,
    }
    orders = json.loads((artifacts / "next_order.json").read_text(encoding="utf-8"))
    assert orders["equity"] == 200_000
    assert {o["symbol"]: o["estimated_size"] for o in orders["orders"]} == {
        "02800.HK": 2500, "03033.HK": 1000, "03466.HK": 750,
    }


def test_versioned_etf_rules_and_evidence(tmp_path, monkeypatch):
    from pytest import raises

    base = {
        "etf_market_rules": "cn-hk-1", "source": "auto", "engine": "daily", "interval": "1D",
        "rebalance_mode": "delta", "market": "HK", "currency": "HKD", "hk_stamp_tax": .001,
        "lot_sizes": {"02800.HK": 500}, "hk_etf_symbols": ["02800.HK"],
    }
    dates = pd.bdate_range("2026-12-01", periods=3)
    _run_contract(tmp_path, monkeypatch, dates, {"02800.HK": [.2, .2, .2]}, **base)
    card = json.loads((tmp_path / "run_card.json").read_text())
    from backtest.run_card import engine_build_sha256

    assert card["engine_capabilities"]["etf_market_rules"] == "cn-hk-1"
    assert card["engine_capabilities"]["engine_build_sha256"] == engine_build_sha256()
    assert card["backtest"]["etf_market_rules"] == "cn-hk-1"
    config = json.loads((tmp_path / "config.json").read_text())
    for override in (
        {"etf_market_rules": "future"}, {"lot_sizes": {}}, {"hk_etf_symbols": []},
        {"codes": ["2800.HK"]}, {"currency": "CNY"}, {"interval": "1m"},
        {"t0_symbols": ["510300.SH"]}, {"codes": ["02800.HK", "02800.HK"]},
        {"stamp_tax": 0.01}, {"transfer_fee": 0}, {"t0_symbols": []},
    ):
        with raises(ValueError):
            runner.BacktestConfigSchema(**(config | override))
    del config["hk_stamp_tax"]
    with raises(ValueError, match="hk_stamp_tax"):
        runner.BacktestConfigSchema(**config)


def test_versioned_cn_etf_explicit_defaults(tmp_path, monkeypatch):
    from pytest import raises

    dates = pd.bdate_range("2026-12-01", periods=3)
    _run_contract(
        tmp_path, monkeypatch, dates, {"588000.SH": [.2, .2, .2]}, market="CN_A", currency="CNY",
        interval="1D", engine="daily", etf_market_rules="cn-hk-1", t0_symbols=[], stamp_tax=0., transfer_fee=0.,
    )
    summary = json.loads((tmp_path / "run_card.json").read_text())["backtest"]
    assert summary["stamp_tax"] == summary["transfer_fee"] == 0.
    assert summary["t0_symbols"] == []
    config = json.loads((tmp_path / "config.json").read_text())
    for override in (
        {"codes": ["588000.SZ"]}, {"t0_symbols": ["518880.SH"]}, {"transfer_fee": .2},
        {"price_limits": {"00001.HK": .1}}, {"hk_stamp_tax": 0.}, {"lot_sizes": {}},
    ):
        with raises(ValueError):
            runner.BacktestConfigSchema(**(config | override))
    del config["t0_symbols"]
    with raises(ValueError, match="t0_symbols"):
        runner.BacktestConfigSchema(**config)
