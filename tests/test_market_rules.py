"""Per-market rule alignment for ETF_ALLOCATION backtests.

The Kotlin side (EtfMarketRules) rejects cross-market mixes and bare tickers,
because ``_detect_market`` silently defaults unknown codes to ``a_share``.
These tests pin the Python-side counterpart: each rule engine must report a
``min_lot`` consistent with its own ``round_size``, otherwise the delta
rebalance no-trade band is wrong for that market.
"""

import pandas as pd
import pytest

from backtest.engines.china_a import ChinaAEngine, _price_limit
from backtest.engines.composite import CompositeEngine
from backtest.engines.global_equity import GlobalEquityEngine
from backtest.models import Position
from backtest.run_card import BACKTEST_SUMMARY_KEYS, _backtest_summary
from backtest.runner import BacktestConfigSchema, _create_market_engine


def _config():
    return {"codes": [], "start_date": "2024-01-02", "end_date": "2024-01-15"}


class TestMinLot:
    def test_a_share_lot_is_100(self):
        assert ChinaAEngine(_config()).min_lot("510300.SH", 4.0) == 100.0

    def test_hk_lot_drives_rounding_and_band_floor(self):
        eng = GlobalEquityEngine({"lot_sizes": {"02800.HK": 500}}, market="hk")
        assert eng.min_lot("02800.HK", 22) == 500
        assert eng.round_size(250, 22) == 0
        assert eng.round_size(999, 22, symbol="02800.HK") == 500
        assert eng._no_trade_band(300_000, "02800.HK", 22) == 500 * 22
        assert eng._no_trade_band(100_000, "02800.HK", 22) == 5_000  # cap still applies

    @pytest.mark.parametrize(("symbol", "lot", "price", "cash"), [
        ("02800.HK", 500, 20.26, 10_130),
        ("03033.HK", 200, 3.004, 600.8),
        ("03466.HK", 50, 16.01, 800.5),
    ])
    def test_exact_lot_after_division_is_not_lost(self, symbol, lot, price, cash):
        eng = GlobalEquityEngine({
            "lot_sizes": {symbol: lot}, "initial_cash": cash, "slippage_hk": 0,
            "hk_stamp_tax": 0, "hk_levy": 0, "hk_commission": 0, "hk_settlement": 0,
        }, market="hk")
        ts = pd.Timestamp("2024-01-02")
        frame = pd.DataFrame({"open": [price], "close": [price]}, index=[ts])
        assert eng.round_size((cash - 0.01) / price, price, symbol=symbol) == 0
        eng._rebalance(symbol, 1, frame, ts, cash)
        assert eng.positions[symbol].size == lot
        assert eng.capital == 0
        result = eng._compute_next_order({symbol: pd.Series([1], index=[ts])}, {symbol: frame}, [symbol])
        assert result["orders"][0]["estimated_size"] == lot

    def test_missing_hk_lot_warns_once_per_symbol(self, caplog):
        eng = GlobalEquityEngine(_config(), market="hk")
        assert eng.min_lot("09988.HK", 20) == 100
        assert eng.round_size(250, 20, symbol="09988.HK") == 200
        assert caplog.text.count("09988.HK") == 1
        assert "100" in caplog.text

    def test_no_open_action_when_target_is_less_than_one_board_lot(self):
        code = "02800.HK"
        eng = GlobalEquityEngine({"lot_sizes": {code: 500}, "initial_cash": 25_000}, market="hk")
        frame = pd.DataFrame({"close": [20]}, index=pd.DatetimeIndex(["2024-01-02"]))
        order = eng._compute_next_order(
            {code: pd.Series([0.2], index=frame.index)}, {code: frame}, [code],
        )
        assert order["orders"][0]["estimated_size"] == 0
        assert order["orders"][0]["action"] == "wait"
        assert not order["has_action"]

    def test_us_allows_fractional_shares(self):
        eng = GlobalEquityEngine(_config(), market="us")
        assert eng.min_lot("SPY.US", 500.0) == 0.01
        assert eng.round_size(1.234, 500.0) == 1.23

    def test_composite_routes_min_lot_by_symbol(self):
        config = {"lot_sizes": {"02800.HK": 500, "03033.HK": 200}}
        eng = CompositeEngine(config, ["510300.SH", "02800.HK", "03033.HK", "SPY.US"])
        assert eng.min_lot("510300.SH", 4.0) == 100.0
        assert eng.min_lot("02800.HK", 20.0) == 500
        assert eng.min_lot("SPY.US", 500.0) == 0.01
        eng._active_symbol = "SPY.US"
        assert eng.round_size(250, 20, symbol="03033.HK") == 200
        assert eng.round_size(250, 20, symbol="02800.HK") == 0
        assert eng.round_size(1.234, 20, symbol="SPY.US") == 1.23

    def test_hk_cash_scaling_preserves_board_lots(self):
        code = "02800.HK"
        eng = GlobalEquityEngine({
            "lot_sizes": {code: 500}, "initial_cash": 30_000, "slippage_hk": 0,
            "rebalance_mode": "delta", "hk_stamp_tax": 0,
        }, market="hk")
        ts = pd.Timestamp("2024-01-02")
        df = pd.DataFrame({"open": [20]}, index=[ts])
        eng._rebalance(code, 1.0, df, ts, 30_000)
        assert eng.positions[code].size == 1000  # 1500 + fees exceeds cash
        assert eng.capital > 0
        eng.capital = 17_000
        eng._rebalance(code, 1.0, df, ts, 80_000)
        assert eng.rebalance_events[0]["qty"] == 500
        assert eng.positions[code].size == 1500

    def test_affordability_uses_fees_for_actual_lots_on_open_and_add(self):
        code = "2800.hk"
        eng = GlobalEquityEngine({
            "lot_sizes": {"02800.HK": 500}, "hk_etf_symbols": ["02800.HK"],
            "initial_cash": 10_003, "slippage_hk": 0,
        }, market="hk")
        ts = pd.Timestamp("2024-01-02")
        eng._rebalance(code, 0.4, pd.DataFrame({"open": [20]}, index=[ts]), ts, 100_000)
        assert eng.positions[code].size == 500
        assert eng.capital == pytest.approx(0.735)
        eng.capital = 10_003
        assert eng._partial_increase(code, 2000, 20, ts) == 500
        assert eng.capital == pytest.approx(0.735)
        eng.capital = 10_002
        assert eng._partial_increase(code, 2000, 20, ts) == 0
        assert eng.capital == 10_002


class TestHongKongFees:
    def test_stock_slippage_preserves_an_exact_duty_boundary(self):
        eng = GlobalEquityEngine({
            "slippage_hk": 0.002, "hk_commission": 0, "hk_levy": 0, "hk_settlement": 0,
        }, market="hk")
        price = eng.apply_slippage(1.60, 1, symbol="00700.HK")
        assert eng.calc_commission(312500, price, 1, True, symbol="00700.HK") == 501

    @pytest.mark.parametrize("is_open", [True, False])
    def test_exemption_is_per_symbol_and_stock_duty_rounds_up(self, is_open):
        codes = ["02800.HK", "03033.HK", "00700.HK", "SPY.US"]
        eng = CompositeEngine({
            "stamp_tax_exempt_symbols": [codes[0]], "hk_etf_symbols": [codes[1]],
            "hk_commission": 0.0002, "hk_levy": 0.00005, "hk_settlement": 0.00001,
        }, codes)
        base = 1001 * 0.00026
        for code in codes[:2]:
            assert eng.calc_commission(100, 10.01, 1, is_open, symbol=code) == pytest.approx(base)
        assert eng.calc_commission(100, 10.01, 1, is_open, symbol=codes[2]) == pytest.approx(base + 2)
        assert eng.calc_commission(100, 10, 1, is_open, symbol=codes[2]) == pytest.approx(1.26)
        assert eng.calc_commission(100, 10, 1, is_open, symbol=codes[3]) == 0

    @pytest.mark.parametrize("is_open", [True, False])
    def test_global_zero_rate_preserves_other_charges(self, is_open):
        eng = GlobalEquityEngine({"hk_stamp_tax": 0.0}, market="hk")
        fees = eng.calc_commission(500, 22, 1, is_open, symbol="02800.HK")
        assert fees == pytest.approx(11_000 * (0.00015 + 0.0000565 + 0.00002))

    @pytest.mark.parametrize(("price", "expected"), [
        (0.9995, 1), (1.001, 1.002), (5.003, 5.005), (10.006, 10.01), (19.991, 19.99),
        (20.009, 20), (20.01, 20.02), (100.03, 100.05), (200.06, 200.1),
        (500.11, 500.2), (1000.26, 1000.5), (2000.5, 2001),
    ])
    def test_part_d_ticks_only_for_declared_etfs(self, price, expected):
        eng = GlobalEquityEngine({"hk_etf_symbols": ["02800.HK"], "slippage_hk": 0}, market="hk")
        assert eng.apply_slippage(price, 1, symbol="02800.HK") == expected
        assert eng.apply_slippage(price, 1, symbol="00700.HK") == price


class TestChinaETF:
    @pytest.mark.parametrize("trade_date", [None, pd.NaT, 20240102, 20240102.0, "invalid"])
    def test_same_day_sale_blocked_with_numeric_or_missing_date(self, trade_date):
        eng = ChinaAEngine({})
        code = "510300.SH"
        eng.positions[code] = Position(code, 1, 10, pd.Timestamp("2024-01-02 09:35"), 100)
        bar = pd.Series({"trade_date": trade_date, "open": 10}, name=pd.Timestamp("2024-01-02 10:05"))
        assert not eng.can_execute(code, 0, bar)

    @pytest.mark.parametrize("composite", [False, True])
    def test_t0_is_an_explicit_exception_to_same_day_sell_only(self, composite):
        config = {"t0_symbols": ["518880.SH"]}
        codes = ["518880.SH", "510300.SH", "159937.SZ", "02800.HK"]
        eng = CompositeEngine(config, codes) if composite else ChinaAEngine(config)
        for code in codes[:3]:
            eng.positions[code] = Position(code, 1, 10, pd.Timestamp("2024-01-02 10:00"), 200)
        bar = pd.Series({"open": 10, "pre_close": 10}, name=pd.Timestamp("2024-01-02 11:00"))
        assert eng.can_execute("518880.SH", 0, bar)
        assert not eng.can_execute("518880.SH", -1, bar)
        assert not eng.can_execute("510300.SH", 0, bar)
        assert not eng.can_execute("159937.SZ", 0, bar)  # unlisted gold ETF
        down = pd.Series({"open": 9, "pre_close": 10}, name=bar.name)
        assert not eng.can_execute("518880.SH", 0, down)
        bar.name = pd.Timestamp("2024-01-03 09:30")
        assert eng.can_execute("510300.SH", 0, bar)

    def test_engine_stops_observe_same_day_resale_limits(self):
        eng = ChinaAEngine({
            "t0_symbols": ["518880.SH"],
            "stop_rules": {"stop_loss": {"enabled": True, "pct": 0.03}},
        })
        codes = ["518880.SH", "510300.SH"]
        dates = pd.DatetimeIndex(["2024-01-02 10:00", "2024-01-02 11:00", "2024-01-03 10:00"])
        frame = pd.DataFrame({"open": [10, 9.5, 9.5], "close": [10, 9.5, 9.5]}, index=dates)
        targets = pd.DataFrame({c: [0.2, 0.0, 0.0] for c in codes}, index=dates)
        closes = pd.DataFrame({c: frame["close"] for c in codes})
        eng._execute_bars(dates, dict.fromkeys(codes, frame), closes, targets, codes)
        assert [(t.symbol, t.exit_time, t.exit_reason) for t in eng.trades] == [
            ("518880.SH", dates[1], "stop_loss"), ("510300.SH", dates[2], "stop_loss"),
        ]

    def test_limit_uses_open_not_end_of_day_change(self):
        eng = ChinaAEngine({})
        assert _price_limit("588000.SH") == _price_limit("159915.SZ") == 0.20
        assert _price_limit("159937.SZ") == _price_limit("159928.SZ") == 0.10
        up = pd.Series({"pre_close": 10, "open": 12, "close": 11, "pct_chg": 10})
        assert not eng.can_execute("588000.SH", 1, up)
        assert eng.can_execute("588000.SH", 0, up)
        down = pd.Series({"pre_close": 10, "open": 8, "close": 10})
        assert not eng.can_execute("588000.SH", 0, down)
        assert eng.can_execute("588000.SH", 1, down)
        later = pd.Series({"pre_close": 10, "open": 11.999, "close": 12, "pct_chg": 20})
        assert eng.can_execute("588000.SH", 1, later)
        assert not eng.can_execute("510300.SH", 1, later)
        assert not eng.can_execute("588000.SH", 1, pd.Series({"pct_chg": 20}))

    @pytest.mark.parametrize("second_close", [9.5, 10.0, 10.5])
    def test_opening_stops_and_delta_sizes_ignore_future_close(self, second_close):
        eng = ChinaAEngine({
            "initial_cash": 100_000, "rebalance_mode": "delta", "commission_rate": 0.005,
            "t0_symbols": ["518880.SH"], "slippage": 0,
            "stop_rules": {"stop_loss": {"enabled": True, "pct": 0.03}},
        })
        code = "518880.SH"
        dates = pd.bdate_range("2024-01-02", periods=3)
        frame = pd.DataFrame({"open": 10, "close": [10, second_close, 10]}, index=dates)
        targets = pd.DataFrame({code: [0.8, 0.4, 0.4]}, index=dates)
        closes = pd.DataFrame({code: frame["close"]})
        eng._execute_bars(dates, {code: frame}, closes, targets, [code])
        assert [(e["side"], e["qty"]) for e in eng.rebalance_events] == [("sell", 4100)]
        assert not any(t.exit_reason == "stop_loss" for t in eng.trades)
        assert eng.equity_snapshots[1].unrealized == pytest.approx(3900 * (second_close - 10))

    def test_blocked_trailing_stop_keeps_peak_and_filled_stop_prevents_reentry(self):
        eng = ChinaAEngine({
            "t0_symbols": ["518880.SH"], "slippage": 0, "rebalance_mode": "delta",
            "stop_rules": {"stop_loss": {"enabled": True, "pct": 0.25, "trailing_pct": 0.05}},
        })
        codes = ["518880.SH", "510300.SH"]
        dates = pd.DatetimeIndex([
            "2024-01-02 09:35", "2024-01-02 10:00", "2024-01-02 14:00", "2024-01-03 10:00",
        ])
        frame = pd.DataFrame({"open": [10, 11, 10, 10], "close": [10, 11, 10, 10]}, index=dates)
        targets = pd.DataFrame(0.3, index=dates, columns=codes)
        closes = pd.DataFrame({c: frame["close"] for c in codes})
        eng._execute_bars(dates, dict.fromkeys(codes, frame), closes, targets, codes)
        assert eng.equity_snapshots[2].positions == 1
        assert [(t.symbol, t.exit_time) for t in eng.trades if t.exit_reason == "stop_loss"] == [
            ("518880.SH", dates[2]), ("510300.SH", dates[3]),
        ]

    def test_etf_price_limit_overrides_and_511_model(self):
        up = pd.Series({"open": 11, "pre_close": 10})
        assert _price_limit("511010.SH") is None
        assert ChinaAEngine({}).can_execute("511010.SH", 1, up)
        eng = ChinaAEngine({"price_limits": {"511010.SH": 0.10, "159928.SZ": 0.20, "510300.SH": None}})
        assert not eng.can_execute("511010.SH", 1, up)
        assert eng.can_execute("159928.SZ", 1, up)
        assert eng.can_execute("510300.SH", 1, up)


class TestRuleConfig:
    @pytest.mark.parametrize("rules", [
        {"lot_sizes": {"02800.HK": 0}}, {"lot_sizes": {"02800.HK": -100}},
        {"lot_sizes": {"02800.HK": True}}, {"lot_sizes": {"02800.HK": 1.5}},
        {"lot_sizes": {"02800.HK": "500"}}, {"t0_symbols": "518880.SH"},
        {"t0_symbols": [" "]}, {"stamp_tax_exempt_symbols": [123]},
        {"hk_stamp_tax": -0.01}, {"price_limits": {"588000.SH": 20}},
        {"lot_sizes": {"2800.HK": 500, "02800.hk": 100}},
        {"price_limits": {"588000.SH": 0.2, "588000.sh": None}},
    ])
    def test_fail_fast_on_invalid_rules(self, rules):
        with pytest.raises(ValueError):
            BacktestConfigSchema(**{**_config(), "codes": ["02800.HK"], **rules})

    @pytest.mark.parametrize(("market", "codes"), [
        ("CN_A", ["SPY"]), ("HK", ["510300.SH"]), ("US", ["SPY.US", "02800.HK"]),
        ("CN_A", ["510300.SH", "02800.HK"]),
    ])
    def test_declared_market_rejects_unknown_and_mismatched_symbols(self, market, codes):
        with pytest.raises(ValueError, match="market"):
            BacktestConfigSchema(**{**_config(), "market": market, "codes": codes})

    def test_undeclared_composite_and_us_contract_remain_valid(self):
        BacktestConfigSchema(**{**_config(), "codes": ["510300.SH", "02800.HK"]})
        BacktestConfigSchema(**{**_config(), "market": "US", "codes": ["SPY.US"]})

    @pytest.mark.parametrize(("market", "code", "source", "expected"), [
        ("CN_A", "518880.SH", "tencent", 100), ("HK", "02800.HK", "eastmoney", 500),
        ("US", "SPY.US", "yahoo", 0.01),
    ])
    def test_declared_market_survives_provider_fallback(self, market, code, source, expected):
        config = {**_config(), "market": market, "codes": [code], "lot_sizes": {"02800.HK": 500}}
        BacktestConfigSchema(**config)
        assert _create_market_engine(source, config, [code]).min_lot(code, 20) == expected

    @pytest.mark.parametrize(("code", "source", "expected"), [
        ("518880.SH", "tencent", 100), ("02800.HK", "eastmoney", 500),
        ("02800.HK", "local", 500), ("SPY.US", "yahoo", 0.01),
        ("SPY", "yfinance", 0.01),  # preserve legacy bare ticker routing
    ])
    def test_symbol_routing_without_market(self, code, source, expected):
        config = {**_config(), "codes": [code], "lot_sizes": {"02800.HK": 500}}
        assert _create_market_engine(source, config, [code]).min_lot(code, 20) == expected


class TestRunCardMarketEcho:
    def test_market_and_currency_are_echoed(self):
        config = {
            "codes": ["02800.HK"],
            "start_date": "2024-01-02",
            "end_date": "2024-01-15",
            "market": "HK",
            "currency": "HKD",
            "rebalance_mode": "delta",
        }
        summary = _backtest_summary(config)
        assert summary["market"] == "HK"
        assert summary["currency"] == "HKD"
        assert summary["rebalance_mode"] == "delta"
        assert "market" in BACKTEST_SUMMARY_KEYS
        assert "currency" in BACKTEST_SUMMARY_KEYS
