"""Per-market rule alignment for ETF_ALLOCATION backtests.

The Kotlin side (EtfMarketRules) rejects cross-market mixes and bare tickers,
because ``_detect_market`` silently defaults unknown codes to ``a_share``.
These tests pin the Python-side counterpart: each rule engine must report a
``min_lot`` consistent with its own ``round_size``, otherwise the delta
rebalance no-trade band is wrong for that market.
"""

from backtest.engines.china_a import ChinaAEngine
from backtest.engines.composite import CompositeEngine
from backtest.engines.global_equity import GlobalEquityEngine
from backtest.run_card import BACKTEST_SUMMARY_KEYS, _backtest_summary


def _config():
    return {"codes": [], "start_date": "2024-01-02", "end_date": "2024-01-15"}


class TestMinLot:
    def test_a_share_lot_is_100(self):
        assert ChinaAEngine(_config()).min_lot("510300.SH", 4.0) == 100.0

    def test_hk_lot_is_100(self):
        eng = GlobalEquityEngine(_config(), market="hk")
        assert eng.min_lot("02800.HK", 20.0) == 100.0
        assert eng.round_size(250.0, 20.0) == 200.0  # consistent with min_lot

    def test_us_allows_fractional_shares(self):
        eng = GlobalEquityEngine(_config(), market="us")
        assert eng.min_lot("SPY.US", 500.0) == 0.01
        assert eng.round_size(1.234, 500.0) == 1.23

    def test_composite_routes_min_lot_by_symbol(self):
        eng = CompositeEngine(_config(), ["510300.SH", "02800.HK", "SPY.US"])
        assert eng.min_lot("510300.SH", 4.0) == 100.0
        assert eng.min_lot("02800.HK", 20.0) == 100.0
        assert eng.min_lot("SPY.US", 500.0) == 0.01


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
