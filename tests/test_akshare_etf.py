"""Daily ETF reference prices, using the shape of Sina's full-history response."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from backtest.engines.china_a import ChinaAEngine
from backtest.engines.composite import CompositeEngine
from backtest.loaders.akshare_loader import DataLoader
from backtest.loaders.base import loader_cache_put, with_pre_close
from backtest.models import Position


def test_etf_reference_before_window_and_across_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TRADING_BACKTEST_DATA_CACHE", "1")
    code = "510300.SH"
    start, end = "2024-01-08", "2024-01-09"
    raw = pd.DataFrame({
        "date": ["2024-01-09", "2024-01-05", "2024-01-08"],
        "open": [10.8, 10.0, 11.0],
        "high": [11.0, 10.0, 11.0],
        "low": [10.7, 10.0, 11.0],
        "close": [10.8, 10.0, 11.0],
        "volume": [100, 200, 300],
    })
    provider = Mock(return_value=raw)
    monkeypatch.setitem(sys.modules, "akshare", SimpleNamespace(fund_etf_hist_sina=provider))
    # Pre-fix cache entries cannot supply the Friday close for Monday's open.
    loader_cache_put(
        source="akshare", symbol=code, timeframe="1D", start_date=start, end_date=end,
        fields=None, frame=raw.set_index("date").iloc[[2, 0]],
    )
    loader = DataLoader()
    frame = loader.fetch([code], start, end)[code]
    assert frame.index.tolist() == [pd.Timestamp(start), pd.Timestamp(end)]
    assert frame["pre_close"].tolist() == [10.0, 11.0]
    engine = ChinaAEngine({"codes": [code], "start_date": start, "end_date": end})
    assert not engine.can_execute(code, 1, frame.iloc[0])
    assert engine.can_execute(code, 1, frame.iloc[1])
    pd.testing.assert_frame_equal(loader.fetch([code], start, end)[code], frame)
    provider.assert_called_once_with(symbol="sh510300")


def test_sina_sparse_reference_price_kept_without_future_fill():
    raw = pd.DataFrame({
        "date": ["2024-01-05", "2024-01-08", "2024-01-09"],
        "open": [10, 9, 8], "high": [10, 9, 8], "low": [10, 9, 8], "close": [10, 9, 8],
        "prevclose": [None, "9.5", None],
    })
    ak = SimpleNamespace(fund_etf_hist_sina=Mock(return_value=raw))
    frame = DataLoader()._fetch_etf(ak, "159915.SZ", "2024-01-05", "2024-01-09")
    assert pd.isna(frame["pre_close"].iloc[0])
    assert frame["pre_close"].iloc[1:].tolist() == [9.5, 9.0]


def test_daily_reference_skips_invalid_prices_and_preserves_provider_values():
    frame = pd.DataFrame(
        {
            "close": [10.5, None, 0, float("inf"), 11],
            "pre_close": pd.array([9, 0, None, None, None], dtype="Int64"),
        },
        index=pd.date_range("2024-01-02", periods=5),
    )
    enriched = with_pre_close(frame.iloc[::-1])
    assert enriched["pre_close"].tolist() == [9, 10.5, 10.5, 10.5, 10.5]
    pd.testing.assert_frame_equal(with_pre_close(enriched), enriched)


def test_bad_bar_before_window_cannot_set_reference_price():
    raw = pd.DataFrame({
        "date": ["2024-01-05", "2024-01-08", "2024-01-09"],
        "open": [10, 10, 11], "high": [10, 10, 11], "low": [10, 10, 11],
        "close": [10, 100, 11],  # Monday close exceeds high.
    })
    ak = SimpleNamespace(fund_etf_hist_sina=Mock(return_value=raw))
    frame = DataLoader()._fetch_etf(ak, "510300.SH", "2024-01-09", "2024-01-09")
    assert frame["pre_close"].tolist() == [10]
    assert not ChinaAEngine({}).can_execute("510300.SH", 1, frame.iloc[0])


def test_unknown_reference_does_not_use_closing_change_at_open():
    eng = ChinaAEngine({})
    for direction, change in [(1, 10), (0, -10)]:
        bar = pd.Series({"pre_close": float("nan"), "open": 10, "pct_chg": change})
        assert eng.can_execute("510300.SH", direction, bar)
        # A close-only feed keeps its percentage-based fallback.
        assert not eng.can_execute("510300.SH", direction, bar.drop("open"))


def test_t1_date_falls_back_to_numeric_column_without_index_timestamp():
    code = "510300.SH"
    eng = ChinaAEngine({})
    eng.positions[code] = Position(code, 1, 10, pd.Timestamp("2024-01-02 10:05"), 100)
    assert not eng.can_execute(code, 0, pd.Series({"trade_date": pd.NaT, "open": 10}))
    assert not eng.can_execute(code, 0, pd.Series({"trade_date": 20240101, "open": 10}))
    assert not eng.can_execute(code, 0, pd.Series({"trade_date": 20240102.0, "open": 10}))
    assert eng.can_execute(code, 0, pd.Series({"trade_date": 20240103, "open": 10}))


def test_daily_bounds_round_half_up_and_apply_only_to_limited_funds():
    eng = ChinaAEngine({"price_limits": {"511010.SH": 0.10, "510300.SH": None}})
    up = pd.Series({"pre_close": 10.005, "open": 11.005})
    down = pd.Series({"pre_close": 10.005, "open": 9.006})
    assert eng.can_execute("511010.SH", 1, up)
    assert eng.can_execute("511010.SH", 0, down)
    assert eng._execution_price("511010.SH", up, 1) == 11.006
    assert eng._execution_price("511010.SH", down, -1) == 9.005
    for code in ("510300.SH", "600000.SH"):
        assert eng._execution_price(code, up, 1) == pytest.approx(11.005 * 1.001)


@pytest.mark.parametrize("composite", [False, True])
def test_etf_slippage_stays_within_limits_on_open_delta_and_exit(composite):
    code = "510300.SH"
    config = {"rebalance_mode": "delta", "commission": 0.005, "commission_rate": 0.005}
    eng = CompositeEngine(config, [code, "02800.HK"]) if composite else ChinaAEngine(config)
    frame = pd.DataFrame(
        {"pre_close": 10, "open": [10.999, 9.001, 10.999, 9.001], "close": 10},
        index=pd.bdate_range("2024-01-02", periods=4),
    )
    for ts, weight in zip(frame.index, (0.5, 0.2, 0.6, 0), strict=True):
        eng._rebalance(code, weight, frame, ts, 100_000)
    assert [e["price"] for e in eng.rebalance_events] == [9, 11]
    assert [(t.entry_price, t.exit_price) for t in eng.trades] == [(11, 9), (11, 9)]
