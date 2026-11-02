"""Contract tests for delta rebalance mode (rebalance_mode="delta").

Covers the target-weight portfolio contract: same-direction weight changes
must trade the share delta when it exceeds the no-trade band, stay put when
it does not, and never change behaviour of the default "signal" mode.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from backtest.engines.china_a import ChinaAEngine
from backtest.models import Position
from backtest.run_card import write_run_card
from backtest.runner import BacktestConfigSchema


SYMBOL = "510300.SH"
SYMBOL2 = "510500.SH"

# Rising, gently-trending prices: no limit-up/limit-down, always tradable.
PRICES = [10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8, 10.9]
PRICES2 = [5.0, 5.05, 5.1, 5.15, 5.2, 5.25, 5.3, 5.35, 5.4, 5.45]
DATES = pd.bdate_range("2024-01-02", periods=10)


def make_frame(prices=PRICES, pre_close_shift=True):
    pre_close = [prices[0]] + prices[:-1] if pre_close_shift else prices
    return pd.DataFrame(
        {
            "open": prices,
            "close": prices,
            "high": prices,
            "low": prices,
            "pre_close": pre_close,
        },
        index=DATES,
    )


class DummyLoader:
    """Offline loader returning a fixed data map."""

    def __init__(self, data_map):
        self._data = data_map

    def fetch(self, codes, start_date, end_date, fields=None, interval="1D"):
        return {c: self._data[c] for c in codes}


class WeightEngine:
    """Signal engine whose output IS the target weight series (precomputed)."""

    def __init__(self, weights):
        self.w = weights

    def generate(self, data_map):
        return {c: pd.Series(v, dtype=float) for c, v in self.w.items()}


def zero_cost_config(**overrides):
    """Config with all friction disabled so trade sizes are exactly computable."""
    cfg = {
        "codes": [SYMBOL],
        "initial_cash": 1_000_000,
        "start_date": "2024-01-02",
        "end_date": "2024-01-15",
        "slippage": 0.0,
        "commission_rate": 0.0,
        "commission_min": 0.0,
        "stamp_tax": 0.0,
        "transfer_fee": 0.0,
    }
    cfg.update(overrides)
    return cfg


def run(weights, **cfg_overrides):
    """Run a backtest with zero friction; return the engine after execution."""
    config = zero_cost_config(**cfg_overrides)
    engine = ChinaAEngine(config)
    engine.run_backtest(
        config,
        DummyLoader({SYMBOL: make_frame()}),
        WeightEngine({SYMBOL: pd.Series(weights, index=DATES)}),
        Path("/tmp/delta-rebalance-test"),
        write_artifacts=False,
    )
    return engine


def run_multi(weights_map, *, run_dir=None, write_artifacts=False,
              artifact_dir=None, **cfg_overrides):
    """Two-symbol run used to exercise both buy- and sell-side adjustments."""
    config = zero_cost_config(codes=[SYMBOL, SYMBOL2], **cfg_overrides)
    frames = {SYMBOL: make_frame(), SYMBOL2: make_frame(PRICES2)}
    engine = ChinaAEngine(config)
    engine.run_backtest(
        config,
        DummyLoader(frames),
        WeightEngine({c: pd.Series(w, index=DATES) for c, w in weights_map.items()}),
        Path(run_dir or "/tmp/delta-rebalance-multi"),
        write_artifacts=write_artifacts,
        artifact_dir=artifact_dir,
    )
    return engine


class TestDeltaRebalance:
    def test_same_direction_weight_change_trades_delta(self):
        # Weight 0.50 (day 0-4) -> 0.20 (day 5-9): a 30%-of-equity reduction,
        # far above the default 2% band. While the weight is constant the
        # daily drift (~0.25% of equity) stays inside the band, so the ONLY
        # rebalance trade is the step change itself.
        engine = run([0.5] * 5 + [0.2] * 5, rebalance_mode="delta")
        rebalances = [t for t in engine.trades if t.exit_reason == "rebalance"]
        assert len(rebalances) == 1
        trade = rebalances[0]

        # Open: 0.5 * 1_000_000 / 10.1 = 49504 -> lot-rounded 49500 shares.
        # Bar 6 (2024-01-10; Jan 6-7 is a weekend) equity = 1_024_750,
        # target 0.2 * that / 10.6 = 19334 -> 19300 shares.
        # Delta sell = 49500 - 19300 = 30200.
        assert trade.exit_time == pd.Timestamp("2024-01-10")
        assert trade.size == 30200
        assert trade.entry_price == pytest.approx(10.1)
        assert trade.exit_price == pytest.approx(10.6)
        assert trade.pnl == pytest.approx(30200 * (10.6 - 10.1))

        # Remaining position is closed by end_of_backtest; sizes sum to open.
        closes = [t for t in engine.trades if t.exit_reason == "end_of_backtest"]
        assert len(closes) == 1
        assert closes[0].size == 19300
        assert closes[0].size + trade.size == 49500

    def test_within_band_no_trade(self):
        # 0.50 -> 0.51: delta notional ~0.3% of equity < default 2% band.
        engine = run([0.5] * 5 + [0.51] * 5, rebalance_mode="delta")
        assert [t.exit_reason for t in engine.trades] == ["end_of_backtest"]
        assert engine.trades[0].size == 49500  # position untouched

    def test_just_above_band_trades(self):
        # 0.50 -> 0.49: delta ~2_200 shares * 10.6 = 23_320 notional, just
        # above the default 2% band (20_495 at day-6 equity) -> trades.
        engine = run([0.5] * 5 + [0.49] * 5, rebalance_mode="delta")
        assert [t.exit_reason for t in engine.trades] == ["rebalance", "end_of_backtest"]

    def test_signal_mode_default_unchanged(self):
        # Regression guard: without rebalance_mode, same-direction change
        # must produce NO trade (legacy open/close/flip semantics).
        engine = run([0.5] * 5 + [0.2] * 5)
        assert [t.exit_reason for t in engine.trades] == ["end_of_backtest"]
        assert engine.trades[0].size == 49500

    def test_zero_target_still_closes_via_signal_path(self):
        engine = run([0.5] * 5 + [0.0] * 5, rebalance_mode="delta")
        assert [t.exit_reason for t in engine.trades] == ["signal"]
        assert engine.trades[0].size == 49500

    def test_partial_increase_has_no_standalone_trade_record(self):
        # TradeRecord models a complete round trip, so a partial INCREASE
        # (buy more of an existing position) cannot emit one on its own — it is
        # folded into the position at a weighted-average entry price and
        # realised on the final close. This is a deliberate contract:
        # trade_count / turnover understate the buy side of delta rebalances.
        engine = run([0.2] * 5 + [0.5] * 5, rebalance_mode="delta")
        assert [t.exit_reason for t in engine.trades] == ["end_of_backtest"]
        trade = engine.trades[0]
        # Open: 0.2 * 1M / 10.1 -> 19800 shares; the increase adds shares.
        assert trade.size > 19800
        # Weighted-average entry is above the original 10.1 (added at 10.6).
        assert 10.1 < trade.entry_price < 10.6
        # Realised PnL is still correct: (exit - avg_entry) * size.
        assert trade.pnl == pytest.approx((trade.exit_price - trade.entry_price) * trade.size)


class TestNoTradeBand:
    def make_engine(self, **overrides):
        return ChinaAEngine(zero_cost_config(**overrides))

    def test_band_formula(self):
        engine = self.make_engine()
        # max(2% * 1M, 1 lot * 10) = 20_000; cap 5% * 1M = 50_000.
        assert engine._no_trade_band(1_000_000, SYMBOL, 10.0) == pytest.approx(20_000)

    def test_band_capped_by_max_pct(self):
        engine = self.make_engine(no_trade_band_pct=0.10)
        # max(100_000, 1_000) = 100_000 -> capped at 5% * 1M = 50_000.
        assert engine._no_trade_band(1_000_000, SYMBOL, 10.0) == pytest.approx(50_000)

    def test_band_lot_floor_for_small_equity(self):
        engine = self.make_engine(no_trade_band_pct=0.001)
        # max(0.1% * 10_000 = 10, 1 lot = 1_000) = 1_000 -> cap 500.
        assert engine._no_trade_band(10_000, SYMBOL, 10.0) == pytest.approx(500)

    def test_band_zero_equity(self):
        engine = self.make_engine()
        assert engine._no_trade_band(0, SYMBOL, 10.0) == 0.0


class TestPartialMechanics:
    def make_engine_with_position(
        self, capital=50_000.0, size=1000.0, entry=10.0, entry_commission=5.0,
    ):
        engine = ChinaAEngine(zero_cost_config())
        engine.capital = capital
        engine.positions[SYMBOL] = Position(
            symbol=SYMBOL,
            direction=1,
            entry_price=entry,
            entry_time=pd.Timestamp("2024-01-02"),
            size=size,
            leverage=1.0,
            entry_bar_idx=0,
            entry_commission=entry_commission,
        )
        return engine

    def test_partial_increase_weighted_average_entry(self):
        engine = self.make_engine_with_position()
        engine._partial_increase(SYMBOL, 500.0, 12.0, pd.Timestamp("2024-01-10"))
        pos = engine.positions[SYMBOL]
        assert pos.size == 1500.0
        assert pos.entry_price == pytest.approx((1000 * 10 + 500 * 12) / 1500)
        assert engine.capital == pytest.approx(50_000 - 500 * 12)

    def test_partial_increase_cash_constraint_scales_down(self):
        engine = self.make_engine_with_position(capital=3_000.0)
        engine._partial_increase(SYMBOL, 500.0, 12.0, pd.Timestamp("2024-01-10"))
        pos = engine.positions[SYMBOL]
        # available 3_000 / 12 = 250 -> lot-rounded 200 shares.
        assert pos.size == 1200.0
        assert engine.capital == pytest.approx(3_000 - 200 * 12)

    def test_partial_reduce_records_trade_and_releases_margin(self):
        engine = self.make_engine_with_position()
        capital_before = engine.capital
        engine._partial_reduce(SYMBOL, 400.0, 11.0, pd.Timestamp("2024-01-10"))
        pos = engine.positions[SYMBOL]
        assert pos.size == 600.0
        # margin released 400*10 = 4_000 + pnl 400*(11-10) = 400 -> 4_400,
        # zero commission configured.
        assert engine.capital == pytest.approx(capital_before + 4_400)
        assert len(engine.trades) == 1
        trade = engine.trades[0]
        assert trade.exit_reason == "rebalance"
        assert trade.size == 400.0
        assert trade.pnl == pytest.approx(400.0)
        assert trade.pnl_pct == pytest.approx(10.0)  # vs margin 400*10

    def test_partial_reduce_entry_commission_prorated(self):
        engine = self.make_engine_with_position(entry_commission=10.0)
        engine._partial_reduce(SYMBOL, 300.0, 11.0, pd.Timestamp("2024-01-10"))
        pos = engine.positions[SYMBOL]
        assert pos.entry_commission == pytest.approx(7.0)  # 10 * 700/1000
        assert engine.trades[0].commission == pytest.approx(3.0)  # sold share


class TestMarketRuleInteraction:
    def test_limit_down_blocks_partial_sell(self):
        # Bar with -10% close: can_execute must block the reduce. Target 0.05
        # implies ~5_555 shares vs 10_000 held -> a reduction, so the blocked
        # path is the sell side.
        engine = ChinaAEngine(
            zero_cost_config(rebalance_mode="delta", no_trade_band_pct=0.0)
        )
        engine.positions[SYMBOL] = Position(
            symbol=SYMBOL, direction=1, entry_price=10.0,
            entry_time=pd.Timestamp("2024-01-02"), size=10_000.0,
            entry_bar_idx=0,
        )
        limit_down_bar = pd.Series(
            {"open": 9.0, "close": 9.0, "pre_close": 10.0},
            name=pd.Timestamp("2024-01-10"),
        )
        engine._adjust_position(SYMBOL, 0.05, limit_down_bar, pd.Timestamp("2024-01-10"), 1_000_000)
        assert engine.trades == []
        assert engine.positions[SYMBOL].size == 10_000.0

    def test_limit_up_blocks_partial_buy(self):
        # Bar with +10% close: buying is blocked (limit-up), selling is not.
        engine = ChinaAEngine(
            zero_cost_config(rebalance_mode="delta", no_trade_band_pct=0.0)
        )
        engine.positions[SYMBOL] = Position(
            symbol=SYMBOL, direction=1, entry_price=10.0,
            entry_time=pd.Timestamp("2024-01-02"), size=10_000.0,
            entry_bar_idx=0,
        )
        limit_up_bar = pd.Series(
            {"open": 11.0, "close": 11.0, "pre_close": 10.0},
            name=pd.Timestamp("2024-01-10"),
        )
        # Target 0.2 * 1M / 11 ≈ 18_100 shares > 10_000 held -> increase (buy).
        engine._adjust_position(SYMBOL, 0.2, limit_up_bar, pd.Timestamp("2024-01-10"), 1_000_000)
        assert engine.trades == []
        assert engine.positions[SYMBOL].size == 10_000.0

    def test_sub_lot_delta_skipped(self):
        engine = ChinaAEngine(
            zero_cost_config(rebalance_mode="delta", no_trade_band_pct=0.0)
        )
        engine.positions[SYMBOL] = Position(
            symbol=SYMBOL, direction=1, entry_price=10.0,
            entry_time=pd.Timestamp("2024-01-02"), size=10_000.0,
            entry_bar_idx=0,
        )
        bar = pd.Series(
            {"open": 10.0, "close": 10.0, "pre_close": 10.0},
            name=pd.Timestamp("2024-01-10"),
        )
        # Target 10_010 shares: delta 10 shares < one lot of 100 -> skip.
        engine._adjust_position(SYMBOL, 0.1001, bar, pd.Timestamp("2024-01-10"), 1_000_000)
        assert engine.trades == []
        assert engine.positions[SYMBOL].size == 10_000.0


class TestNextOrderAdjust:
    def test_next_order_reports_adjust(self):
        # Day 8 weight 0.2 executes on day 9; day 9's raw signal 0.02 never
        # executes (no day 10 in range) -> end position stays at 0.2 sizing
        # while the recommendation targets 0.02 -> "adjust".
        weights = [0.5] * 5 + [0.2] * 4 + [0.02]
        engine = run(weights, rebalance_mode="delta", no_trade_band_pct=0.001)
        signal_map = {SYMBOL: pd.Series(weights, index=DATES)}
        result = engine._compute_next_order(
            signal_map, {SYMBOL: make_frame()}, [SYMBOL]
        )
        order = result["orders"][0]
        assert order["action"] == "adjust"
        assert order["delta_size"] < 0
        assert order["delta_notional"] > 0

    def test_next_order_hold_in_signal_mode(self):
        weights = [0.5] * 5 + [0.2] * 4 + [0.02]
        engine = run(weights)  # default signal mode
        signal_map = {SYMBOL: pd.Series(weights, index=DATES)}
        result = engine._compute_next_order(
            signal_map, {SYMBOL: make_frame()}, [SYMBOL]
        )
        assert result["orders"][0]["action"] == "hold"


class TestConfigSchema:
    def test_rebalance_mode_validated(self):
        with pytest.raises(ValueError):
            BacktestConfigSchema(
                codes=[SYMBOL], start_date="2024-01-02", end_date="2024-01-15",
                rebalance_mode="deltaish",
            )

    def test_band_pct_validated(self):
        with pytest.raises(ValueError):
            BacktestConfigSchema(
                codes=[SYMBOL], start_date="2024-01-02", end_date="2024-01-15",
                no_trade_band_pct=1.5,
            )

    def test_delta_config_accepted(self):
        schema = BacktestConfigSchema(
            codes=[SYMBOL], start_date="2024-01-02", end_date="2024-01-15",
            rebalance_mode="delta", no_trade_band_pct=0.02,
            no_trade_band_max_pct=0.05,
        )
        assert schema.rebalance_mode == "delta"
        assert schema.no_trade_band_pct == 0.02


class TestRebalanceEvents:
    """``rebalance_events.csv`` records BOTH sides of delta adjustments.

    ``trades.csv`` keeps its round-trip PnL semantics (a partial increase is
    folded into the weighted-average position), so turnover / trade-count
    metrics must read the events file instead.
    """

    WEIGHTS = {
        SYMBOL: [0.5] * 5 + [0.2] * 5,    # reduce -> sell
        SYMBOL2: [0.2] * 5 + [0.4] * 5,   # increase -> buy
    }

    def test_events_cover_both_sides(self):
        engine = run_multi(self.WEIGHTS, rebalance_mode="delta")
        events = engine.rebalance_events
        assert {e["side"] for e in events} == {"buy", "sell"}
        sell = [e for e in events if e["side"] == "sell"]
        buy = [e for e in events if e["side"] == "buy"]
        assert len(sell) == len(buy) == 1
        assert sell[0]["code"] == SYMBOL and buy[0]["code"] == SYMBOL2
        for e in events:
            assert e["qty"] > 0
            assert e["notional"] == pytest.approx(e["qty"] * e["price"], abs=0.01)
            assert e["reason"] == "rebalance"
            assert e["target_weight"] > 0
        # The sell side has a matching realised-PnL trade row; the buy side
        # deliberately does NOT (that is the gap this artifact closes).
        rebalance_trades = [t for t in engine.trades if t.exit_reason == "rebalance"]
        assert len(rebalance_trades) == 1
        assert rebalance_trades[0].size == sell[0]["qty"]
        assert not any(
            t.symbol == SYMBOL2 and t.exit_reason == "rebalance"
            for t in engine.trades
        )

    def test_no_events_in_signal_mode(self):
        engine = run_multi(self.WEIGHTS)  # default signal mode
        assert engine.rebalance_events == []

    def test_csv_artifact_and_stale_cleanup(self, tmp_path):
        art = tmp_path / "artifacts"
        engine = run_multi(
            self.WEIGHTS, rebalance_mode="delta",
            run_dir=str(tmp_path / "delta-run"), write_artifacts=True,
            artifact_dir=art,
        )
        csv_path = art / "rebalance_events.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert len(df) == len(engine.rebalance_events) == 2
        assert set(df["side"]) == {"buy", "sell"}
        assert list(df.columns) == [
            "timestamp", "code", "side", "price", "qty", "notional",
            "target_weight", "reason",
        ]
        # A later signal-mode run into the same artifact dir must not leave a
        # stale events file behind.
        run_multi(
            self.WEIGHTS, run_dir=str(tmp_path / "signal-run"),
            write_artifacts=True, artifact_dir=art,
        )
        assert not csv_path.exists()


class TestRunCardCapabilities:
    """The run card must advertise delta support so callers can reject an
    engine version that would silently ignore rebalance_mode."""

    def test_capabilities_and_config_echo(self, tmp_path):
        config = {
            "codes": [SYMBOL],
            "start_date": "2024-01-02",
            "end_date": "2024-01-15",
            "rebalance_mode": "delta",
            "engine_version": "test-commit",
        }
        card = write_run_card(tmp_path, config, {"total_return": 0.1})
        assert card["engine_capabilities"]["delta_rebalance"] is True
        assert card["engine_capabilities"]["rebalance_events_csv"] is True
        assert card["backtest"]["rebalance_mode"] == "delta"
        assert card["backtest"]["engine_version"] == "test-commit"
        # Written to disk as valid JSON too (not just the in-memory dict).
        assert json.loads((tmp_path / "run_card.json").read_text())[
            "engine_capabilities"
        ]["capability_version"] == "delta-1"
