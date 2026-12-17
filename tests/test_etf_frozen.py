"""End-to-end trust, execution and accounting checks for the frozen ETF contract."""

import hashlib
import json
import sys
from decimal import Decimal

import pandas as pd
import pytest

from backtest import runner
from backtest.etf_snapshot import frozen_frames
from backtest.run_card import engine_build_sha256

DATES = [str(day.date()) for day in pd.bdate_range("2026-10-06", periods=7)]


def bars(prices, dates=None):
    return [
        dict(date=date, open=p, high=p, low=p, close=p, volume=12_000)
        for date, p in zip(dates if dates is not None else DATES, prices, strict=True)
    ]


def fingerprint(pool):
    # Equivalent to the host's BigDecimal.stripTrailingZeros().toPlainString().
    def number(x):
        return format(Decimal(str(x)).normalize(), "f")

    data = "".join(
        f"{symbol}|{row['date']}|{number(row['open'])}|{number(row['high'])}|"
        f"{number(row['low'])}|{number(row['close'])}|{row['volume']}\n"
        for symbol in sorted(pool) for row in pool[symbol]
    )
    return hashlib.sha256(data.encode()).hexdigest()


def config(pool, codes, **options):
    return {
        "codes": list(codes), "market": "US", "currency": "USD", "engine": "daily",
        "initial_cash": 10_000, "start_date": DATES[0], "end_date": DATES[-1],
        "source": "auto", "rebalance_mode": "delta", "slippage_us": 0,
        "etf_frozen_bars": pool, "etf_data_hash": fingerprint(pool), **options,
    }


def run(directory, monkeypatch, pool, targets, **options):
    monkeypatch.setenv("TRADING_BACKTEST_ALLOWED_RUN_ROOTS", str(directory))
    monkeypatch.setitem(sys.modules, "signal_engine", None)
    monkeypatch.setattr(runner, "_fetch_auto", lambda *a: pytest.fail("unexpected provider call"))
    monkeypatch.setattr("backtest.benchmark.resolve_benchmark", lambda **k: pytest.fail("external benchmark"))
    settings = config(pool, targets, **options)
    (directory / "code").mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(settings))
    (directory / "code/signal_engine.py").write_text(
        "import pandas as pd\n"
        f"WEIGHTS = {targets!r}\n"
        "class SignalEngine:\n"
        "    def generate(self, data_map):\n"
        "        return {c: pd.Series(w, index=data_map[c].index) for c,w in WEIGHTS.items()}\n"
    )
    runner.main(directory)
    card = json.loads((directory / "run_card.json").read_text())
    assert card["backtest"]["etf_data_hash"] == settings["etf_data_hash"]
    assert card["backtest"]["etf_rebalance_interval"] == settings.get("etf_rebalance_interval", 1)
    assert card["backtest"]["etf_reduce_only_dates"] == settings.get("etf_reduce_only_dates", [])
    assert card["engine_capabilities"]["engine_build_sha256"] == engine_build_sha256()
    assert card["engine_capabilities"]["etf_ledger"] == "frozen-daily-v2"
    assert card["backtest"].get("etf_listed_from", {}) == settings.get("etf_listed_from", {})
    assert card["metrics"]["etf_reconciled"] is True
    assert card["data_sources"] == ["etf_frozen_bars"]
    artifacts = directory / "artifacts"
    assert not (artifacts / "next_order.json").exists()
    return card["metrics"], pd.read_csv(artifacts / "actual_positions.csv"), pd.read_csv(artifacts / "fills.csv")


def test_frozen_us_sells_before_buys_full_ledger_and_common_benchmark(tmp_path, monkeypatch):
    pool = {
        "ZZZ.US": bars([10.0] * 7),
        "AAA.US": bars([20.0] * 7),
        "SPY.US": bars([100, 100, 101, 102, 103, 104, 105]),
    }
    # Admitted pool may contain extra securities. Warm-up dates cannot change test positions.
    pool["ZZZ.US"].insert(0, dict(pool["ZZZ.US"][0], date="2026-10-05", volume=900))
    weights = {
        "ZZZ.US": [.9, 0, 0, 0, 0, 0, 0],
        "AAA.US": [0, .8, .6, .89, 0, .51, 0],
    }
    info, actual, fills = run(tmp_path, monkeypatch, pool, weights, benchmark="SPY.US")
    assert set(actual.code) == set(weights)
    assert fills.side.tolist() == ["buy", "sell", "buy", "sell", "buy", "sell", "buy", "sell"]
    assert fills.reason.tolist() == ["open", "close", "open", "reduce", "increase", "close", "open", "end_of_backtest"]
    assert fills.qty.tolist() == [900, 900, 400, 100, 145, 445, 255, 255]
    assert fills.timestamp.iloc[0] == DATES[1]
    assert fills.fill_id.is_unique
    assert fills.status.iloc[-1] == "TECHNICAL"
    events = pd.read_csv(tmp_path / "artifacts" / "rebalance_events.csv")
    assert events.qty.tolist() == fills.qty.iloc[:-1].tolist()
    assert info["etf_turnover"] == pytest.approx(fills.notional.iloc[:-1].sum() / 10_000)
    assert info["etf_turnover_one_way"] == info["etf_turnover"] / 2
    assert info["etf_fill_count"] == 7
    assert info["etf_excess_return"] == pytest.approx(-.05)
    assert info["etf_actual_gross_mean"] == pytest.approx(actual.groupby("timestamp").weight.sum().mean())
    assert actual.equity.eq(10000).all()
    assert actual.groupby("timestamp").cash.first().iloc[-1] == 4900
    assert info["etf_fees"] == 0
    assert info["etf_target_gross_mean"] == pytest.approx(info["etf_actual_gross_mean"])


def test_frozen_cn_fees_price_limit_and_pre_liquidation_nav(tmp_path, monkeypatch):
    symbol = "510300.SH"
    pool = {symbol: bars([10, 11, 10, 10, 10, 10, 10])}
    metrics, actual, fills = run(
        tmp_path, monkeypatch, pool, {symbol: [.4, .4, .8, .6, .3, .2, .2]},
        market="CN_A", currency="CNY", etf_market_rules="cn-hk-1", t0_symbols=[],
        commission_rate=0.005, stamp_tax=0.0, transfer_fee=0.0, slippage=0,
    )
    assert fills.reason.iloc[0] == "market_rule"  # limit-up open
    assert fills.status.iloc[0] == "REJECTED"
    assert actual.qty.iloc[1] == 0
    assert actual.qty.iloc[2] == 300  # target sized at previous close 11, bought at 10
    assert fills.fee.iloc[1] == 15.0
    assert actual.equity.iloc[2] == 9985.0
    assert metrics["etf_fees"] == pytest.approx(fills.fee.iloc[:-1].sum())
    assert metrics["final_value"] == pytest.approx(10_000 - metrics["etf_fees"])
    assert fills.cash_after.iloc[-1] == pytest.approx(metrics["final_value"] - fills.fee.iloc[-1])
    assert (actual.qty % 100 == 0).all()
    assert metrics["etf_excess_return"] is None
    assert metrics["benchmark_return"] is None
    equity = pd.read_csv(tmp_path / "artifacts" / "equity.csv")
    assert equity[["benchmark_equity", "active_ret"]].isna().all().all()


def test_frozen_hk_lots_no_trade_equality_and_taxes(tmp_path, monkeypatch):
    symbol = "02800.HK"
    pool = {symbol: bars([20] * 7)}
    info, actual, fills = run(
        tmp_path, monkeypatch, pool, {symbol: [.4, .6, .2, .1, 0, 0, 0]},
        market="HK", currency="HKD", etf_market_rules="cn-hk-1",
        hk_stamp_tax=.001, hk_etf_symbols=[symbol], lot_sizes={symbol: 100},
        hk_commission=0, hk_levy=0, hk_settlement=0, slippage_hk=0, no_trade_band_max_pct=.2,
    )
    assert fills.reason.tolist() == ["open", "within_no_trade_band", "within_no_trade_band", "close"]
    assert actual.qty.tolist() == [0, 200, 200, 200, 0, 0, 0]
    assert info["etf_fees"] == 0  # ETF is exempt
    assert info["etf_rejected_count"] == 2


def test_frozen_us_integer_lot_cash_cap_and_equality(tmp_path, monkeypatch):
    symbol = "QQQ.US"
    info, actual, fills = run(
        tmp_path, monkeypatch, {symbol: bars([91] * 7)},
        {symbol: [.001, .234, .24, 1, 1, 1, 1]}, no_trade_band_pct=0, us_commission=.02,
    )
    assert fills.reason.iloc[0] == "opening_below_lot"
    assert fills.qty.iloc[1] == 25
    assert fills.qty.iloc[2] == 1  # US uses <, not <=, at 1 share
    assert "PARTIAL" in set(fills.status)
    assert (actual.qty % 1 == 0).all()
    assert (actual.cash >= 0).all()
    assert info["etf_actual_gross_mean"] < info["etf_target_gross_mean"]


def test_frozen_gap_halt_and_drawdown_recovery(tmp_path, monkeypatch):
    symbol = "SPY.US"
    pool = {symbol: bars([100, 102, 100, 100, 99, 101, 101])}
    pool[symbol][2]["volume"] = 0
    info, actual, fills = run(tmp_path, monkeypatch, pool, {symbol: [.5] * 7}, benchmark=symbol)
    assert fills.reason.tolist()[:3] == ["opening_gap", "suspended", "open"]
    assert actual.qty.tolist()[:4] == [0, 0, 0, 50]
    assert info["etf_peak_date"] == DATES[3]
    assert info["etf_trough_date"] == DATES[4]
    assert info["etf_recovery_days"] == (pd.Timestamp(DATES[5]) - pd.Timestamp(DATES[4])).days


@pytest.mark.parametrize("mutate,match", [
    (lambda cfg: cfg.pop("etf_data_hash"), "mismatch"),
    (lambda cfg: cfg.pop("etf_frozen_bars"), "missing"),
    (lambda cfg: cfg.update(benchmark="SPY.US"), "symbols missing"),
    (lambda cfg: cfg.update(optimizer="risk_parity"), "offline"),
    (lambda cfg: cfg.update(slippage_us=-1), "slippage"),
    (lambda cfg: cfg.update(etf_rebalance_interval=0), "interval"),
    (lambda cfg: cfg.update(etf_rebalance_interval=True), "interval"),
    (lambda cfg: cfg.update(etf_rebalance_interval=1.1), "interval"),
    (lambda cfg: cfg.update(etf_reduce_only_dates=[DATES[1], DATES[0]]), "sorted"),
    (lambda cfg: cfg.update(etf_reduce_only_dates=[DATES[0]] * 2), "unique"),
    (lambda cfg: cfg.update(etf_reduce_only_dates=["2020-02-30"]), "signal calendar"),
    (lambda cfg: cfg["etf_frozen_bars"]["AAA.US"].pop(3), "calendar mismatch"),
    (lambda cfg: cfg["etf_frozen_bars"]["AAA.US"][1].update(date=DATES[0]), "unordered"),
    (lambda cfg: cfg["etf_frozen_bars"]["AAA.US"][1].update(high=1), "OHLC"),
    (lambda cfg: cfg["etf_frozen_bars"]["AAA.US"][1].update(volume=float("nan")), "finite"),
    (lambda cfg: cfg["etf_frozen_bars"]["AAA.US"][1].update(volume=100), "mismatch"),
    (lambda cfg: cfg["etf_frozen_bars"]["AAA.US"][1].update(date="2028-01-01"), "future"),
])
def test_reject_bad_snapshot_before_trading(mutate, match):
    pool = {"AAA.US": bars([26.555] * 7), "ZZZ.US": bars([8.125] * 7)}
    cfg = config(pool, pool)
    mutate(cfg)
    with pytest.raises(ValueError, match=match):
        frozen_frames(cfg)


def test_frozen_invalid_weights_cannot_be_normalized_away(tmp_path, monkeypatch):
    pool = {"AAA.US": bars([10] * 7), "ZZZ.US": bars([20] * 7)}
    with pytest.raises(ValueError, match="100%"):
        run(tmp_path, monkeypatch, pool, {s: [.6] * 7 for s in pool})


def test_interval_starts_with_first_nonzero_signal(tmp_path, monkeypatch):
    symbol = "AAA.US"
    _, actual, fills = run(tmp_path, monkeypatch, {symbol: bars([10] * 7)},
                           {symbol: [0, .6, 0, .2, .8, 0, .5]}, etf_rebalance_interval=2)
    assert actual.qty.tolist() == [0, 0, 600, 600, 200, 200, 0]
    assert fills.timestamp.tolist() == [DATES[i] for i in (2, 4, 6)]


def test_reduce_only_signal_blocks_next_open_buys_but_allows_sells(tmp_path, monkeypatch):
    pool = {"AAA.US": bars([10] * 7), "BBB.US": bars([10] * 7)}
    _, actual, fills = run(tmp_path, monkeypatch, pool, {
        "AAA.US": [.4, .2, .3, .3, .3, .3, .3],
        "BBB.US": [0, .4, .4, .4, .4, .4, .4],
    }, etf_reduce_only_dates=[DATES[1], DATES[2]])
    assert actual[actual.code == "AAA.US"].qty.tolist() == [0, 400, 200, 200, 300, 300, 300]
    assert actual[actual.code == "BBB.US"].qty.tolist() == [0, 0, 0, 0, 400, 400, 400]
    assert fills[fills.reason == "reduce_only"].timestamp.tolist() == [DATES[2], DATES[3], DATES[3]]


# ── Late-listed (tail-subset calendar) contract: etf_listed_from ──────────────


def late_pool():
    """AAA.US full window; LATE.US only the last 4 sessions (listed DATES[3])."""
    return {
        "AAA.US": bars([10] * 7),
        "LATE.US": bars([20] * 4, DATES[3:]),
    }


def test_late_listed_tail_subset_accepted_with_matching_hash():
    pool = late_pool()
    cfg = config(pool, pool, etf_listed_from={"LATE.US": DATES[3]})
    frames = frozen_frames(cfg)  # etf_data_hash check included
    assert len(frames["AAA.US"]) == 7
    assert len(frames["LATE.US"]) == 4
    assert frames["LATE.US"].index[0] == pd.Timestamp(DATES[3])


def test_late_listed_undeclared_still_calendar_mismatch():
    pool = late_pool()
    with pytest.raises(ValueError, match="calendar mismatch"):
        frozen_frames(config(pool, pool))


@pytest.mark.parametrize("listed_day", ["2026-10-08", "2026-10-12", "2026-10-05", DATES[0]])
def test_late_listed_declaration_must_match_panel_and_window(listed_day):
    pool = late_pool()
    cfg = config(pool, pool, etf_listed_from={"LATE.US": listed_day})
    with pytest.raises(ValueError):
        frozen_frames(cfg)


def test_late_listed_hole_after_listing_still_rejected():
    pool = late_pool()
    pool["LATE.US"].pop(1)  # remove DATES[4], a session AFTER listing
    cfg = config(pool, pool, etf_listed_from={"LATE.US": DATES[3]})
    with pytest.raises(ValueError, match="calendar mismatch"):
        frozen_frames(cfg)


def test_late_listed_tail_truncation_still_rejected():
    pool = late_pool()
    pool["LATE.US"].pop()  # window end missing: data not fetched to the end
    cfg = config(pool, pool, etf_listed_from={"LATE.US": DATES[3]})
    with pytest.raises(ValueError, match="calendar mismatch"):
        frozen_frames(cfg)


def test_late_listed_unknown_symbol_rejected():
    pool = late_pool()
    cfg = config(pool, pool, etf_listed_from={"NOPE.US": DATES[3]})
    with pytest.raises(ValueError, match="outside the frozen pool"):
        frozen_frames(cfg)


def _assert_clean_ledger(directory, metrics, actual):
    assert metrics["etf_reconciled"] is True
    equity = pd.read_csv(directory / "artifacts" / "equity.csv")
    assert not actual.isna().any().any()
    assert not equity.select_dtypes("number").isin([float("inf"), float("-inf")]).any().any()
    # mark() enforces cash + gross == nav every session; re-check from the ledger.
    grouped = actual.groupby("timestamp")
    assert (grouped.market_value.sum() + grouped.cash.first() - grouped.equity.first()).abs().max() < 1e-6


def test_late_listed_us_pre_listing_orders_rejected_and_zero_positions(tmp_path, monkeypatch):
    pool = late_pool()
    metrics, actual, fills = run(tmp_path, monkeypatch, pool, {
        "AAA.US": [.5, .5, .5, .2, .2, .2, .2],
        "LATE.US": [.3, .3, .3, .3],
    }, etf_listed_from={"LATE.US": DATES[3]})
    late = actual[actual.code == "LATE.US"].sort_values("timestamp")
    assert late[late.timestamp < DATES[3]].qty.tolist() == [0, 0, 0]
    assert late[late.timestamp < DATES[3]].market_value.eq(0).all()
    rejected = fills[fills.reason == "not_listed"]
    assert rejected.timestamp.tolist() == [DATES[1], DATES[2]]
    assert rejected.status.eq("REJECTED").all() and rejected.qty.eq(0).all()
    buys = fills[(fills.code == "LATE.US") & (fills.status.isin(["FILLED", "PARTIAL"]))]
    assert buys.timestamp.iloc[0] == DATES[3]  # first buy at the listing-day open
    # The standing allocation intent is expressed on the pre-listing base
    # sessions (no bar -> not_listed); the listing-day open fills normally.
    _assert_clean_ledger(tmp_path, metrics, actual)


def test_late_listed_hk_lot50_pre_listing_rejection(tmp_path, monkeypatch):
    pool = {
        "02800.HK": bars([20] * 7),
        "03466.HK": bars([10] * 4, DATES[3:]),
    }
    metrics, actual, fills = run(
        tmp_path, monkeypatch, pool,
        {"02800.HK": [.5] * 7, "03466.HK": [.3] * 4},
        market="HK", currency="HKD", etf_market_rules="cn-hk-1",
        lot_sizes={"02800.HK": 500, "03466.HK": 50},
        hk_stamp_tax=.001, hk_etf_symbols=["02800.HK", "03466.HK"],
        hk_commission=0, hk_levy=0, hk_settlement=0, slippage_hk=0,
        etf_listed_from={"03466.HK": DATES[3]},
    )
    late = actual[actual.code == "03466.HK"].sort_values("timestamp")
    assert late[late.timestamp < DATES[3]].qty.tolist() == [0, 0, 0]
    assert fills[fills.reason == "not_listed"].timestamp.tolist() == [DATES[1], DATES[2]]
    held = late[late.qty > 0]
    assert len(held) and (held.qty % 50 == 0).all()
    _assert_clean_ledger(tmp_path, metrics, actual)


def test_late_listed_cn_a_t1_and_commission_unchanged(tmp_path, monkeypatch):
    pool = {
        "510300.SH": bars([4] * 7),
        "159995.SZ": bars([1] * 4, DATES[3:]),
    }
    metrics, actual, fills = run(
        tmp_path, monkeypatch, pool,
        {"510300.SH": [.5] * 7, "159995.SZ": [.3] * 4},
        market="CN_A", currency="CNY", etf_market_rules="cn-hk-1", t0_symbols=[],
        commission_rate=0.005, stamp_tax=0.0, transfer_fee=0.0, slippage=0,
        etf_listed_from={"159995.SZ": DATES[3]},
    )
    late = actual[actual.code == "159995.SZ"].sort_values("timestamp")
    assert late[late.timestamp < DATES[3]].qty.tolist() == [0, 0, 0]
    assert fills[fills.reason == "not_listed"].timestamp.tolist() == [DATES[1], DATES[2]]
    held = late[late.qty > 0]
    assert len(held) and (held.qty % 100 == 0).all()
    assert metrics["etf_fees"] > 0  # 0.5% commission path still active
    _assert_clean_ledger(tmp_path, metrics, actual)
