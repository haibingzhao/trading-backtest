"""Regression cases for the isolated ETF account replay contract."""

from datetime import datetime
from decimal import Decimal
import json
from zoneinfo import ZoneInfo

import pytest

from backtest.engines.etf_shadow import replay
from backtest.runner import main


def _spec():
    t = int(datetime(2026, 12, 10, 15, 25, tzinfo=ZoneInfo("America/New_York")).timestamp() * 1000)
    return {
        "engine": "ETF_SHADOW_REPLAY", "contract": "etf-shadow-v1", "market": "US", "mode": "INTRADAY",
        "availableAt": t - 1, "expiresAt": t + 60_000, "sessionClose": t + 2100000, "buyCutoff": t + 300000,
        "starts": list(range(t, t + 2100000, 300000)), "dates": ["2026-12-" + d for d in ("10", "11", "14", "15", "16")],
        "cash": "500", "openOrders": [], "hedge": False, "positions": {"SPY.US": 5}, "locked": {},
        "marks": {"SPY.US": "100"}, "closes": {"SPY.US": [90, 80, 90, 100, 110]},
        "lots": {"SPY.US": 1}, "cost": {"rate": "0", "minimum": "0", "levy": "0"},
        "bars": {"SPY.US": [[100, 105, 90, 90]] * 7},
        "a": [{"symbol": "SPY.US", "quantity": 5, "side": "BUY", "limit": "100"}], "b": [],
    }


def test_replay_matches_initial_and_end_of_session_holdings():
    data = _spec()
    result = replay(data)
    assert list(map(Decimal, result["a"]["nav"])) == [1000, 900, 800, 900, 1000, 1100]
    assert Decimal(result["a"]["drawdown"]) == Decimal(".2")
    assert Decimal(result["b"]["drawdown"]) == Decimal(".1")
    assert Decimal(result["a"]["netReturn"]) == Decimal(".1")
    assert Decimal(result["b"]["netReturn"]) == Decimal(".05")
    assert len(result["a"]["fills"]) == 1
    data["b"] = data["a"]
    assert replay(data)["b"] == result["a"]


@pytest.mark.parametrize("bad", [
    {"openOrders": ["live"]}, {"hedge": True}, {"positions": {"SPY.US": "NaN"}},
    {"expiresAt": 1}, {"availableAt": 9_999_999_999_999}, {"lots": {"SPY.US": 100}},
    {"closes": {"SPY.US": [100] * 4}}, {"cash": "0"},
])
def test_invalid_inputs_cannot_contribute_to_statistics(bad):
    with pytest.raises(ValueError):
        replay({**_spec(), **bad})


def test_missing_held_quantity_constraint_invalidates_only_alternative():
    data = _spec()
    data["locked"] = {"SPY.US": 1}
    data["b"] = [{"symbol": "SPY.US", "side": "SELL", "limit": "100", "quantity": 5}]
    result = replay(data)
    assert result["b"] is None and Decimal(result["a"]["drawdown"]) == Decimal(".2")


def test_sell_leg_must_complete_and_buy_can_only_touch_later_bars():
    data = _spec()
    data["buyCutoff"] += 300000
    data["lots"]["QQQ.US"] = 1
    data["closes"]["QQQ.US"] = [100] * 5
    data["bars"]["QQQ.US"] = [[90, 105, 90, 100]] + [[101, 105, 101, 102]] * 6
    sell = {"symbol": "SPY.US", "side": "SELL", "limit": "100", "quantity": 5}
    data["a"] = [sell, {"symbol": "QQQ.US", "side": "BUY", "limit": "100", "quantity": 10}]
    result = replay(data)
    assert [f["symbol"] for f in result["a"]["fills"]] == ["SPY.US"]
    sell["limit"] = "106"
    assert not replay(data)["a"]["fills"]


def test_daily_proxy_uses_only_next_open_not_daily_extremes():
    data = _spec()
    data.update(mode="DAILY_PROXY", starts=[data["starts"][0] + 86400000 - 21300000],
                dates=["2026-12-" + d for d in ("11", "14", "15", "16", "17")],
                bars={"SPY.US": [[100, 100, 100, 100]]})
    assert replay(data)["mode"] == "DAILY_PROXY"
    data["bars"]["SPY.US"][0][2] = 90
    with pytest.raises(ValueError):
        replay(data)


def test_runner_uses_only_the_frozen_input(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADING_BACKTEST_ALLOWED_RUN_ROOTS", str(tmp_path))
    run = tmp_path / "dispatch"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(_spec()))
    main(run)
    body = json.loads((run / "artifacts/etf_shadow.json").read_text())
    assert len(body["configHash"]) == len(body["engineHash"]) == 64
