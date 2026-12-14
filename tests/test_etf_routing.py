"""Offline checks for ETF data selection and replay through the runner."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from backtest import runner


def _bars(price=20.0):
    bars = pd.DataFrame(
        price, index=pd.bdate_range("2024-01-02", periods=4),
        columns=["open", "high", "low", "close"],
    )
    bars["volume"] = 100_000
    return bars


def _provider(name, frames):
    return SimpleNamespace(name=name, fetch=Mock(return_value=frames), is_available=lambda: True)


def _run(tmp_path, monkeypatch, **kwargs):
    monkeypatch.setenv("TRADING_BACKTEST_ALLOWED_RUN_ROOTS", str(tmp_path))
    monkeypatch.setitem(sys.modules, "signal_engine", None)
    config = {
        "codes": ["02800.HK", "03033.HK"], "lot_sizes": {"02800.HK": 500, "03033.HK": 200},
        "start_date": "2024-01-02", "end_date": "2024-01-05",
        "source": "auto", "market": "HK", "rebalance_mode": "delta", **kwargs,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "signal_engine.py").write_text(
        "import pandas as pd\n"
        "class SignalEngine:\n"
        "    def generate(self, data_map):\n"
        "        return {c: pd.Series(0.3, index=df.index) for c, df in data_map.items()}\n",
        encoding="utf-8",
    )
    runner.main(tmp_path)
    return json.loads((tmp_path / "run_card.json").read_text(encoding="utf-8"))


def test_single_provider_fetches_once_and_reuses_clean_bars(tmp_path, monkeypatch):
    bars = _bars()
    bars.loc[bars.index[1], "high"] = 10
    primary = _provider("eastmoney", {"02800.HK": bars})
    monkeypatch.setattr(runner, "_get_loader", lambda source: lambda: primary)
    card = _run(tmp_path, monkeypatch, source="eastmoney", codes=["02800.HK"])
    primary.fetch.assert_called_once()
    assert card["data_sources"] == ["eastmoney"]
    assert len(pd.read_csv(tmp_path / "artifacts/ohlcv_02800.HK.csv")) == 3


def test_auto_only_fills_gaps_and_records_actual_sources(tmp_path, monkeypatch):
    primary = _provider("eastmoney", {"02800.HK": _bars(), "03033.HK": _bars(-1.0)})
    backup = _provider("yahoo", {"02800.HK": _bars(13.0), "03033.HK": _bars(10.0)})
    broken = Mock(side_effect=RuntimeError("provider unavailable"))
    monkeypatch.setattr(runner, "resolve_loader", lambda market: primary)
    monkeypatch.setattr(runner, "FALLBACK_CHAINS", {"hk_equity": ["eastmoney", "broken", "yahoo"]})
    monkeypatch.setattr(runner, "LOADER_REGISTRY", {"broken": broken, "yahoo": lambda: backup})
    card = _run(tmp_path, monkeypatch, market=None)
    broken.assert_called_once()
    assert backup.fetch.call_args.args[0] == ["03033.HK"]
    assert card["data_sources"] == ["eastmoney", "yahoo"]
    assert pd.read_csv(tmp_path / "artifacts/ohlcv_02800.HK.csv")["close"].eq(20).all()
    assert pd.read_csv(tmp_path / "artifacts/ohlcv_03033.HK.csv")["close"].eq(10).all()


@pytest.mark.parametrize("market, codes", [
    ("CN_A", ["518880.SH", "510300.SH"]), ("HK", ["02800.HK", "03033.HK"]),
    ("US", ["SPY.US", "QQQ.US"]),
])
def test_declared_delta_rejects_partial_data(tmp_path, monkeypatch, capsys, market, codes):
    primary = _provider("primary", {codes[0]: _bars()})
    backup = _provider("backup", {})
    backup.fetch.side_effect = RuntimeError("data unavailable")
    monkeypatch.setattr(runner, "resolve_loader", lambda market: primary)
    monkeypatch.setattr(runner, "FALLBACK_CHAINS", {runner._detect_market(codes[0]): ["backup"]})
    monkeypatch.setattr(runner, "LOADER_REGISTRY", {"backup": lambda: backup})
    with pytest.raises(SystemExit, match="1"):
        _run(tmp_path, monkeypatch, market=market, codes=codes)
    assert backup.fetch.call_args.args[0] == [codes[1]]
    assert codes[1] in json.loads(capsys.readouterr().out)["error"]


def test_explicit_local_does_not_fall_back_to_network(tmp_path, monkeypatch, capsys):
    local = _provider("local", {"02800.HK": _bars()})
    network = Mock()
    monkeypatch.setattr(runner, "_get_loader", lambda source: lambda: local)
    monkeypatch.setattr(runner, "FALLBACK_CHAINS", {"hk_equity": ["yahoo"]})
    monkeypatch.setattr(runner, "LOADER_REGISTRY", {"yahoo": network})
    with pytest.raises(SystemExit, match="1"):
        _run(tmp_path, monkeypatch, source="local")
    network.assert_not_called()
    assert "03033.HK" in json.loads(capsys.readouterr().out)["error"]


def test_legacy_undeclared_portfolio_can_use_partial_data(tmp_path, monkeypatch):
    primary = _provider("eastmoney", {"02800.HK": _bars()})
    monkeypatch.setattr(runner, "resolve_loader", lambda market: primary)
    monkeypatch.setattr(runner, "FALLBACK_CHAINS", {"hk_equity": ["eastmoney"]})
    card = _run(tmp_path, monkeypatch, market=None)
    assert card["data_sources"] == ["eastmoney"]


@pytest.mark.parametrize("code", ["518880.SH", "02800.HK"])
def test_missing_open_cannot_fall_back_to_same_day_close(monkeypatch, code):
    primary = _provider("primary", {code: _bars().drop(columns="open")})
    fallback = _bars()
    fallback.loc[fallback.index[0], "open"] = float("nan")
    fallback.loc[fallback.index[1], "high"] = float("inf")
    backup = _provider("backup", {code: fallback})
    monkeypatch.setattr(runner, "resolve_loader", lambda market: primary)
    monkeypatch.setattr(runner, "FALLBACK_CHAINS", {runner._detect_market(code): ["backup"]})
    monkeypatch.setattr(runner, "LOADER_REGISTRY", {"backup": lambda: backup})
    config = {}
    result = runner._fetch_auto([code], config)
    pd.testing.assert_frame_equal(result[code], fallback.iloc[2:])
    assert config["_run_card_effective_sources"] == ["backup"]


@pytest.mark.parametrize("code", ["518880.SH", "02800.HK"])
def test_intraday_equity_retries_midnight_only_daily_bars(monkeypatch, code):
    primary = _provider("daily", {code: _bars()})
    minutes = _bars()
    minutes.index = pd.date_range("2024-01-02 10:00", periods=4, freq="5min")
    backup = _provider("minutes", {code: minutes})
    monkeypatch.setattr(runner, "resolve_loader", lambda market: primary)
    monkeypatch.setattr(runner, "FALLBACK_CHAINS", {runner._detect_market(code): ["minutes"]})
    monkeypatch.setattr(runner, "LOADER_REGISTRY", {"minutes": lambda: backup})
    config = {}
    result = runner._fetch_auto([code], config, "5m")
    pd.testing.assert_frame_equal(result[code], minutes)
    assert config["_run_card_effective_sources"] == ["minutes"]
