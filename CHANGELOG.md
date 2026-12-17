# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Frozen ETF contract supports late-listed symbols (tail-subset calendar): a new
  optional `etf_listed_from` config map (`{symbol: ISO listing day}`) lets a declared
  symbol's trading calendar be the base calendar's tail from its listing day. Before
  listing the symbol is untradable — positive intents are rejected with reason
  `not_listed`, positions stay 0, valuation contribution is 0, and no NaN reaches
  metrics/equity/actual_positions. Undeclared symbols keep the full-equality check;
  mid-calendar holes and tail truncation are still rejected. The listing day must equal
  the panel's first bar and fall within `(start_date, end_date]`.
- `etf_listed_from` is echoed in the run card `backtest` summary for audit.
- `pytest` dev extra (`pip install -e "trading-backtest[dev]"`) and a DEVELOPMENT.md
  testing section.

### Changed

- `etf_ledger` capability version bumped `frozen-daily-v1` → `frozen-daily-v2`
  (semantic change: new config field + new rejection reason). Kotlin callers must
  update their expected version and pin the new `engine_build_sha256`.
- `etf_data_hash` algorithm is unchanged; `etf_listed_from` is config-only and does
  not enter the hash.

## [0.1.0] - 2025-07-25

### Added

- Multi-market backtest engines: A-share, US/HK equity, crypto, China futures, global futures, forex, options portfolio, and composite cross-market engine
- 15+ data loaders with automatic fallback: tushare, akshare, baostock, mootdx, yfinance, yahoo, stooq, sina, eastmoney, tencent, ccxt, okx, futu, tiingo, finnhub, alphavantage, FMP, SEC EDGAR, local file loader
- Built-in strategy framework (`backtest.strategy`): Regime detection (6 states, 5 detectors), grid/trend sub-strategies, risk management
- Portfolio optimizers: mean-variance, equal volatility, max diversification, risk parity, momentum rank
- Statistical validation: Monte Carlo simulation, Bootstrap CI, Walk-Forward analysis
- Walk-Forward Optimization (WFO) and Time Series Cross-Validation for parameter robustness
- HTML report generation with embedded charts and Chinese localization
- Run card system for reproducible research
- Local Parquet data cache (opt-in via `TRADING_BACKTEST_DATA_CACHE=1`)
- Strategy templates: EMA crossover, momentum regime, mean reversion (Bollinger Band)
- Comprehensive metrics: Sharpe, Sortino, Calmar, max drawdown, win rate, profit factor, etc.
- Benchmark comparison and rolling correlation analysis
- Parameter sensitivity analysis and grid search
- Lot size analysis for HK/A-share markets
- Fill price stress testing
- Distribution analysis and periodic metrics breakdown
