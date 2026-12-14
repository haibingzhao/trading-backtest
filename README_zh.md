# trading-backtest

[English](README.md)

多市场回测引擎，支持股票、期货、外汇、加密货币、期权等 7 种市场类型。

## 特性

- **多市场支持**：A股、美股/港股、国内期货、国际期货、外汇、加密货币、期权
- **15+ 数据源**：tushare、yfinance、akshare、ccxt、futu 等，内置自动 fallback
- **灵活策略接口**：实现 `SignalEngine.generate()` 即可接入任意自定义策略
- **内置策略框架**：Regime 检测、网格/趋势子策略、风控管理
- **组合优化器**：均值方差、风险平价、最大分散化、等波动率
- **统计验证**：Monte Carlo 模拟、Walk-Forward 分析、时间序列交叉验证
- **自动报告生成**：HTML 回测报告，含权益曲线、交易记录、绩效指标

## 安装

```bash
# 核心安装
pip install trading-backtest

# 安装特定数据源依赖
pip install "trading-backtest[a-share]"       # A股（tushare, akshare, baostock）
pip install "trading-backtest[global-equity]" # 美股/港股（yfinance）
pip install "trading-backtest[crypto]"        # 加密货币（ccxt）
pip install "trading-backtest[futu]"          # 富途 API
pip install "trading-backtest[all]"           # 全部依赖
```

## 快速开始

### 1. 安装

```bash
pip install "trading-backtest[global-equity]"  # 美股/港股，使用 yfinance
```

### 2. 创建策略目录

```bash
mkdir -p runs/my_strategy/code
```

### 3. 编写配置（`runs/my_strategy/config.json`）

```json
{
  "codes": ["AAPL", "MSFT"],
  "start_date": "2023-01-01",
  "end_date": "2024-01-01",
  "source": "auto",
  "interval": "1D",
  "engine": "daily",
  "initial_cash": 1000000,
  "signal_params": {
    "ema_fast": 12,
    "ema_slow": 26
  }
}
```

### 4. 实现信号引擎（`runs/my_strategy/code/signal_engine.py`）

```python
import pandas as pd

class SignalEngine:
    def __init__(self, ema_fast=12, ema_slow=26, **kwargs):
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow

    def generate(self, data_map: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
        """
        输入: data_map = {"AAPL": DataFrame, "MSFT": DataFrame}
              每个 DataFrame 包含 OHLCV 列，index 为 DatetimeIndex
        输出: signal_map = {"AAPL": Series, "MSFT": Series}
              信号值: +1 (做多), -1 (做空), 0 (空仓)
        """
        signals = {}
        for code, df in data_map.items():
            fast = df["close"].ewm(span=self.ema_fast).mean()
            slow = df["close"].ewm(span=self.ema_slow).mean()
            signal = (fast > slow).astype(int) * 2 - 1
            signals[code] = signal
        return signals
```

或使用**内置策略**（一行代码，无需自定义）：

```python
# runs/my_strategy/code/signal_engine.py
from backtest.strategy import DefaultSignalEngine as SignalEngine
```

### 5. 运行回测

```bash
python -m backtest.runner runs/my_strategy
```

### 6. 查看结果

输出在 `runs/my_strategy/artifacts/` 目录下：
- `report.html` — 可视化 HTML 报告（浏览器打开）
- `equity.csv` — 净值曲线
- `trades.csv` — 交易记录
- `metrics.csv` — 绩效指标

## 使用示例

### A股

```json
{
  "codes": ["600519.SH"],
  "start_date": "2023-01-01",
  "end_date": "2025-01-01",
  "source": "auto",
  "commission": 0.005,
  "signal_params": {"ema_fast": 8, "ema_slow": 21}
}
```

> A股需安装 `pip install "trading-backtest[a-share]"`。在 `.env` 中设置 `TUSHARE_TOKEN` 可获得最佳数据质量，也可使用免费数据源（akshare/baostock）无需 API Key。

### 港股

```json
{
  "codes": ["09988.HK"],
  "start_date": "2024-01-01",
  "end_date": "2025-07-01",
  "source": "auto",
  "hk_commission": 0.005,
  "hk_stamp_tax": 0.001,
  "signal_params": {"allow_short": true, "risk_per_trade": 0.05}
}
```

### A 股和港股 ETF 目标权重回测

上游按市场分别下发 `config.json`，信号值表示目标权重。下面是两份配置中与市场规则相关的字段。仍需填写起止日期等通用字段。声明 `market` 后，所有代码必须与该市场一致并带交易所后缀。跨市场组合沿用原有自动路由，省略 `market`。

- 交易规则按标的后缀选择。自动取数时，行情源只补缺失或没有有效行情的标的，已通过校验的数据直接用于回测。显式指定 `CN_A`、`HK` 或 `US` 的 `delta` 组合若仍缺行情，回测会报错并列出缺失代码。`source="local"` 只读本地数据。
- 信号在下一根 K 线开盘执行。开盘调仓和止损检查使用当时的开盘价估值，收盘后再记录净值。当止损受 T+1 或跌停限制时，保留移动止损记录供后续重新判断。触发止损的标的在本根 K 线不再按目标权重买入。

**A 股 ETF**

```json
{
  "codes": ["510300.SH", "518880.SH", "588000.SH", "159937.SZ"],
  "market": "CN_A",
  "source": "auto",
  "rebalance_mode": "delta",
  "commission": 0.005,
  "commission_rate": 0.005,
  "stamp_tax": 0,
  "transfer_fee": 0,
  "t0_symbols": ["518880.SH", "159937.SZ"],
  "price_limits": {"159937.SZ": 0.10}
}
```

- 仅 `t0_symbols` 中的标的可当日买入后卖出。名单由上游按 `etf_universe_member.settlement_cycle = 'T0'` 生成，缺省为空。做空和涨跌停检查仍然有效。A 股佣金计算使用 `commission_rate` 和 `commission_min`。
- `588xxx` 和[深交所首批 20% 名单](https://docs.static.szse.cn/www/aboutus/trends/news/W020200821764606607644.pdf)中的 18 只创业板 ETF 按 20% 检查。其他 `159xxx` 默认 10%。新上市产品或不同跟踪指数可用 `price_limits` 逐标的指定比例，`null` 表示跳过。
- **模型假设**　按本次验收约定，`511xxx` 默认跳过涨跌停检查。这可能高估可成交量。[上交所交易规则第 3.3.13 条](https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml)规定基金通常有 10% 限制，[深交所债券 ETF 说明](https://investor.szse.cn/video/t20140527_537956.html)也列出 10%。可按产品公告显式设置，如 `"price_limits": {"511010.SH": 0.10}`。
- 日线优先使用行情源的前收盘价，缺失时用该标的此前最近的有效收盘价推导。除息日的推导值可能与交易所参考价不同。开盘价与前收盘价用于检查涨跌停，滑点后的成交价也受上下限约束。缺少前收盘价时跳过该次检查，禁止用当天收盘涨跌幅推断。日内数据不会把上一根分钟线收盘价当成昨收。
- 同向加仓沿用原持仓的 `entry_time`。日内多次调仓可能提前卖出当天新增的 T+1 份额，当前未按买入批次拆分可卖数量。期末 `end_of_backtest` 强平仅用于回测结算。

**港股 ETF**

```json
{
  "codes": ["02800.HK", "03033.HK", "03466.HK"],
  "market": "HK",
  "source": "auto",
  "rebalance_mode": "delta",
  "lot_sizes": {"02800.HK": 500, "03033.HK": 200, "03466.HK": 50},
  "hk_stamp_tax": 0,
  "hk_etf_symbols": ["02800.HK", "03033.HK", "03466.HK"]
}
```

- `lot_sizes` 取自上游 `etf_universe_member.lot_size`，每手股数必须为正整数。缺失时回退到 100 股，每个标的告警一次。该配置在一次回测内固定。带宽为权益的 2% 与一手市值两者中的较大值，上限为权益的 5%。
- 规则查询忽略后缀大小写，港股数字代码补齐五位，例如 `2800.hk` 与 `02800.HK` 使用同一条规则，持仓和导出文件仍保留原代码。`lot_sizes` 或 `price_limits` 中同一标的存在冲突值时拒绝运行。
- 纯 ETF 组合可用 `hk_stamp_tax: 0` 整体免税，佣金、征费和结算费仍计算。混合组合保留默认税率，用 `hk_etf_symbols` 声明 ETF，可同时启用[印花税豁免](https://www.ird.gov.hk/eng/faq/ETFs.htm)与[港交所 ETF 价位表](https://www.hkex.com.hk/Products/Securities/Exchange-Traded-Products/Investors?sc_lang=en)的滑点后就近取整。仅需免税时用 `stamp_tax_exempt_symbols`。两份名单外的标的按[港交所收费规则](https://www.hkex.com.hk/Services/Rules-and-Forms-and-Fees/Fees/Securities-%28Hong-Kong%29/Trading/Transaction?sc_lang=en)默认双边各收 0.1%，每笔向上取整至 1 港元。卖出资金即时可用，未模拟 T+2 交收。

**回测核对**

- `run_card.json` 的 `config_hash` 覆盖完整配置，`data_sources` 记录实际提供行情的数据源。
- `artifacts/rebalance_events.csv` 记录实际增减仓，`trades.csv` 记录按平仓拆分的往返交易。日内回测保留成交时间，日线仅保留日期。
- `lot_size_orders.csv` 记录多头开仓和加仓的实际买单。开仓目标不足一手的尝试记为零股，单独计入 `missed_trades`。每根 K 线重试一次就计一次。
- `lot_size_impact.json` 按每笔成交买单的半手市值估算取整影响，混合手数时 `lot_size` 为 `null`，逐标的值见 `lot_sizes`。旧回测缺少买单文件时退回到 `trades.csv` 估算，可能重复计算分批平仓或遗漏加仓。

自定义 `BaseEngine` 子类覆盖 `round_size`、`apply_slippage` 或 `calc_commission` 时，需接受可选关键字参数 `symbol`。内置引擎已支持该参数。

### 加密货币（24/7）

```json
{
  "codes": ["BTC-USDT", "ETH-USDT"],
  "start_date": "2024-01-01",
  "end_date": "2025-01-01",
  "source": "okx",
  "interval": "4H",
  "initial_cash": 100000,
  "leverage": 2.0
}
```

> 加密货币需安装 `pip install "trading-backtest[crypto]"` 以支持多交易所（ccxt）。内置 `okx` 数据源无需额外依赖。

### Walk-Forward 参数优化

在 `config.json` 中添加以下配置验证参数鲁棒性：

```json
{
  "walk_forward_opt": {
    "param_grid": {
      "ema_fast": [5, 8, 12],
      "ema_slow": [13, 21, 30],
      "risk_per_trade": [0.03, 0.05]
    },
    "n_splits": 3,
    "objective": "sharpe"
  }
}
```

```bash
python -m backtest.walk_forward_opt runs/my_strategy
# 输出: runs/my_strategy/artifacts/walk_forward_opt.json
```

### 统计验证

```json
{
  "validation": {
    "monte_carlo": {"n_simulations": 1000, "confidence": 0.95},
    "walk_forward": {"n_splits": 5}
  }
}
```

### 更多示例

参见 [`examples/`](examples/) 目录：
- `examples/ema_crossover/` — 自定义 EMA 交叉策略（手写 SignalEngine）
- `examples/builtin_strategy/` — 一行代码使用内置策略框架

## 配置说明

| 字段 | 必填 | 说明 |
|------|------|------|
| `codes` | ✅ | 标的代码列表 |
| `start_date` | ✅ | 开始日期 (YYYY-MM-DD) |
| `end_date` | ✅ | 结束日期 (YYYY-MM-DD) |
| `source` | ❌ | 数据源，默认 `auto` |
| `interval` | ❌ | K线周期：`1m/5m/15m/30m/1H/4H/1D` |
| `engine` | ❌ | 引擎类型：`daily/options` |
| `initial_cash` | ❌ | 初始资金（默认 1000000） |
| `signal_params` | ❌ | 传递给 SignalEngine 的参数 |
| `benchmark` | ❌ | 基准标的（如 `SPY`） |

### 标的代码格式

| 市场 | 格式示例 |
|------|----------|
| A股 | `000001.SZ`, `600519.SH` |
| 美股 | `AAPL`, `MSFT` |
| 港股 | `00700.HK`, `09988.HK` |
| 期货 | `IF2312`, `CU2401` |
| 加密货币 | `BTC-USDT`, `ETH-USDT` |
| 外汇 | `USD/CNY`, `EUR/USD` |

## 引擎架构

```
BaseEngine (base.py)
├── ChinaAEngine          # A股（T+1, 涨跌停）
├── GlobalEquityEngine    # 美股/港股（T+0）
├── CryptoEngine          # 加密货币（24/7）
├── ChinaFuturesEngine    # 国内期货
├── GlobalFuturesEngine   # 国际期货
├── ForexEngine           # 外汇
├── CompositeEngine       # 跨市场组合
└── OptionsPortfolioEngine # 期权组合
```

## 环境变量

复制 `.env.example` 为 `.env` 并配置 API Key：

```bash
cp .env.example .env
```

主要变量：
- `TUSHARE_TOKEN` — Tushare API token（A股数据）
- `TIINGO_API_KEY` — Tiingo API key（美股）
- `TRADING_BACKTEST_DATA_CACHE=1` — 启用本地 Parquet 缓存

完整列表见 `.env.example`。

## 开发

```bash
# 环境搭建
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
pip install pytest ruff mypy

# 测试
pytest tests/ -v

# 代码检查
ruff check backtest/

# 类型检查
mypy backtest/
```

详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 项目结构

```
trading-backtest/
├── backtest/
│   ├── engines/          # 市场引擎
│   ├── loaders/          # 数据源适配器
│   ├── optimizers/       # 组合优化器
│   ├── strategy/         # 内置策略框架
│   ├── templates/        # 报告与策略模板
│   ├── runner.py         # CLI 入口
│   ├── metrics.py        # 绩效指标计算
│   └── models.py         # 数据模型
├── examples/             # 示例策略
├── tests/                # 单元测试
├── .github/workflows/    # CI/CD
└── pyproject.toml        # 项目配置
```

## 致谢

本项目 fork 自 [HKUDS/Vibe-Trading](https://github.com/HKUDS/Vibe-Trading)，感谢原作者的优秀工作。

## License

[MIT](LICENSE)
