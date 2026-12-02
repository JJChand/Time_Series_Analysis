# Database guide for coding agents / 编码代理数据库指南

## Connection and scope / 连接与范围

The desktop database is PostgreSQL `mystock`. The four project-facing tables are in schema `market`. The schema and sample counts below were inspected on 1 December 2026 (Hong Kong time) and describe the database at that point.

桌面端数据库为 PostgreSQL `mystock`，四张项目相关表均位于 `market` 模式。下列结构及行数于香港时间 2026 年 12 月 1 日实查，反映当时的数据库状态。

- On the desktop, set `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` and `PGPASSWORD` using the repository-root `.env` or process environment. Process variables take precedence. Keep credentials out of source and reports.
- 在桌面端使用仓库根目录的 `.env` 或进程环境变量配置上述 `PG*` 参数。进程环境变量优先。凭据应保存在本地配置中。
- `src/tsa/data.py` uses a read-only connection to extract bars. Choose a source and instrument explicitly. The full research pipeline can run offline against the frozen CSV. The S&P 500 analysis is standalone. Use `load_aligned()` for the later joint comparison.
- `src/tsa/data.py` 通过只读连接提取日线。查询时明确指定数据源和标的。研究流程可离线读取冻结 CSV，S&P 500 分析可单独运行。后续联合比较使用 `load_aligned()` 按交易日期对齐。

## Tables and keys / 表及键

| Table / 表 | Grain and relations / 粒度与关系 | Rows at inspection / 实查行数 |
|---|---|---:|
| `market.instruments` | One row per instrument record. PK `instrument_id`. UNIQUE `(venue, symbol, delisted_on)` plus a partial unique index on `(venue, symbol)` for active records (`delisted_on IS NULL`). / 每行一个标的记录。主键为 `instrument_id`。上述组合有唯一约束，活跃标的另有场所与代码的部分唯一索引。 | 18 |
| `market.data_sources` | One row per feed. PK `source_code`. / 每行一个数据源，主键为 `source_code`。 | 3 |
| `market.daily_bars` | One daily bar per `(instrument_id, source_code, session_date)`, the composite PK. The first two columns are FKs to instruments and sources. / 每行对应一个标的、一个数据源、一个交易日，三者构成联合主键。前两列分别外键关联标的表和数据源表。 | 15,016 |
| `market.industry_classifications` | One classification observation per `(instrument_id, source_code, scheme, observed_on)`, the composite PK. The first two columns reference instruments and sources. / 每行对应某标的、来源、分类体系及观察日期的一次分类，四者构成联合主键。前两列分别外键关联标的表和数据源表。 | 0 |

### Columns and meanings / 列及含义

All fields are `NOT NULL` except those marked nullable. / 除标注可空的字段外，其余列均为 `NOT NULL`。

| Table / 表 | Column and PostgreSQL type / 列及类型 | Meaning / 含义 |
|---|---|---|
| `instruments` | `instrument_id bigint` | PK generated always as identity. Resolve via metadata in queries. / 自动生成的标的主键，查询通过元数据解析。 |
| | `symbol text`, `venue text`, `name text` | Stored ticker, venue/provider namespace, and display name. / 数据库代码、交易场所或供应商命名空间及显示名称。 |
| | `instrument_type text` | One of `common_stock`, `preferred_stock`, `etf`, `adr`, `index`, `other`. / 标的类型，取值为左列所列枚举。 |
| | `currency text` | Three uppercase letters. `XXX` is stored for the VIX. / 三位大写字母，VIX 存为 `XXX`。 |
| | `delisted_on date` (nullable / 可空) | Delisting date. NULL identifies the active record. / 退市日期，空值表示当前有效记录。 |
| `data_sources` | `source_code text`, `name text` | Feed key and display name. / 来源主键和显示名称。 |
| | `ohlc_basis text`, `adjustment_method text` (latter nullable / 后者可空) | Price basis and, where present, corporate-action adjustment convention. / 日线价格口径及适用时的公司行动复权规则。 |
| `daily_bars` | `instrument_id bigint`, `source_code text`, `session_date date` | Bar key. `session_date` is the market's session date and has no time zone. / 日线联合键。日期为市场交易日期，无时区。 |
| | `open_price numeric`, `high_price numeric`, `low_price numeric`, `close_price numeric` | OHLC. The database enforces positive lows, finite highs, and open and close within the daily range. / 开高低收。数据库约束最低价为正、最高价为有限值，且开收盘价均在日内区间内。 |
| | `adjusted_close numeric`, `volume bigint` (both nullable / 均可空) | When present, adjusted close is positive and finite and volume is nonnegative. Both were NULL for all 980 S&P 500 rows. / 存在时，复权收盘价为正且有限，成交量非负。实查 980 条 S&P 500 记录的这两列均为空。 |
| | `ingested_at timestamptz` | Ingestion timestamp, default `CURRENT_TIMESTAMP`; use `session_date` to order observations. / 入库时间，默认 `CURRENT_TIMESTAMP`；观测序列按 `session_date` 排序。 |
| `industry_classifications` | `instrument_id bigint`, `source_code text`, `scheme text`, `observed_on date` | Classification observation key. / 分类观察记录的联合键。 |
| | `sector text`, `industry_group text`, `industry text`, `sub_industry text` (last three nullable / 后三列可空) | Industry hierarchy from broad to granular. / 从大类到细分领域的行业层级。 |

The third feed, `futu_opend_daily`, stores regular-session unadjusted OHLC and describes its adjusted close as Futu QFQ forward-adjusted. The two project index feeds store levels in index points.

第三个数据源 `futu_opend_daily` 的常规交易时段 OHLC 为不复权价格，其复权收盘价采用富途 QFQ 前复权口径。两个项目指数数据源均以指数点位存储。

## Project series / 项目序列

| Analysis key / 分析键 | Venue / 场所 | Symbol / 代码 | Feed / 数据源 | Verified coverage / 实查范围 |
|---|---|---|---|---|
| `sp500` | `SNP` | `^GSPC` | `yahoo_sp500_daily` (Yahoo Finance, unadjusted index OHLC / 雅虎财经不复权指数日线) | 980 sessions / 个交易日, 2023-01-03 to / 至 2026-11-27 |
| `vix` | `CBOE` | `VIX` | `cboe_vix_daily` (official Cboe daily index OHLC / Cboe 官方指数日线) | 980 sessions / 个交易日, 2023-01-03 to / 至 2026-11-27 |

Filter by active venue, symbol and source to get one bar per date. The IDs observed on this desktop were 18 for `^GSPC` and 17 for `VIX`. The loader resolves IDs through `market.instruments` so it also works with databases that assign different IDs. The database stores the VIX symbol as `VIX`.

按有效的交易场所、代码及数据源筛选，同一日期即可取到一条日线。本机实查 `^GSPC` 的 ID 为 18，`VIX` 为 17。加载器通过 `market.instruments` 解析 ID，因此也适用于 ID 分配不同的数据库。库中 VIX 的代码写作 `VIX`。

```sql
SELECT b.session_date AS date, b.open_price AS open, b.high_price AS high,
       b.low_price AS low, b.close_price AS close
FROM market.daily_bars AS b
JOIN market.instruments AS i USING (instrument_id)
WHERE i.venue = 'SNP' AND i.symbol = '^GSPC' AND i.instrument_type = 'index'
  AND i.delisted_on IS NULL AND b.source_code = 'yahoo_sp500_daily'
ORDER BY b.session_date;
```

## Reproduce the S&P 500 analysis / 复现 S&P 500 分析

The extract returns all available sessions. The analysis applies the inclusive window in `src/tsa/config.py`. The snapshot contract is `date,open,high,low,close` with ISO dates, unique session keys, and finite positive OHLC values. For S&P 500 price returns use raw `close` and retain observed sessions only. Keep adjacent-session returns across holiday closures and include early-closing sessions with daily bars.

提取程序返回库中全部可用交易日。分析按 `src/tsa/config.py` 的日期区间取样并包含首尾。快照字段为 `date,open,high,low,close`，采用 ISO 日期，交易日期唯一，OHLC 必须为大于零的有限值。S&P 500 价格收益率使用原始收盘点位，仅保留实际交易日。节假日前后的收益率按相邻交易日计算，提前收盘的交易日照常纳入。

Freeze from the desktop when refreshing the input. The existing snapshot suffices for an analysis rerun. / 更新数据时在桌面端生成快照；重跑分析可直接使用已有快照。

```powershell
# Desktop refresh / 桌面端刷新
python -m pip install "psycopg[binary]>=3.1" "python-dotenv>=1"
$env:PYTHONPATH = "src"
python -m tsa.data freeze sp500

# Offline analysis / 离线分析
python -m pip install -r requirements.txt
python analysis/sp500.py
```

The snapshot and SHA-256 manifest live in [data/snapshot](data/snapshot/). Results are in the [bilingual S&P 500 report](reports/sp500.md) with generated [figures](reports/figures/sp500/) and [tables](reports/tables/sp500/).

快照和 SHA-256 清单位于 [data/snapshot](data/snapshot/)。结果见 [S&P 500 双语报告](reports/sp500.md)，并附有 [图形](reports/figures/sp500/) 和 [表格](reports/tables/sp500/)。

The 2021–2022 supplement contains 503 earlier sessions from the same Yahoo Finance ticker. It is used for the 2021-start robustness check only. The manifest records the chart request and the exact OHLC match on all 250 overlapping 2023 sessions.

2021–2022 年补充快照来自同一 Yahoo Finance 代码，含 503 个更早的交易日，仅用于以 2021 年为起点的稳健性检验。清单记录下载请求，并注明 2023 年重叠的 250 个交易日 OHLC 全部一致。
