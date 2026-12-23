# B0–B1 → B2 交接单

> 2026-12-23 · 熊泽睿（B1 数据与工程）→ B2（EDA 与合稿）
> 配套文件：`report_v1.md`（§1 = B0，§2 = B1）+ `figures/fig1_market.png`、`figures/fig2_adj_factor.png`

## 1. 合稿怎么贴进 `reports/final_report.md`

| 我的稿 | 贴到 | 说明 |
|---|---|---|
| §1 引言 1.1–1.4 | §1 引言 1.1–1.4 | 整节替换 |
| §2.1 五个数据源 | §2.1 数据与口径 | 开头；Table 2 可压成 3 行 |
| §2.2 三步清洗 | §2.1 续 | 10 页上限下三段各留 1–2 句即可 |
| §2.3 质量检查 | §2.1 续 | Table 3 至少留前 4 行 |
| §2.4 可复现 | §2.1 末 + §8 代码仓库 | 一两句 |
| §2.5 成分股快照 | §2.1 末 或 3.1 旁 | 与幸存者偏差说明放一起 |

## 2. 合稿前必须统一的三处数字

| 项 | 组里现在流传的写法 | 实测 / 报告应写 | 出处 |
|---|---|---|---|
| 上涨周占比 | `reports/eda_findings.md`：全样本 57.7%，1996–2005 为 54.7% | **57.9%**（905/1,564 周）；1996–2005 为 **55.4%**（522 周） | `data/processed/weekly_labels.parquet` 重算 |
| `daily_panel` 列数 | `docs/data_dictionary.md` 两处写「11 列」 | **12 列** | `reports/data_quality.md`、`docs/reproduce_log.md` |
| 复权因子末年值 | `docs/variable_descriptions.md`、课件稿：0.989 | **0.992**（2025-12-31；0.989 停在 2025-12-18） | `data/processed/daily_panel.parquet` |

另：`reports/final_report.md` 开头写「全文每个数字都来自 `reports/metrics.csv`」，仓库里没有这个文件（现在是 `reports/model_results.csv` 和 `reports/perf.csv`）；且 §1–§2 的数字来自 `reports/figures/eda_stats.json`、`reports/data_quality.md`、`docs/reproduce_log.md`、`data/raw/manifest.json`。建议改成「结果节数字来自 results / perf」。

## 3. 数据与口径（仓库里已有，不用我另准备）

- 拿数据：`git pull` → `uv sync` → `uv run python -m src.pipeline --stage download` → `uv run python -m src.pipeline --stage clean`（约 4 秒）
- 验收三连：`uv run pytest -q` 全绿；`weekly_panel.parquet` 是 (1566, 12)、1996-01-05 ~ 2025-12-31；`uv run python -m src.export_csv` 行数一致
- 字段含义：`docs/variable_descriptions.md`（唯一入口）｜口径与决策：`docs/data_dictionary.md`｜质量结论：`reports/data_quality.md`｜复现记录：`docs/reproduce_log.md`｜上手步骤：`docs/onboarding.md`
- 红线：**不要**重新复权 / 重采样 / 前向填充（唯一真源是 `src/data_clean.py`）；周 = ISO 周最后一个交易日；VIX 与两个利率已 `shift(1)`；标签、切分、特征都是 B3 的，别动
- 异常只标注不改值（`data/processed/anomalies.csv`，122 条）；末尾周 2025-12-31 是不完整周（3 个交易日）
- 数据不进 git（唯一例外是 README 顶部写的 B3 快照）

## 4. 两张图

- `figures/fig1_market.png` = `sp500-final/reports/figures/eda_01_market.png` 的副本（B2 自己的图）
- `figures/fig2_adj_factor.png` = `sp500-final/slides/figures/en/F3_adj_factor.png`
- §2 没用 day→week 示意（slides 的 F2），想要可加

## 5. 未闭合

- 我这部分没有代码遗留，B1 的质量报告与复现验证都跑过
- 待定：上表三处文档笔误由谁改（建议 P2 改 `eda_findings.md`，我或 P1 改另两处；我的稿已按实测值写）
