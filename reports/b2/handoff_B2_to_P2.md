# B2 → 合稿交接单

> 2026-12-24 · 赵一玮（B2，EDA & Reporting）→ 合稿人
> 配套文件：`reports/b2/report_v1.md`（§3.1 正文）+ `reports/b2/figures/fig3_dist.png`、`fig4_corr.png`

## 1. 合稿怎么贴

| 我的稿 | 贴到 | 说明 |
|---|---|---|
| `### 3.1` 全节（含 Table 5） | `reports/final_report.md` 的 `## 3. 结果与讨论` → `### 3.1` | **整节替换模板占位** `____（4 张图 + 每张一句结论）` |
| 图 3（`fig3_dist.png`） | §3.1.2 下方 | 来自 `reports/figures/eda_02_dist.png` |
| 图 4（`fig4_corr.png`） | §3.1.4 下方 | 来自 `reports/figures/eda_04_corr.png` |

**注意编号**：B1 的 `fig1_market.png` 已经用了 `eda_01_market.png`（B1 §1.2 的 Figure 1）。所以
§3.1 的图从 **Figure 3** 接着编，market 图**不重复放**，§3.1.1 只引用 Figure 1。

**如果页数超 10 页**（按优先级删）：
1. 先删 §3.1.5 最后一段（两种收益口径的 caveat），只保留前三句边界；
2. 再删 §3.1.3 第二段（1996–2005 的 470 周验证），数字已在 `eda_findings.md`；
3. 最后才压缩 §3.1.4 第二段（秩 21/22），但**不要删 Figure 4 的脚注**——那是这节最硬的一条。

## 2. 合稿前已统一的三处数字（B1 交接单第 2 节）

已在本分支改完（commit 里能看到）：

| 项 | 原写法 | 已改为 | 出处 |
|---|---|---|---|
| 上涨周占比 | `eda_findings.md`：全样本 57.7%、1996–2005 54.7% | **57.9%（905/1,564 周）**；1996–2005 **55.4%（522 周）** | `weekly_labels` 重算 |
| `daily_panel` 列数 | `docs/data_dictionary.md` 两处写 11 列 | **12 列**（第 29 行 + 第 101 行核对表） | `reports/data_quality.md` |
| 复权因子末年值 | `docs/variable_descriptions.md` 写 0.989 | **0.992**（2025-12-31） | `daily_panel.parquet` |

> 这三处是 **文档笔误**，不影响 `eda_stats.json` 里的任何数字（json 里本来就没有这三个）。

## 3. §3.1 引用的数字，全部能在 `reports/figures/eda_stats.json` 找到

| 正文写法 | json 字段 |
|---|---|
| 18.5× / 10.2% | `market.multiple` / `market.cagr_pct` |
| −55.2% / 2009-03-09 / 41.3 个月 / 2012-08-16 | `market.max_drawdown_pct` / `trough` / `months_to_recover` / `recovery` |
| skew −0.55 / 超额峰度 6.08 / 最差周 −19.8% | `dist.weekly_skew` / `weekly_excess_kurtosis` / `worst_week_pct` |
| 1.21% 超 3σ | `dist.pct_weeks_beyond_3sd`（对比正态 0.27%） |
| 20 日波动 16.5% / 95 分位 32.3% / 峰值 95.9% / 14 倍 | `vol.*` |
| VIX 五分位 0.07/0.19/0.16/0.06/0.46、Spearman 0.061、n=1,564 | `vix.quintile_means_pct` / `spearman_corr` / `n_weeks` |
| 23/231 对 >0.8、17 个 VIF>5、最大 1,043.8 | `corr.*` |
| rank 21/22、`mom_12_1 = ret_12m − ret_1m` | `corr.matrix_rank` / `exact_identity` |
| 8 PC 到 90%、PC1 44.4% | `pca.n_components_90pct` / `pc1_var_pct` |
| 503 只 / 11 板块 / 37.6% / 2008 | `sectors.*` |

**不在 json 里的**（来自 `reports/eda_findings.md` 的假设检验，同为脚本算的）：
470 周、组内标准差 1.52→3.55、VIX 1996–2005 Spearman 0.067、四分位区间均值。
**折内的 PC1 40.4% / PC7** 来自 B5（`reports/b5_pca_variance.csv`），不是我的数。

## 4. 待确认 / 未闭

- `final_report.md` 开头那句「全文每个数字都来自 `reports/metrics.csv`」还没改（B1 交接单第 4 点）——**建议合稿时改成**：「结果节数字来自 `reports/model_results.csv` 与 `reports/perf.csv`；§1–§2 来自 `eda_stats.json`、`data_quality.md`、`reproduce_log.md`、`manifest.json`」。
- 组里可能还有别的同学的 §3.2–§3.6 没交；B4 已在 `reports/b4/report_v1.md`（PR #13，open）。
- 我这节没有未验证的数字；所有数由 `src/eda.py` 生成，`uv run python -m src.eda` 可重跑。
