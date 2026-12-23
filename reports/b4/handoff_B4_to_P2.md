# B4 → P2 合稿交接单

> 供稿人：P4（B4 传统机器学习与决策规则）  
> 对应稿件：`reports/b4/report_v1.md`  
> 数据唯一真源：`reports/model_results.csv`、`reports/perf.csv`、`docs/hyperparams.md`、`docs/preregistration.md`

---

## 1. 与 `reports/final_report.md` 章节对照

| `reports/b4/report_v1.md` 章节 | 贴入 `final_report.md` 位置 | 备注 |
|---|---|---|
| `§2.5` Models, frozen hyperparameter protocol, and decision rules | `§2.5 模型与决策规则` | 含 Table 1（冻结超参表）；若全篇超 10 页，可将 Table 1 移入附录或压缩为 1 段文字 |
| `§2.6` Methods tried or considered that did not work | `§2.6 试过但没用的方法` | 包含 B4 的 RF 失败、R4 验证期过拟合（2.4618 → 0.292）、HGB/R3 省略原因；合稿时可拼上 B5 的多 seed 方差与 AE 单折说明 |
| `§3.2` Prediction layer | `§3.2 预测层` | 含 Table 2；可与 B5 的 DNN/CNN/PCA 指标行合并成一张总表 |
| `§3.3` Strategy layer: six-curve comparison | `§3.3 策略层：六条曲线` | 含 Table 3（六条主线 + RF 对照），可直接配 P6 画的净值/回撤图 |
| `§3.5` Computational performance (CPU) | `§3.5 性能` | 含 Table 4；合稿时将 B5 的 DNN/CNN 耗时与内存行追加到同一张表 |
| `§3.6` Discussion | `§3.6 讨论` | 含 Table 5（配对 block bootstrap 95% CI） |
| References `[1]`–`[4]` | `§5 参考文献` | 合稿时按全篇出现顺序重编序号（接在 B1 的 `[1]`–`[2]` 之后，变为 `[3]`–`[6]`） |

---

## 2. 合稿前必须统一的 3 处口径（防打架）

1. **数字真源文件名**：`final_report.md` 开头写的 `reports/metrics.csv` 在仓库中不存在；B4 全部数字均严格取自 **`reports/model_results.csv`** 与 **`reports/perf.csv`**（保留 4 位小数 / 百分数 2 位小数），无任何手算。
2. **与 PPT 第 15 页的微小数值差异**：
   - PPT 第 15 页展示的 `logreg` 预测指标为 `AUC 0.521 / Balanced acc 0.526 / F1 0.662 / Brier 0.249`、`always_long` 为 `F1 0.746 / Brier 0.405`。
   - 仓库当前 `reports/model_results.csv` 的实际精确值为 `logreg`: **`AUC 0.5218 / Balanced acc 0.5219 / F1 0.6612 / Brier 0.2498`**，`always_long`: **`F1 0.7452 / Brier 0.4062`**。
   - **报告统一以仓库 `reports/model_results.csv` 为准**，合稿前请与 P6 确认最终 PDF 与 PPT 是否需要同步回填。
3. **两处已修复的表述坑**：
   - **上涨周比例**：已与 B1 交接单对齐，统一写全样本 **`57.9%`**（而非 PPT 上的 `57.7%`）。
   - **AUC 置信区间**：代码未对 AUC 做 bootstrap（只对 Sharpe 差值做了 `block=8, n_boot=5000` 的配对 bootstrap），故正文中**已删除** PPT 第 15 页 *"The 95% interval for AUC crosses 0.5"* 一句，改为严谨的点估计表述。
