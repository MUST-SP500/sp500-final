---
title: "From Data to Decision: S&P 500 Weekly Timing, 1996–2025"
subtitle: "Part B4 — Traditional Machine Learning, Decision Rules, and Out-of-Sample Evaluation"
course: "Data Science Open-Source Tools · Final Project"
group: "G05 · MUST-SP500"
presented_by: "Guo Feiyang (P4 / B4)"
date: "24 December 2026"
---

## 2. Methods (Part B4: Models, Hyperparameter Protocol, and Decision Rules)

### 2.5 Models, frozen hyperparameter protocol, and decision rules

To isolate genuine predictive signal from post-hoc threshold mining, the modelling and trading layers are strictly decoupled into a one-way pipeline (`src/models_ml.py` and `src/decision.py`). All models operate on the same 22 ratio-based features and the identical 18-fold expanding-window schedule (`2008–2025`, 938 out-of-sample decision weeks) with a 2-week purge between every training cut-off and test year. Within each fold, winsorization and standardization are fitted exclusively on the training segment and then applied to the test year.

**Model suite.** Three traditional machine-learning baselines from `scikit-learn` [1] are evaluated alongside four passive or rule-based benchmarks:

1. **L2 Logistic Regression (`logreg`, pre-registered primary model).** Predicts the probability $\hat{p}_t = P(r_{oo,t} > 0 \mid X_t)$ that next week's open-to-open return is positive. L2 regularization shrinks unstable coefficients under weekly noise and low sample-to-feature ratios.
2. **Ridge Regression (`ridge`).** Predicts the continuous log return $\hat{\mu}_t = \mathbb{E}[r_{oo,t} \mid X_t]$ under an L2 penalty, supplying return-magnitude forecasts for continuous position sizing.
3. **Random Forest (`rf`, nonlinear control).** A 200-tree ensemble (`min_samples_leaf=10`) included to test whether nonlinear feature interactions improve weekly directional ranking relative to a linear classifier [2].
4. **Passive and heuristic benchmarks.** Buy-and-hold SPY (`buy_and_hold`, 100% invested), always-long (`always_long`, identical exposure used as the classification baseline), constant 60/40 equity/cash (`const_60`, separating market-exposure scaling from timing skill), and a 200-day moving-average rule (`sma200`, long when close exceeds its 200-day moving average, cash otherwise).

**One-shot hyperparameter freeze.** To eliminate test-set snooping, all hyperparameters and scaling constants were selected once on the 2006–2007 validation split (`validation_split.json`: 468 training weeks, 104 validation weeks) and permanently frozen in `docs/hyperparams.md` before touching any 2008–2025 fold (Table 1). Subsequent runs read the frozen table directly rather than re-tuning. Crucially, the primary classification models were tuned strictly on pure prediction metrics (AUC or RMSE), never on validation Sharpe.

**Table 1. Hyperparameters selected once on the 2006–2007 validation split and frozen across all 18 test folds (2008–2025). Source: `docs/hyperparams.md`.**

| Model | Parameter | Search grid | Frozen value | Selection criterion (2006–2007 Val) |
|---|---|---|---|---|
| `logreg` | $C$ (inverse L2 penalty) | 0.01 / 0.1 / 1.0 / 10.0 | `10.0` | Val AUC = 0.5687 |
| `logreg` (R1) | Probability threshold | Pre-registered fixed | `0.50` | Pre-registered (zero tuning) |
| `ridge` | $\alpha$ (L2 penalty) | 0.1 / 1 / 10 / 100 / 1000 | `0.1` | Val RMSE = 0.01694 |
| `ridge` (R4) | $\kappa$ (Kelly fraction) | 0.05 / 0.1 / 0.25 / 0.5 / 1.0 | `0.1` | Val Net Sharpe = 2.4618 |
| `rf` | `max_depth` (`n_estimators=200`, `min_samples_leaf=10`) | 3 / 5 / 8 | `8` | Val AUC = 0.5171 |

**Decision rules and execution friction.** All strategies are long/cash only ($w_t \in [0, 1]$), with one-way transaction costs of $c = 5\text{ bps}$ applied multiplicatively as $(1 - c\,|w_t - w_{t-1}|)$ and uninvested cash earning the 3-month Treasury bill bond-equivalent yield (`DTB3`) scaled by the actual trading days in the holding week. Three rules map model outputs into weekly target weights $w_t$:

* **R1 — Fixed threshold (pre-registered primary rule):** $w_t = \mathbb{I}(\hat{p}_t > 0.50)$. Zero tunable parameters; tests whether raw probability forecasts survive transaction costs without position-sizing optimization.
* **R2 — Training-quantile threshold:** $w_t = \mathbb{I}(\hat{p}_t > Q_{0.60}(\hat{p}_{\text{train}}))$, where the threshold is the 60th percentile of in-fold training probabilities. This guards against probability drift when a model outputs systematically elevated probabilities during bull markets, restricting entries to the top 40% of signals.
* **R4 — Ridge + fractional Kelly sizing:** $w_t = \mathrm{clip}\!\left(\kappa\,\hat{\mu}_t / \hat{\sigma}_t^2,\; 0,\; 1\right)$ [3], where $\hat{\mu}_t$ is the Ridge return forecast, $\hat{\sigma}_t = \max(\mathrm{vol\_20}_t / \sqrt{52},\, 10^{-4})$ is the weekly realized volatility estimate, and $\kappa = 0.1$ scales down theoretical Kelly leverage to curb turnover and fat-tail drawdowns.

### 2.6 Methods tried or considered that did not work

In line with the pre-registration protocol, negative and omitted approaches are documented explicitly alongside the evidence for their failure:

1. **Random Forest (`rf_R1`) failed on out-of-sample ranking.** Evaluated by out-of-sample AUC across 2008–2025, Random Forest scored `0.4782`—below the `0.5000` random baseline and 4.4 percentage points below L2 Logistic Regression (`0.5218`)—with balanced accuracy barely above chance (`0.5045`). Even after capping tree depth at 8 and enforcing `min_samples_leaf=10`, recursive splits overfit transient noise in a dataset containing only ~52 weekly observations per year and a very low signal-to-noise ratio.
2. **Validation-tuned fractional Kelly (`ridge_R4`) suffered severe regime-shift degradation.** Although `kappa = 0.1` achieved an impressive `2.4618` net Sharpe on the 2006–2007 pre-crisis validation window, its out-of-sample net Sharpe collapsed to `0.292` (the lowest among all evaluated strategies), with a weak Spearman rank IC of `0.0421` and `RMSE = 0.02628`. Because `2006–2007` preceded the 2008 volatility regime shift, tuning a continuous sizing multiplier on a single two-year calm period did not generalize across 18 subsequent years.
3. **Omitted extensions (scope and complexity control).** HistGradientBoosting (`HGB`) and confidence-weighted sizing (`R3`, `rule_confidence`) were intentionally left unimplemented within the one-week project budget (`src/models_ml.py`, `src/decision.py`). Given that a depth-constrained tree ensemble already overfit weekly noise and that R2/R4 failed to lift risk-adjusted returns above R1 or passive benchmarks, adding higher-variance tree boosters or extra rule variants would increase data-snooping risk without addressing the underlying signal bottleneck.

---

## 3. Results and Discussions (Part B4)

### 3.2 Prediction layer: weak ranking signal, well-calibrated probabilities

Across the 938 out-of-sample decision weeks (2008–2025), the pre-registered L2 Logistic Regression delivers only marginal directional discrimination over chance (Table 2).

**Table 2. Out-of-sample prediction metrics (2008–2025, 938 weeks). Source: `reports/model_results.csv`.**

| Predictor | AUC | Balanced Accuracy | F1 | Brier Score |
|---|---|---|---|---|
| L2 Logistic Regression (`logreg`) | 0.5218 | 0.5219 | 0.6612 | 0.2498 |
| Random Forest (`rf`) | 0.4782 | 0.5045 | 0.6850 | 0.2493 |
| Always-long baseline | 0.5000 | 0.5000 | 0.7452 | 0.4062 |

*Regression diagnostics (`ridge`):* `RMSE = 0.02628`, `MAE = 0.01818`, `Spearman IC = 0.0421`, directional accuracy = `0.5267`.

Three conclusions follow from the prediction layer:

* **Ranking power is real in sign but negligible in magnitude.** Logistic Regression reaches an AUC of `0.5218` and balanced accuracy of `0.5219`—only `0.022` above a coin flip. This reflects weak statistical ordering rather than an actionable standalone edge.
* **F1 is distorted by class imbalance.** Logistic Regression scores a lower F1 (`0.6612`) than `always_long` (`0.7452`) because equities carry a strong positive drift (57.9% of evaluable weeks are positive across the full sample). Predicting "up" every week earns 100% recall for free, confirming why F1 and raw accuracy are unsuitable primary metrics in equity timing.
* **Better calibration does not guarantee profit.** Both `logreg` (`0.2498`) and `rf` (`0.2493`) achieve much lower Brier scores [4] than `always_long` (`0.4062`), because `always_long` assigns a constant 1.0 probability to positive returns and incurs large squared penalties during market sell-offs. A lower Brier score confirms conservative probability calibration, not economic profitability after trading friction.

### 3.3 Strategy layer: six-curve comparison after 5 bps costs

Translating forecasts into weekly positions under identical execution timing, `DTB3` cash accrual, and 5 bps one-way transaction costs reveals a sharp gap between passive benchmarks and ML timing rules (Table 3).

**Table 3. Out-of-sample strategy performance at 5 bps one-way cost (2008–2025, 938 weeks). Source: `reports/model_results.csv`.**

| Strategy | CAGR | Ann. Vol | Net Sharpe | MaxDD (Weekly) | MaxDD (Daily) | Ann. Turnover | Trades | Avg. Position |
|---|---|---|---|---|---|---|---|---|
| `logreg_R1` (primary) | 5.77% | 15.62% | 0.353 | −47.89% | −48.65% | 8.81 | 159 | 70.6% |
| `logreg_R2` (quantile) | 4.93% | 11.44% | 0.362 | −31.08% | −32.27% | 12.97 | 234 | 37.1% |
| `ridge_R4` (Kelly 0.1) | 3.53% | 8.65% | 0.292 | −18.40% | −19.88% | 8.83 | 485 | 33.0% |
| `buy_and_hold` | 11.18% | 18.42% | 0.596 | −51.51% | −51.48% | 0.06 | 1 | 100.0% |
| `const_60` | 7.58% | 11.05% | 0.596 | −34.15% | −34.13% | 0.03 | 1 | 60.0% |
| `sma200` | 8.46% | 12.22% | 0.618 | −21.23% | −22.08% | 2.94 | 53 | 77.6% |
| *Control: `rf_R1`* | *9.77%* | *17.14%* | *0.553* | *−47.26%* | *−48.18%* | *9.92* | *179* | *80.1%* |

* **Primary result (`logreg_R1` vs. passive benchmarks).** The pre-registered `logreg_R1` earns a `5.77%` CAGR and `0.353` net Sharpe, trailing both `buy_and_hold` (`11.18%` CAGR, `0.596` Sharpe) and `const_60` (`7.58%` CAGR, `0.596` Sharpe). Comparing against `const_60` is particularly revealing: `logreg_R1` holds a *higher* average equity weight (`70.6%` vs. `60.0%`) yet earns `1.81%` less per year with a deeper daily drawdown (`−48.65%` vs. `−34.13%`) and `8.81×` annual turnover (`159` trades). Its timing decisions destroyed value rather than merely scaling down risk.
* **Decision-rule comparison (R1 vs. R2 vs. R4).** Changing how predictions map to weights reshapes the risk profile dramatically while leaving risk-adjusted efficiency poor. Tightening entry selectivity via `logreg_R2` cuts average exposure to `37.1%` and reduces daily MaxDD from `−48.65%` to `−32.27%`, nudging Net Sharpe slightly to `0.362` despite higher annual turnover (`12.97×`). `ridge_R4` pushes average exposure down to `33.0%` and achieves the shallowest drawdown of the entire study (`−19.88%` daily), but frequent small rebalances (`485` trades) and weak return forecasts drag CAGR to `3.53%` and Net Sharpe to `0.292`.
* **Why `rf_R1` beats `logreg_R1` in Sharpe despite worse AUC.** Although Random Forest has the worst classification ranking (`AUC = 0.4782`), `rf_R1` records a higher Net Sharpe (`0.553`) and CAGR (`9.77%`) than `logreg_R1`. This is an exposure artifact, not superior skill: `rf_R1` stayed invested `80.1%` of the time (closer to `buy_and_hold`'s `100%`) during a secular bull market, harvesting equity beta while still underperforming passive `buy_and_hold` (`0.596`).
* **Heuristic benchmark (`sma200`).** The simple trend-following `sma200` rule delivers the highest point-estimate Net Sharpe (`0.618`) and cuts daily MaxDD by more than half (`−22.08%` vs. `−51.48%`) with modest turnover (`2.94×`, `53` trades), though as shown in §3.6 its Sharpe advantage over passive holding is statistically indistinguishable from zero.

### 3.5 Computational performance (CPU)

Runtime, throughput, and peak memory were profiled per fold across all 18 expanding windows on CPU using `time.perf_counter()` and Python's `tracemalloc` (Table 4).

**Table 4. Training runtime, inference latency, throughput, peak memory, and parameter counts on CPU. Source: `reports/perf.csv`.**

| Model | Train Time (s / fold) | Predict Time (ms / fold) | Throughput (rows / s) | Peak Memory (MB) | Parameters | Device |
|---|---|---|---|---|---|---|
| `logreg` | 0.0429 | 0.4430 | 117,633.8 | 0.333 | 23 | CPU |
| `ridge` | 0.0019 | 0.2971 | 175,392.7 | 0.328 | 23 | CPU |
| `rf` | 1.3241 | 26.4739 | 1,968.4 | 0.495 | — | CPU |

Linear models are virtually instantaneous: across all 18 folds combined, `logreg` finishes training in `0.77 s` (`8.0 ms` total inference) and `ridge` in `0.034 s` (`5.3 ms` total inference), each using under `0.34 MB` of traced peak memory for 23 parameters (22 feature weights plus 1 intercept). Random Forest is roughly `31×` slower to fit (`23.83 s` across 18 folds) and `60×` slower at inference (`1,968` vs. `117,634` rows/s) while degrading out-of-sample AUC—confirming that linear regularization dominates on both computational efficiency and predictive stability.

### 3.6 Discussion: statistical uncertainty and economic significance

To avoid binary p-value claims, every strategy's net Sharpe difference relative to `buy_and_hold` and `const_60` was evaluated via a paired moving-block bootstrap (`block = 8` weeks, `5,000` resamples, Table 5). Because `buy_and_hold` and `const_60` share an identical net Sharpe (`0.596`, as scaling risky weight linearly scales both excess return and volatility), differences against both benchmarks coincide.

**Table 5. Paired block-bootstrap 95% confidence intervals for Net Sharpe differences (`block=8`, `n_boot=5,000`). Source: `reports/model_results.csv`.**

| Strategy | $\Delta$ Sharpe vs. `buy_and_hold` | 95% CI vs. `buy_and_hold` | $\Delta$ Sharpe vs. `const_60` | 95% CI vs. `const_60` | Interpretation |
|---|---|---|---|---|---|
| `logreg_R1` | −0.243 | [−0.454, −0.045] | −0.243 | [−0.454, −0.045] | Significantly worse than passive |
| `logreg_R2` | −0.235 | [−0.636, +0.114] | −0.235 | [−0.636, +0.114] | Negative point est.; CI crosses 0 |
| `ridge_R4` | −0.305 | [−0.711, +0.071] | −0.305 | [−0.711, +0.071] | Negative point est.; CI crosses 0 |
| `rf_R1` | −0.044 | [−0.220, +0.129] | −0.044 | [−0.220, +0.129] | Indistinguishable from passive |
| `sma200` | +0.021 | [−0.389, +0.388] | +0.021 | [−0.389, +0.388] | Indistinguishable from passive |

Two findings anchor the discussion:

1. **The pre-registered primary rule significantly underperforms buy-and-hold.** `logreg_R1` trails passive holding by `−0.243` Sharpe units with a 95% CI of `[−0.454, −0.045]`, strictly below zero. In weekly S&P 500 timing, a slight `0.022` AUC edge cannot offset missed bull-market rebounds and `8.81×` annual turnover at 5 bps per side.
2. **Low statistical power prevents declaring small Sharpe differences as real.** Consistent with our pre-registered limitation (18 out-of-sample years cannot reliably separate Sharpe gaps smaller than `0.4–0.6`), the bootstrap intervals for `logreg_R2`, `ridge_R4`, `rf_R1`, and even `sma200` (`[−0.389, +0.388]`) are roughly `0.35–0.78` Sharpe units wide and all straddle zero. Thus, while `R2`, `R4`, and `sma200` meaningfully reduce historical drawdown (`−19.9%` to `−32.3%` daily vs. `−51.5%` for SPY), none provides statistically defensible evidence of superior risk-adjusted return over passive holding.

---

## References (B4 additions, IEEE format; renumber when merging into `final_report.md`)

[1] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, Oct. 2011.

[2] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324.

[3] J. L. Kelly Jr., "A new interpretation of information rate," *Bell System Technical Journal*, vol. 35, no. 4, pp. 917–926, Jul. 1956, doi: 10.1002/j.1538-7305.1956.tb03809.x.

[4] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, Jan. 1950, doi: 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2.