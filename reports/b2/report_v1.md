---
title: "From Data to Decision: S&P 500 Weekly Timing, 1996–2025"
subtitle: "Part B2 — Exploratory analysis"
course: "Data Science Open-Source Tools · Final Project"
group: "G05 · MUST-SP500"
presented_by: "Zhao Yiwei (赵一玮)"
date: "24 December 2026"
---

## 3.1 Exploratory analysis: four findings that fixed the method

EDA was run before any model was fitted, on the same two panels §2 describes. Seven
figures were specified up front — each answers one falsifiable question — and all of
them, with every number quoted below, are produced by `src/eda.py` into
`reports/figures/eda_stats.json`. Four of the findings changed what the rest of the
project was allowed to do (Table 5).

**Table 5. Four EDA findings, the evidence, and the choice each one fixed.**

| # | Finding | Key evidence | Method it fixed |
|---|---|---|---|
| 1 | The prize is large and so is the price | 18.5× in 30 years (10.2% a year); −55.2% drawdown; 41.3 months to regain the peak | Report the drawdown path next to every return, not the endpoint alone |
| 2 | Weekly returns are left-skewed and fat-tailed | skew −0.55, excess kurtosis 6.08; 1.21% of weeks beyond 3σ vs 0.27% expected; worst −19.8% | No normal-based risk sizing; comparisons carry bootstrap intervals |
| 3 | Volatility is predictable; direction is not | 20-day vol spans a 14-fold range; VIX quintile means non-monotone, Spearman 0.061 | Position sized by risk (R4 Kelly), not by a directional bet |
| 4 | The 22 features are largely redundant — and rank is 21 | 23 of 231 pairs \|r\|>0.8; 17 VIF>5 (max 1,043.8); rank 21/22; 8 PCs to 90% | In-fold PCA and ridge; a deliberately small model pool |

### 3.1.1 The prize and the price are both large

Over 1996-01-05 to 2025-12-31 the SPY total-return price rose 18.5-fold, a compound
10.2% a year. The path to that endpoint is the problem (Figure 1, §1.2): the series
fell 55.2% from its peak to the trough of 2009-03-09, and did not regain the old high
until 2012-08-16 — 41.3 months underwater. The 200-day moving average and the three
NBER recession bands are drawn on that figure only as reference: neither enters a model
(§2.4).

The consequence is narrow but firm: if a timing rule is worth its costs, it has to
shorten that 41-month recovery, not merely add a little at the end. That is why every
later comparison reports the drawdown path next to the return.

### 3.1.2 Weekly returns are not normal

The distribution of weekly returns is left-skewed and fat-tailed (Figure 3): skewness
−0.55 and excess kurtosis 6.08, against 0 and 0 for a normal. The worst week, 2008-10-10,
lost 19.8%; the best gained 13.3%. The tail is not a single outlier: 1.21% of weeks fall
beyond three standard deviations, while a normal distribution predicts 0.27% — about
four and a half times as many. A normal model would therefore understate the frequency
of the weeks that matter most. Two choices follow: risk is sized from realised
volatility rather than a normal quantile, and every interval reported later in this section
comes from a block bootstrap, not from a normality assumption.

![Figure 3. Weekly return distribution: histogram with a normal fit, and the normal Q–Q plot. The tails leave the reference line on both sides; skew −0.55, excess kurtosis 6.08. Source: `reports/figures/eda_02_dist.png`.](figures/fig3_dist.png)

### 3.1.3 Volatility clusters, direction does not

Volatility is strongly persistent. The 20-day annualised measure averages 16.5%, sits
at 32.3% in its 95th percentile, and peaks at 95.9% on 2008-10-31 — a 14-fold range
between the calmest and the most volatile regimes. Weekly returns do not carry the
same signal in their mean: across VIX quintiles the mean next-week return is 0.07,
0.19, 0.16, 0.06 and 0.46 per cent (Q1 to Q5), not monotone, with a Spearman
correlation of only 0.061 over 1,564 weeks. The spread between Q5 and Q1 is 0.39
percentage points.

The same test on the hold-out decade 1996–2005 (470 weeks, never used to pick anything)
gives the same picture: quintile means non-monotone, and the quantity that does rise
steadily is the dispersion — the within-group standard deviation goes from 1.52% to
3.55%. This is the empirical basis for one sentence used throughout: direction is
nearly unpredictable, risk is not.

### 3.1.4 The 22 features are redundant, and one column is an identity

The correlation matrix of the 22 features is dense (Figure 4). Of 231 pairs, 23 have
|r| > 0.8; the four strongest are `ret_12m`↔`mom_12_1` 0.96, `vol_20`↔`atr_14` 0.95,
`atr_14`↔`vix_level` 0.94 and `vol_60`↔`downside_vol` 0.93. Seventeen of the 22
features have VIF > 5 and the maximum is 1,043.8 on `px_ma200`, which implies R² ≈ 0.999
against the other 21 — a standard error inflated about 32-fold.

The stronger statement is arithmetic rather than statistical: the feature matrix has
rank 21 of 22 (Figure 4, footnote). `mom_12_1` is exactly `ret_12m − ret_1m` on log
returns, so one of the three columns is a linear combination of the other two and its
VIF is infinite. This is a property of the definitions, not a numerical accident. The
consequences were passed back to the feature owner: drop one of the three momentum
columns; until then any coefficient on them is not interpretable, though predictions
are unaffected because the projection is unique. It also justifies PCA rather than
makes it fashionable: eight principal components reach 90% of the variance, the first
alone 44.4% (the scree plot is `reports/figures/eda_07_pca.png`, not reproduced here to
stay within the ten-page limit).

![Figure 4. Left: 22 × 22 correlation matrix. Right: variance inflation factors (top 12, capped at 50). Footnote records the exact linear dependency and the matrix rank. Source: `reports/figures/eda_04_corr.png`.](figures/fig4_corr.png)

### 3.1.5 What EDA did not do

Three boundaries, stated so that the numbers above are not over-read. First, the
correlation matrix, the variance inflation factors and the principal components are
**full-sample and descriptive** (1,514 complete rows); they justify a method and were
not used to select a feature or set a hyperparameter. The PCA that enters the models
is refitted inside every training fold (§2.4), where PC1 explains 40.4% and 90% is
reached at PC7 — a different sample gives a slightly different count, not a different
conclusion. Second, the constituent snapshot — 503 names, 11 sectors, 37.6% added
since 2015, median joining year 2008 — is reported but not corrected for; the strategy
trades SPY itself, not a cross-section, so survivorship never enters the backtest.
Third, the NBER bands are background only.

One caveat on the two return conventions: §3.1.2–3.1.3 use week-close-to-week-close
returns, while the features and labels in §2.2 use open-to-open log returns; the
skewness and kurtosis differ slightly between the two (full numbers in
`reports/eda_findings.md`) and the two are never mixed in one calculation.

## References

See §5. All figures in this section are generated by `uv run python -m src.eda`;
the numbers are in `reports/figures/eda_stats.json`, and the hypothesis tests behind
§3.1.3 are in `reports/eda_findings.md`.
