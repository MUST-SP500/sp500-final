---
title: "From Data to Decision: S&P 500 Weekly Timing, 1996–2025"
subtitle: "Part B0–B1 — Problem definition and data engineering"
course: "Data Science Open-Source Tools · Final Project"
group: "G05 · MUST-SP500"
presented_by: "Xiong Zerui (熊泽睿)"
date: "23 December 2026"
---

## 1. Introduction

### 1.1 Problem statement

The project asks whether the S&P 500 can be timed at weekly frequency using only free, public data — and whether a positive answer can be made credible.

**Q1.** Over 1996–2025, does a long/cash weekly timing strategy built from price, volatility and Treasury-yield data beat buy-and-hold SPY on risk-adjusted returns after transaction costs?

**Q2.** If the gain is too small to separate from noise, can the project still deliver a pipeline that demonstrates it did not cheat?

*Scope.* SPY is the tradable asset, represented by a total-return synthetic price (dividends reinvested). The price index ^GSPC is kept only to reconcile SPY and never enters a model. ^VIX, DGS10 and DTB3 are the macro inputs. All five series are free and re-downloadable. The sample runs from 1996-01-05 to 2025-12-31 and is observed weekly. Positions are long or cash; the one-way cost is 5 bps. A decision made at the close of week *w* is executed at the open of *w+1* and closed at the open of *w+2*; the label is the return of that holding period.

### 1.2 Background: the case for timing, and three traps

Buy-and-hold is a high bar. Over the sample the SPY total-return price rose 18.5-fold, 10.2% a year. Timing is worth its cost only if it improves the path rather than the endpoint, and the path is the problem: the series fell 55.2% from its peak to the trough of 2009-03-09 and needed 41.3 months to regain the old high (2012-08-16; Figure 1). A strategy that holds cash part of the time is interesting only if it shortens such recoveries without giving up too much of the 10.2%.

![Figure 1. SPY total-return price (log scale) with its 200-day moving average and NBER recessions, and the drawdown from the running peak. Deepest drawdown −55.2% on 2009-03-09. Source: `sp500-final/reports/figures/eda_01_market.png`.](figures/fig1_market.png)

The data carry three traps. Each one sets a rule for the pipeline (Table 1).

**Table 1. Three traps and the rules they impose.**

| Trap | Evidence / mechanism | Rule adopted |
|---|---|---|
| Look-ahead | ^VIX and the H.15 Treasury series are stamped 16:15 ET, 15 minutes after the 16:00 equity close; using the same day's value reads the future | ^VIX, DGS10 and DTB3 are lagged one trading day; gaps are filled forward for at most 5 trading days, and the fill is applied before the lag |
| Survivorship | 37.6% of the current 503 index constituents joined after 2015; the median member joined in 2008 | Only the SPY series is modelled; no history is rebuilt from today's constituent list |
| Metric illusion | 57.9% of the 1,564 evaluable weeks are up, so "always up" scores 57.9% accuracy | Primary metrics are balanced accuracy, AUC and the Brier score; raw accuracy appears only as a footnote |

Two distributional facts set expectations. Weekly returns are fat-tailed — skewness −0.55, excess kurtosis 6.08, worst week −19.8% on 2008-10-10 — and volatility is persistent: the 20-day annualised measure averages 16.5% and peaks at 95.9% on 2008-10-31, a 14-fold range between regimes. Whatever is predictable at a weekly horizon is more likely to be the variance than the sign of next week's return.

### 1.3 Related work

Welch and Goyal (2008) re-examined the variables that the literature had proposed as equity-premium predictors and found that, by and large, they had predicted poorly both in sample and out of sample for thirty years, that the models were unstable, and that they would not have helped an investor restricted to the information available at the time [1]. The prior for this project is therefore the null, and the protocol is designed so that a null result is reported rather than hidden.

Sullivan, Timmermann and White (1999) applied White's Reality Check bootstrap to a century of daily Dow Jones data and to the whole universe of technical trading rules from which a winner is picked. Measured by the Sharpe ratio, the best rule in the Brock–Lakonishok–LeBaron universe has a p-value of 0.12 when judged in isolation, rising to 0.72 once the full set of rules it was chosen from is accounted for [2]. A rule selected from many trials is not evidence; one pre-specified test is.

### 1.4 Contributions

1. **A leak-controlled data layer.** Five free series are downloaded into read-only raw snapshots with a manifest (URL, retrieval time, rows, SHA-256). A three-step clean — adjust, aggregate to weeks, align with a one-day lag — yields a weekly panel of 1,566 weeks × 12 columns with no missing values and a daily panel of 7,550 days × 12 columns whose only three blanks are the first day's lagged macro values. Conventions live in one dictionary and are enforced by tests.
2. **A protocol fixed before the test set is read.** `docs/preregistration.md` fixes the primary model (L2 logistic regression, 22 features), the primary rule (threshold 0.5), the primary metric (net Sharpe after 5 bps), an 18-fold expanding-window schedule with a 2-week purge, and five leakage tests. The test period is used once.
3. **A reproducibility check anyone can rerun.** Dependencies are locked with uv. One command downloads, cleans, re-runs the quality report and compares; with every generated file deleted, the rebuild matches on 22 of 22 checked quantities — row counts, dates, volumes and missing counts identical, prices to 5e-4.

The rest of this part documents the data layer: sources (§2.1), the three cleaning steps (§2.2), quality checks (§2.3), reproducibility (§2.4) and the constituent snapshot (§2.5).

## 2. Data

### 2.1 Five sources

The data layer rests on five free time series and one snapshot (Table 2).

**Table 2. Sources. The five time series cover 1996-01-02 to 2025-12-31, daily; the constituent snapshot is dated 2026-11-23.**

| Series | Role | Source | Rows |
|---|---|---|---|
| SPY | tradable asset (total-return synthetic price) | Yahoo Finance | 7,550 |
| ^GSPC | reconciliation only; never modelled | Yahoo Finance | 7,550 |
| ^VIX | implied volatility | Yahoo Finance | 7,550 |
| DGS10 | 10-year Treasury yield | FRED (H.15) | 7,505 |
| DTB3 | 3-month T-bill discount rate (cash return) | FRED (H.15) | 7,505 |
| Current constituents | survivorship reference | Wikipedia | 503 |

Three choices are deliberate. Every input is free, public and re-downloadable — coverage was not the criterion, and series that cannot be obtained on a point-in-time basis (a dollar index, firm fundamentals) were left out. The frequency is weekly: 7,550 daily rows are more observations but mostly noise, and one decision a week is where a 5 bps one-way cost is realistic. And ^GSPC is a price index that cannot be traded, so it serves only to reconcile SPY and never enters a model.

Raw downloads are written once, set read-only, and never edited. `data/raw/manifest.json` records for each file its URL, retrieval time (2026-11-23, 13:10 +08:00), row count, date range and SHA-256. The 7,550 versus 7,505 row difference is not missing data in the ordinary sense: reindexed to the exchange calendar, each rate series has 58 single-day gaps (at most three a year), while 13 FRED rows fall on dates that are not exchange trading days.

### 2.2 Three cleaning steps: adjust, aggregate, align

**Adjust.** Yahoo provides a raw close and a dividend-adjusted close. The daily factor

$$f_t = \mathrm{adj\_close}_t / \mathrm{close}_t$$

scales open, high and low on the same day; the adjusted close is taken directly from `adj_close` instead of being recomputed as `close × f`, so a spot check on any single day is exactly equal rather than equal within 1e-15. Figure 2 shows the factor over thirty years: 0.589 on 1996-01-02 to 0.992 on 2025-12-31, rising in steps of 0.2–0.8% (median 0.44%) at each quarterly dividend — 121 up-jumps and no down-jump; a downward step would mean the vendor had rewritten history. Because f is one constant per day, ratios of prices — returns, moving-average gaps, volatility — are free of dividend jumps over the whole sample, which is why the feature set uses ratios only and never a price level.

![Figure 2. The adjustment factor f = adj_close / close, 1996–2025. Top: full sample, 0.589 → 0.992. Bottom: 2023–2025, one step per ex-dividend. 121 steps up, 0 down. Source: `sp500-final/slides/figures/en/F3_adj_factor.png`.](figures/fig2_adj_factor.png)

**Aggregate.** A week is an ISO calendar week, dated by its last trading day. Open is the first day's adjusted open, high and low the week's extremes, close the last day's adjusted close, volume the sum, and `n_trading_days` the number of days actually traded. A holiday week is one row with a lower count, not a gap: of 1,566 weeks, 1,292 have five days, 270 four and 3 three, and one has a single day — 2001-W37, the week of 11 September 2001, dated 2001-09-10. A calendar-Friday resample (`resample('W-FRI')`) is not equivalent: 54 of its 1,566 labels fall on a Friday the exchange was closed — the week of 11 September 2001 would be dated 2001-09-14, and the four-day week 2020-W53 (ending 2020-12-31) would be dated 2021-01-01 — so the date column, and any year derived from it, would disagree with the trading calendar.

**Align.** Each macro series is reindexed to the exchange calendar, forward-filled for at most five trading days, and then shifted one trading day: row *t* carries the last value published before *t*. The order is the point — fill first, lag second; in the reverse order a same-day release would enter the same day's row and create a look-ahead no later test could see. The one-day lag itself is required because the VIX is computed from quotes at 16:15 ET and the Federal Reserve publishes H.15 at about the same time, 15 minutes after the equity close. All 58 gaps per rate series are within the five-day cap; the VIX has none.

After the three steps the weekly panel has 1,566 rows × 12 columns (1996-01-05 to 2025-12-31) and the daily panel 7,550 × 12 (1996-01-02 to 2025-12-31). The weekly panel has no missing value; the daily panel has three, all on its first row, where the lag has no previous day.

### 2.3 Quality checks

`src/data_quality.py` re-reads the panels and the raw files, reports the checks below and changes nothing (Table 3).

**Table 3. Data-quality checks on the cleaned panels.**

| Check | Result |
|---|---|
| Weekly panel | 1,566 × 12; 52–53 weeks in each of the 30 years, no gap year; last week (2025-12-31) incomplete, 3 trading days |
| Daily panel | 7,550 × 12; the only blanks are `vix`, `dgs10`, `dtb3` on 1996-01-02 |
| OHLC identity | no violation in either panel: low ≤ min(open, close), high ≥ max(open, close) |
| Missing values | 0 in the weekly panel, 0.000% per column |
| Zero-volume days / runs of ≥3 equal closes | 0 / 0 |
| Adjustment-factor steps | 121 up (4.0 a year), 0 down |
| Extreme returns | 1 week beyond ±15%: 2008-10-10, −19.8%; no day beyond ±20%; the ten largest days fall in 2008, 2020 and 2025 and are kept as recorded |
| SPY vs ^GSPC daily returns | 0.9853 full sample; 0.9986 from 2010 on |
| Macro gaps | 58 per rate series, all filled; 0 left missing |
| Anomaly list | 122 rows: 121 dividend steps and one extreme week; values unchanged |

The full-sample correlation with ^GSPC is 0.9853, below the 0.99 the protocol asked for, and the shortfall lies in the source rather than the alignment. A lag scan places the maximum at lag 0 (0.985) against −0.08 at ±1 day. SPY traded in sixteenths of a dollar until decimalisation in 2001 — about 9 bp on a $62 share — and the index close is itself rounded, so the two return series differ by a median of 18.7 bp a day in 1996–2000; from 2010 the median difference falls to 2.7 bp. The index is a check only, so no model is affected.

Suspect points are flagged, never fixed: they go to `data/processed/anomalies.csv` with a suggested action, and the panels keep the source values. All 122 flags were reviewed — 121 ex-dividend steps and the week of 2008-10-10, a genuine market move — so the report can quote any number and recompute it from raw.

### 2.4 Reproducibility

**Environment.** Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`; `.python-version` fixes Python 3.12. A single `uv sync` rebuilds the environment, and pip is not used. CI runs `uv sync --frozen`, the test suite and a pipeline self-check (`uv run main.py --check`). At the time of writing 152 tests pass and 2 are skipped by design (deep-learning tests need the optional torch extra; one reconciliation test awaits a module of another work package).

**Rebuild.** `uv run python -m src.reproduce` runs download → clean → quality report → constituent snapshot → CSV export and writes `docs/reproduce_log.md`. With `--full-rebuild` it deletes the 12 generated files first and rebuilds them from the sources. The recorded run took 4.25 s; all 22 comparison checks matched (Table 4) — row counts, dates, volume sums and missing counts exactly, first and last close to 5e-4. The tolerance is needed because Yahoo recomputes the adjustment factor on every request: between downloads `adj_close` moves by about 1e-4 while open, high, low and volume are identical. The manifest SHA-256 is therefore a fingerprint of a snapshot in time, not a promise across machines; the cross-machine check is rows + dates + close, and any quotation of the data carries the retrieval date.

**Table 4. Full rebuild from a clean tree: 22 of 22 checks match.**

| Quantity | Before | After |
|---|---|---|
| Weekly rows × columns | 1,566 × 12 | 1,566 × 12 |
| Weekly span | 1996-01-05 – 2025-12-31 | same |
| Weekly volume sum | 690,091,047,500 | same |
| Weekly missing values | 0 | 0 |
| Daily rows × columns | 7,550 × 12 | 7,550 × 12 |
| Daily missing values | 3 | 3 |
| Raw files (rows) | 7,550 × 3; 7,505 × 2; 503 | same |
| Checks matched | — | 22 / 22 |

**Documentation.** Field meanings have one entry point, `docs/variable_descriptions.md`: a quick-reference table, one variable table per file, and the naming conventions (`_raw`, `_adj`, `f`, `n_`). A test reads the column-name constants from the code and fails if any name is absent from the document, so a renamed column cannot leave the dictionary behind.

**Data are not in git.** `data/` is ignored; a fresh clone rebuilds both panels in about four seconds from `uv sync` plus two commands. The one documented exception is the B3 hand-off snapshot named in the README.

### 2.5 Constituent snapshot

On 2026-11-23 the current list of S&P 500 constituents was copied from Wikipedia into `data/raw/wiki/constituents.csv`: 503 rows × 8 columns (symbol, security, GICS sector, GICS sub-industry, headquarters, date added, CIK, year founded), recorded in the manifest like any other raw file. It is not a model input. The list supports one statement in the background: 37.6% of today's 503 members joined the index since 2015 and the median member joined in 2008, so a backtest rebuilt from today's list would hold today's survivors. The model trades SPY, whose history does not depend on membership, so the bias is documented rather than corrected. The list spans 11 GICS sectors, the largest being Industrials with 83 members.

The page carries no history of additions and deletions, and reconstructing one would require a monthly crawl of archived snapshots — beyond the scope of a one-week project. The turnover chart was dropped and this snapshot put in its place (decision log, ADR-003).

## References

[1] I. Welch and A. Goyal, "A comprehensive look at the empirical performance of equity premium prediction," *The Review of Financial Studies*, vol. 21, no. 4, pp. 1455–1508, 2008, doi: 10.1093/rfs/hhm014.

[2] R. Sullivan, A. Timmermann, and H. White, "Data-snooping, technical trading rule performance, and the bootstrap," *The Journal of Finance*, vol. 54, no. 5, pp. 1647–1691, 1999, doi: 10.1111/0022-1082.00163.
