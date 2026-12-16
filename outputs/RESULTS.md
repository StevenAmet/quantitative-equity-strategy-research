# Quantitative equity research — results

**Data: Yahoo Finance — adjusted daily open/close, reported volume. Evaluation: 2020-01-02 to 2025-12-31. Starting capital $100,000 per strategy.**

## 1. How to read the results
A backtest asks what would have happened if we had followed a trading rule in the past. Each approach starts with the same money and trades at the next market open after its signal. It pays 0.10% of each buy or sell amount, representing an assumed combined fee and slippage cost. Cash earns 0%. No borrowed money or short selling. The last open is a valuation, not a forced sale.

| Strategy | Total return | Annual return | Volatility | Largest fall | Sharpe | Costs | Final value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AAPL 50/200 trend | 101.32% | 12.38% | 27.86% | -33.55% | 0.56 | $1,623 | $201,319 |
| TSLA 50/200 trend | 554.81% | 36.81% | 60.40% | -65.56% | 0.82 | $6,733 | $654,807 |
| Low-volatility 10 | 89.30% | 11.23% | 15.36% | -22.95% | 0.77 | $4,224 | $189,302 |
| Equal-weight 30 | 161.28% | 17.37% | 18.77% | -31.75% | 0.95 | $684 | $261,284 |
| AAPL Decision tree | 335.35% | 27.80% | 28.77% | -24.02% | 1.00 | $73,240 | $435,346 |
| AAPL Logistic regression | 226.82% | 21.84% | 29.98% | -33.47% | 0.81 | $33,716 | $326,822 |
| SPY buy & hold | 131.53% | 15.03% | 19.81% | -32.05% | 0.81 | $100 | $231,534 |
| AAPL buy & hold | 281.65% | 25.03% | 32.39% | -33.33% | 0.85 | $100 | $381,645 |
| TSLA buy & hold | 1510.05% | 58.96% | 70.58% | -74.97% | 1.01 | $100 | $1,610,051 |

![Growth of investment](01_equity_curves.png)

Total return measures the overall change in investment value. Annual return converts that change to an equivalent yearly compound growth rate. Volatility measures how much daily returns fluctuate, scaled to a year. A drawdown of -20% means a fall from $100 to $80 relative to a previous peak. The Sharpe ratio compares average daily return with daily volatility, annualised using 252 trading days and a zero assumed cash rate. It does not measure maximum loss.

![Drawdowns](02_drawdowns.png)

![Annual returns](03_strategy_returns.png)

## 2. Trading rules and benchmarks

**AAPL 50/200 trend**: annual return 12.38% versus 25.03% for AAPL buy & hold (-12.65 percentage points); maximum drawdown -33.55%. Total assumed trading costs $1,623. A return comparison alone is not enough: assess downside, time out of the market and turnover.

**TSLA 50/200 trend**: annual return 36.81% versus 58.96% for TSLA buy & hold (-22.15 percentage points); maximum drawdown -65.56%. Total assumed trading costs $6,733. A return comparison alone is not enough: assess downside, time out of the market and turnover.

**Low-volatility 10**: annual return 11.23% versus 17.37% for Equal-weight 30 (-6.14 percentage points); maximum drawdown -22.95%. Total assumed trading costs $4,224. A return comparison alone is not enough: assess downside, time out of the market and turnover.

**AAPL Logistic regression**: annual return 21.84% versus 25.03% for AAPL buy & hold (-3.19 percentage points); maximum drawdown -33.47%. Total assumed trading costs $33,716. A return comparison alone is not enough: assess downside, time out of the market and turnover.

**AAPL Decision tree**: annual return 27.80% versus 25.03% for AAPL buy & hold (+2.78 percentage points); maximum drawdown -24.02%. Total assumed trading costs $73,240. A return comparison alone is not enough: assess downside, time out of the market and turnover.

The broad-market SPY comparison is useful, but the equal-weight version of the same 30 stocks is the more direct factor benchmark. The chosen stocks are surviving, familiar companies, not historical index membership; this creates selection/survivorship bias. The low-volatility rule selects the ten stocks with the lowest standard deviation of daily close returns over the prior 63 sessions, then buys equal dollar weights at the next open after month end. Between rebalances the share holdings are unchanged.

## 3. Machine learning results
Logistic regression and a shallow decision tree estimate whether AAPL’s next tradable open-to-open return will be positive. Both use only information known at the previous close. Models retrain at the start of each evaluation year using only outcomes whose ending open was strictly before that year. Threshold = 0.5; settings are fixed rather than selected using test results.

| Model | Observations | Accuracy | Precision | Recall | F1 | Always-up accuracy | Always-up F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decision tree | 1506 | 54.65% | 55.21% | 85.89% | 0.672 | 54.12% | 0.702 |
| Logistic regression | 1506 | 53.59% | 54.23% | 91.29% | 0.680 | 54.12% | 0.702 |

![Machine learning comparison](04_ml_scores.png)

Accuracy is the share of all predictions that are correct. Precision answers: of the predicted up days, how many actually went up? Recall answers: of the actual up days, how many were predicted? F1 combines precision and recall. A model must be compared to an always-up prediction; an accuracy above 50% is not sufficient. A small classification edge need not translate to returns once trade costs and the sizes of gains and losses matter.

## 4. Trading cost sensitivity
![Cost sensitivity](05_cost_sensitivity.png)

A basis point is 0.01 percentage points. At 10 bps a $10,000 purchase costs $10; selling the same amount costs another $10. Cost tests use 0, 10 and 25 bps per side. These are assumptions, not broker quotes. Frequent trading can turn a seemingly attractive signal into a weaker strategy.

## 5. What can and cannot be concluded
The study uses daily adjusted prices when Yahoo is selected, not actual executable bid/ask quotes. The fixed stock list is selected with hindsight. There is no point-in-time index membership, delisted-stock dataset, tax, liquidity, individual execution modelling or financing. Corporate actions depend on vendor adjustments; cash earns zero, and actual risk-free rates vary. The period is fixed before running; the models have no hyperparameter search. No results guarantee future performance. Machine learning predicts direction, not magnitude. A historical association is not proof of a persistent trading edge.

See the CSV files for all results, yearly model training cutoffs and monthly stock selections.
