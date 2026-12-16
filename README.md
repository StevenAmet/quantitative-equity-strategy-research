# Quantitative Equity Strategy Research

**Author: Steven Amet**

Independent Python research investigating whether simple trading rules, low-volatility investing and basic machine learning can deliver better results than buying and holding. The objective is to understand **why a strategy performs as it does**, including the cost of trading, market exposure and the risk of using information that would not have been available at the time.

## Start here

- [Research notebook](Quantitative_Equity_Research.ipynb) — executed by GitHub Actions when the results are generated.
- [Demonstration report and charts](demo_outputs/RESULTS.md) — **invented prices, not historical stock performance.** Published after the demonstration succeeds.
- [Historical research report](outputs/RESULTS.md) — available only after a successful Yahoo Finance run and publication.
- [Research workflow status](../../actions) — check the validation and historical-data jobs.

The main study uses a fixed 2015–2025 price history, with 2015–2019 for initial model training and 2020–2025 for evaluation. Daily signals are formed at the market close and executed at the next available open. Every strategy starts with $100,000, no borrowing or short selling, and pays an assumed 10 basis points (0.10%) on each purchase or sale. Cash earns 0%. All returns are in USD. These are research assumptions, not actual trading costs or investment recommendations.

## Four parts of the research

| Research module | What we test | What we learn |
|---|---|---|
| Backtesting and simulated trading | Apple and Tesla 50-day/200-day moving-average crossovers | How a trend strategy enters/exits, manages capital and compares with simply owning the stock |
| Factor investing | Rebalance monthly to the ten least volatile of 30 selected US stocks | Whether holding less volatile stocks changes returns and drawdowns |
| Machine learning | Logistic regression and a shallow decision tree on Apple | Whether previous price movements, volume and technical indicators help predict the next tradable return direction |
| Performance analysis | Comparison against SPY, individual buy-and-hold and equal-weight benchmarks | Annual return, maximum drawdown, Sharpe ratio, turnover and costs |

## 1. Strategy backtesting

A moving average is the average closing price over a specified number of trading sessions. When the 50-day average is greater than the 200-day average, the trend strategy holds the stock; otherwise it holds cash. It trades only when the rule changes, apart from initial portfolio formation. A long-only strategy does not profit from falling prices through short positions. It can miss rallies after leaving the market.

### Why trade at the next open?

Suppose a signal is calculated using Monday's closing price. The model cannot buy at Monday's open or assume execution at Monday's already-observed close. It trades at Tuesday's open. This prevents a common kind of **look-ahead bias**: using information before it would have been known.

## 2. Low-volatility factor investing

A factor is a measurable characteristic used to compare securities. We calculate daily close-to-close returns and their standard deviation over the previous 63 sessions (approximately three months). At each month-end close, the ten stocks with the lowest historical volatility receive equal 10% target weights at the next market open. Shares are held unchanged between rebalances; the weights can drift.

The direct benchmark is a monthly rebalanced equal-weight portfolio of the same 30 stocks. SPY, an S&P 500 ETF, is the broad market comparison. The universe is deliberately fixed and chosen from familiar surviving companies; it is **not historical S&P 500 membership** and may overstate or distort factor performance due to survivorship and selection bias. It cannot establish that the low-volatility anomaly exists in the full historical market.

## 3. Machine learning

The models predict whether Apple's return from the next open to the following open will be positive. This target aligns with the trading rule rather than predicting a return that has already happened. A prediction at Monday close targets Tuesday open to Wednesday open.

| Feature | Meaning |
|---|---|
| One-day return | Most recent percentage price change |
| Five-day return | Recent short-term direction |
| RSI (14) | Relative strength index, using simple 14-session average gains and losses; high values indicate stronger recent gains, not a guaranteed reversal |
| Volume ratio | Today's trading volume divided by its 20-session average |
| Volatility (20) | How widely recent daily returns fluctuate |
| Trend (20/60) | 20-session average price divided by 60-session average price, minus one |

Logistic regression estimates the probability of an up move; a shallow decision tree learns simple conditional rules. The model parameters and 0.5 signal threshold are specified before evaluation. Models are retrained each January using an expanding training period, excluding any training label whose ending open is on or after the new evaluation year. The logistic regression scaler is fitted only to its training data. No random train/test split or test-period parameter optimisation is used. At the close, a probability of at least 0.5 triggers a long position at the next open; otherwise it triggers cash. In the first evaluation session the ML strategies hold cash until a test prediction can be traded. Predictions without a known ending open are excluded from classification scores. We compare to always predicting up, not just a 50% accuracy target.

## 4. Understand the numbers — plain English

| Metric | What it means |
|---|---|
| Total return | If $100,000 becomes $120,000, total return is 20%. |
| Annualised return (CAGR) | The equivalent yearly compound growth rate over the full evaluation period. |
| Volatility | How much daily returns vary; annualised using 252 trading sessions. |
| Maximum drawdown | The largest percentage fall from a previous investment peak, including the initial capital. A fall from $100 to $80 is a 20% drawdown. |
| Sharpe ratio | Average daily return above the assumed 0% cash rate divided by daily return volatility, multiplied by the square root of 252. Higher is better under this specific measure, but it does not guarantee safety. |
| Turnover | How much is bought and sold relative to the portfolio value. Here annual turnover sums both purchases and sales and divides by elapsed years. |
| Slippage | Difference between a reference price and the price actually achieved. This project uses an assumed combined fee/slippage cost, not observed executions. |
| Accuracy | Share of predictions that correctly identify up or non-up days. |
| Precision | Of days predicted to go up, the percentage that actually go up. |
| Recall | Of actual up days, the percentage correctly predicted. |
| F1 score | Harmonic mean of precision and recall. Compare with the always-up baseline. |

The performance charts compare growth of $100, falls from peaks, annualised returns, classification scores and returns under 0, 10 and 25 bps trading costs. The report explains each strategy relative to its relevant benchmark. Negative or disappointing results remain in the report; no strategy is selected because it happened to perform well.

## Run the actual historical study

```bash
pip install -r requirements.txt
python -m pytest -q
python research.py --source yahoo
jupyter lab
```

Open `Quantitative_Equity_Research.ipynb`. It displays historical results if `outputs/` exists, otherwise the clearly labelled demonstration. Run the notebook again after the historical study. Yahoo Finance data is obtained through `yfinance` without a paid API key. It is not a guaranteed free market-data service; check usage terms and access. Raw data is not redistributed. The code fails explicitly when a ticker or a date/ticker record is missing or invalid; it does not silently substitute synthetic data. Missing entire sessions across all tickers are not detected against an exchange calendar. Prices are vendor-adjusted open/close prices; total-return effects and corporate actions depend on vendor adjustments. The fixed historical universe and adjusted vendor series are not point-in-time research data.

To reproduce the **synthetic test only**:

```bash
python research.py --source demo
```

It writes to `demo_outputs/`, never replacing the historical results. Synthetic dates are weekdays, not exchange trading sessions. Supply your own validated adjusted price data with `python research.py --source csv --csv prices.csv` (columns Date, Ticker, Open, Close, Volume; every ticker required). CSV provenance remains the user's responsibility.

### Interactive performance dashboard

```bash
pip install -r requirements-viewer.txt
streamlit run viewer.py
```

The dashboard uses the same dark institutional style as the City Explorer, with teal guide and amber worked examples. Choose a strategy and benchmark, compare against SPY as a second reference, change the example starting investment, inspect the actual prediction counts and always-up classification benchmark, and test the saved 0/10/25 bps cost scenarios. Metric question marks and table headings explain the terms; the interpretations use the selected saved results. Read the [dashboard guide](docs/VIEWER_GUIDE.md). No live price download or trading. Deploy `viewer.py` from main using Streamlit Community Cloud (Python 3.12); dependencies are in requirements.txt. Historical and synthetic results stay distinct. The independent viewer validation workflow checks changes without rerunning the historical market-data download; use the historical workflow manually after research dependency changes.

## GitHub Actions

The provided workflow runs unit tests and the synthetic smoke test automatically. A separate historical-data job first publishes the labelled synthetic demonstration and executed notebook, then downloads the fixed period, runs the backtests, executes the notebook and publishes generated `outputs/` and notebook to main after a successful run. If the historical download fails, the workflow reports the failure and does not publish fictional historical results; the labelled demonstration remains available. The historical job can be run manually with **Actions → Validate equity research → Run workflow**. No Streamlit deployment is necessary. A public repository with Actions enabled and permission for the workflow to write contents is needed.

## Limitations

Fixed survivor universe, no historical index constituent or delisting data, daily rather than intraday quotes, adjusted vendor prices, no actual liquidity or execution simulation, no taxes, dividends represented through price adjustments rather than explicit cash distributions, no interest on cash, no leverage. Costs are stylised. ML predicts direction not magnitude. Results are dependent on the selected period, stocks and assumptions; even a successful historical result is not proof of a persistent edge. This is independent educational research, not a trading recommendation.
