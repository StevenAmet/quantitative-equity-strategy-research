# How to use me — Quantitative Equity Strategy Research

Choose the historical results, then click an amber example or select a strategy and benchmark. Hover over the question mark beside a metric or input (tap on touchscreens); hover over a table heading for its definition.

## Which benchmark?
Use SPY for a broad-market comparison, Apple or Tesla buy-and-hold for a same-stock trading comparison, and Equal-weight 30 to isolate the low-volatility selection rule within the same stock universe. The dashboard also shows SPY as a second reference. All use the saved test period and assumed costs.

The starting investment is a worked dollar example. If the original $100,000 simulation became $200,000, a $10,000 example becomes $20,000. The percentage return is unchanged; costs scale proportionally in the example, and the backtest is not rerun.

## Financial results
Annualised return is the equivalent yearly compound growth rate; volatility measures fluctuations; maximum drawdown is the largest decline from a previous high. Sharpe compares average daily return with daily volatility at a zero assumed cash rate. The cost tab shows what changes when assumed charges rise from 0 to 10 or 25 basis points per trade.

## Machine learning
Accuracy = all correct predictions / all scored predictions. Precision = correct predicted up days / predicted up days. Recall = correctly predicted up days / actual up days. F1 is the harmonic mean of precision and recall (2 × precision × recall / (precision + recall)). For example, precision 60% and recall 80% produces F1 = 0.686.

Always predicting up is a real comparison calculated from the same labelled sample. It has recall of 100% when positive days exist, but never correctly identifies non-up days. Compare all metrics and the trading results; high accuracy or F1 alone is not proof of a profitable signal.

## Limits
Historical simulations are not future forecasts. A fixed surviving stock list creates selection bias, fees are assumed, cash earns zero, and actual execution and taxes are not modelled. Synthetic results are explicitly labelled and must not be interpreted as historical prices.
