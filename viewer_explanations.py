"""Shared plain-English definitions and comparison calculations."""
import pandas as pd
import numpy as np

HELP={
'Results':'Choose historical Yahoo Finance results or the explicitly labelled invented-data demonstration. These are saved research runs, not live trades.',
'Strategy':'A rule for holding shares or cash, or a buy-and-hold comparison. All strategies begin with the same capital.',
'Benchmark':'A reference investment used for comparison. SPY measures the broad US market; a same-stock buy-and-hold strategy isolates the effect of trading that stock; Equal-weight 30 uses the same fixed stock universe as the low-volatility strategy.',
'Starting investment':'The same hypothetical USD starting amount for both strategies. This scales the published $100,000 backtest proportionally; it does not rerun trades or change percentage returns.',
'Total return':'Overall percentage gain or loss over the full period. If $100 grows to $120, the total return is 20%. Includes modelled trading costs.',
'Annualised return':'Equivalent annual compound growth rate (CAGR). A 10% annualised return over two years turns $100 into $121, not $120.',
'Annualised volatility':'How widely daily returns fluctuate, scaled to one year using 252 trading sessions. Higher volatility means greater price variation, not necessarily a loss.',
'Maximum drawdown':'Largest percentage decline from an earlier portfolio peak, including initial capital. A fall from $100 to $80 is a -20% drawdown. A less negative value means a smaller historical fall.',
'Sharpe (cash rate 0%)':'Average daily return above the assumed zero cash rate divided by daily return volatility, multiplied by the square root of 252. A higher value indicates more return per unit of volatility under these assumptions. It is not a guaranteed return.',
'Trading costs ($)':'Sum of assumed transaction charges over the test, in USD, on both purchases and sales. At 10 basis points (0.10%), a $10,000 purchase costs $10. These are modelled fee and slippage costs, not actual broker bills.',
'Traded notional ($)':'Total dollar amount bought and sold over the study; can be much larger than the starting balance because money is reinvested.',
'Annual turnover':'Sum of each trade amount divided by the portfolio value at that trade, divided by elapsed years. 4.65x means annual purchases plus sales equal about 4.65 times portfolio value. This counts both sides.',
'Final value ($)':'The amount the original $100,000 would have grown to at the final valuation in this historical simulation, net of assumed trading costs. No forced liquidation.',
'Annual return difference':'Selected strategy CAGR minus benchmark CAGR, in percentage points. For example, 12% minus 10% = +2 percentage points. Not an annual dollar profit or risk-adjusted alpha.',
'Final value difference':'Selected strategy ending value minus benchmark ending value at the same example starting capital. A negative amount means the benchmark ended with more money.',
'Accuracy':'Correct predictions divided by all scored predictions. If 55 of 100 up/non-up predictions are right, accuracy is 55%. Compare against always predicting up.',
'Precision':'Of the days the model predicted would rise, the fraction that actually rose: TP / (TP + FP). If 60 of 100 predicted up days rise, precision is 60%.',
'Recall':'Of all days that actually rose, the fraction the model correctly predicted: TP / (TP + FN). If 80 of 100 actual up days were found, recall is 80%.',
'F1':'F1 score combines precision and recall: 2 × precision × recall / (precision + recall). Range 0 to 1. Precision 60% and recall 80% gives F1 ≈ 0.686. It does not measure investment profit.',
'Always-up accuracy':'Accuracy of a deliberately simple model that predicts every return will be positive. Equals the actual fraction of positive days in the scored sample.',
'Always-up F1':'F1 of predicting up every time: precision equals the positive-day fraction and recall is 100% if any positive day occurs. A model can have lower F1 yet identify some non-up days.',
'Observations':'Number of predictions with a fully observed subsequent open-to-open return. Unobservable final labels are excluded.',
'TP':'True positive: predicted up and the next tradable return was positive.',
'FP':'False positive: predicted up but the next tradable return was zero or negative.',
'TN':'True negative: predicted non-up and the next tradable return was zero or negative.',
'FN':'False negative: predicted non-up but the next tradable return was positive.',
'Model':'Logistic regression estimates an up probability using features; a shallow decision tree learns simple conditional splits. Both train only on earlier completed outcomes.',
'Cost (bps per side)':'One basis point is 0.01 percentage points. 10 bps = 0.10% of each buy or sell; 25 bps = 0.25%. A round trip pays both sides.',
'Growth of investment':'Value of identical initial amounts using the saved simulated portfolio path. Purchases, sales and assumed charges are included.',
'Drawdown chart':'At each date, percentage below the highest previous value (or initial capital). Zero means at a new or previous peak.',
'Performance overview':'Historical or synthetic research summary, never a forecast. Hover or tap ? to see what the figures mean.'
}
def help_for(k):return HELP.get(k,'Reported result from the saved simulation.')
def preferred_benchmark(name,available):
    target='Equal-weight 30' if name=='Low-volatility 10' else 'AAPL buy & hold' if name.startswith('AAPL ') and name!='AAPL buy & hold' else 'TSLA buy & hold' if name.startswith('TSLA ') and name!='TSLA buy & hold' else 'SPY buy & hold'
    if target==name or target not in available:target=next(n for n in available if n!=name)
    return target
def comparison(p,strategy,benchmark,capital,initial):
    a,b=p.loc[strategy],p.loc[benchmark]
    return {'strategy_value':float(a['Final value ($)'])*capital/initial,'benchmark_value':float(b['Final value ($)'])*capital/initial,
            'return_gap':float(a['Annualised return']-b['Annualised return']),
            'drawdown_gap':float(a['Maximum drawdown']-b['Maximum drawdown']),
            'vol_gap':float(a['Annualised volatility']-b['Annualised volatility']),
            'sharpe_gap':float(a['Sharpe (cash rate 0%)']-b['Sharpe (cash rate 0%)']),
            'cost_gap':float(a['Trading costs ($)']-b['Trading costs ($)'])*capital/initial}
def with_baseline(scores):
    """Use actual observed class counts, not a fictional 50% classifier."""
    rows=[]
    for _,r in scores.iterrows():
        n=int(r.Observations); positives=int(r.TP+r.FN); negatives=int(r.TN+r.FP)
        if positives+negatives!=n or n<=0:raise ValueError('Inconsistent classification counts')
        p=positives/n; recall=1. if positives else 0.
        f=2*p*recall/(p+recall) if p+recall else 0.
        rows.append({'Model':r.Model,'Observations':n,'Accuracy':p,'Precision':p,'Recall':recall,'F1':f,'TN':0,'FP':negatives,'FN':0,'TP':positives})
    return pd.DataFrame(rows)
