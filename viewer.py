"""Read-only, educational research dashboard. No runtime market-data requests."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import altair as alt
from viewer_explanations import HELP,help_for,preferred_benchmark,comparison,with_baseline

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Quantitative Equity Strategy Research',layout='wide')
st.markdown('<style>'+(ROOT/'.streamlit'/'report.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)
st.markdown('<div class="research-hero"><div class="research-kicker">QUANTITATIVE RESEARCH / EQUITY STRATEGIES</div><h1>Quantitative Equity Strategy Research</h1><p>Trading rules · Factor investing · Machine learning · Steven Amet</p></div>',unsafe_allow_html=True)
def toggle():st.session_state['guide']=not st.session_state.get('guide',False)
st.button('How to use me',key='open_guide',type='primary',use_container_width=True,on_click=toggle,help='Open the plain-English guide to the dashboard and its financial and machine learning metrics.')
if st.session_state.get('guide',False):
    st.markdown((ROOT/'docs'/'VIEWER_GUIDE.md').read_text(encoding='utf-8'))
    st.button('Return to research',on_click=toggle,type='primary')
    st.stop()
choices=[x for x in ['outputs','demo_outputs'] if (ROOT/x/'metadata.json').exists()]
if not choices:st.info('Run python research.py --source yahoo or generate the labelled demonstration first.');st.stop()
folder=st.selectbox('Results',choices,format_func=lambda x:'Historical / supplied data' if x=='outputs' else 'Synthetic demonstration',help=help_for('Results'))
out=ROOT/folder
meta=json.loads((out/'metadata.json').read_text())
st.caption(meta['source']+' · '+meta['test_start']+' to '+meta['test_end']+' · USD · '+str(meta['cost_bps'])+' bps per trade · cash earns 0%')
if meta['source'].startswith('SYNTHETIC'):st.warning('Invented prices — not actual historical results. All comparisons below are for demonstration only.')
elif not meta['source'].startswith('Yahoo Finance'):st.warning('User-supplied prices; data provenance is not independently verified.')
else:st.caption('Historical simulation, not live trading or a forecast. Fixed surviving stock universe; selection bias and assumed execution costs apply.')
p=pd.read_csv(out/'performance.csv').set_index('Strategy')
eq=pd.read_csv(out/'equity_curves.csv',parse_dates=['Date']).set_index('Date')
dd=pd.read_csv(out/'drawdowns.csv',parse_dates=['Date']).set_index('Date')
scores=pd.read_csv(out/'ml_scores.csv')
costs=pd.read_csv(out/'cost_sensitivity.csv')
baseline=with_baseline(scores)
money=lambda x:f'${x:,.0f}'
pct=lambda x:f'{x:.2%}'
pp=lambda x:f'{x*100:+.2f} pp'
signedmoney=lambda x:('+' if x>=0 else '−')+money(abs(x))
def metric(col,k,v,delta=None,inverse=False):
    col.metric(k,v,delta=delta,delta_color='inverse' if inverse else 'normal',help=help_for(k))
def table(df):
    configs={}
    for k in df.columns:
        if k in ['Total return','Annualised return','Annualised volatility','Maximum drawdown','Accuracy','Precision','Recall','Always-up accuracy']:
            configs[k]=st.column_config.NumberColumn(k,format='percent',help=help_for(k))
        elif k in ['F1','Always-up F1','Sharpe (cash rate 0%)']:
            configs[k]=st.column_config.NumberColumn('F1 score' if k=='F1' else k,format='%.3f',help=help_for(k))
        elif k in ['Final value ($)','Trading costs ($)','Traded notional ($)']:
            configs[k]=st.column_config.NumberColumn(k,format='dollar',help=help_for(k))
        elif k=='Annual turnover':
            configs[k]=st.column_config.NumberColumn(k,format='%.2f x',help=help_for(k))
        else:configs[k]=st.column_config.Column(k,help=help_for(k))
    st.dataframe(df,column_config=configs,hide_index=True,use_container_width=True)
colors=['#4BD8CA','#F3B84E','#78B4EB','#D38BE2','#EF826F','#A5CE7D']
def curve(frame,ylab,fmt):
    data=frame.rename_axis('Date').reset_index().melt(id_vars='Date',var_name='Strategy',value_name='Value')
    chart=alt.Chart(data).mark_line(strokeWidth=2).encode(x=alt.X('Date:T',title=None),y=alt.Y('Value:Q',title=ylab,axis=alt.Axis(format=fmt),scale=alt.Scale(zero=False)),color=alt.Color('Strategy:N',scale=alt.Scale(domain=list(frame.columns),range=colors[:len(frame.columns)]),legend=alt.Legend(orient='bottom')),tooltip=[alt.Tooltip('Date:T',format='%d %b %Y'),alt.Tooltip('Strategy:N'),alt.Tooltip('Value:Q',format=fmt)]).properties(height=320)
    st.altair_chart(chart,use_container_width=True)
st.markdown('### Choose a research example')
with st.container(key='example_buttons'):
    for c,label,s,b in zip(st.columns(3),['Low-volatility investing','Decision tree vs Apple','Trend vs Tesla'],['Low-volatility 10','AAPL Decision tree','TSLA 50/200 trend'],['Equal-weight 30','AAPL buy & hold','TSLA buy & hold']):
        def apply_example(s=s,b=b):
            st.session_state['strategy']=s
            st.session_state['benchmark']=b
        c.button(label,key='example_'+s,on_click=apply_example,type='primary',use_container_width=True,help='Load a worked comparison using the saved research results.')
if 'strategy' not in st.session_state:st.session_state['strategy']='Low-volatility 10'
def reset_benchmark():st.session_state['benchmark']=preferred_benchmark(st.session_state['strategy'],p.index.tolist())
if 'benchmark' not in st.session_state:reset_benchmark()
if st.session_state['benchmark']==st.session_state['strategy']:reset_benchmark()
a,b,c=st.columns([2,2,1.4])
strategy=a.selectbox('Strategy',p.index.tolist(),key='strategy',on_change=reset_benchmark,help=help_for('Strategy'))
bench=b.selectbox('Benchmark',[x for x in p.index if x!=strategy],key='benchmark',help=help_for('Benchmark'))
capital=c.number_input('Starting investment ($)',min_value=100.,max_value=10_000_000.,value=100_000.,step=1000.,help=help_for('Starting investment'))
r=p.loc[strategy];ref=p.loc[bench]
v=comparison(p,strategy,bench,capital,meta['initial_usd'])
st.markdown('### Performance overview')
cols=st.columns(4)
metric(cols[0],'Annualised return',pct(r['Annualised return']),pp(v['return_gap']))
metric(cols[1],'Maximum drawdown',pct(r['Maximum drawdown']),pp(v['drawdown_gap']))
metric(cols[2],'Sharpe (cash rate 0%)',f"{r['Sharpe (cash rate 0%)']:.2f}",f"{v['sharpe_gap']:+.2f}")
metric(cols[3],'Annualised volatility',pct(r['Annualised volatility']),pp(v['vol_gap']),inverse=True)
st.caption('Changes below the metrics compare with the selected benchmark. Percentage-point differences are labelled pp; a less negative drawdown means a smaller historical fall.')
tabs=st.tabs(['Overview & benchmark','Machine learning','Trading costs','Full results'])
with tabs[0]:
    st.markdown('### What do these results mean?')
    gap=v['return_gap'];fall=v['drawdown_gap'];vgap=v['vol_gap']
    st.write(f"{strategy} earned {pct(r['Annualised return'])} a year on average (compound growth), compared with {pct(ref['Annualised return'])} for {bench}. That is {abs(gap)*100:.2f} percentage points {'higher' if gap>0 else 'lower' if gap<0 else 'different'}.")
    st.write(f"The largest historical fall was {abs(r['Maximum drawdown']):.2%}, compared with {abs(ref['Maximum drawdown']):.2%} for the benchmark. The strategy experienced a {'smaller' if fall>0 else 'larger' if fall<0 else 'similar'} fall and {'lower' if vgap<0 else 'higher' if vgap>0 else 'similar'} volatility. This does not establish that it will behave the same way in future markets.")
    st.markdown('### Worked example — same starting amount')
    m1,m2,m3=st.columns(3)
    metric(m1,'Final value ($)',money(v['strategy_value']))
    m1.caption(strategy)
    metric(m2,'Final value ($)',money(v['benchmark_value']))
    m2.caption(bench)
    metric(m3,'Final value difference',signedmoney(v['strategy_value']-v['benchmark_value']))
    st.write(f"If both started with {money(capital)}, the selected strategy would have finished with {money(abs(v['strategy_value']-v['benchmark_value']))} {'more' if v['strategy_value']>v['benchmark_value'] else 'less' if v['strategy_value']<v['benchmark_value'] else 'difference'} than its benchmark over this test period. This is proportional scaling of saved results, not a fresh simulation.")
    st.markdown('### Growth of investment',help=help_for('Growth of investment'))
    curve(eq[[strategy,bench]]/meta['initial_usd']*capital,'Investment value ($)', '$,.0f')
    st.markdown('### Fall from previous peak',help=help_for('Drawdown chart'))
    curve(dd[[strategy,bench]],'Drawdown',' .0%'.strip())
    st.markdown('### A second reference: the broad US market')
    broad=p.loc['SPY buy & hold']
    st.write(f"Over the same period, SPY returned {pct(broad['Annualised return'])} a year, with a largest fall of {abs(broad['Maximum drawdown']):.2%}. A {money(capital)} starting investment would have ended at {money(broad['Final value ($)']*capital/meta['initial_usd'])}. Use this alongside the same-stock or same-universe benchmark; differences in investment exposure matter.")
    st.markdown('### Side-by-side figures')
    table(p.loc[list(dict.fromkeys([strategy,bench,'SPY buy & hold']))].reset_index())
with tabs[1]:
    st.markdown('### Can the models predict an up day?')
    st.write('The models predict whether Apple will rise from the next market open to the following open. Predictions use only information known at the earlier close. They are compared with a deliberately simple rule: always predict up.')
    model=st.selectbox('Model',scores.Model.tolist(),help=help_for('Model'))
    s=scores[scores.Model==model].iloc[0];base=baseline[baseline.Model==model].iloc[0]
    c1,c2,c3,c4=st.columns(4)
    for col,k in zip([c1,c2,c3,c4],['Accuracy','Precision','Recall','F1']):
        val=f'{s[k]:.3f}' if k=='F1' else pct(s[k])
        diff=f"{s[k]-base[k]:+.3f}" if k=='F1' else pp(s[k]-base[k])
        metric(col,k,val,diff)
    st.caption('Changes compare with always predicting up on exactly the same scored observations. F1 is a score from 0 to 1, not a percentage return.')
    comp=pd.DataFrame([{'Model':model,**{k:s[k] for k in ['Observations','Accuracy','Precision','Recall','F1','TP','FP','TN','FN']}},{'Model':'Always predict up',**{k:base[k] for k in ['Observations','Accuracy','Precision','Recall','F1','TP','FP','TN','FN']}}])
    table(comp)
    st.markdown('### Explain the actual predictions')
    tp,fp,tn,fn=[int(s[k]) for k in ['TP','FP','TN','FN']]
    n=int(s.Observations)
    st.write(f"**Accuracy:** {tp+tn:,} of {n:,} predictions were correct ({pct(s.Accuracy)}). Always predicting up was correct {int(base.TP):,} times ({pct(base.Accuracy)}).")
    st.write(f"**Precision:** the model predicted up {tp+fp:,} times. Of these, {tp:,} actually rose ({pct(s.Precision)}).")
    st.write(f"**Recall:** there were {tp+fn:,} actual positive returns. The model found {tp:,} of them ({pct(s.Recall)}).")
    st.write(f"**F1 score:** {s.F1:.3f}, compared with {base.F1:.3f} for always predicting up. This balances precision and recall but does not measure investment profits. Always-up can score well because it catches every positive day, while never identifying non-up days.")
    st.markdown('### Prediction outcomes (confusion matrix)')
    table(pd.DataFrame([{'Actual outcome':'Up','Predicted up':tp,'Predicted non-up':fn},{'Actual outcome':'Non-up','Predicted up':fp,'Predicted non-up':tn}]))
    st.caption('Non-up includes unchanged or falling returns. TP/FP/TN/FN definitions are in the guide and table tooltips.')
    st.markdown('### Does better prediction mean more money?')
    trade=p.loc['AAPL '+model];buy=p.loc['AAPL buy & hold']
    st.write(f"The {model.lower()} trading strategy returned {pct(trade['Annualised return'])} annually after assumed trading costs, versus {pct(buy['Annualised return'])} for holding Apple. Accuracy alone does not determine returns: the size and timing of moves, time in cash and trading costs also matter.")
    table(scores)
with tabs[2]:
    st.markdown('### What if trading were more expensive?')
    st.caption('10 bps = 0.10% on each purchase or sale. A $10,000 trade costs $10; selling the same amount costs another $10.')
    cv=costs[costs.Strategy.isin([strategy,bench])].copy()
    table(cv[['Strategy','Cost (bps per side)','Annualised return','Trading costs ($)','Final value ($)']])
    chart=alt.Chart(cv).mark_line(point=True,strokeWidth=2).encode(x=alt.X('Cost (bps per side):Q',title='Cost on each buy or sell (bps)'),y=alt.Y('Annualised return:Q',axis=alt.Axis(format='.1%'),scale=alt.Scale(zero=False)),color=alt.Color('Strategy:N',scale=alt.Scale(domain=[strategy,bench],range=colors[:2])),tooltip=['Strategy','Cost (bps per side)',alt.Tooltip('Annualised return:Q',format='.2%')]).properties(height=300)
    st.altair_chart(chart,use_container_width=True)
    z=cv[cv.Strategy==strategy].set_index('Cost (bps per side)')
    if {0,10,25}<=set(z.index):
        st.write(f"At zero assumed costs, {strategy} returned {pct(z.loc[0,'Annualised return'])} annually. At 10 bps it returned {pct(z.loc[10,'Annualised return'])}, and at 25 bps it returned {pct(z.loc[25,'Annualised return'])}. The final-value difference between 0 and 25 bps is {money(z.loc[0,'Final value ($)']-z.loc[25,'Final value ($)'])} on the original {money(meta['initial_usd'])} backtest. It includes the effect of lost compounding, not just fees.")
    st.caption('These costs are illustrative, not broker quotes. The historical study does not model liquidity or actual execution slippage.')
with tabs[3]:
    st.markdown('### All nine strategies')
    table(p.reset_index())
    st.download_button('Download performance results (CSV)',p.to_csv().encode('utf-8'),'performance.csv','text/csv',use_container_width=True)
    with st.expander('Definitions & research limitations'):
        for k,meaning in HELP.items():st.markdown('**'+k+'** — '+meaning)
        st.write('Signals at close; execution next open. Fixed survivor universe, adjusted prices, no borrowing or shorting, no taxes, zero cash interest. No empirical guarantee or investment recommendation.')
    st.markdown('[Full research report and notebook on GitHub](https://github.com/StevenAmet/quantitative-equity-strategy-research)')
