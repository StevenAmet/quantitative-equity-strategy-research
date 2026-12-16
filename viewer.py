"""Optional read-only viewer for saved study results."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Quantitative Equity Research',layout='wide')
st.title('Quantitative Equity Strategy Research')
st.caption('Steven Amet · Long-only simulated strategies · saved research results')
choices=[x for x in ['outputs','demo_outputs'] if (ROOT/x/'metadata.json').exists()]
if not choices:st.info('Run python research.py --source yahoo (or --source demo for invented data) first.');st.stop()
folder=st.selectbox('Results',['Historical / supplied data' if x=='outputs' else 'Synthetic demonstration' for x in choices]);out=ROOT/('outputs' if folder.startswith('Historical') else 'demo_outputs')
meta=json.loads((out/'metadata.json').read_text());st.caption(meta['source']+' · '+meta['test_start']+' to '+meta['test_end'])
if meta['source'].startswith('SYNTHETIC'):st.warning('Invented prices — not actual historical results.')
p=pd.read_csv(out/'performance.csv').set_index('Strategy'); eq=pd.read_csv(out/'equity_curves.csv',parse_dates=['Date']).set_index('Date');dd=pd.read_csv(out/'drawdowns.csv',parse_dates=['Date']).set_index('Date');names=st.multiselect('Compare strategies',p.index.tolist(),default=['SPY buy & hold','Low-volatility 10','AAPL 50/200 trend']);
if names:
    fmt={k:st.column_config.NumberColumn(format='percent',help=v) for k,v in {'Total return':'Overall change in investment value.','Annualised return':'Equivalent annual compound return.','Annualised volatility':'Daily fluctuations scaled to one year.','Maximum drawdown':'Largest fall from an earlier peak.'}.items()}
    st.dataframe(p.loc[names],column_config=fmt)
    st.subheader('Growth of $100 invested');st.line_chart(eq[names]/meta['initial_usd']*100)
    st.subheader('Fall from previous peak (%)');st.line_chart(dd[names]*100)
st.subheader('Machine learning scores');st.dataframe(pd.read_csv(out/'ml_scores.csv'),hide_index=True)
st.caption('Accuracy measures all correct predictions. Precision measures correct predicted up days. Recall measures how many actual up days were found. F1 combines precision and recall.')
st.subheader('Trading cost sensitivity');st.image(str(out/'05_cost_sensitivity.png'))
