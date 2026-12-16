import numpy as np
import pandas as pd
import pytest
from research import *


def test_data_validation():
    x=demo_data();assert x.Ticker.nunique()==31
    with pytest.raises(ValueError):clean(pd.concat([x,x.iloc[:1]]))
    with pytest.raises(ValueError):clean(x.iloc[1:])


def test_next_open_and_cost():
    ix=pd.date_range('2020-01-01',periods=5); op=pd.DataFrame({'X':[100.,200.,220.,242.,250.]},index=ix)
    w=pd.DataFrame({'X':[1.,np.nan,0.,np.nan,np.nan]},index=ix)
    r=backtest(op,w,'2020-01-02',0,100)
    assert np.isclose(r.Equity.iloc[0],100) # cannot capture jump before the execution
    assert np.isclose(r.Equity.iloc[1],110)
    assert np.isclose(r.Equity.iloc[-1],121)
    c=backtest(op,w,'2020-01-02',10,100)
    assert c['Trading cost'].sum()>0 and c.Equity.iloc[-1]<121
    assert np.all(c.Cash>=-1e-8)


def test_buy_and_hold_no_rebalance():
    ix=pd.date_range('2020-01-01',periods=4);op=pd.DataFrame({'X':[100,100,110,121],'Y':[100,100,100,100]},index=ix)
    w=pd.DataFrame([[.5,.5],[np.nan,np.nan],[np.nan,np.nan],[np.nan,np.nan]],index=ix,columns=op.columns)
    r=backtest(op,w,'2020-01-02',0,100)
    assert np.isclose(r.Equity.iloc[-1],110.5)
    assert r['Traded notional'].iloc[1:].eq(0).all()


def test_features_and_walk_forward():
    x=demo_data();a=x[x.Ticker=='AAPL'].set_index('Date');f=feature_frame(a.Close,a.Volume,a.Open)
    assert np.isnan(f.label.iloc[-1]) and np.isnan(f.label.iloc[-2])
    p=walk_forward(f)
    assert (pd.to_datetime(p.last_training_label_date)<pd.to_datetime(p.test_year.astype(str)+'-01-01')).all()
    assert p.probability_up.between(0,1).all()
    # Changing prices after a decision cannot change features at that decision.
    t=a.index[500];b=a.copy();b.loc[b.index>t,'Close']*=2
    np.testing.assert_allclose(f.loc[t,FEATURES].astype(float),feature_frame(b.Close,b.Volume,b.Open).loc[t,FEATURES].astype(float))


def test_factor_weights_and_benchmarks():
    x=demo_data();op=x.pivot(index='Date',columns='Ticker',values='Open');close=x.pivot(index='Date',columns='Ticker',values='Close');v=x.pivot(index='Date',columns='Ticker',values='Volume')
    weights,pred,sel=targets(close,v,op);w=weights['Low-volatility 10'].dropna()
    assert (w.gt(0).sum(axis=1)==10).all();assert np.allclose(w.sum(axis=1),1)
    day=w.index[0];vol=close[STOCKS].pct_change(fill_method=None).rolling(63).std().loc[day].sort_values().head(10).index
    assert set(vol)==set(w.columns[w.loc[day]>0])
    assert weights['SPY buy & hold'].dropna().shape[0]==1
