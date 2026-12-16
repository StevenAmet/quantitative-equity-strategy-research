"""Independent, long-only equity research. Signals at close; execution next open.
No external data is accessed unless --source yahoo is explicitly selected.
"""
from pathlib import Path
import argparse, json, warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parent
STOCKS='AAPL MSFT AMZN GOOGL META TSLA JPM BAC WFC GS V MA JNJ PFE MRK UNH PG KO PEP WMT COST HD MCD XOM CVX CAT IBM CSCO INTC DIS'.split()
SYMBOLS=STOCKS+['SPY']
START='2015-01-01'; END='2026-01-01'; TEST='2020-01-01'
FEATURES=['return_1d','return_5d','rsi_14','volume_ratio','volatility_20','trend_20_60']


def clean(frame):
    """Strict complete-case data validation; don't invent prices or forward-fill."""
    required=['Date','Ticker','Open','Close','Volume']
    if not set(required)<=set(frame.columns):raise ValueError('Missing Date/Ticker/Open/Close/Volume')
    x=frame[required].copy();x['Date']=pd.to_datetime(x.Date,errors='raise').dt.tz_localize(None).dt.normalize();x['Ticker']=x.Ticker.astype(str).str.upper()
    x=x[x.Ticker.isin(SYMBOLS)].copy()
    if x.duplicated(['Date','Ticker']).any():raise ValueError('Duplicate date/ticker; resolve source first')
    for c in ['Open','Close','Volume']:x[c]=pd.to_numeric(x[c],errors='coerce')
    if not np.isfinite(x[['Open','Close','Volume']]).all().all() or (x[['Open','Close']]<=0).any().any() or (x.Volume<0).any():raise ValueError('Missing or invalid market values')
    x=x.sort_values(['Date','Ticker']); counts=x.groupby('Date').Ticker.nunique()
    if counts.empty or not counts.eq(len(SYMBOLS)).all():raise ValueError('Incomplete universe on one or more dates; no silent forward-fill or deletion')
    if set(x.Ticker)!=set(SYMBOLS):raise ValueError('Missing tickers')
    return x.reset_index(drop=True)


def load_yahoo():
    import yfinance as yf
    parts=[]
    for t in SYMBOLS:
        d=yf.download(t,start=START,end=END,auto_adjust=True,progress=False,threads=False,timeout=20)
        if d.empty:raise RuntimeError(f'No Yahoo Finance data for {t}; retry later or supply a validated CSV. No synthetic substitution.')
        if isinstance(d.columns,pd.MultiIndex):d.columns=d.columns.get_level_values(0)
        d=d.reset_index();d['Ticker']=t;parts.append(d[['Date','Ticker','Open','Close','Volume']])
    return clean(pd.concat(parts,ignore_index=True))


def demo_data(seed=42):
    """Entirely invented data for test/teaching only; not stock performance."""
    rng=np.random.default_rng(seed); dates=pd.bdate_range('2015-01-02','2025-12-31'); n=len(dates)
    common=rng.normal(.00025,.009,n); common[(dates.year==2022)]-=.00045
    rows=[]
    for j,t in enumerate(SYMBOLS):
        noise=rng.normal(0,.006+.00045*j,n) if t!='SPY' else rng.normal(0,.001,n)
        overnight=rng.normal(0,.003,n); daily=common*(.8+(.02*j if t!='SPY' else .2))+noise
        close=100*np.exp(np.cumsum(daily)); op=np.r_[100,close[:-1]]*np.exp(overnight)
        vol=rng.lognormal(13+.04*j,.35,n)
        rows.append(pd.DataFrame({'Date':dates,'Ticker':t,'Open':op,'Close':close,'Volume':vol}))
    return clean(pd.concat(rows,ignore_index=True))


def feature_frame(close,volume,op):
    r=close.pct_change(fill_method=None); delta=close.diff(); gains=delta.clip(lower=0).rolling(14).mean(); losses=(-delta.clip(upper=0)).rolling(14).mean()
    rsi=100-100/(1+gains/losses.replace(0,np.nan)); rsi=rsi.mask(losses.eq(0)&gains.gt(0),100).mask(losses.eq(0)&gains.eq(0),50)
    f=pd.DataFrame({'return_1d':r,'return_5d':close.pct_change(5,fill_method=None),'rsi_14':rsi,'volume_ratio':volume/volume.rolling(20).mean().replace(0,np.nan),'volatility_20':r.rolling(20).std(),'trend_20_60':close.rolling(20).mean()/close.rolling(60).mean()-1})
    future=op.shift(-2)/op.shift(-1)-1
    f['label']=future.gt(0).where(future.notna());f['label_end']=pd.Series(op.index,index=op.index).shift(-2)
    return f


def walk_forward(f,test_start=TEST):
    """Annual expanding training; label must be observable strictly before test year starts."""
    rows=[]
    for year in sorted(f.loc[test_start:].index.year.unique()):
        start=max(pd.Timestamp(f'{year}-01-01'),pd.Timestamp(test_start)); end=pd.Timestamp(f'{year+1}-01-01')
        train=f[(f.index<start)&(f.label_end<start)].dropna(subset=FEATURES+['label']); test=f[(f.index>=start)&(f.index<end)].dropna(subset=FEATURES)
        if len(train)<250 or train.label.nunique()<2 or test.empty:raise ValueError(f'Insufficient training or test data in {year}')
        models={'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)), 'Decision tree':DecisionTreeClassifier(max_depth=3,min_samples_leaf=40,random_state=42)}
        for name,model in models.items():
            model.fit(train[FEATURES],train.label.astype(int)); p=model.predict_proba(test[FEATURES])[:,list(model.classes_).index(1)]
            rows.append(pd.DataFrame({'Date':test.index,'Model':name,'probability_up':p,'signal':(p>=.5).astype(int),'actual_up':test.label.to_numpy(),'training_rows':len(train),'last_training_label_date':train.label_end.max(),'test_year':year}))
    return pd.concat(rows,ignore_index=True)


def targets(close,volume,op):
    """Decision targets indexed by the close at which information is known.
    NaN row = no rebalance. Targets are executed at next available open.
    """
    ans={}; idx=close.index; cols=close.columns
    for ticker in ['AAPL','TSLA']:
        s=close[ticker]; signal=(s.rolling(50).mean()>s.rolling(200).mean()).astype(float)
        signal=signal.where(s.rolling(200).count().eq(200))
        w=pd.DataFrame(0.,index=idx,columns=cols);w[ticker]=signal;w.loc[signal.isna(),:]=np.nan
        # Only switch on entry/exit. No daily rebalancing of cash or share counts.
        changed=signal.ne(signal.shift())| (idx==idx[idx.searchsorted(pd.Timestamp(TEST))-1])
        ans[f'{ticker} 50/200 trend']=w.where(changed,axis=0)
    vol=close[STOCKS].pct_change(fill_method=None).rolling(63).std()
    monthly=pd.Series(idx.to_period('M'),index=idx).ne(pd.Series(idx.to_period('M'),index=idx).shift(-1));monthly.iloc[-1]=False
    w=pd.DataFrame(np.nan,index=idx,columns=cols); selections=[]
    for day in idx[monthly]:
        row=vol.loc[day].dropna()
        if len(row)<len(STOCKS):continue
        chosen=row.sort_index().sort_values(kind='stable').head(10).index.tolist();w.loc[day]=0.;w.loc[day,chosen]=.1
        selections.append({'decision_date':day,'stocks':', '.join(chosen),'mean_63d_daily_vol':row.loc[chosen].mean()})
    ans['Low-volatility 10']=w
    equal=pd.DataFrame(np.nan,index=idx,columns=cols);equal.loc[idx[monthly]]=0.;equal.loc[idx[monthly],STOCKS]=1/len(STOCKS);ans['Equal-weight 30']=equal
    ml=walk_forward(feature_frame(close.AAPL,volume.AAPL,op.AAPL))
    for model,g in ml.groupby('Model'):
        sig=g.set_index('Date').signal.reindex(idx); w=pd.DataFrame(0.,index=idx,columns=cols);w.AAPL=sig;w.loc[sig.isna(),:]=np.nan
        ans[f'AAPL {model}']=w.where(sig.ne(sig.shift()),axis=0)
    for t in ['SPY','AAPL','TSLA']:
        w=pd.DataFrame(np.nan,index=idx,columns=cols); day=idx[idx.searchsorted(pd.Timestamp(TEST))-1];w.loc[day]=0.;w.loc[day,t]=1.;ans[f'{t} buy & hold']=w
    return ans,ml,pd.DataFrame(selections)


def backtest(op,decision,test_start=TEST,cost_bps=10.,initial=100_000.):
    """Hold shares between trades. Trade at next open, then value to next open.
    Cost = bps times actual traded notional (buys AND sells). Cash earns zero.
    The final open is valuation only, with no assumed liquidation.
    """
    if cost_bps<0 or cost_bps>=10000:raise ValueError('Invalid cost rate')
    op=op.astype(float); idx=op.index; first=idx.searchsorted(pd.Timestamp(test_start));
    if first==0 or first>=len(idx)-1:raise ValueError('Need a prior close and two evaluation opens')
    schedule=decision.reindex(index=idx,columns=op.columns).shift(1)
    # First available evaluation open: implement last fully specified decision before it.
    prior=decision.reindex(index=idx,columns=op.columns).iloc[:first].dropna(how='any')
    if not prior.empty and schedule.iloc[first].isna().all():schedule.iloc[first]=prior.iloc[-1]
    shares=np.zeros(op.shape[1]);cash=float(initial);records=[];cost_rate=cost_bps/10000
    for k in range(first,len(idx)):
        price=op.iloc[k].to_numpy(); holdings=shares*price; before=cash+holdings.sum(); cost=0.;trade=0.
        w=schedule.iloc[k].to_numpy(dtype=float)
        if k<len(idx)-1 and not np.isnan(w).all():
            if not np.isfinite(w).all() or (w<0).any() or w.sum()>1+1e-10:raise ValueError('Invalid target weights')
            # Solve exact self-financing target notional after costs by bisection.
            lo=0.;hi=before
            for _ in range(45):
                mid=(lo+hi)/2; fee=cost_rate*np.abs(mid*w-holdings).sum()
                if mid+fee>before:hi=mid
                else:lo=mid
            after=(lo+hi)/2; desired=after*w;trade=np.abs(desired-holdings).sum();cost=cost_rate*trade;shares=desired/price;cash=after-desired.sum()
        equity=cash+(shares*price).sum()
        records.append({'Date':idx[k],'Equity':equity,'Cash':cash,'Trading cost':cost,'Traded notional':trade,'Turnover':trade/before if before else 0.})
    r=pd.DataFrame(records).set_index('Date');r['Daily return']=r.Equity.pct_change();r.iloc[0,r.columns.get_loc('Daily return')]=r.Equity.iloc[0]/initial-1
    r['Drawdown']=r.Equity/np.maximum(initial,r.Equity.cummax())-1
    return r


def metrics(r,initial=100_000.):
    years=(r.index[-1]-r.index[0]).days/365.25; daily=r['Daily return']; std=daily.std()
    return {'Total return':r.Equity.iloc[-1]/initial-1,'Annualised return':(r.Equity.iloc[-1]/initial)**(1/years)-1,'Annualised volatility':std*np.sqrt(252),'Maximum drawdown':r.Drawdown.min(),'Sharpe (cash rate 0%)':daily.mean()/std*np.sqrt(252) if std>0 else np.nan,'Trading costs ($)':r['Trading cost'].sum(),'Traded notional ($)':r['Traded notional'].sum(),'Annual turnover':r.Turnover.sum()/years,'Final value ($)':r.Equity.iloc[-1]}


def ml_scores(pred):
    rows=[]
    for name,g in pred.dropna(subset=['actual_up']).groupby('Model'):
        y=g.actual_up.astype(int);p=g.signal.astype(int);tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
        rows.append({'Model':name,'Observations':len(y),'Accuracy':accuracy_score(y,p),'Precision':precision_score(y,p,zero_division=0),'Recall':recall_score(y,p,zero_division=0),'F1':f1_score(y,p,zero_division=0),'Always-up accuracy':y.mean(),'Always-up F1':f1_score(y,np.ones(len(y)),zero_division=0),'TN':tn,'FP':fp,'FN':fn,'TP':tp})
    return pd.DataFrame(rows)


def run(frame,out,source):
    from report import write_report
    frame=clean(frame);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    op=frame.pivot(index='Date',columns='Ticker',values='Open'); close=frame.pivot(index='Date',columns='Ticker',values='Close'); volume=frame.pivot(index='Date',columns='Ticker',values='Volume')
    weights,pred,selections=targets(close,volume,op)
    portfolios={name:backtest(op,w) for name,w in weights.items()}; summary=pd.DataFrame({name:metrics(r) for name,r in portfolios.items()}).T.rename_axis('Strategy')
    sensitivity=pd.DataFrame([{'Strategy':name,'Cost (bps per side)':c,**metrics(backtest(op,w,cost_bps=c))} for name,w in weights.items() for c in [0,10,25]])
    scores=ml_scores(pred);summary.to_csv(out/'performance.csv');sensitivity.to_csv(out/'cost_sensitivity.csv',index=False);scores.to_csv(out/'ml_scores.csv',index=False);pred.to_csv(out/'ml_predictions.csv',index=False);selections.to_csv(out/'low_volatility_selections.csv',index=False)
    pd.concat({k:v.Equity for k,v in portfolios.items()},axis=1).to_csv(out/'equity_curves.csv');pd.concat({k:v.Drawdown for k,v in portfolios.items()},axis=1).to_csv(out/'drawdowns.csv')
    meta={'source':source,'test_start':str(next(iter(portfolios.values())).index[0].date()),'test_end':str(op.index[-1].date()),'ticker_count':len(STOCKS),'cost_bps':10,'initial_usd':100000,'cash_rate':0,'raw_price_rows':len(frame)}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');write_report(out,summary,scores,sensitivity,portfolios,meta)
    print(summary.round(4).to_string()); print('\n',scores.to_string(index=False));return summary,scores


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',choices=['yahoo','demo','csv'],required=True);p.add_argument('--csv');p.add_argument('--out');a=p.parse_args()
    if a.source=='csv' and not a.csv:p.error('--csv is required with --source csv')
    if a.source=='demo':data=demo_data();source='SYNTHETIC DEMO — invented prices, not historical investment results'
    elif a.source=='yahoo':data=load_yahoo();source='Yahoo Finance — adjusted daily open/close, reported volume'
    else:data=pd.read_csv(a.csv);source='USER CSV — provenance and adjustments must be verified by user'
    run(data,a.out or ROOT/('demo_outputs' if a.source=='demo' else 'outputs'),source)
