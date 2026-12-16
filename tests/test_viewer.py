from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from viewer_explanations import comparison,preferred_benchmark,with_baseline
ROOT=Path(__file__).resolve().parents[1]
def test_baseline_and_scaling():
    scores=pd.read_csv(ROOT/'demo_outputs'/'ml_scores.csv')
    b=with_baseline(scores)
    assert (b.Accuracy.round(10)==scores['Always-up accuracy'].round(10)).all()
    assert (b.F1.round(10)==scores['Always-up F1'].round(10)).all()
    p=pd.read_csv(ROOT/'demo_outputs'/'performance.csv').set_index('Strategy')
    a=comparison(p,'Low-volatility 10','Equal-weight 30',10000,100000)
    assert a['strategy_value']==pytest.approx(p.loc['Low-volatility 10','Final value ($)']/10)
    assert preferred_benchmark('AAPL Decision tree',p.index.tolist())=='AAPL buy & hold'
def test_viewer():
    a=AppTest.from_file(str(ROOT/'viewer.py'),default_timeout=45).run()
    assert not a.exception,[e.message for e in a.exception]
    assert any(m.label=='F1' and m.proto.help for m in a.metric)
    assert any(m.label=='Annualised return' and m.proto.help for m in a.metric)
    a.button(key='example_AAPL Decision tree').click().run()
    assert not a.exception,[e.message for e in a.exception]
    assert a.selectbox(key='strategy').value=='AAPL Decision tree'
    assert a.selectbox(key='benchmark').value=='AAPL buy & hold'
    a.button(key='open_guide').click().run()
    assert not a.exception,[e.message for e in a.exception]
    assert any('How to use me — Quantitative' in m.value for m in a.markdown)
