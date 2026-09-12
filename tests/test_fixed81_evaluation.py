import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from intraday_volatility.evaluation import add_losses,align_predictions,dm_test,model_confidence_set


def test_small_qlike_is_stable_and_nonfinite_is_not_dropped():
    f=pl.DataFrame({'target_log_rv':[0.,1e-8,-1e-8],'prediction_log_rv':[0.,0.,0.]})
    loss=add_losses(f)['qlike'].to_numpy()
    assert loss[0]==0 and (loss[1:]>0).all()
    np.testing.assert_allclose(loss[1:],5e-17,rtol=1e-7)
    with pytest.raises((ValueError,FloatingPointError)):
        add_losses(pl.DataFrame({'target_log_rv':[1000.],'prediction_log_rv':[0.]}))


def test_exact_label_conflicts_duplicate_keys_and_missing_rows_rejected():
    a=add_losses(pl.DataFrame({'key':[1,2,3],'target_log_rv':[1.,2.,3.],'prediction_log_rv':[1.,2.,3.]}))
    align_predictions({'a':a,'b':a},keys=['key'])
    with pytest.raises(ValueError,match='labels disagree'):
        align_predictions({'a':a,'b':a.with_columns((pl.col('target_log_rv')+1e-13).alias('target_log_rv'))},keys=['key'])
    with pytest.raises(ValueError,match='duplicate'):
        align_predictions({'a':a,'b':pl.concat([a,a])},keys=['key'])
    with pytest.raises(ValueError,match='keys differ'):
        align_predictions({'a':a,'b':a.head(2)},keys=['key'])


def test_dm_matches_statsmodels_and_is_scale_invariant():
    rng=np.random.default_rng(4); x=rng.normal(.1,1,150)
    result=dm_test(x,5)
    fit=sm.OLS(x,np.ones((len(x),1))).fit(cov_type='HAC',cov_kwds={'maxlags':5,'use_correction':False})
    np.testing.assert_allclose(result['dm_stat'],fit.tvalues[0],rtol=1e-12)
    np.testing.assert_allclose(result['pvalue'],fit.pvalues[0],rtol=1e-12)
    np.testing.assert_allclose(dm_test(x*1e-12,5)['dm_stat'],result['dm_stat'],rtol=1e-12)
    assert dm_test(np.zeros(50))['pvalue']==1


def test_mcs_exact_ties_and_reproducibility():
    rng=np.random.default_rng(7)
    x=rng.normal(size=100)**2
    assert model_confidence_set(np.column_stack([x,x]),['a','b'])['included']==['a','b']
    values=np.column_stack([x,x,rng.normal(size=100)**2+3])
    a=model_confidence_set(values,['a','b','c'],reps=200,seed=4)
    b=model_confidence_set(values,['a','b','c'],reps=200,seed=4)
    assert a==b and a['pvalues']['a']==a['pvalues']['b']
