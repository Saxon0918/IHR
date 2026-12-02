"""Fixed-weight holdout and whole-graph bootstrap contracts, no research runs."""
import copy

import numpy as np
import pytest

import ihr.stage4_s1_contrasts as contrasts


def fixture():
    rng=np.random.default_rng(1803)
    J=rng.normal(size=(9,3));A=rng.normal(size=(9,9));S=A@A.T+np.eye(9)
    return J,S


def test_ten_frozen_sets_match_protocol_and_nested_sets_include_old_moments():
    assert len(contrasts.MOMENT_SETS)==10
    assert contrasts.MOMENT_SETS['ABS3']==[0,4,2]
    assert contrasts.MOMENT_SETS['EXT3-C10']==[0,4,7]
    assert contrasts.MOMENT_SETS['EXT5-C10']==[0,4,5,2,7]
    assert contrasts.MOMENT_SETS['NEST-AC']==[0,1,2,4,7]


def test_saved_calibration_fit_has_full_unit_weights_hash_and_exact_constraints():
    J,S=fixture();ix=contrasts.MOMENT_SETS['EXT5-C10']
    saved=contrasts.fit_frozen_contrast(J,S,ix,[7,70,5,1000,1,1,5,5,5],
        calibration_R=500,calibration_hash='independent-calibration',moment_set='EXT5-C10')
    w=np.array(saved['weights'])
    assert saved['status']=='ok' and len(w)==9
    assert all(w[i]==0 for i in set(range(9))-set(ix))
    assert w@J[:,:2]==pytest.approx([0,0],abs=1e-11)
    assert w@J[:,2]==pytest.approx(1,abs=1e-11)
    assert saved['var_cal']==pytest.approx(w@S@w)
    repeated=contrasts.fit_frozen_contrast(J,S,ix,[7,70,5,1000,1,1,5,5,5],
        calibration_R=500,calibration_hash='independent-calibration',moment_set='EXT5-C10')
    assert repeated['weight_hash']==saved['weight_hash']
    changed=contrasts.fit_frozen_contrast(J,S,ix,calibration_hash='different-calibration')
    assert changed['weight_hash']!=saved['weight_hash']


def test_justidentified_weights_are_not_improved_by_changing_covariance():
    J,S=fixture();a=contrasts.fit_frozen_contrast(J,S,[0,1,2]);b=contrasts.fit_frozen_contrast(J,np.eye(9),[0,1,2])
    assert a['weights']==pytest.approx(b['weights'],abs=1e-11)
    assert a['weights'][:3]==pytest.approx(np.linalg.inv(J[:3])[2],abs=1e-11)
    failed=contrasts.fit_frozen_contrast(J,np.zeros((9,9)),[0,1,2])
    assert failed['weights'] is None and failed['status']=='covariance_not_positive_definite'


def test_independent_evaluation_preserves_weights_and_n_minus_one_variance_vs_mse(monkeypatch):
    J,S=fixture();saved=contrasts.fit_frozen_contrast(J,S,[0,1,2]);original=copy.deepcopy(saved)
    rng=np.random.default_rng(814);X=rng.normal(size=(12,9));g=np.arange(9)/10
    N3=np.array([0,1,2,3]*3)
    monkeypatch.setattr(contrasts,'fit_frozen_contrast',lambda *args,**kwargs:pytest.fail('Evaluation may not train'))
    result=contrasts.evaluate_frozen_contrasts({'RE3':saved},X,g,1.,n=30,N3=N3,
        bootstrap_draws=0,evaluation_hash='independent-eval')
    row=result['methods']['RE3'];e=(X-g)@np.array(saved['weights'])
    assert saved==original
    assert row['var_eval']==pytest.approx(np.var(e,ddof=1))
    assert row['mse']==pytest.approx(np.mean(e*e))
    assert row['bias']==pytest.approx(e.mean())
    assert row['mse_bias_variance_identity_error']<1e-12
    residual=e-(3*N3/30-1)
    assert row['residual_variance']==pytest.approx(np.var(residual,ddof=1))
    assert row['empirical_count_residual_identity_error']<1e-12
    assert not row['validated_information_is_unbiased']


def test_paired_bootstrap_matches_literal_graph_resampling_and_bonferroni_quantiles():
    rng=np.random.default_rng(187);X=rng.normal(size=(8,3));g=np.zeros(3)
    weights={'RE3':[1.,.2,0.], 'NEW':[.5,.1,.3]}
    result=contrasts.evaluate_frozen_contrasts(weights,X,g,1.,bootstrap_draws=200,
        rng=np.random.default_rng(73),return_bootstrap_indices=True,
        comparisons=[{'left':'NEW','right':'RE3','confidence':.975,'primary':True}])
    index=np.array(result['bootstrap']['indices']);left=X@weights['NEW'];right=X@weights['RE3']
    va=np.var(left[index],axis=1,ddof=1);vb=np.var(right[index],axis=1,ddof=1)
    pair=result['comparisons'][0]
    expected=np.quantile(va/vb,[.0125,.9875])
    assert [pair['variance_ratio_interval']['low'],pair['variance_ratio_interval']['high']]==pytest.approx(expected,abs=1e-12)
    expected=np.quantile(va-vb,[.0125,.9875])
    assert [pair['variance_difference_interval']['low'],pair['variance_difference_interval']['high']]==pytest.approx(expected,abs=1e-12)
    assert [pair['difference_ci_low'],pair['difference_ci_high']]==pytest.approx(expected,abs=1e-12)
    assert result['bootstrap']['all_contrasts_share_resamples']
    assert not result['bootstrap']['weights_refitted']
    assert not result['bootstrap']['full_training_uncertainty_included']


def test_rank_failed_and_zero_reference_are_explicit_not_dropped_or_filled():
    X=np.arange(18).reshape(6,3).astype(float)
    result=contrasts.evaluate_frozen_contrasts({'RE3':[0.,0.,0.],'NEW':[1.,0.,0.],
        'FAILED':{'status':'covariance_not_positive_definite','weights':None}},X,np.zeros(3),0.,
        bootstrap_draws=20,rng=np.random.default_rng(4),comparisons=[('NEW','RE3'),('FAILED','RE3')])
    assert result['methods']['RE3']['var_eval']==0
    assert result['methods']['RE3']['validated_information_is_infinite']
    assert result['comparisons'][0]['variance_ratio'] is None
    assert result['comparisons'][0]['variance_ratio_interval']['undefined']==20
    assert result['comparisons'][1]['status']=='undefined_contrast_variance'
    assert result['methods']['FAILED']['evaluation_graphs']==6


def test_efficiency_above_one_is_reported_without_clipping_and_single_graph_undefined():
    X=np.array([[0.],[.01],[0.],[.01]])
    result=contrasts.evaluate_frozen_contrasts({'fixed':[1.]},X,[0.],1.,n=30,bootstrap_draws=0)
    assert result['methods']['fixed']['efficiency']>1
    assert result['methods']['fixed']['excess_variance_by_subtraction']<0
    assert not result['methods']['fixed']['efficiency_is_clipped']
    one=contrasts.evaluate_frozen_contrasts({'fixed':[1.]},X[:1],[0.],1.,bootstrap_draws=5,rng=np.random.default_rng(1))
    assert one['methods']['fixed']['var_eval'] is None
    assert one['methods']['fixed']['variance_bootstrap_interval']['defined']==0


def test_calibration_dimensions_and_evaluation_rng_counts_are_checked():
    J,S=fixture()
    with pytest.raises(ValueError):contrasts.fit_frozen_contrast(J,S,[0,0,2])
    with pytest.raises(ValueError):contrasts.fit_frozen_contrast(J,S,[0,1,2],calibration_moments=np.zeros((3,9)),calibration_R=4)
    with pytest.raises(TypeError):contrasts.evaluate_frozen_contrasts({'fixed':[1.]},np.zeros((3,1)),[0.],0.,bootstrap_draws=5)
    with pytest.raises(ValueError):contrasts.evaluate_frozen_contrasts({'fixed':[1.]},np.zeros((3,1)),[0.],0.,n=30,N3=[.5,0,0],bootstrap_draws=0)


def test_neighborhood_evaluation_uses_fixed_anchor_for_bias_and_mse():
    X=np.array([[2.],[3.],[4.]])
    result=contrasts.evaluate_frozen_contrasts({'fixed':[.5]},X,[1.],2.,anchor_b=.25,
        n=20,N3=[1,2,3],bootstrap_draws=0)
    row=result['methods']['fixed'];outputs=.25+.5*(X[:,0]-1.)
    assert row['linear_outputs']==pytest.approx(outputs)
    assert row['contrast_errors']==pytest.approx(outputs-2.)
    assert row['bias']==pytest.approx(np.mean(outputs-2.))
    assert row['mse']==pytest.approx(np.mean((outputs-2.)**2))
    assert row['residual_errors']==pytest.approx(outputs-3*np.array([1,2,3])/20)
    assert row['var_eval']==pytest.approx(np.var(outputs,ddof=1))


def test_fit_metadata_is_kept_and_calibration_sensitivity_is_not_evaluated():
    fits={'RE3':{'weights':[1.],'status':'ok','batch':2,'covariance_method':'RAW',
        'calibration_R':200,'moment_set':'RE3','var_cal':2.},
        'sensitivity':{'weights':[1.],'status':'ok','calibration_only_sensitivity':True}}
    out=contrasts.evaluate_frozen_contrasts(fits,np.arange(5.)[:,None],[0.],1.,n=30,bootstrap_draws=0,
        comparisons=[('sensitivity','RE3')])
    row=out['methods']['RE3']
    assert row['batch']==2 and row['covariance_method']=='RAW'
    assert row['calibration_R']==200 and row['moment_set']=='RE3'
    assert row['excess_variance']==row['excess_variance_by_subtraction']
    assert row['variance_ci_low'] is None
    assert out['methods']['sensitivity']['status']=='excluded_calibration_only_sensitivity'
    assert out['comparisons'][0]['status']=='undefined_contrast_variance'
