"""Harness contract tests. Formal Gaussian study audit is not run by pytest."""
import math
import numpy as np
import pytest

import ihr.stage4_s2_validation as validation


def test_scaled_mixed_error_retains_severe_nonfinite_and_unclipped_values():
    row=validation._error([1.,10.],[1.,1.],[1.,2.],atol=1e-3)
    assert not row['passed'] and row['max_absolute_error']==9
    assert row['max_scaled_absolute_error']==4.5
    assert row['max_mixed_error_ratio']==4500
    bad=validation._error([np.inf],[0.],atol=1)
    assert not bad['passed'] and not bad['finite']


def test_technical_math_sections_cannot_masquerade_as_formal_gate_A():
    out=validation.run_validation({'technical_mode':True,'sections':['linear_algebra','constraints']})
    assert out['status']=='technical_passed',out['sections']
    assert not out['required_sections_complete'] and not out['gate_A_mathematical_harness_passed']
    assert out['new_simulated_bank_graphs']==0 and out['new_independent_performance_graphs']==0
    assert all(v['status']=='passed' for v in out['sections'].values())
    incomplete=validation.run_validation({'sections':['constraints']})
    assert incomplete['status']=='incomplete'


def test_failures_are_preserved_in_required_denominator_and_other_audits_continue(monkeypatch):
    calls=[]
    def fail(cfg):raise ArithmeticError('synthetic counterexample')
    def passed(cfg):calls.append(1);return {'status':'passed','records':[],'maxerrors':{}}
    monkeypatch.setitem(validation.SECTION_FUNCTIONS,'linear_algebra',fail)
    monkeypatch.setitem(validation.SECTION_FUNCTIONS,'constraints',passed)
    out=validation.run_validation({'sections':['linear_algebra','constraints']})
    assert out['status']=='failed' and len(calls)==1
    assert 'synthetic counterexample' in out['sections']['linear_algebra']['error']
    assert not out['gate_A_mathematical_harness_passed']


def test_formal_representatives_cover_predeclared_levels_and_primary_points():
    p=validation.REPRESENTATIVE_POINTS
    assert len(p)==12 and {v['n'] for v in p}=={100,300}
    assert {v['a'] for v in p}=={2,5,9}
    assert {v['v'] for v in p}=={0,.25,2.25,6.25}
    assert {v['b'] for v in p}=={0,1,2,4}
    assert all(any(v['n']==n and v['a']==5 and v['v']==2.25 and v['b']==1 for v in p) for n in (100,300))


def test_literal_marked_reference_uses_observed_graph_subsets():
    from ihr.data import Graph
    # A triangle with an isolated fourth node: C1=3/4 exactly. Joining the
    # fourth node to any triangle node disqualifies its external missing mark.
    triangle=Graph(4,{(0,1),(0,2),(1,2)});joined=Graph(4,{(0,1),(0,2),(1,2),(0,3)})
    rows=validation._literal_marked_matrix([triangle,joined],4,[0,1],[0,1])
    assert rows[:,0]==pytest.approx([1,1])
    assert rows[:,2:]==pytest.approx(np.array([[.75,.75],[.75,0.]]))


def test_small_reference_helper_matches_handwritten_independent_fair_dyads():
    ref,am,cm,marked=validation._small_reference(3,0.,[0.],[1.],0.)
    assert am==[0,1,2] and cm==[0]
    assert ref['mean'][:4]==pytest.approx([1.,.5,.125,0.])
    assert marked==pytest.approx([1.,.5,.25,.125])
    assert ref['joint_states']==16  # eight D states times two Z states


def test_known_artificial_roots_are_separate_from_research_population_matrix():
    out=validation.run_validation({'technical_mode':True,'sections':['artificial_roots']})
    assert out['status']=='technical_passed',out['sections']
    assert len(out['sections']['artificial_roots']['records'][0]['roots'])==4


def test_unknown_or_duplicate_sections_are_rejected():
    with pytest.raises(ValueError):validation.run_validation({'sections':['unknown']})
    with pytest.raises(ValueError):validation.run_validation({'sections':['constraints','constraints']})


def _mock_population_numerics(monkeypatch,drift64):
    import ihr.stage4_s2_population as population
    import ihr.random_effects_generator as generator
    B=np.arange(27.).reshape(9,3)/30+np.eye(9,3)
    curvature=np.linspace(.01,.03,9)
    def synthetic(n,theta,name,Q=64,jacobian=True):
        theta=np.asarray(theta,float)
        drift=drift64 if Q==64 else .05 if Q==32 else 0.
        return {'values':B@theta+curvature*(theta@theta)+drift,
            'jacobian':B+2*curvature[:,None]*theta,'status':'ok'}
    monkeypatch.setattr(population,'population_selected_moments',synthetic)
    monkeypatch.setattr(generator,'calibrate_population_intercept',lambda *a,**k:-2.)


def test_population_audit_harness_runs_on_synthetic_math_without_gaussian_research(monkeypatch):
    _mock_population_numerics(monkeypatch,0.)
    out=validation.run_validation({'technical_mode':True,'sections':['population_numerics'],
        'independent_background_reference':False})
    assert out['status']=='technical_passed',out['sections']
    section=out['sections']['population_numerics']
    assert section['representative_levels_complete'] and len(section['records'])==12
    assert set(section['records'][0]['values_by_Q'])=={32,64,128}
    assert set(section['records'][0]['candidate_objectives_by_Q'])=={32,64,128}
    assert not section['independent_background_reference_enabled']
    assert section['records'][0]['independent_background_quad'] is None
    assert section['records'][0]['independent_background_reference_status']=='disabled_for_explicit_technical_synthetic_population'
    assert not out['gate_A_mathematical_harness_passed']


def test_serious_quadrature_mismatch_is_retained_and_cannot_pass(monkeypatch):
    _mock_population_numerics(monkeypatch,.2)
    out=validation.run_validation({'technical_mode':True,'sections':['population_numerics'],
        'independent_background_reference':False})
    assert out['status']=='failed' and not out['gate_A_mathematical_harness_passed']
    assert out['maxerrors']['max_scaled_absolute_error']>=.199999999
    row=out['sections']['population_numerics']['records'][0]
    assert row['Q64_Q128_difference_scaled'][4]==pytest.approx(.2)
    assert not row['checks']['Q64_Q128_scaled_moments']['passed']


def test_independent_gaussian_reference_checks_entire_uniform_row_and_right_heat_derivative():
    n=7;alpha=-1.1;v=0.;b=.4;c=alpha+math.log(n-1);K=math.comb(n-1,2);q=1-b/K
    p=1/(1+math.exp(-alpha));d=p*(1-p);e=d*(1-2*p)
    out=validation._quad_background_reference(n,[c,v,b])
    assert out['converged'] and out['production_GH_nodes_or_derivatives_used'] is False
    assert out['mu']==pytest.approx((n-1)*(1-(1-p)*q**(n-2)),abs=1e-13)
    reference=[(n-1)*q**(n-2)*d,(n-1)*q**(n-2)*e,(n-1)*(n-2)*(1-p)*q**(n-3)/K]
    assert out['jacobian_mu_cvb']==pytest.approx(reference,abs=1e-13)
    assert out['jacobian_mu_cvb'][1]>0 # v=0 has a nonzero right derivative
    assert out['epsabs']==1e-13 and out['epsrel']==1e-13
    assert max(out['quad_error_estimates_mu_and_J'])<1e-10


def test_independent_gaussian_reference_symmetric_and_saturated_small_n_cases():
    # Symmetry makes E sigma(sqrt(2v)Z)=1/2 and its heat derivative zero.
    for v in (0.,.4):
        out=validation._quad_background_reference(3,[math.log(2),v,1.])
        assert out['mu']==pytest.approx(2.,abs=1e-13)
        assert out['jacobian_mu_cvb']==pytest.approx([0.,0.,1.],abs=1e-13)
        assert out['integrals']['pair_probability']==pytest.approx(.5,abs=1e-13)
        assert out['integrals']['pair_v_heat_derivative']==pytest.approx(0.,abs=1e-14)


def test_synthetic_population_cannot_pass_enabled_independent_gaussian_reference(monkeypatch):
    _mock_population_numerics(monkeypatch,0.)
    out=validation.run_validation({'technical_mode':True,'sections':['population_numerics'],
        'population_points':[{'n':7,'a':2.,'v':0.,'b':0.}]})
    assert out['status']=='failed' and not out['gate_A_mathematical_harness_passed']
    row=out['sections']['population_numerics']['records'][0]
    assert row['checks']['Q64_Q128_scaled_moments']['passed']
    assert row['checks']['Q64_analytic_J_vs_FD']['passed']
    assert not row['checks']['Q64_mu_vs_independent_quad']['passed']
    assert not row['checks']['Q64_J_mu_vs_independent_quad']['passed']
    assert row['checks']['independent_quad_converged']['passed']
    assert row['checks']['independent_quad_reported_precision']['passed']
    assert set(row['independent_background_differences_by_Q'])=={32,64,128}


def test_formal_harness_cannot_disable_independent_reference(monkeypatch):
    _mock_population_numerics(monkeypatch,0.)
    out=validation.run_validation({'sections':['population_numerics'],
        'independent_background_reference':False})
    assert out['status']=='failed' and not out['gate_A_mathematical_harness_passed']
    assert 'Only explicitly technical' in out['sections']['population_numerics']['error']
