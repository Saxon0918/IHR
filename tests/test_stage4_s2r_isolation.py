import numpy as np
import pytest
from ihr.stage4_s2r_solver import solve_s2r_fixed_weight,validate_s2r_config
from ihr.stage4_s2_population import SCALES,MOMENT_SETS


def callback(n,x,name,Q=64,jacobian=True):
    p=len(MOMENT_SETS[name]);j=np.vstack((np.eye(3),np.zeros((p-3,3))))
    scales=SCALES[list(MOMENT_SETS[name])]
    return {"values":scales*(j@x),"jacobian":scales[:,None]*j}


@pytest.mark.parametrize("key",["truth","scenario","true_b","N3","latent_U"])
def test_truth_public_config_rejected(key):
    with pytest.raises(ValueError):validate_s2r_config({key:1})


def test_truth_argument_and_observed_metadata_rejected():
    with pytest.raises(TypeError):solve_s2r_fixed_weight(100,np.zeros(3),"RE3",true_b=1.)
    with pytest.raises(ValueError):solve_s2r_fixed_weight(100,{"values":[1.,1.,1.],"truth":1.},"RE3")
    with pytest.raises(ValueError):solve_s2r_fixed_weight(100,np.zeros(3),"RE3",starts=[{"theta":[0.,1.,.5],"scenario":"main"}])


@pytest.mark.parametrize("key,value",[("kkt_tolerance",1e-5),("parameter_scales",[1.,2.,1.]),("tie_tolerance",1e-9),("quadrature_audit_order",256)])
def test_canonical_rules_cannot_be_relaxed(key,value):
    with pytest.raises(ValueError):validate_s2r_config({key:value})


def test_identical_observed_input_has_identical_numerical_output():
    observed=np.array([.4,.6,.2])*SCALES[:3]
    # Latent objects stay outside the estimator call: changing those labels
    # cannot enter initialization, stopping, budget or candidate selection.
    outputs=[]
    for latent_metadata in ({"H":[1],"true_b":0},{"H":[],"true_b":4}):
        outputs.append(solve_s2r_fixed_weight(100,observed,"RE3",start_grid=[],population_callback=callback))
    assert np.array_equal(outputs[0]["theta"],outputs[1]["theta"])
    assert outputs[0]["objective"]==outputs[1]["objective"]
    assert outputs[0]["chosen_source"]==outputs[1]["chosen_source"]
    assert outputs[0]["resources"]["population_calls"]==outputs[1]["resources"]["population_calls"]


@pytest.mark.parametrize("method",["common","ext3"])
def test_actual_graph_complete_fit_ignores_poisoned_latent_attributes(method):
    from ihr.data import Graph
    from ihr.stage4_s2r_estimators import fit_common_s2r,fit_ext3_s2r
    edges=[(i,(i+1)%20) for i in range(20)]+[(0,2),(1,3),(4,6)]
    first,second=Graph(20,edges),Graph(20,edges)
    class Poison:
        def __array__(self,*args,**kwargs):raise AssertionError("latent array accessed")
        def __iter__(self):raise AssertionError("latent object iterated")
        def __repr__(self):raise AssertionError("latent metadata serialized")
    object.__setattr__(first,"H",Poison());object.__setattr__(first,"U",Poison())
    object.__setattr__(first,"N3",Poison());object.__setattr__(first,"true_parameters",Poison())
    object.__setattr__(second,"H",[]);object.__setattr__(second,"U",[1000.])
    object.__setattr__(second,"N3",123456);object.__setattr__(second,"true_parameters",{"b":4.})
    cfg={"max_population_calls":80,"time_limit":30.,"max_nfev":10,"max_starts":2,
         "profile_v_grid":[0.,1.,6.25],"profile_b_grid":[0.,1.,4.]}
    fn=fit_common_s2r if method=="common" else fit_ext3_s2r
    left=fn(first,cfg,start_grid=[]);right=fn(second,cfg,start_grid=[])
    assert left["information_regime"]==right["information_regime"]=="graph_only"
    assert left["truth_accessed"] is False
    assert left["graph_hash"]==right["graph_hash"]
    assert np.array_equal(left["observed_all9"],right["observed_all9"])
    assert left["status"]==right["status"]
    assert np.array_equal(left["theta"],right["theta"])
    assert left["objective"]==right["objective"]
    assert left["total_population_calls"]==right["total_population_calls"]
    assert len(left["candidates"])==len(right["candidates"])
    for a,b in zip(left["candidates"],right["candidates"]):
        for key in ("theta","values","jacobian","gradient_full"):
            assert np.array_equal(a[key],b[key])
        assert a["objective"]==b["objective"] and a["source"]==b["source"] and a["Q"]==b["Q"]
