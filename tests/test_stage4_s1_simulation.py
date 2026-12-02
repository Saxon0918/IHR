import numpy as np
import pytest
from ihr.data import Graph,Hypergraph
from ihr.random_effects_generator import generate_random_effects_instance
from ihr.stage4_s1_simulation import simulate_iid,population_alpha,observed_statistics


@pytest.mark.parametrize("n,tau,b",[(8,0.,0.),(9,.5,1.),(12,1.5,1.)])
def test_same_seed_matches_original_gen_iid_distribution(n,tau,b):
    spec={"generator":"GEN-IID","n":n,"tau":tau,"b":b,"a_n":5}
    old,truth,_,_,meta=generate_random_effects_instance(spec,1221)
    new,new_truth,new_meta=simulate_iid(n,population_alpha(n,tau),tau,b,1221)
    assert new==old and new_truth==truth
    assert new_meta["alpha"]==meta["alpha"]
    assert new_meta["u"]==meta["u"]


def test_fixed_count_and_observed_truth_isolation():
    g,h,m=simulate_iid(8,-2.,.5,0.,41,fixed_triple_count=5)
    assert sum(len(e)==3 for e in h.edges)==5 and m["N3"]==5
    h1=Hypergraph(4,[(0,1,2)]);h2=Hypergraph(4,[(0,1),(0,2),(1,2)])
    from ihr.data import project
    np.testing.assert_array_equal(observed_statistics(project(h1)[0]),observed_statistics(project(h2)[0]))
    for forbidden in ("true_b","true_N3","true_rho","U","truth"):
        with pytest.raises(TypeError):observed_statistics(g,**{forbidden:1})
