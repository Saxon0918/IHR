"""Graph-only Stage4 summaries have no parameter/truth input channel."""
import inspect
import numpy as np
import pytest

from ihr.data import Graph, Hypergraph
from ihr.stage4_bounded_moments import observed_absence_moment
from ihr.stage4_weighted_triangles import observed_weighted_triangles
from ihr.stage4_parallel_null import parallel_conditional_test, triangle_count


@pytest.mark.parametrize("forbidden",["truth","latent_truth","true_rho","true_tau","true_b","true_u","oracle_parameters"])
def test_graph_statistics_reject_truth_fields(forbidden):
    g=Graph(4,[(0,1),(1,2),(0,2)])
    for f in (observed_absence_moment,observed_weighted_triangles):
        with pytest.raises(TypeError):f(g,1,**{forbidden:1})
    with pytest.raises(TypeError):
        parallel_conditional_test(g,triangle_count,1,3,np.random.default_rng(1),**{forbidden:1})


def test_observed_values_do_not_depend_on_unobserved_decomposition():
    from ihr.data import project
    latent1=Hypergraph(4,[(0,1,2)])
    latent2=Hypergraph(4,[(0,1),(0,2),(1,2)])
    g1,_=project(latent1);g2,_=project(latent2)
    assert g1==g2
    for f in (observed_absence_moment,observed_weighted_triangles):
        assert f(g1,1)==f(g2,1)
        assert "truth" not in inspect.signature(f).parameters
        with pytest.raises(TypeError):f(latent1,1)
