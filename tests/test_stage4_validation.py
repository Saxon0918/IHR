import numpy as np
import pytest

from ihr.stage4_validation import exact_discrete_reference, _finite_tables


def test_independent_reference_empty_complete_and_state_budget():
    for n in (3,4):
        empty=exact_discrete_reference(n,-np.inf,[0.],[1.],0.)
        assert empty["mass"]==pytest.approx(1)
        assert empty["absence"]==pytest.approx(np.ones(n))
        assert empty["total"]==pytest.approx(np.zeros(n-2))
        full=exact_discrete_reference(n,np.inf,[0.],[1.],0.)
        assert full["absence"][0]==1
        assert full["absence"][1:]==pytest.approx(np.zeros(n-1))
        assert full["total"][0]==pytest.approx((n-1)*(n-2)/2)
    with pytest.raises(ValueError,match="state budget"):
        exact_discrete_reference(5,-2,[-.6,.6],[.5,.5],.09,max_states=100)
    with pytest.raises(ValueError,match="array budget"):
        _finite_tables(5,100)


def test_independent_reference_local_and_marked_averages():
    ans=exact_discrete_reference(4,-2.1,[-.6,.9],[.7,.3],.12)
    assert ans["mass"]==pytest.approx(1,abs=1e-12)
    K=3
    assert ans["total"]==pytest.approx(K*ans["local_event"])
    assert ans["true"]==pytest.approx(K*ans["local_true"])
    assert np.all(ans["true"]<=ans["total"]+1e-14)
