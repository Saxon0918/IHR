import time
import numpy as np
import pytest
from ihr.stage4_s2r_solver import S2rBudget,BudgetExhausted
from ihr.stage4_s2_population import MOMENT_SETS,SCALES


def linear(n,x,name,Q=64,jacobian=True):
    p=len(MOMENT_SETS[name]);j=np.zeros((p,3));j[:3]=np.eye(3)
    return {"values":j@x,"jacobian":j}


@pytest.mark.parametrize("calls,seconds,alloc",[(300,30,[165,45,75,15]),(120,12,[66,18,30,6]),(180,15,[99,27,45,9])])
def test_default_and_short_allocations(calls,seconds,alloc):
    b=S2rBudget(100,{"max_population_calls":calls,"time_limit":seconds},population_callback=linear)
    assert list(b.allocations.values())==alloc
    assert b.phase_limits["search"][0]==alloc[0]
    b.enter("audit");b.enter("polish")
    assert b.remaining_calls()==calls-alloc[-1]
    b.enter("final")
    assert b.remaining_calls()==calls


def test_fun_jac_exact_cache_and_distinct_orders():
    b=S2rBudget(100,population_callback=linear);x=np.array([.1,.2,.3])
    first=b.evaluate(x,"RE3",64);second=b.evaluate(x,"RE3",64)
    second["values"][0]=100
    assert first["values"][0]!=100
    assert b.population_calls==1 and b.cache_hits==1
    x[0]=np.nextafter(x[0],1)
    b.evaluate(x,"RE3",64);b.enter("audit");b.evaluate(x,"RE3",128)
    assert b.population_calls==3 and len(b.evaluation_events)==3


def test_failed_and_overrun_call_is_recorded():
    def slow(*args,**kwargs):time.sleep(.02);raise TimeoutError("slow fixture")
    b=S2rBudget(100,{"time_limit":.01},population_callback=slow)
    with pytest.raises(TimeoutError):b.evaluate([0.,0.,0.],"RE3")
    r=b.resources()
    assert r["population_calls"]==1 and r["interrupted_or_failed_population_calls"]==1
    assert r["wall_cap_exceeded_measured"] and r["wall_overage_seconds"]>0
    assert r["attempted_evaluations"][0]["reason"]=="slow fixture"


def test_tiny_search_cannot_consume_final_reserve():
    b=S2rBudget(100,{"max_population_calls":2},population_callback=linear)
    b.evaluate([0.,0.,0.],"RE3")
    with pytest.raises(BudgetExhausted):b.evaluate([.1,0.,0.],"RE3")
    b.enter("final");b.evaluate([.1,0.,0.],"RE3",128)
    assert b.resources()["population_calls"]==2
