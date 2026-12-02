import math
import numpy as np
import pytest

from ihr.random_effects_generator import (generate_random_effects_instance,
                                         calibrate_population_intercept)
from ihr.revision_experiments import generate_revision_instance
from ihr.pooled_moments import expected_background_degree


def test_iid_population_calibration_precedes_effects_and_is_reproducible():
    spec={"generator":"GEN-IID","n":30,"a_n":5.,"tau":1.2,"b":1.}
    first=generate_random_effects_instance(spec,911)
    repeat=generate_random_effects_instance(spec,911)
    second=generate_random_effects_instance(spec,912)
    assert first==repeat
    assert first[4]["alpha"]==second[4]["alpha"]
    assert first[4]["conditional_expected_dyad_degree"]!=second[4]["conditional_expected_dyad_degree"]
    assert expected_background_degree(30,first[4]["alpha"],1.2,128)==pytest.approx(5.,abs=1e-9)
    assert not first[4]["node_effects_centered"]
    null=generate_random_effects_instance({**spec,"b":0.},911)
    assert {e for e in first[1].edges if len(e)==2}==set(null[1].edges)


def test_cal_is_exact_historical_generator_and_odds_is_distinct():
    spec={"generator":"GEN-CAL","n":20,"a_n":5.,"tau":1.5,"b":1.}
    cal=generate_random_effects_instance(spec,71)
    old=generate_revision_instance({"n":20,"kappa2":5.,"sigma_u":1.5,"kappa3":1.},71)
    assert cal[:4]==old[:4]
    assert cal[4]["conditional_expected_dyad_degree"]==pytest.approx(5.,abs=1e-10)
    odds=generate_random_effects_instance({"generator":"GEN-ODDS","n":20,"a_infty":5.,"tau":1.5,"b":1.},71)
    assert odds[4]["alpha"]==pytest.approx(math.log(5/19)-1.5**2)
    assert 0<odds[4]["a_n"]<5.


@pytest.mark.parametrize("a",[0.,3.])
def test_iid_exact_background_boundaries(a):
    graph,truth,rho,pi,meta=generate_random_effects_instance({"n":4,"a_n":a,"tau":1.5,"b":0.},99)
    assert set(rho.values())=={a/3}
    assert len(graph.edges)==(0 if a==0 else 6)
    assert meta["background_endpoint"] in {"zero","one"}
    assert calibrate_population_intercept(4,a,1.5)==(-math.inf if a==0 else math.inf)


def test_generator_rejects_illegal_models_and_strength():
    with pytest.raises(ValueError): generate_random_effects_instance({"n":4,"b":4.},1)
    with pytest.raises(ValueError): generate_random_effects_instance({"n":4,"generator":"OTHER"},1)
    with pytest.raises(ValueError): generate_random_effects_instance({"n":4,"a_n":5.},1)
