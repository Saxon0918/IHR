"""Public bank/config isolation; estimator integration is owned by root."""
import numpy as np
import pytest

from ihr.data import Graph, Hypergraph
import ihr.stage4_s2_bank as bank


@pytest.mark.parametrize("key",["truth","true_b","true_N3","true_alpha","true_tau","rho","U","scenario","oracle_parameters"])
def test_target_truth_is_rejected_at_any_public_config_depth(key):
    with pytest.raises(ValueError):bank.validate_public_config({key:1.})
    with pytest.raises(ValueError):bank.validate_public_config({"parameter_bounds":{"lower":[-8,0,0],"upper":[5,6.25,4],key:1.}})
    with pytest.raises(ValueError):bank.validate_public_config({"initializations":[{key:1.}]})


def test_config_whitelist_is_strict_and_copies_defaults_and_public_domain():
    with pytest.raises(ValueError,match="Unknown"):bank.validate_public_config({"known_a_n":5.})
    cfg=bank.validate_public_config();cfg["parameter_bounds"]["lower"][0]=-20.
    assert bank.validate_public_config()["parameter_bounds"]["lower"]==[-8.,0.,0.]
    assert bank.public_bounds(3)[1][2]==1.
    assert bank.public_bounds(100)[1].tolist()==[5.,6.25,4.]
    with pytest.raises(ValueError):bank.validate_public_config({"seed":1,"master_seed":2})
    with pytest.raises(ValueError):bank.validate_public_config({"moment_scales":[1.]*9})
    with pytest.raises(ValueError):bank.validate_public_config({"parameter_bounds":{"lower":[-8,-1,0],"upper":[5,6.25,4]}})


def test_same_observed_graph_has_same_seed_independent_of_unseen_decomposition():
    graph=Graph(5,{(0,1),(0,2),(1,2)})
    latent_one=Hypergraph(5,{(0,1,2)});latent_two=Hypergraph(5,{(0,1),(0,2),(1,2)})
    assert latent_one!=latent_two
    public=bank.public_simulation_parameters(5,2.,.25,.5)
    h=bank.graph_only_hash(graph)
    first=bank.calibration_seed(public,79,0,graph_hash=h)
    second=bank.calibration_seed(public,79,0,graph_hash=bank.graph_only_hash(Graph(5,reversed(sorted(graph.edges)))))
    assert first==second
    assert first!=bank.calibration_seed(public,79,0)
    assert first!=bank.calibration_seed(public,79,1,graph_hash=h)
    with pytest.raises(TypeError):bank.graph_only_hash(latent_one)


def test_pilot_lookup_cannot_accept_scenario_or_truth_kwargs_and_does_not_simulate(monkeypatch):
    monkeypatch.setattr(bank,"build_calibration_node",lambda *a,**k:pytest.fail("Lookup must not implicitly sample"))
    frozen=bank.FrozenBank()
    with pytest.raises(TypeError):bank.lookup_pilot_covariance({"c":0,"v":.25,"b":1,"scenario":"hidden"},100,frozen)
    with pytest.raises(TypeError):bank.lookup_pilot_covariance([0,.25,1],100,frozen,true_b=1)
    request=bank.lookup_pilot_covariance([0,.25,1],100,frozen)
    assert request["status"]=="needs_direct_calibration"
    assert request["calibration_uses_target_truth"] is False
    assert not request["bank_mutated"]


@pytest.mark.parametrize("config",[{"time_limit":0},{"max_nfev":True},{"rcond":0},{"rcond":1},
    {"ridge_relative":-1},{"calibration_R":20},{"direct_max_graphs_per_target":-1},
    {"seed":-1},{"profile_b_grid":[1,0]},{"profile_v_grid":[0,np.nan]}])
def test_invalid_public_numerical_or_budget_settings_fail_before_estimation(config):
    with pytest.raises((ValueError,TypeError)):bank.validate_public_config(config)
