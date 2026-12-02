import json
import numpy as np

from ihr.stage4_history_summary import summarize_history,MOMENT_SETS


def test_moment_names_match_protocol_section_13():
    from ihr.stage4_history_summary import MOMENT_NAMES
    assert [MOMENT_NAMES[i] for i in MOMENT_SETS["ABS3"]]==["mu","A10","t_star"]
    assert [MOMENT_NAMES[i] for i in MOMENT_SETS["EXT3-C10"]]==["mu","A10","C10"]
    assert [MOMENT_NAMES[i] for i in MOMENT_SETS["EXT5-C20"]]==["mu","A10","A30","t_star","C20"]


def fixture_records(generator="GEN-IID"):
    rng=np.random.default_rng(123)
    rows=[]
    for i in range(20):
        rows.append({"group_id":"toy","generator":generator,"n":100,"tau":.5,"b":1,
            "observed_moments":rng.normal(size=9).tolist(),"evaluation":{"ms":[0,5,10,19],"total":[3,1,.5,.1],
                "true":[1,.5,.3,.08],"false":[2,.5,.2,.02],"true_retention":[1,.5,.3,.08],
                "weighted_precision":[1/3,.5,.6,.8],"true_triangle_count":1,"triangle_count":3,"zero_weight_counts":[0,0,0,0]}})
    return rows,{"toy":{"jacobian":rng.normal(size=(9,3)).tolist(),"coordinates":["alpha","tau","b"],"quadrature_warning":False}}


def test_whole_graph_shared_bootstrap_and_information_sets(tmp_path):
    rows,refs=fixture_records()
    result=summarize_history(rows,refs,{"seed":4,"moment_scales":[1]*9,"bootstrap_draws":5,"covariance_regularization":None},tmp_path)
    assert result["status"]=="completed" and result["summary"]["historical_graphs"]==20
    boot=json.loads((tmp_path/"bootstrap/toy.json").read_text())
    assert np.asarray(boot["whole_graph_row_indices"]).shape==(5,20)
    assert boot["moment_sets_share_same_resamples"]
    assert set(boot["draws"])==set(MOMENT_SETS)
    group=json.loads((tmp_path/"group_covariance/toy.json").read_text())
    for z in group["information"].values():
        assert z["regularization"] is None and z["working_information"] is None
    np.testing.assert_allclose(group["sample_covariance"],np.cov([r["observed_moments"] for r in rows],rowvar=False,ddof=1))


def test_cal_does_not_evaluate_iid_jacobian_and_rank_not_repaired(tmp_path):
    rows,refs=fixture_records("GEN-CAL");refs["toy"]={"status":"not_applicable_calibration_generator"}
    result=summarize_history(rows,refs,{"seed":4,"moment_scales":[1]*9,"bootstrap_draws":2},tmp_path)
    assert result["status"]=="completed"
    group=json.loads((tmp_path/"group_covariance/toy.json").read_text())
    assert group["information_status"]=="not_applicable_calibration_generator"
    assert not (tmp_path/"bootstrap/toy.json").exists()
    rows,refs=fixture_records()
    for r in rows:r["observed_moments"]=[1]*9
    summarize_history(rows,refs,{"seed":4,"moment_scales":[1]*9,"bootstrap_draws":2},tmp_path)
    group=json.loads((tmp_path/"group_covariance/toy.json").read_text())
    assert all(v["information"] is None for v in group["information"].values())
