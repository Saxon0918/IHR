import gzip
import json

import numpy as np
import pytest

from ihr.io import content_hash,sha256_file
from ihr.stage4_s1_core import calibrate_core


def fixture(b=1.,batch=0):
    rng=np.random.default_rng(882)
    J=rng.normal(size=(9,3));X=rng.normal(size=(24,9))
    s={"n":30,"alpha":-3.,"tau":.5,"b":b}
    series={"X":X,"N3":rng.binomial(4060,b/406,size=24),"scenario":s,
        "role":"CAL","R":24,"batch":batch,"calibration_hash":"saved-independent-calibration"}
    reference={"values":np.arange(9.),"jacobian":J,"coordinates":["alpha","tau","b"],
        "moment_scales":np.ones(9),**s}
    config={"seed":981,"prefixes":[12,24],"extra_calibration_R":12,
        "shrinkages":[.2,.05,.5],"calibration_bootstrap_draws":3}
    return series,reference,config


def load(path):
    with gzip.open(path,"rt") as stream:return json.load(stream)


def test_core_persists_all_fits_hashes_and_calibration_only_uncertainty(tmp_path):
    series,ref,config=fixture();original=content_hash([series,ref,config])
    result=calibrate_core(series,ref,config,tmp_path)
    assert len(result["fits"])==2*8*10
    assert len(result["rows"])==len(result["fits"])
    assert result["weights_sha256"]==sha256_file(tmp_path/"weights.json.gz")
    assert result["audit_sha256"]==sha256_file(tmp_path/"calibration_audit.json.gz")
    saved=load(result["weights_file"]);audit=load(result["audit_file"])
    assert saved["fits"]==result["fits"]
    assert audit["weights_sha256"]==result["weights_sha256"]
    assert saved["evaluation_accessed"] is False and saved["calibration_prefixes_are_correlated"]
    assert audit["score_audit"]["independent_graphs"]==24
    assert len(audit["bootstrap"]["12"]["records"]["RAW|EXT5-C10"])==3
    assert set(audit["bootstrap"]["24"]["records"])=={"RAW|RE3","RAW|EXT5-C10","CF-COV|RE3","CF-COV|EXT5-C10"}
    assert audit["bootstrap"]["12"]["all_methods_and_sets_share_graph_resamples"]
    assert content_hash([series,ref,config])==original
    for label,fit in saved["fits"].items():
        assert label.endswith("batch0") and fit["weights_are_frozen"]
        assert fit["calibration_hash"]==result["prefix_hashes"][str(fit["calibration_R"])]
        assert fit["calibration_only_sensitivity"]==(fit["shrinkage_lambda"] in (.05,.5))
    with pytest.raises(ValueError,match="already exist"):calibrate_core(series,ref,config,tmp_path)


def test_core_is_deterministic_and_does_not_compute_extra_prefixes_or_bootstrap(tmp_path):
    series,ref,config=fixture(batch=2)
    a=calibrate_core(series,ref,config,tmp_path/"a")
    b=calibrate_core(series,ref,config,tmp_path/"b")
    assert a["weights_sha256"]==b["weights_sha256"] and a["audit_sha256"]==b["audit_sha256"]
    assert a["prefixes"]==[12] and len(a["fits"])==8*10
    assert load(a["audit_file"])["bootstrap"]=={}
    assert all(f["batch"]==2 for f in a["fits"].values())


def test_null_cf_is_alias_and_bound_is_log_recorded(tmp_path):
    series,ref,config=fixture(b=0.);config["calibration_bootstrap_draws"]=0
    result=calibrate_core(series,ref,config,tmp_path)
    raw=result["fits"]["RAW|RE3|R24|batch0"]
    cf=result["fits"]["CF-COV|RE3|R24|batch0"]
    assert cf["weights"]==raw["weights"] and cf["alias_of"]=="RAW"
    audit=load(result["audit_file"])
    assert audit["score_audit"]["status"]=="boundary_not_applicable"
    null=audit["audits"]["RAW|RE3|R24|batch0"]
    assert null["bound_status"]=="one_sided_null_upper" and null["log_bound"] is not None


@pytest.mark.parametrize("invalid",["eval","prefix","coordinates","count","reference"])
def test_core_rejects_bad_provenance_or_inputs_before_writing(tmp_path,invalid):
    series,ref,config=fixture()
    if invalid=="eval":series["role"]="EVAL"
    if invalid=="prefix":config["prefixes"]=[24,12]
    if invalid=="coordinates":series["scenario"]["tau"]=ref["tau"]=0.
    if invalid=="count":series["N3"]=np.ones(23)
    if invalid=="reference":ref["b"]=2.
    with pytest.raises(ValueError):calibrate_core(series,ref,config,tmp_path)
    assert not list(tmp_path.iterdir())
