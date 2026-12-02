"""Calibration-only S1 covariance fits, persisted before holdout access.

This module has no graph generator or evaluation reader. Prefixes share their
original independent graph sequence and are explicitly correlated diagnostics.
"""
from __future__ import annotations

import gzip
import json
import math
from numbers import Integral
from pathlib import Path

import numpy as np

from .io import content_hash,jsonable,sha256_file
from .stage4_s1_covariance import (audit_information_bound,
    estimate_count_factored_covariance,score_covariance_audit)
from .stage4_s1_contrasts import MOMENT_NAMES,MOMENT_SETS,fit_frozen_contrast
from .stage4_s1_simulation import SCALES


def _save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as stream:
        stream.write(json.dumps(jsonable(value),sort_keys=True,allow_nan=False).encode())


def _inputs(series,reference,config):
    if series.get("role","CAL")!="CAL":raise ValueError("Calibration requires a CAL series")
    if reference.get("status","ok")!="ok":raise ValueError("Audited population reference must have status ok")
    X=np.asarray(series["X"],float);N3=np.asarray(series["N3"])
    J=np.asarray(reference.get("jacobian",reference.get("J")),float)
    values=np.asarray(reference["values"],float)
    scales=np.asarray(reference.get("moment_scales",config.get("moment_scales",SCALES)),float)
    if X.ndim!=2 or X.shape[1]!=9 or len(X)<2 or not np.isfinite(X).all():
        raise ValueError("Calibration X must be a finite R by nine matrix, R>=2")
    if J.shape!=(9,3) or values.shape!=(9,) or not np.isfinite(J).all() or not np.isfinite(values).all():
        raise ValueError("Nine population moments and a finite nine by three Jacobian required")
    if scales.shape!=(9,) or not np.isfinite(scales).all() or np.any(scales<=0):
        raise ValueError("Nine positive finite fixed scales required")
    batch=series.get("batch",0)
    if isinstance(batch,bool) or not isinstance(batch,Integral) or batch<0:raise ValueError("Invalid calibration batch")
    if "R" in series and series["R"]!=len(X):raise ValueError("Series R differs from matrix rows")
    calibration_hash=series.get("calibration_hash")
    if not isinstance(calibration_hash,str) or not calibration_hash:raise ValueError("Saved calibration hash required")
    s=dict(series["scenario"])
    for key in ("n","alpha","tau","b"):
        if key not in s:raise ValueError("Calibration scenario lacks population parameters")
        if key in reference and reference[key]!=s[key]:raise ValueError("Reference and calibration scenario differ")
    if not math.isfinite(s["alpha"]) or not math.isfinite(s["tau"]) or s["tau"]<0:
        raise ValueError("Finite alpha and nonnegative finite tau required")
    coordinates=reference.get("coordinates")
    if s["tau"]==0 and coordinates is None:
        raise ValueError("At tau=0 explicit audited one-sided v coordinates are required")
    if coordinates is not None:
        if len(coordinates)!=3 or str(coordinates[0])!="alpha" or str(coordinates[2])!="b":
            raise ValueError("Expected alpha, nuisance spread, b parameter order")
        if s["tau"]==0 and not str(coordinates[1]).startswith("v="):
            raise ValueError("At tau=0 the audited one-sided v=tau^2 column is required")
    prefixes=list(config.get("prefixes",[20,50,100,200,500])) if batch==0 else [config.get("extra_calibration_R",200)]
    if not prefixes or any(isinstance(R,bool) or not isinstance(R,Integral) or not 2<=R<=len(X) for R in prefixes) or prefixes!=sorted(set(prefixes)):
        raise ValueError("Predetermined prefixes must be increasing distinct legal graph counts")
    draws=config.get("calibration_bootstrap_draws",200)
    if isinstance(draws,bool) or not isinstance(draws,Integral) or draws<0:raise ValueError("Invalid calibration bootstrap draws")
    return X,N3,J,values,scales,int(batch),s,coordinates,list(map(int,prefixes)),int(draws),calibration_hash


def _brief(audit):
    gap=audit["psd_gap"] or {}
    return {"status":audit["adjusted"]["status"],"information":audit["adjusted"]["information"],
        "estimated_variance":audit["adjusted"]["estimated_variance"],
        "known_status":audit["known"]["status"],"known_information":audit["known"]["information"],
        "known_bound_ratio":audit["known_bound_audit"]["ratio"],
        "adjusted_bound_ratio":audit["adjusted_bound_audit"]["ratio"],
        "known_exceeds_bound":audit["known_bound_audit"]["exceeds_bound"],
        "adjusted_exceeds_bound":audit["adjusted_bound_audit"]["exceeds_bound"],
        "bound":audit["bound"],"log_bound":audit["log_bound"],"bound_status":audit["bound_status"],
        "covariance_minimum_eigenvalue":audit["raw_spectral"]["minimum_eigenvalue"],
        "covariance_condition_number":audit["raw_spectral"]["condition_number"],
        "covariance_rank":audit["raw_spectral"]["rank"],
        "psd_gap_minimum_eigenvalue":gap.get("minimum_eigenvalue"),
        "psd_gap_relative_negative":gap.get("relative_negative"),
        "psd_gap_within_roundoff":gap.get("psd_within_relative_roundoff")}


def _interval(values):
    finite=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
    return {"low":float(np.quantile(finite,.025)) if len(finite) else None,
        "high":float(np.quantile(finite,.975)) if len(finite) else None,
        "defined":len(finite),"undefined":len(values)-len(finite),"confidence":.95}


def _calibration_bootstrap(X,N3,J,scales,s,R,draws,rng,bound_options):
    state=rng.bit_generator.state
    records={f"{method}|{name}":[] for method in ("RAW","CF-COV") for name in ("RE3","EXT5-C10")}
    indices=[]
    for _ in range(draws):
        ix=rng.integers(R,size=R);indices.append(ix)
        covariance=estimate_count_factored_covariance(X[ix],N3[ix],s["n"],s["b"],J,scales,shrinkages=())
        for method,key in (("RAW","raw"),("CF-COV","cf")):
            for name in ("RE3","EXT5-C10"):
                selected=MOMENT_SETS[name]
                audit=audit_information_bound(J[selected],covariance[key][np.ix_(selected,selected)],
                    s["n"],s["b"],scales[selected],**bound_options)
                records[f"{method}|{name}"].append(_brief(audit))
    intervals={label:{key:_interval([row[key] for row in rows]) for key in
        ("information","known_information","adjusted_bound_ratio","known_bound_ratio",
         "covariance_minimum_eigenvalue","psd_gap_minimum_eigenvalue","psd_gap_relative_negative")}
        for label,rows in records.items()}
    return {"draws":draws,"calibration_R":R,"records":records,"intervals":intervals,
        "rng_state_before":state,"indices_sha256":content_hash(indices),
        "all_methods_and_sets_share_graph_resamples":True,"resampling_unit":"whole independent graph row",
        "no_bootstrap_weight_used_on_evaluation":True,"CF_psd_is_a_construction_property":True,
        "intervals_are_descriptive_not_exact_tests":True}


def calibrate_core(series,reference,config,output):
    """Fit all prespecified covariance/moment contrasts using CAL rows only.

    Full-unit weights, J, S and input hashes are saved to ``weights.json.gz``
    before the function returns. No EVAL matrix is accepted by this API.
    """
    X,N3,J,values,scales,batch,s,coordinates,prefixes,draws,calhash=_inputs(series,reference,config)
    output=Path(output);weight_path=output/"weights.json.gz";audit_path=output/"calibration_audit.json.gz"
    if weight_path.exists() or audit_path.exists():raise ValueError("Frozen or partial calibration artifacts already exist")
    # Full data/count legality is checked before creating any frozen artifact.
    estimate_count_factored_covariance(X,N3,s["n"],s["b"],J,scales,shrinkages=())
    null_log_bound=None
    if s["b"]==0:
        from .stage4_s1_scores import null_score_upper_log
        null_log_bound=null_score_upper_log(s["n"],s["alpha"],s["tau"])
    bound_options={"rcond":float(config.get("rcond",1e-10)),"null_log_bound":null_log_bound}
    shrinkages=tuple(config.get("shrinkages",[.2,.05,.5]));eps=float(config.get("epsilon_relative",1e-10))
    fits={};audits={};rows=[];prefix_hashes={}
    for R in prefixes:
        prefix_hash=content_hash({"series_hash":calhash,"R":R,"X":X[:R],"N3":N3[:R]})
        prefix_hashes[str(R)]=prefix_hash
        covariance=estimate_count_factored_covariance(X[:R],N3[:R],s["n"],s["b"],J,scales,
            shrinkages=shrinkages,epsilon_relative=eps,rcond=bound_options["rcond"])
        for variant in covariance["variants"]:
            method=variant["variant_id"];S=variant["covariance"]
            sensitivity=variant["lambda"] is not None and variant["lambda"]!=.2
            for name,selected in MOMENT_SETS.items():
                label=f"{method}|{name}|R{R}|batch{batch}"
                audit=audit_information_bound(J[selected],S[np.ix_(selected,selected)],
                    s["n"],s["b"],scales[selected],**bound_options)
                fit=fit_frozen_contrast(J,S,selected,scales,covariance_method=method,calibration_R=R,
                    calibration_hash=prefix_hash,moment_set=name,calibration_moments=X[:R],rcond=bound_options["rcond"])
                fit.update(batch=batch,scenario=s,series_calibration_hash=calhash,
                    calibration_only_sensitivity=sensitivity,covariance_family=variant["method_id"],
                    shrinkage_lambda=variant["lambda"],epsilon_scaled=variant["epsilon_scaled"],
                    working_covariance=variant["working_covariance"],alias_of=variant["alias_of"],
                    coordinates=coordinates,moment_names=list(MOMENT_NAMES))
                fits[label]=fit;audits[label]=audit
                rows.append({**s,"id":label,"moment_set":name,"covariance_method":method,
                    "calibration_R":R,"batch":batch,"calibration_hash":prefix_hash,
                    "calibration_only_sensitivity":sensitivity,"working_covariance":variant["working_covariance"],
                    "weight_hash":fit["weight_hash"],"var_cal":fit["var_cal"],
                    "var_cal_empirical":fit.get("var_cal_empirical"),**_brief(audit)})
    weights={"fits":fits,"scenario":s,"batch":batch,"calibration_hash":calhash,
        "prefix_hashes":prefix_hashes,"prefixes":prefixes,"coordinates":coordinates,
        "moment_names":list(MOMENT_NAMES),"moment_sets":MOMENT_SETS,"moment_scales":scales,
        "population_reference_hash":content_hash(reference),"weights_are_frozen":True,
        "calibration_prefixes_are_correlated":True,"evaluation_accessed":False}
    _save(weight_path,weights);weight_hash=sha256_file(weight_path)
    score=score_covariance_audit(X,N3,s["n"],s["b"],J[:,2]) if batch==0 else {"status":"extra_batch_not_primary_score_audit"}
    bootstrap={}
    if batch==0:
        seed_material=int(content_hash({"calibration_hash":calhash,"role":"calibration_bootstrap"})[:16],16)
        rng=np.random.default_rng(np.random.SeedSequence([int(config.get("seed",0)),seed_material]))
        for R in prefixes:
            bootstrap[str(R)]=_calibration_bootstrap(X[:R],N3[:R],J,scales,s,R,draws,rng,bound_options)
    _save(audit_path,{"audits":audits,"score_audit":score,"bootstrap":bootstrap,
        "weights_sha256":weight_hash,"calibration_hash":calhash,"scenario":s,"batch":batch,
        "bounds_are_not_information_clipping":True,"provided_covariance_is_not_automatically_true":True})
    return {"status":"complete","fits":fits,"rows":rows,"scenario":s,"batch":batch,
        "calibration_hash":calhash,"prefix_hashes":prefix_hashes,"prefixes":prefixes,
        "independent_graphs":len(X),"weights_file":str(weight_path),"weights_sha256":weight_hash,
        "audit_file":str(audit_path),"audit_sha256":sha256_file(audit_path),
        "weights_saved_before_evaluation":True,"evaluation_accessed":False,
        "calibration_prefixes_are_correlated":True,"calibration_bootstrap_draws":draws if batch==0 else 0}
