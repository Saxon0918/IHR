#!/usr/bin/env python3
"""Postprocess frozen SIM-CAL matrices; no EVAL reads, simulation or weights.

All four nested comparisons use submatrices of the same saved full nine-moment
parent covariance, including for shrinkage/working variants. No set-specific
regularization is recomputed. Full-rank information inverses are evaluated from
the complete singular spectrum; rank failures never invoke a pseudoinverse.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime,timezone
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


SETS={"RE3":[0,1,2],"NEST-A":[0,1,2,4],"NEST-C":[0,1,2,7],"NEST-AC":[0,1,2,4,7]}
TRANSITIONS=(("RE3","NEST-A",4,"A10"),("RE3","NEST-C",7,"C10"),
    ("NEST-A","NEST-AC",7,"C10"),("NEST-C","NEST-AC",4,"A10"))


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def payload_hash(value):
    return hashlib.sha256(json.dumps(clean(value),sort_keys=True,allow_nan=False).encode()).hexdigest()


def relative_error(a,b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b))/max(np.linalg.norm(b),np.finfo(float).tiny))


def matrix_diagnostic(S,J,rcond):
    singular=np.linalg.svd((S+S.T)/2,compute_uv=False);eigen=np.linalg.eigvalsh((S+S.T)/2)
    scale=max(float(singular[0]),np.finfo(float).tiny)
    rank=int(np.sum(singular>rcond*scale));error=float(np.max(abs(S-S.T)))
    out={"covariance_rank":rank,"covariance_minimum_eigenvalue":float(eigen[0]),
        "covariance_condition_number":float(singular[0]/singular[-1]) if singular[-1]>0 else None,
        "covariance_symmetry_error":error,"jacobian_rank":None,"whitened_jacobian_singular_values":None}
    if error>1e-12+rcond*max(1.,float(np.max(abs(S)))):return "covariance_not_symmetric",out,None,None,None
    if eigen[0]<=0:return "covariance_not_positive_definite",out,None,None,None
    if rank<len(S):return "covariance_numerically_rank_deficient",out,None,None,None
    L=np.linalg.cholesky((S+S.T)/2);Z=np.linalg.solve(L,J)
    _,sj,Vt=np.linalg.svd(Z,full_matrices=False);jr=int(np.sum(sj>rcond*sj[0]));H=Z.T@Z
    out.update(jacobian_rank=jr,whitened_jacobian_singular_values=sj.tolist(),
        whitened_jacobian_condition_number=float(sj[0]/sj[-1]) if sj[-1]>0 else None,
        information_condition_number=float((sj[0]/sj[-1])**2) if sj[-1]>0 else None)
    if jr<3:return "active_jacobian_rank_deficient",out,L,Z,H
    # All three singular values are inverted; no truncation/pseudoinverse.
    inverse=(Vt.T/(sj*sj))@Vt
    return "ok",out,L,Z,(H,inverse)


def schur_row(base_fit,parent_fit,base_name,parent_name,new_index,new_name,rcond,tolerance):
    J=np.asarray(parent_fit["jacobian"],float);S=np.asarray(parent_fit["calibration_covariance"],float)
    scales=np.asarray(parent_fit["scales"],float);ix=SETS[base_name];aug=SETS[parent_name]
    row={"base_set":base_name,"augmented_set":parent_name,"new_moment":new_name,
        "base_moment_indices":ix,"augmented_moment_indices":aug,"append_order":[*ix,new_index],
        "same_full_nine_moment_parent":False,"status":None,"rcond":rcond,"identity_tolerance":tolerance,
        "saved_base_status":base_fit["status"],"saved_augmented_status":parent_fit["status"],
        "saved_var_cal_base":base_fit.get("var_cal"),"saved_var_cal_augmented":parent_fit.get("var_cal"),
        "base_weight_hash":base_fit.get("weight_hash"),"augmented_weight_hash":parent_fit.get("weight_hash"),
        "information_is_population_truth":False,"weights_computed_or_changed":False,
        "new_identification_if_base_singular":False,"matrix_projected_or_clipped":False}
    if J.shape!=(9,3) or S.shape!=(9,9) or scales.shape!=(9,) or not all(np.isfinite(z).all() for z in (J,S,scales)) or np.any(scales<=0):
        row["status"]="invalid_saved_matrix_or_scales";return row
    same=all(np.array_equal(np.asarray(base_fit[k],float),np.asarray(parent_fit[k],float)) for k in
        ("jacobian","calibration_covariance","scales"))
    if base_fit["moment_indices"]!=ix or parent_fit["moment_indices"]!=aug:
        row["status"]="saved_moment_indices_disagree";return row
    row["same_full_nine_moment_parent"]=same
    row["parent_covariance_payload_sha256"]=payload_hash(S)
    if not same:row["status"]="different_parent_matrices_no_append_theorem";return row
    Ss=S/scales[:,None]/scales[None,:];Js=J/scales[:,None]
    Sb=Ss[np.ix_(ix,ix)];Sa=Ss[np.ix_(aug,aug)]
    bs,bd,L,Z,Hb=matrix_diagnostic(Sb,Js[ix],rcond)
    ast,ad,_,_,Ha=matrix_diagnostic(Sa,Js[aug],rcond)
    row.update(base_status=bs,augmented_status=ast,
        **{f"base_{k}":v for k,v in bd.items()},**{f"augmented_{k}":v for k,v in ad.items()})
    if ast=="ok":
        Hdirect,Gdirect=Ha;row.update(information_matrix_augmented_direct=Hdirect,
            var_b_augmented_direct=float(Gdirect[2,2]))
        saved=parent_fit.get("var_cal")
        row["saved_augmented_variance_relative_error"]=relative_error(Gdirect[2,2],saved) if saved is not None else None
    if bs!="ok":
        row["new_identification_if_base_singular"]=ast=="ok";row["status"]="base_"+bs;return row
    Hbase,Gbase=Hb;row.update(information_matrix_base=Hbase,var_b_base_direct=float(Gbase[2,2]))
    saved=base_fit.get("var_cal")
    row["saved_base_variance_relative_error"]=relative_error(Gbase[2,2],saved) if saved is not None else None
    c=Ss[ix,new_index];z=np.linalg.solve(L,c)
    sy=float(Ss[new_index,new_index]);schur=sy-float(z@z);d=Js[new_index]-z@Z
    threshold=rcond*max(abs(sy),float(z@z),np.finfo(float).tiny)
    response_threshold=rcond*max(1.,float(np.linalg.norm(Js[new_index])),float(np.linalg.norm(z@Z)))
    raw_scale=scales[new_index]
    row.update(s_perp_scaled=schur,s_perp=schur*raw_scale**2,
        schur_residual_jacobian_scaled=d,schur_residual_jacobian=d*raw_scale,
        d_alpha=float(d[0]*raw_scale),d_spread=float(d[1]*raw_scale),d_b=float(d[2]*raw_scale),
        schur_variance_rank_threshold_scaled=threshold,residual_jacobian_rank_threshold_scaled=response_threshold,
        residual_variance_fraction=schur/sy if sy>0 else None)
    if schur<=threshold:
        row["status"]="redundant_append_to_tolerance" if abs(schur)<=threshold and np.linalg.norm(d)<=response_threshold else "nonpositive_or_unresolved_schur_variance"
        return row
    increment=np.outer(d,d)/schur;Hsum=Hbase+increment
    t=Gbase@d;denominator=schur+float(d@t)
    reduction=float(t[2]**2/denominator);Vsm=float(Gbase[2,2]-reduction)
    row.update(information_increment=increment,information_matrix_augmented_schur=Hsum,
        information_increment_eigenvalues=np.linalg.eigvalsh(increment),
        sherman_morrison_denominator_scaled=denominator,
        var_b_reduction_sherman_morrison=reduction,var_b_augmented_sherman_morrison=Vsm,
        conditioning_warning=bool(max(bd["information_condition_number"],ad.get("information_condition_number") or 0)>1/rcond))
    if ast!="ok":row["status"]="augmented_"+ast;return row
    direct_reduction=float(Gbase[2,2]-Gdirect[2,2])
    Herr=relative_error(Hsum,Hdirect);Verr=relative_error(Vsm,Gdirect[2,2])
    Rerr=abs(reduction-direct_reduction)/max(abs(Gbase[2,2]),abs(Gdirect[2,2]),np.finfo(float).tiny)
    Gsum=Gbase-np.outer(t,t)/denominator
    row.update(var_b_reduction_direct=direct_reduction,
        information_matrix_identity_relative_error=Herr,
        information_matrix_identity_max_absolute_error=float(np.max(abs(Hsum-Hdirect))),
        inverse_information_identity_relative_error=relative_error(Gsum,Gdirect),
        augmented_variance_identity_relative_error=Verr,
        variance_reduction_identity_error_relative_to_base_variance=Rerr,
        append_reduces_calibration_variance_to_tolerance=bool(direct_reduction>=-tolerance*abs(Gbase[2,2])),
        identity_within_tolerance=bool(max(Herr,Verr,Rerr)<=tolerance),
        status="ok" if max(Herr,Verr,Rerr)<=tolerance else "numerical_identity_discrepancy_retained")
    return row


def export(root,run=None,rcond=1e-10,tolerance=1e-7):
    root=Path(root).resolve();out=root/"reports/stage4/s1";inputs={}
    def read(path,expected=None,compressed=False):
        path=Path(path);h=digest(path)
        if expected is not None and h!=expected:raise ValueError(f"Frozen input checksum changed: {path}")
        inputs[str(path.relative_to(root))]=h
        with (gzip.open(path,"rt") if compressed else path.open()) as stream:return json.load(stream)
    registry=read(out/"results_manifest.json")
    if run is None:
        matches=[x for x in registry["experiments"] if x["experiment"]=="s1b_covariance" and x["status"]=="completed"]
        if len(matches)!=1:raise ValueError("Specify a unique completed S1b run")
        run=root/matches[0]["run_id"]
    else:run=Path(run).resolve()
    manifest=read(run/"run_manifest.json")
    if manifest["experiment"]!="s1b_covariance" or manifest["status"]!="completed":raise ValueError("Completed S1b required")
    index=read(run/"artifact_index.json",manifest["artifact_index_sha256"])
    plan=read(run/"core_plan.json",index["core_plan.json"])
    rows=[];groups=0
    for sid,entry in sorted(plan.items()):
        s=entry["scenario"]
        for cal in entry["calibration"]:
            rel=cal["weights"]
            if index[rel]!=cal["weights_sha256"]:raise ValueError("Plan and artifact index disagree")
            result=read(run/rel,index[rel],compressed=True);fits=result["fits"];grouped={}
            for label,fit in fits.items():
                key=(fit["covariance_method"],fit["calibration_R"],fit.get("batch",0))
                if fit["moment_set"] in grouped.setdefault(key,{}):raise ValueError("Duplicate saved moment set")
                grouped[key][fit["moment_set"]]=fit
            for (method,R,batch),saved in sorted(grouped.items()):
                groups+=1
                for base_name,parent_name,new_index,new_name in TRANSITIONS:
                    parent_fit=saved[parent_name];base_fit=saved[base_name]
                    row={"scenario_id":sid,"n":s["n"],"alpha":s["alpha"],"tau":s["tau"],"b":s["b"],
                        "lambda3":s["n"]*s["b"]/3,"calibration_R":R,"batch":batch,"covariance_method":method,
                        "covariance_family":parent_fit.get("covariance_family",method.split("-lambda")[0]),
                        "working_covariance":bool(parent_fit.get("working_covariance","SHRINK" in method)),
                        "shrinkage_lambda":parent_fit.get("shrinkage_lambda"),"epsilon_scaled":parent_fit.get("epsilon_scaled"),
                        "calibration_only_sensitivity":parent_fit.get("calibration_only_sensitivity",False),
                        "coordinates":parent_fit.get("coordinates"),"calibration_hash":parent_fit.get("calibration_hash"),
                        "source_calibration_file":str((run/rel).relative_to(root)),"source_calibration_sha256":index[rel],
                        "parent_covariance_convention":"subblocks of the same saved full nine-moment covariance; no set-specific re-shrinkage",
                        **schur_row(base_fit,parent_fit,base_name,parent_name,new_index,new_name,rcond,tolerance)}
                    row["id"]=f"{sid}|{method}|R{R}|batch{batch}|{base_name}->{parent_name}"
                    rows.append(clean(row))
    csv_path=out/"schur_mechanism.csv";fields=sorted({key for row in rows for key in row})
    with csv_path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fields,lineterminator="\n");writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,separators=(",",":"),allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    error_keys=("information_matrix_identity_relative_error","augmented_variance_identity_relative_error",
        "variance_reduction_identity_error_relative_to_base_variance","saved_base_variance_relative_error","saved_augmented_variance_relative_error")
    maxima={key:max((r[key] for r in rows if r.get(key) is not None),default=None) for key in error_keys}
    flags=[{k:r.get(k) for k in ("id","status","conditioning_warning",*error_keys)} for r in rows
        if r["status"]!="ok" or r.get("conditioning_warning")]
    audit={"schema_version":1,"created_at_UTC":datetime.now(timezone.utc).isoformat(),
        "status":"completed" if not any(r["status"]!="ok" for r in rows) else "completed_with_retained_statuses",
        "script_sha256":digest(__file__),"study_source_sha256":manifest["source_sha256"],
        "study_run":str(run.relative_to(root)),"rows":len(rows),"calibration_covariance_groups":groups,
        "transitions":[f"{a}->{b}" for a,b,_,_ in TRANSITIONS],"status_counts":dict(Counter(r["status"] for r in rows)),
        "method_counts":dict(Counter(r["covariance_method"] for r in rows)),
        "all_rows_share_saved_parent_matrix":all(r["same_full_nine_moment_parent"] for r in rows),
        "maximum_identity_relative_errors":maxima,"retained_numerical_or_rank_flags":flags,
        "input_sha256":inputs,"output_sha256":{"reports/stage4/s1/schur_mechanism.csv":digest(csv_path)},
        "rcond":rcond,"identity_relative_tolerance":tolerance,
        "all_saved_calibration_prefixes_methods_batches_included":True,"calibration_only_mechanism_diagnostics":True,
        "working_covariances_are_not_population_truth":True,"evaluation_arrays_read":False,
        "simulation_runs":0,"weights_computed_or_modified":0,"main_endpoints_or_weights_changed":False,
        "regularization_recomputed":False,"pseudoinverse_or_psd_projection_used":False,
        "inverse_method":"all singular values of full-rank whitened three-column J are inverted; rank failures remain undefined",
        "uncertainty_note":"algebraic calibration identities only; no new population or EVAL confidence claim"}
    audit_path=out/"schur_mechanism_audit.json";audit_path.write_text(json.dumps(clean(audit),indent=2,allow_nan=False)+"\n")
    return {"rows":len(rows),"status_counts":audit["status_counts"],"maximum_identity_relative_errors":maxima,
        "csv_sha256":digest(csv_path),"audit_sha256":digest(audit_path),"script_sha256":audit["script_sha256"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--calibration-run",type=Path);parser.add_argument("--rcond",type=float,default=1e-10)
    parser.add_argument("--identity-tolerance",type=float,default=1e-7);args=parser.parse_args()
    with threadpool_limits(limits=1):print(json.dumps(export(args.root,args.calibration_run,args.rcond,args.identity_tolerance),indent=2))
