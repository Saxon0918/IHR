"""Descriptive whole-graph S0 covariance, retention and Oracle information.

These historical plug-in covariances are not independent calibration samples.
No fitted method or confirmatory risk claim is produced by this module.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .io import write_json,jsonable
from .stage4_information import nuisance_adjusted_information

MOMENT_NAMES=("mu","f2","t_star","f3","A10","A30","C05","C10","C20")
MOMENT_SETS={"RE3":[0,1,2],"RE4":[0,1,2,3],"ABS3":[0,4,2],
    "EXT3-C10":[0,4,7],"EXT5-C05":[0,4,5,2,6],"EXT5-C10":[0,4,5,2,7],"EXT5-C20":[0,4,5,2,8]}


def _csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=sorted(set().union(*(r.keys() for r in rows))) if rows else ["status"]
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,keys);writer.writeheader();writer.writerows(jsonable(rows))


def _quantiles(values):
    valid=[v for v in values if v is not None and np.isfinite(v)]
    return np.quantile(valid,[.025,.5,.975]).tolist() if valid else [None]*3


def _info(J,S,indices,scales):
    return nuisance_adjusted_information(J[indices],S[np.ix_(indices,indices)],[0,1],2,
        moment_scales=scales[indices],regularization=None)


def _positive_ratio(numerator,denominator):
    return float(numerator/denominator) if denominator>0 else None


def summarize_history(records,population_references,config,output):
    output=Path(output);scales=np.asarray(config["moment_scales"],float)
    if scales.shape!=(9,) or np.any(scales<=0) or config.get("covariance_regularization") is not None:
        raise ValueError("S0 requires nine fixed scales and unregularized primary covariance")
    if int(config["bootstrap_draws"])<1:raise ValueError("At least one bootstrap draw required")
    groups=[];info_rows=[];mass_rows=[]
    for gi,gid in enumerate(sorted(set(r["group_id"] for r in records))):
        rows=[r for r in records if r["group_id"]==gid];first=rows[0]
        X=np.asarray([r["observed_moments"] for r in rows],float)
        if X.ndim!=2 or X.shape[1]!=9 or X.shape[0]<2 or not np.isfinite(X).all():
            raise ValueError("Finite paired whole-graph nine-vectors and R>=2 required")
        R=len(rows);S=np.cov(X,rowvar=False,ddof=1);standardized=S/scales[:,None]/scales[None,:]
        sd=np.sqrt(np.diag(S));den=sd[:,None]*sd[None,:]
        corr=np.divide(S,den,out=np.full_like(S,np.nan),where=den>0)
        singular=np.linalg.svd(standardized,compute_uv=False);eigen=np.linalg.eigvalsh(standardized)
        group={"group_id":gid,"generator":first["generator"],"n":first["n"],"tau":first["tau"],"b":first["b"],
            "independent_historical_graphs":R,"new_independent_graphs":0,"moment_names":MOMENT_NAMES,
            "moment_scales":scales,"sample_mean":X.mean(axis=0),"sample_covariance":S,"sample_correlation":corr,
            "standardized_covariance_eigenvalues":eigen,"standardized_covariance_singular_values":singular,
            "standardized_covariance_rank":int(np.count_nonzero(singular>1e-10*singular[0])) if singular[0]>0 else 0,
            "covariance_divisor":R-1,"covariance_calibration_independent_of_evaluation":False,
            "information_interpretation":"historical covariance plug-in at Oracle IID parameters; descriptive, not full-graph Fisher or independent risk validation",
            "regularization":None,"moment_set_indices":MOMENT_SETS}
        ms=list(first["evaluation"]["ms"])
        if any(list(r["evaluation"]["ms"])!=ms for r in rows):raise ValueError("Within-group m changed")
        truths=np.array([r["evaluation"]["true"] for r in rows]);falses=np.array([r["evaluation"]["false"] for r in rows])
        totals=np.array([r["evaluation"]["total"] for r in rows])
        if not np.allclose(truths+falses,totals,atol=1e-10,rtol=1e-10):raise ValueError("Mass decomposition changed")
        baseline_true=float(truths[:,0].sum());baseline_ratio=_positive_ratio(falses[:,0].sum(),baseline_true)
        for j,m in enumerate(ms):
            true=float(truths[:,j].sum());false=float(falses[:,j].sum());ratio=_positive_ratio(false,true)
            retention=[r["evaluation"]["true_retention"][j] for r in rows]
            precision=[r["evaluation"]["weighted_precision"][j] for r in rows]
            valid_ret=[x for x in retention if x is not None];valid_prec=[x for x in precision if x is not None]
            zero_counts=[r["evaluation"].get("zero_weight_counts",[0]*len(ms))[j] for r in rows]
            nc=sum(r["evaluation"]["triangle_count"] for r in rows)
            mass_rows.append({"group_id":gid,"generator":first["generator"],"n":first["n"],"tau":first["tau"],"b":first["b"],"graphs":R,"m":m,
                "fraction_of_external_nodes":m/(first["n"]-3) if first["n"]>3 else 0,
                "mean_true_mass":true/R,"mean_false_mass":false/R,"mean_total_mass":float(totals[:,j].mean()),
                "pooled_false_true_ratio":ratio,"ratio_relative_to_C0":_positive_ratio(ratio,baseline_ratio) if ratio is not None and baseline_ratio is not None else None,
                "pooled_true_retention":_positive_ratio(true,baseline_true),"mean_graph_true_retention":float(np.mean(valid_ret)) if valid_ret else None,
                "graph_retention_undefined":R-len(valid_ret),"mean_graph_weighted_precision":float(np.mean(valid_prec)) if valid_prec else None,
                "graph_precision_undefined":R-len(valid_prec),"candidate_weight_zero_fraction":sum(zero_counts)/nc if nc else None,
                "pooled_weighted_precision":_positive_ratio(true,true+false),"true_ratio_defined":true>0,
                "labels_used_for_evaluation_only":True})
        ref=population_references[gid];group["population_reference"]=ref
        if first["generator"]!="GEN-IID":
            group["information_status"]="not_applicable_calibration_generator"
            for name in MOMENT_SETS:
                info_rows.append({"group_id":gid,"generator":first["generator"],"n":first["n"],"tau":first["tau"],"b":first["b"],"moment_set":name,
                    "graphs":R,"status":"not_applicable_calibration_generator","information":None,"estimated_variance":None})
        else:
            J=np.asarray(ref["jacobian"],float)
            if J.shape!=(9,3) or not np.isfinite(J).all():raise ValueError("Finite Oracle Jacobian required")
            base={name:_info(J,S,ix,scales) for name,ix in MOMENT_SETS.items()}
            group["information_status"]="descriptive_oracle";group["information"]=base
            group["jacobian_coordinates"]=ref["coordinates"]
            rng=np.random.default_rng(np.random.SeedSequence([int(config["seed"]),46,gi]))
            indices=rng.integers(R,size=(int(config["bootstrap_draws"]),R))
            boot={name:[] for name in MOMENT_SETS}
            for draw,ix in enumerate(indices):
                BS=np.cov(X[ix],rowvar=False,ddof=1)
                result={name:_info(J,BS,selected,scales) for name,selected in MOMENT_SETS.items()}
                base_info=result["RE3"]["information"]
                for name,z in result.items():
                    boot[name].append({"draw":draw,"status":z["status"],"information":z["information"],"estimated_variance":z["estimated_variance"],
                        "ratio_to_RE3":_positive_ratio(z["information"],base_info) if z["information"] is not None and base_info is not None else None,
                        "covariance_rank":z["rank"]["covariance"],"active_jacobian_rank":z["rank"]["active_jacobian"]})
            write_json(output/"bootstrap"/f"{gid}.json",{"group_id":gid,"whole_graph_row_indices":indices,
                "moment_sets_share_same_resamples":True,"draws":boot,"seed_components":[config["seed"],46,gi],
                "interpretation":"descriptive paired historical whole-graph bootstrap; no independent confirmation or nominal interval coverage guarantee"})
            for name,z in base.items():
                b=boot[name];ci=_quantiles([v["information"] for v in b]);vci=_quantiles([v["estimated_variance"] for v in b]);rci=_quantiles([v["ratio_to_RE3"] for v in b])
                ratio=_positive_ratio(z["information"],base["RE3"]["information"]) if z["information"] is not None and base["RE3"]["information"] is not None else None
                info_rows.append({"group_id":gid,"generator":first["generator"],"n":first["n"],"tau":first["tau"],"b":first["b"],"graphs":R,"moment_set":name,
                    "status":z["status"],"information":z["information"],"estimated_variance":z["estimated_variance"],"ratio_to_RE3":ratio,
                    "coordinate_nuisance_2":ref["coordinates"][1],"bootstrap_draws":len(b),"bootstrap_valid":sum(v["status"]=="ok" for v in b),
                    "bootstrap_status_counts":str(dict(Counter(v["status"] for v in b))),
                    "information_p025":ci[0],"information_median":ci[1],"information_p975":ci[2],
                    "variance_p025":vci[0],"variance_median":vci[1],"variance_p975":vci[2],
                    "paired_ratio_p025":rci[0],"paired_ratio_median":rci[1],"paired_ratio_p975":rci[2],
                    "raw_covariance_rank":z["rank"]["covariance"],"raw_active_jacobian_rank":z["rank"]["raw_active_jacobian"],
                    "regularization":None,"quadrature_warning":ref.get("quadrature_warning",False),"independent_evaluation":False})
        write_json(output/"group_covariance"/f"{gid}.json",group);groups.append(group)
    _csv(output/"information_summary.csv",info_rows);_csv(output/"mass_summary.csv",mass_rows)
    summary={"historical_graphs":len(records),"groups":len(groups),"iid_graphs":sum(r["generator"]=="GEN-IID" for r in records),
        "cal_graphs":sum(r["generator"]=="GEN-CAL" for r in records),"information_rows":len(info_rows),"mass_rows":len(mass_rows),
        "new_independent_graphs":0,"fitted_stage4_estimators":0,"confirmatory_evidence":False}
    return {"status":"completed","groups":len(groups),"summary":summary}
