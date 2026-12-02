"""SIM-CAL frozen contrasts and independent, paired whole-graph evaluation.

Evaluation never optimizes or changes weights. Its bootstrap is conditional on
the saved calibration fit, not a full-training uncertainty guarantee.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from .io import content_hash
from .stage4_information import nuisance_adjusted_information


MOMENT_NAMES = ("mu", "f2", "t_star", "f3", "A10", "A30", "C05", "C10", "C20")
MOMENT_SETS = {"RE3":[0,1,2], "RE4":[0,1,2,3], "ABS3":[0,4,2],
    "EXT3-C10":[0,4,7], "EXT5-C05":[0,4,5,2,6], "EXT5-C10":[0,4,5,2,7],
    "EXT5-C20":[0,4,5,2,8], "NEST-A":[0,1,2,4], "NEST-C":[0,1,2,7],
    "NEST-AC":[0,1,2,4,7]}


def fit_frozen_contrast(jacobian, cal_cov, moment_indices, scales=None, *,
        nuisance_indices=(0,1), target_index=2, covariance_method="RAW",
        calibration_R=None, calibration_hash=None, moment_set=None,
        calibration_moments=None, rcond=1e-10):
    """Fit only from calibration covariance/J; return full-input-unit weights.

    The supplied covariance may be a declared working CF/shrinkage matrix. It
    is never silently regularized here, and a raw rank failure remains missing.
    """
    J, S = np.asarray(jacobian,float), np.asarray(cal_cov,float)
    if J.ndim != 2 or S.shape != (len(J),len(J)):
        raise ValueError("Full calibration covariance/Jacobian dimensions disagree")
    ix = list(moment_indices)
    if not ix or len(set(ix)) != len(ix) or any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or not 0<=i<len(J) for i in ix):
        raise ValueError("Moment indices must be distinct in-range integers")
    scale = np.ones(len(J)) if scales is None else np.asarray(scales,float)
    if scale.shape != (len(J),) or np.any(scale<=0) or not np.isfinite(scale).all():
        raise ValueError("Full positive finite moment scales are required")
    info = nuisance_adjusted_information(J[ix],S[np.ix_(ix,ix)],nuisance_indices,target_index,
                                         moment_scales=scale[ix],rcond=rcond)
    full = None
    if info["status"] == "ok":
        full = np.zeros(len(J));full[ix] = info["weights"]
    result = {"status":info["status"],"weights":None if full is None else full.tolist(),
        "moment_indices":ix,"moment_set":moment_set,"covariance_method":str(covariance_method),
        "calibration_R":calibration_R,"calibration_hash":calibration_hash,
        "jacobian":J.tolist(),"calibration_covariance":S.tolist(),"scales":scale.tolist(),
        "information":info["information"],"var_cal":info["estimated_variance"],
        "nuisance_response":info["nuisance_response"],"target_response":info["target_response"],
        "rank":info["rank"],"singular_values":info["singular_values"],"information_diagnostics":info,
        "regularization_applied_by_contrast_fit":False,"weights_are_frozen":True,
        "information_regime":"SIM-CAL known-parameter local Oracle contrast",
        "var_cal_interpretation":"declared calibration working covariance; not necessarily empirical training risk"}
    if calibration_moments is not None:
        X = np.asarray(calibration_moments,float)
        if X.ndim!=2 or X.shape[1]!=len(J) or len(X)<2 or not np.isfinite(X).all():
            raise ValueError("Calibration moment matrix must be finite with R>=2")
        if calibration_R is not None and int(calibration_R)!=len(X):
            raise ValueError("Calibration R does not match saved calibration moments")
        result["var_cal_empirical"] = None if full is None else float(np.var(X@full,ddof=1))
    result["weight_hash"] = content_hash({k:result[k] for k in
        ("weights","moment_indices","moment_set","covariance_method","calibration_R","calibration_hash","jacobian","calibration_covariance","scales","status")})
    return result


def _interval(values, confidence):
    a = np.asarray(values,float)
    a = a[np.isfinite(a)]
    q = ((1-confidence)/2,(1+confidence)/2)
    bounds = np.quantile(a,q).tolist() if len(a) else [None,None]
    return {"low":bounds[0],"high":bounds[1],"confidence":confidence,
            "quantiles":list(q),"defined":len(a),"undefined":len(values)-len(a)}


def _ratio(a,b):
    return float(a/b) if a is not None and b is not None and b>0 and math.isfinite(a) and math.isfinite(b) else None


def _comparison_specs(comparisons, labels, confidence):
    if comparisons is None:
        comparisons = [(label,"RE3") for label in labels if label!="RE3"] if "RE3" in labels else []
    output=[]
    for item in comparisons:
        if isinstance(item,Mapping):
            left,right=item["left"],item["right"]
            ci=float(item.get("confidence",confidence));primary=bool(item.get("primary",False))
        else:
            left,right=item;ci=float(confidence);primary=False
        if left not in labels or right not in labels or left==right:
            raise ValueError("Comparison labels must be distinct saved contrasts")
        if not 0<ci<1:raise ValueError("Comparison confidence must lie in (0,1)")
        output.append((left,right,ci,primary))
    return output


def evaluate_frozen_contrasts(frozen, eval_moment_matrix, population_moment, b, *,
        n=None, N3=None, comparisons=None, bootstrap_draws=2000, rng=None,
        confidence=.95, evaluation_hash=None, return_bootstrap_indices=False,
        anchor_b=None):
    """Evaluate fixed weights on independent graphs; never train in bootstrap.

    ``frozen`` maps labels to saved fit dictionaries or explicit fixed vectors.
    A comparison mapping can specify confidence=.975 and primary=True. All
    comparisons share the same graph resamples. N3 is explicit Oracle evaluation
    metadata and is used only for the count/residual variance decomposition.
    ``population_moment`` is the frozen anchor's population moment. ``anchor_b``
    defaults to true evaluation b for the same-parameter S1c case. D4 must pass
    the frozen anchor b explicitly when evaluating at a different true b.
    """
    if not isinstance(frozen,Mapping) or not frozen:
        raise ValueError("A nonempty mapping of frozen contrasts is required")
    X,g = np.asarray(eval_moment_matrix,float),np.asarray(population_moment,float)
    if X.ndim!=2 or len(X)<1 or g.shape!=(X.shape[1],) or not np.isfinite(X).all() or not np.isfinite(g).all():
        raise ValueError("Finite independent evaluation matrix and population moment required")
    b=float(b);E=len(X)
    if not math.isfinite(b) or b<0:raise ValueError("b must be finite and nonnegative")
    anchor_b=b if anchor_b is None else float(anchor_b)
    if not math.isfinite(anchor_b) or anchor_b<0:raise ValueError("anchor_b must be finite and nonnegative")
    if not 0<float(confidence)<1:raise ValueError("confidence must lie in (0,1)")
    if isinstance(bootstrap_draws,bool) or int(bootstrap_draws)!=bootstrap_draws or bootstrap_draws<0:
        raise ValueError("bootstrap_draws must be a nonnegative integer")
    draws=int(bootstrap_draws)
    if draws and not isinstance(rng,np.random.Generator):
        raise TypeError("A recorded Generator is required for evaluation bootstrap")
    Vc=None
    if n is not None:
        if isinstance(n,bool) or int(n)!=n or n<3:raise ValueError("n must be an integer >=3")
        K=math.comb(int(n)-1,2)
        if b>K or anchor_b>K:raise ValueError("b or anchor_b exceeds the finite-model domain")
        Vc=3*b*(1-b/K)/n
    counts=None
    if N3 is not None:
        counts=np.asarray(N3,float)
        if n is None or counts.shape!=(E,) or not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts!=np.floor(counts)) or np.any(counts>math.comb(int(n),3)):
            raise ValueError("Oracle N3 requires n and E nonnegative integer event counts")
    methods={};valid=[];vectors=[]
    for label,entry in frozen.items():
        saved=entry if isinstance(entry,Mapping) else {"status":"ok","weights":entry}
        vector=saved.get("weights")
        base={"label":label,"calibration_status":saved.get("status","ok"),
              "weight_hash":saved.get("weight_hash",content_hash(vector)),"evaluation_graphs":E,
              "var_cal":saved.get("var_cal"),"var_cal_empirical":saved.get("var_cal_empirical"),
              "calibration_hash":saved.get("calibration_hash"),"anchor_b":anchor_b,
              **{key:saved.get(key) for key in ("covariance_method","calibration_R","moment_set","batch")}}
        sensitivity=bool(saved.get("calibration_only_sensitivity",False))
        if vector is None or saved.get("status","ok")!="ok" or sensitivity:
            methods[label]={**base,"status":"excluded_calibration_only_sensitivity" if sensitivity else "calibration_unavailable",
                "var_eval":None,"validated_information":None,"bias":None,"mse":None,
                "optimism":None,"excess_variance":None,"efficiency":None,
                "variance_ci_low":None,"variance_ci_high":None}
            continue
        w=np.asarray(vector,float)
        if w.shape!=(X.shape[1],) or not np.isfinite(w).all():
            raise ValueError("Frozen contrast has incorrect full dimension/nonfinite weights")
        error=anchor_b-b+(X-g)@w
        var=float(np.var(error,ddof=1)) if E>1 else None
        mean=float(error.mean());mse=float(np.mean(error*error))
        result={**base,"status":"ok" if E>1 else "insufficient_evaluation_graphs",
            "bias":mean,"bias_mcse":None if var is None else math.sqrt(var/E),"mse":mse,"sd":None if var is None else math.sqrt(var),
            "var_eval":var,"sample_variance_divisor":E-1 if E>1 else None,"mse_divisor":E,
            "mse_bias_variance_identity_error":None if var is None else abs(mse-((E-1)/E*var+mean*mean)),
            "validated_information":_ratio(1.,var),"validated_information_is_infinite":var==0,
            "validated_information_is_unbiased":False,"optimism":_ratio(var,base["var_cal"]),
            "complete_count_variance":Vc,"excess_variance_by_subtraction":None if var is None or Vc is None else var-Vc,
            "excess_variance":None if var is None or Vc is None else var-Vc,
            "efficiency":_ratio(Vc,var),"efficiency_is_clipped":False,
            "unit_response_only_at_anchor":True,
            "complete_count_bound_inapplicable_for_changed_b":b!=anchor_b,
            "complete_count_bound_requires_same_nuisance_and_target_anchor":True,
            "excess_and_efficiency_interpretation":"arithmetic diagnostics; unit-response bound applies only at the full frozen anchor",
            "target_response":saved.get("target_response"),"nuisance_response":saved.get("nuisance_response"),
            "contrast_errors":error.tolist(),"linear_outputs":(b+error).tolist()}
        if counts is not None:
            count_error=3*counts/n-b;residual=error-count_error
            rv=float(np.var(residual,ddof=1)) if E>1 else None
            bv=float(np.var(count_error,ddof=1)) if E>1 else None
            cross=float(np.cov(residual,count_error,ddof=1)[0,1]) if E>1 else None
            result.update(residual_errors=residual.tolist(),residual_variance=rv,
                empirical_count_variance=bv,residual_count_covariance=cross,
                empirical_count_residual_identity_error=None if var is None else abs(var-(rv+bv+2*cross)))
        methods[label]=result;valid.append(label);vectors.append(error)
    specs=_comparison_specs(comparisons,list(frozen),confidence)
    errors=np.column_stack(vectors) if vectors else np.empty((E,0))
    variances=np.empty((0,len(valid)));mses=np.empty_like(variances);residual_variances=None
    boot={"draws":draws,"independent_unit":"whole evaluation graph",
        "all_contrasts_share_resamples":True,"weights_refitted":False,
        "conditional_on_saved_calibration_weights":True,"full_training_uncertainty_included":False}
    if draws:
        boot["rng_state_before_hash"]=content_hash(rng.bit_generator.state)
        indices=rng.integers(E,size=(draws,E))
        frequency=np.zeros((draws,E),dtype=np.int32)
        np.add.at(frequency,(np.arange(draws)[:,None],indices),1)
        boot["indices_hash"]=content_hash(indices)
        if return_bootstrap_indices:boot["indices"]=indices.tolist()
        if valid and E>1:
            centered=errors-errors.mean(axis=0)
            means=frequency@centered/E
            variances=(frequency@(centered*centered)-E*means*means)/(E-1)
            # Preserve numerical failures rather than making negative variance 0.
            variances=np.where(variances>=0,variances,np.nan)
            mses=frequency@(errors*errors)/E
            if counts is not None:
                residual=errors-(3*counts/n-b)[:,None]
                residual-=residual.mean(axis=0)
                rm=frequency@residual/E
                residual_variances=(frequency@(residual*residual)-E*rm*rm)/(E-1)
                residual_variances=np.where(residual_variances>=0,residual_variances,np.nan)
        else:
            variances=np.full((draws,len(valid)),np.nan);mses=np.full_like(variances,np.nan)
    for index,label in enumerate(valid):
        methods[label]["variance_bootstrap_interval"]=_interval(variances[:,index],float(confidence))
        methods[label]["mse_bootstrap_interval"]=_interval(mses[:,index],float(confidence))
        methods[label]["variance_ci_low"]=methods[label]["variance_bootstrap_interval"]["low"]
        methods[label]["variance_ci_high"]=methods[label]["variance_bootstrap_interval"]["high"]
    comparisons_out=[]
    for left,right,ci,primary in specs:
        a,z=methods[left],methods[right]
        row={"left":left,"right":right,"confidence":ci,"primary":primary,
             "planned_graph_pairs":E,"weights_refitted":False,"evaluation_hash":evaluation_hash}
        if left not in valid or right not in valid or E<2:
            row.update(status="undefined_contrast_variance",defined_graph_pairs=0,
                       variance_ratio=None,variance_difference=None,
                       ratio_ci_low=None,ratio_ci_high=None,difference_ci_low=None,difference_ci_high=None)
        else:
            i,j=valid.index(left),valid.index(right)
            ratio=_ratio(a["var_eval"],z["var_eval"])
            denominator=variances[:,j]
            br=np.divide(variances[:,i],denominator,out=np.full(len(denominator),np.nan),where=denominator>0)
            row.update(status="ok" if ratio is not None else "zero_reference_variance",
                defined_graph_pairs=E,variance_ratio=ratio,
                variance_difference=a["var_eval"]-z["var_eval"],mse_difference=a["mse"]-z["mse"],
                variance_ratio_interval=_interval(br,ci),
                variance_difference_interval=_interval(variances[:,i]-variances[:,j],ci),
                mse_difference_interval=_interval(mses[:,i]-mses[:,j],ci))
            row.update(ratio_ci_low=row["variance_ratio_interval"]["low"],
                ratio_ci_high=row["variance_ratio_interval"]["high"],
                difference_ci_low=row["variance_difference_interval"]["low"],
                difference_ci_high=row["variance_difference_interval"]["high"])
            if residual_variances is not None:
                row.update(residual_variance_difference=a["residual_variance"]-z["residual_variance"],
                    residual_variance_difference_interval=_interval(residual_variances[:,i]-residual_variances[:,j],ci))
        comparisons_out.append(row)
    return {"status":"completed","methods":methods,"comparisons":comparisons_out,
        "evaluation_graphs":E,"evaluation_hash":evaluation_hash,"population_moment":g.tolist(),"b":b,"anchor_b":anchor_b,
        "complete_count_variance":Vc,"bootstrap":boot,"weights_trained_on_evaluation":False,
        "information_regime":"independent Oracle local-contrast evaluation, not a deployed nonlinear estimator"}


def evaluate_frozen_contrast(weights, eval_moment_matrix, population_moment, b, **kwargs):
    """Single-contrast convenience wrapper with the same no-training contract."""
    return evaluate_frozen_contrasts({"contrast":weights},eval_moment_matrix,population_moment,b,**kwargs)
