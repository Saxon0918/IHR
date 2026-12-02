"""SIM-CAL covariance estimates and uncorrected local-information audits.

One row is one independently simulated graph. Count-factored estimates use
latent N3 only in this explicit simulation API. No matrix produced here is
automatically the true population covariance; shrinkage remains a working model.
"""
from __future__ import annotations

from copy import deepcopy
import math
from numbers import Integral

import numpy as np
from scipy.stats import norm

from .stage4_information import nuisance_adjusted_information


def _scenario(n,b):
    if isinstance(n,(bool,np.bool_)) or not isinstance(n,Integral) or n<3:
        raise ValueError("n must be an integer >=3")
    n=int(n);b=float(b);K=math.comb(n-1,2)
    if not math.isfinite(b) or not 0<=b<=K:raise ValueError("b is outside [0,K_n]")
    return n,b,K,1-b/K


def _scales(scales,p):
    scales=np.ones(p) if scales is None else np.asarray(scales,float)
    if scales.shape!=(p,) or not np.isfinite(scales).all() or np.any(scales<=0):
        raise ValueError("Moment scales must be positive finite and match columns")
    return scales


def _data(X,N3,n,b):
    n,b,K,q=_scenario(n,b)
    X,N3=np.asarray(X,float),np.asarray(N3,float)
    if X.ndim!=2 or X.shape[0]<2 or X.shape[1]<1 or not np.isfinite(X).all():
        raise ValueError("X must contain at least two finite independent graph rows")
    if N3.shape!=(len(X),) or not np.isfinite(N3).all() or np.any(N3!=np.floor(N3)) or np.any((N3<0)|(N3>math.comb(n,3))):
        raise ValueError("N3 must contain one legal integer latent count per graph")
    if b==0 and np.any(N3!=0):raise ValueError("b=0 is incompatible with positive latent counts")
    if b==K and np.any(N3!=math.comb(n,3)):raise ValueError("b=K_n requires every latent triple")
    return X,N3,n,b,K,q


def _covariance(X):
    centered=X-X.mean(axis=0)
    return centered.T@centered/(len(X)-1)


def covariance_spectrum(covariance,scales=None,*,rcond=1e-10):
    S=np.asarray(covariance,float)
    if S.ndim!=2 or S.shape[0]!=S.shape[1] or not len(S) or not np.isfinite(S).all():
        raise ValueError("Covariance must be finite nonempty square")
    scales=_scales(scales,len(S));rcond=float(rcond)
    if not math.isfinite(rcond) or not 0<rcond<1:raise ValueError("rcond must lie in (0,1)")
    scaled=S/scales[:,None]/scales[None,:]
    symmetric=(scaled+scaled.T)/2
    eigen=np.linalg.eigvalsh(symmetric);singular=np.linalg.svd(symmetric,compute_uv=False)
    spectral=float(singular[0]);threshold=rcond*spectral
    rank=int(np.sum(singular>threshold))
    symmetry_error=float(np.max(np.abs(scaled-scaled.T)))
    symmetric_ok=symmetry_error<=1e-12+rcond*max(spectral,np.finfo(float).tiny)
    if not symmetric_ok:status="not_symmetric"
    elif spectral==0:status="all_zero_variance"
    elif eigen[0]<=0:status="not_positive_definite"
    elif rank<len(S):status="numerically_rank_deficient"
    else:status="ok"
    diagonal=np.diag(symmetric);positive=diagonal>0
    corr={"status":"ok" if positive.all() else "zero_or_negative_variance_columns",
          "positive_variance_indices":np.flatnonzero(positive).tolist(),"eigenvalues":None,"rank":None,"condition_number":None}
    if positive.any():
        idx=np.flatnonzero(positive);d=np.sqrt(diagonal[positive])
        matrix=symmetric[np.ix_(idx,idx)]/d[:,None]/d[None,:]
        ce=np.linalg.eigvalsh(matrix);cs=np.linalg.svd(matrix,compute_uv=False)
        corr.update(eigenvalues=ce.tolist(),rank=int(np.sum(cs>rcond*cs[0])),
            condition_number=float(cs[0]/cs[-1]) if cs[-1]>0 else None,
            full_matrix=bool(positive.all()))
    return {"status":status,"scaled_covariance":scaled,"eigenvalues":eigen.tolist(),
        "minimum_eigenvalue":float(eigen[0]),"spectral_norm":spectral,"singular_values":singular.tolist(),
        "rank":rank,"rank_threshold":threshold,"rcond":rcond,"symmetric":symmetric_ok,
        "symmetry_error":symmetry_error,"positive_definite":bool(symmetric_ok and eigen[0]>0),
        "psd_within_relative_roundoff":bool(symmetric_ok and eigen[0]>=-rcond*max(spectral,np.finfo(float).tiny)),
        "condition_number":float(singular[0]/singular[-1]) if singular[-1]>0 else None,
        "correlation_spectrum":corr,"moment_scales":scales.tolist(),"matrix_projected_or_clipped":False}


def estimate_count_factored_covariance(X,N3,n,b,J,scales=None,*,shrinkages=(.2,.05,.5),
        epsilon_relative=1e-10,rcond=1e-10,target_index=2):
    X,N3,n,b,K,q=_data(X,N3,n,b)
    J=np.asarray(J,float);p=X.shape[1];scales=_scales(scales,p)
    if J.ndim!=2 or J.shape[0]!=p or not np.isfinite(J).all():raise ValueError("J must be finite and match moment columns")
    if isinstance(target_index,bool) or not isinstance(target_index,Integral) or not 0<=target_index<J.shape[1]:raise ValueError("Illegal target index")
    epsilon_relative=float(epsilon_relative)
    shrinkages=tuple(float(x) for x in shrinkages)
    if not math.isfinite(epsilon_relative) or epsilon_relative<0 or any(not math.isfinite(x) or not 0<=x<=1 for x in shrinkages) or len(set(shrinkages))!=len(shrinkages):
        raise ValueError("Invalid explicit shrinkage settings")
    jb=J[:,target_index];Bstar=3*N3/n;Vc=3*b*q/n
    raw=_covariance(X)
    residual=X-Bstar[:,None]*jb[None,:]
    residual_cov=_covariance(residual)
    count_term=Vc*np.outer(jb,jb)
    cf=residual_cov+count_term
    alias=b==0
    if alias:residual_cov=raw;cf=raw
    variants=[]
    def append(method,cov,*,shrinkage=None,epsilon=0.,working=False,alias_of=None,source=None):
        variants.append({"method_id":method,"variant_id":method if shrinkage is None else f"{method}-lambda{shrinkage:g}",
            "lambda":shrinkage,"epsilon_scaled":epsilon,"covariance":cov,
            "covariance_scaled":cov/scales[:,None]/scales[None,:],
            "spectral":covariance_spectrum(cov,scales,rcond=rcond),"working_covariance":working,
            "unbiased_for_population_covariance":not working,
            "unbiasedness_requires_fixed_correct_jb":method.startswith("CF"),
            "alias_of":alias_of,"shrinkage_source":source})
    append("RAW",raw)
    append("CF-COV",cf,alias_of="RAW" if alias else None)
    raw_scaled=raw/scales[:,None]/scales[None,:]
    res_scaled=residual_cov/scales[:,None]/scales[None,:]
    term_scaled=count_term/scales[:,None]/scales[None,:]
    for lam in shrinkages:
        mean_raw=float(np.mean(np.diag(raw_scaled)));mean_res=float(np.mean(np.diag(res_scaled)))
        eps_raw=epsilon_relative*mean_raw;eps_res=epsilon_relative*mean_res
        sr=(1-lam)*raw_scaled+lam*np.diag(np.diag(raw_scaled))+eps_raw*np.eye(p)
        cr=(1-lam)*res_scaled+lam*np.diag(np.diag(res_scaled))+eps_res*np.eye(p)
        raw_work=sr*scales[:,None]*scales[None,:]
        cf_work=(cr+term_scaled)*scales[:,None]*scales[None,:]
        if alias:cf_work=raw_work
        append("RAW-SHRINK",raw_work,shrinkage=lam,epsilon=eps_raw,working=True,source="raw sample covariance")
        append("CF-SHRINK",cf_work,shrinkage=lam,epsilon=eps_res,working=True,
            alias_of=f"RAW-SHRINK-lambda{lam:g}" if alias else None,source="count residual sample covariance before adding analytic rank-one term")
    return {"status":"complete","raw":raw,"cf":cf,"residual_covariance":residual_cov,
        "residual_rows":residual,"complete_count_covariance":count_term,"complete_variance":Vc,
        "jb":jb,"variants":variants,"independent_graphs":len(X),"ddof":1,
        "moment_scales":scales.tolist(),"epsilon_relative":epsilon_relative,"shrinkages":list(shrinkages),
        "b_zero_cf_aliases_raw":alias,"cf_is_independent_improvement_at_null":False,
        "count_term_psd_property_is_not_independent_validation":True,
        "analytic_jb_assumed_fixed_and_audited":True,"information_regime":"SIM-CAL",
        "latent_counts_are_target_graph_inputs":False,"matrices_are_estimates_not_true_covariance":True,
        "sample_count_mean":float(N3.mean()),"expected_count_mean":n*b/3,
        "sample_count_variance":float(np.var(N3,ddof=1)),"expected_count_variance":n*b*q/3}


def audit_information_bound(J,S,n,b,scales=None,*,nuisance_indices=(0,1),target_index=2,
        rcond=1e-10,bound_relative_tolerance=1e-10,null_log_bound=None,alpha=None,tau=None):
    n,b,K,q=_scenario(n,b)
    bound_relative_tolerance=float(bound_relative_tolerance)
    if not math.isfinite(bound_relative_tolerance) or bound_relative_tolerance<0:
        raise ValueError("bound_relative_tolerance must be finite and nonnegative")
    J,S=np.asarray(J,float),np.asarray(S,float)
    if J.ndim!=2 or not np.isfinite(J).all() or S.shape!=(J.shape[0],J.shape[0]):raise ValueError("J/covariance dimensions disagree")
    scales=_scales(scales,len(S));spectral=covariance_spectrum(S,scales,rcond=rcond)
    known=nuisance_adjusted_information(J,S,[],target_index,moment_scales=scales,rcond=rcond)
    adjusted=nuisance_adjusted_information(J,S,list(nuisance_indices),target_index,moment_scales=scales,rcond=rcond)
    bound=None;log_bound=None;coefficient=None
    if 0<b<K:
        coefficient=3*b*q/n
        log_bound=math.log(n)-math.log(3)-math.log(b)-math.log(q)
        bound=math.exp(log_bound) if log_bound<=math.log(np.finfo(float).max) else math.inf
        bound_status="interior_complete_data_bound";bound_kind="complete_latent_information"
    elif b==0:
        if null_log_bound is None and alpha is not None and tau is not None:
            from .stage4_s1_scores import null_score_upper_log
            null_log_bound=null_score_upper_log(n,alpha,tau)
        if null_log_bound is None:
            bound_status="null_bound_not_supplied";bound_kind="null_observed_U_score_upper"
        else:
            log_bound=float(null_log_bound)
            if not math.isfinite(log_bound):raise ValueError("A null log bound must be finite")
            bound=math.exp(log_bound) if log_bound<=math.log(np.finfo(float).max) else math.inf
            coefficient=math.exp(-log_bound) if -log_bound<=math.log(np.finfo(float).max) else math.inf
            bound_status="one_sided_null_upper";bound_kind="null_observed_U_score_upper"
    else:bound_status="saturated_triple_boundary_not_regular";bound_kind=None
    gap=None
    if coefficient is not None:
        jb=J[:,target_index]/scales
        if math.isfinite(coefficient):
            matrix=(spectral["scaled_covariance"]+spectral["scaled_covariance"].T)/2-coefficient*np.outer(jb,jb)
            eigen=np.linalg.eigvalsh(matrix);denom=max(spectral["spectral_norm"],np.finfo(float).tiny)
            relative=float(max(0.,-eigen[0])/denom)
            gap={"matrix_scaled":matrix,"eigenvalues":eigen.tolist(),"minimum_eigenvalue":float(eigen[0]),
                "relative_negative":relative,"normalizing_spectral_norm":spectral["spectral_norm"],
                "psd_within_relative_roundoff":bool(relative<=bound_relative_tolerance),
                "raw_covariance_symmetric":spectral["symmetric"],"matrix_projected_or_clipped":False}
        else:gap={"status":"bound_reciprocal_overflow","matrix_scaled":None}
    def compare(result):
        value=result["information"]
        if value is None or bound is None:return {"ratio":None,"exceeds_bound":None,"predicted_sd":None}
        ratio=math.exp(math.log(value)-log_bound) if math.log(value)-log_bound<math.log(np.finfo(float).max) else math.inf
        return {"ratio":ratio,"exceeds_bound":bool(ratio>1+bound_relative_tolerance),
                "predicted_sd":math.sqrt(result["estimated_variance"])}
    return {"status":"complete","n":n,"b":b,"raw_spectral":spectral,"known":known,"adjusted":adjusted,
        "complete_bound":bound if 0<b<K else None,"complete_variance":3*b*q/n if 0<b<K else None,
        "bound":bound,"log_bound":log_bound,"bound_status":bound_status,"bound_kind":bound_kind,
        "bound_float_overflow":bool(bound is not None and math.isinf(bound)),
        "bound_reciprocal_underflow":bool(coefficient==0) if coefficient is not None else False,
        "complete_data_sd":math.sqrt(3*b*q/n) if 0<b<K else None,
        "known_bound_audit":compare(known),"adjusted_bound_audit":compare(adjusted),"psd_gap":gap,
        "J":J,"covariance":S,"moment_scales":scales.tolist(),
        "bound_relative_tolerance":bound_relative_tolerance,"information_regime":"SIM-CAL/ORACLE-AUDIT",
        "provided_covariance_is_not_automatically_true":True,"information_clipped_to_bound":False}


def score_covariance_audit(X,N3,n,b,jb,*,bootstrap_draws=0,rng=None,confidence=.95):
    X,N3,n,b,K,q=_data(X,N3,n,b);jb=np.asarray(jb,float)
    if jb.shape!=(X.shape[1],) or not np.isfinite(jb).all():raise ValueError("jb must match finite moment columns")
    if b in (0,K):
        return {"status":"boundary_not_applicable","reason":"Complete score needs interior b; use forced insertion at zero",
                "information_regime":"SIM-CAL","independent_graphs":len(X),"is_exact_validation":False}
    if not math.isfinite(confidence) or not 0<confidence<1:raise ValueError("confidence must lie in (0,1)")
    if isinstance(bootstrap_draws,bool) or not isinstance(bootstrap_draws,Integral) or bootstrap_draws<0:raise ValueError("bootstrap_draws must be nonnegative integer")
    if bootstrap_draws and rng is None:raise ValueError("Bootstrap requires an explicit reproducible rng")
    R=len(X);Vc=3*b*q/n;score=(N3-n*b/3)/(b*q);Bstar=3*N3/n
    xc=X-X.mean(axis=0);sc=score-score.mean();bc=Bstar-Bstar.mean()
    contribution_s=R/(R-1)*xc*sc[:,None];contribution_b=R/(R-1)*xc*bc[:,None]
    cov_s=contribution_s.mean(axis=0);cov_b=contribution_b.mean(axis=0)
    influence_s=contribution_s-cov_s;influence_b=contribution_b-cov_b
    se_s=influence_s.std(axis=0,ddof=1)/math.sqrt(R);se_b=influence_b.std(axis=0,ddof=1)/math.sqrt(R)
    critical=float(norm.ppf((1+confidence)/2))
    bootstrap=None
    if bootstrap_draws:
        state=deepcopy(rng.bit_generator.state);draws_s=[];draws_b=[]
        for _ in range(bootstrap_draws):
            idx=rng.integers(R,size=R);xx=X[idx]-X[idx].mean(axis=0)
            ss=score[idx]-score[idx].mean();bb=Bstar[idx]-Bstar[idx].mean()
            draws_s.append(xx.T@ss/(R-1));draws_b.append(xx.T@bb/(R-1))
        ds,db=np.asarray(draws_s),np.asarray(draws_b);tail=(1-confidence)/2
        bootstrap={"draws":int(bootstrap_draws),"rng_state_before":state,
            "score_covariance_replicates":ds,"count_covariance_replicates":db,
            "score_covariance_mcse":ds.std(axis=0,ddof=1) if bootstrap_draws>1 else None,
            "count_covariance_mcse":db.std(axis=0,ddof=1) if bootstrap_draws>1 else None,
            "score_covariance_interval":np.quantile(ds,[tail,1-tail],axis=0),
            "count_covariance_interval":np.quantile(db,[tail,1-tail],axis=0),
            "resampling_unit":"independent graph row; common indices for all components"}
    return {"status":"complete","covariance_X_score":cov_s,"expected_covariance_X_score":jb,
        "covariance_X_count_estimate":cov_b,"expected_covariance_X_count_estimate":Vc*jb,
        "score_covariance_error":cov_s-jb,"count_covariance_error":cov_b-Vc*jb,
        "score_covariance_mcse":se_s,"count_covariance_mcse":se_b,
        "score_covariance_interval":np.vstack([cov_s-critical*se_s,cov_s+critical*se_s]),
        "count_covariance_interval":np.vstack([cov_b-critical*se_b,cov_b+critical*se_b]),
        "influence_functions":{"score_covariance":influence_s,"count_covariance":influence_b},
        "mcse_method":"first-order graph-level influence function; approximate, especially with heavy tails",
        "confidence":confidence,"bootstrap":bootstrap,"independent_graphs":R,"ddof":1,
        "score_mean":float(score.mean()),"score_mean_mcse":float(score.std(ddof=1)/math.sqrt(R)),
        "score_variance":float(score.var(ddof=1)),"expected_score_variance":n/(3*b*q),
        "two_covariance_checks_are_algebraically_linked":True,
        "sample_linear_identity_max_error":float(np.max(np.abs(cov_b-Vc*cov_s))),
        "information_regime":"SIM-CAL","is_exact_validation":False,
        "simultaneous_coverage_guaranteed":False,"statistical_unit":"independent simulated graph"}
