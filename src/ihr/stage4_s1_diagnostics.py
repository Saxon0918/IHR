"""Conditional S1e RE3/Oracle fits and exact, cross-term error accounting.

O0 delegates unchanged to the existing graph-only RE3 estimator. O1--O3 are
explicit Oracle diagnostics using the same three moments and public scales.
These fits do not train or select any Stage4 estimator.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from .data import Graph
from .io import content_hash, write_json
from .pooled_moments import (expected_background_degree, fit_pooled_moments,
    network_moments, population_moments, population_moments_jacobian)
from .stage3_types import SharedEstimate
from .stage4_information import nuisance_adjusted_information


def _theta(theta):
    if isinstance(theta, dict):
        values=[theta["alpha"],theta["tau"],theta.get("b",theta.get("kappa3"))]
    else:
        values=theta
    a=np.asarray(values,float)
    if a.shape!=(3,) or not np.isfinite(a).all() or a[1]<0 or a[2]<0:
        raise ValueError("Finite Oracle (alpha,tau,b), tau,b>=0 required")
    return a


def _public_config(config):
    cfg=dict(config or {})
    if cfg.get("mode","MOM-RE3")!="MOM-RE3" or cfg.get("pilot_compatibility",False):
        raise ValueError("S1e uses the existing non-pilot MOM-RE3 target")
    scales=np.asarray(cfg.get("moment_scales",[7.,70.,5.]),float)[:3]
    if scales.shape!=(3,) or not np.array_equal(scales,[7.,70.,5.]):
        raise ValueError("S1e fixes the historical RE3 scales to (7,70,5)")
    cfg.update(mode="MOM-RE3",moment_scales=[7.,70.,5.])
    return cfg


def fit_re3_oracle(graph, oracle_theta, public_config=None, rng=None, *, mode="O1"):
    """Fit a labeled restricted Oracle model; O0 never sees Oracle settings."""
    if mode not in ("O0","O1","O2","O3"):
        raise ValueError("Only O0--O3 are scheduled; O4 is a different target")
    config=_public_config(public_config)
    if mode=="O0":
        return fit_pooled_moments(graph,config,rng)
    if not isinstance(graph,Graph) or graph.n<3:
        raise ValueError("A graph with n>=3 is required")
    started=time.perf_counter();truth=_theta(oracle_theta);n=graph.n
    K=math.comb(n-1,2)
    if truth[2]>K:raise ValueError("Oracle b lies outside the finite-model domain")
    lower=np.asarray(config.get("lower_bounds",[-8.,0.,0.]),float)
    upper=np.asarray(config.get("upper_bounds",[5.,2.5,4.]),float).copy()
    if "max_kappa3" in config:upper[2]=float(config["max_kappa3"])
    if "b_bounds" in config:
        bounds=np.asarray(config["b_bounds"],float)
        if bounds.shape!=(2,):raise ValueError("b_bounds needs two endpoints")
        lower=lower.copy();lower[2],upper[2]=bounds
    upper[2]=min(upper[2],K)
    if lower.shape!=(3,) or upper.shape!=(3,) or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower>=upper) or lower[1]!=0 or lower[2]!=0:
        raise ValueError("The public box must include exact tau=0 and b=0")
    true_x=truth.copy();true_x[0]+=math.log(n-1)
    if np.any(true_x<lower) or np.any(true_x>upper):
        raise ValueError("Oracle parameters must lie within the shared public domain")
    fixed={1:truth[1]} if mode=="O1" else {0:true_x[0]} if mode=="O2" else {0:true_x[0],1:truth[1]}
    order=int(config.get("quadrature_order",64));audit_order=int(config.get("quadrature_audit_order",128))
    scales=np.array([7.,70.,5.]);observed=np.asarray(network_moments(graph)["values"],float)[:3]
    seconds=float(config.get("time_limit",30.))
    if not math.isfinite(seconds) or seconds<=0:raise ValueError("Positive finite fit time limit required")
    max_nfev=int(config.get("max_nfev",150))
    if max_nfev<1:raise ValueError("Positive optimization evaluation budget required")
    deadline=started+seconds;cache={};records=[];solutions=[]
    starts=[np.asarray(s,float) for s in config.get("initializations",[[1.5,.1,.1],[.5,1.,1.],[-1.,1.5,.1],[-2.,2.,2.]])]
    if len(starts)<4 or any(s.shape!=(3,) or not np.isfinite(s).all() for s in starts):
        raise ValueError("At least four finite public initializations required")

    def evaluate(x,endpoint):
        key=(tuple(map(float,x)),bool(endpoint))
        if key not in cache:
            if time.perf_counter()>=deadline:raise TimeoutError("Oracle fit wall budget exhausted")
            cache[key]=population_moments_jacobian(n,-math.inf if endpoint else x[0]-math.log(n-1),x[1],x[2],order)
        return cache[key]

    def optimize(initial,extra,label,endpoint=False):
        x0=np.clip(np.asarray(initial,float),lower,upper)
        held={**fixed,**extra}
        for j,value in held.items():x0[j]=value
        active=[j for j in range(3) if j not in held]
        record={"kind":label,"initial_values":x0.tolist(),"fixed_coordinates":held,
            "zero_background":endpoint,"randomness_used":False,"active_coordinates":active}
        if time.perf_counter()>=deadline:
            record.update(status="not_run_time_limit",converged=False);records.append(record);return
        clock=time.perf_counter();last={}
        def unpack(z):
            x=x0.copy();x[active]=z;return x
        def residual(z):
            x=unpack(z);values,jac=evaluate(x,endpoint);r=(values[:3]-observed)/scales
            last.update(x=x.copy(),values=values.copy(),jac=jac.copy(),residual=r.copy())
            return r
        def derivative(z):
            _,jac=evaluate(unpack(z),endpoint);return jac[:3,active]/scales[:,None]
        try:
            if active:
                fit=least_squares(residual,x0[active],jac=derivative,bounds=(lower[active],upper[active]),
                    max_nfev=max_nfev,xtol=float(config.get("xtol",1e-9)),
                    ftol=float(config.get("ftol",1e-9)),gtol=float(config.get("gtol",1e-9)))
                residual(fit.x)
                record.update(status="ok" if fit.success else "fit_warning",converged=bool(fit.success),
                    reason=str(fit.message),nfev=int(fit.nfev),optimality=float(fit.optimality))
            else:
                residual(np.empty(0));record.update(status="fixed_candidate",converged=True,nfev=1)
        except Exception as exc:
            record.update(status="time_limit" if isinstance(exc,TimeoutError) else "numeric_error",
                converged=False,reason=f"{type(exc).__name__}: {exc}")
        record["wall_seconds"]=time.perf_counter()-clock
        if last:
            r=last["residual"];objective=float(r@r)
            record.update(final_values=last["x"].tolist(),objective=objective,
                residuals=r.tolist(),population_moments=last["values"].tolist(),
                gradient=(2*(last["jac"][:3]/scales[:,None]).T@r).tolist())
            solutions.append((objective,last["x"].copy(),endpoint,record))
        records.append(record)

    base={"mode":mode,"information_regime":"EVAL/ORACLE restricted RE3 diagnostic",
        "oracle_fixed_coordinates":{str(j):float(v) for j,v in fixed.items()},
        "parameter_coordinates":["c=alpha+log(n-1)","tau","b"],
        "parameter_bounds":{"lower":lower.tolist(),"upper":upper.tolist()},
        "moment_scales":scales.tolist(),"raw_moments":observed.tolist(),
        "quadrature_order":order,"quadrature_audit_order":audit_order,
        "objective_type":"sum_squared_scaled_RE3_moment_residuals",
        "same_three_moments_as_O0":True,"oracle_initialization_used":False,
        "fixed_nuisance_makes_target_overidentified":True,"global_optimum_certified":False}
    with threadpool_limits(limits=1):
        for i,initial in enumerate(starts):optimize(initial,{},f"positive_start_{i}")
        initial=min(solutions,key=lambda x:x[0])[1] if solutions else starts[0]
        optimize(initial,{2:0.},"fixed_b_zero")
        if 1 not in fixed:
            optimize(initial,{1:0.},"fixed_tau_zero")
            optimize(initial,{1:0.,2:0.},"fixed_uniform_null")
        if 0 not in fixed:
            optimize(initial,{0:lower[0]},"exact_zero_background",endpoint=True)
        if not solutions:
            return SharedEstimate(n,None,None,None,None,f"RE3-ORACLE-{mode}",
                information_regime="EVAL/ORACLE",diagnostics={**base,"status":"no_fit",
                    "converged":False,"initializations":records,"wall_seconds":time.perf_counter()-started})
        objective,x,endpoint,selected=min(solutions,key=lambda x:x[0])
        alpha=-math.inf if endpoint else float(x[0])-math.log(n-1);tau=float(x[1]);b=float(x[2])
        values,jac=evaluate(x,endpoint);r=(values[:3]-observed)/scales
        audit=population_moments(n,alpha,tau,b,audit_order)
        qerror=np.abs(values[:3]-audit[:3])/scales
        active=[j for j in range(3) if j not in fixed]
        weighted=jac[:3]/scales[:,None];stationarity_x=x.copy();stationarity_upper=upper.copy()
        coordinates="c,tau,b";tol=float(config.get("stationarity_boundary_tolerance",1e-8))
        if not endpoint and 1 in active and x[1]<=tol:
            step=float(config.get("variance_diagnostic_step",1e-5))
            weighted[:,1]=(population_moments(n,alpha,math.sqrt(tau*tau+step),b,order)[:3]-values[:3])/(step*scales)
            stationarity_x[1]=tau*tau;stationarity_upper[1]=upper[1]**2;coordinates="c,v=tau^2,b"
        gradient=2*weighted.T@r;projected=gradient.copy()
        for j in range(3):
            if j in fixed or (stationarity_x[j]<=lower[j]+tol and gradient[j]>0) or (stationarity_x[j]>=stationarity_upper[j]-tol and gradient[j]<0):
                projected[j]=0.
        norm=float(np.linalg.norm(projected,ord=np.inf));stationary=not endpoint and norm<=float(config.get("joint_stationarity_tolerance",1e-6))
        near=[sol for sol in solutions if sol[0]<=objective+float(config.get("near_optimal_objective_tolerance",1e-6))]
        spread=float(max(sol[1][2] for sol in near)-min(sol[1][2] for sol in near))
        singular=np.linalg.svd(weighted[:,active],compute_uv=False)
        weak=bool(endpoint or singular[-1]<float(config.get("identification_singular_tolerance",1e-6)) or spread>float(config.get("weak_b_spread",.25)))
        quad=bool(max(qerror)>float(config.get("quadrature_scaled_tolerance",1e-4)))
        status="weakly_identified" if endpoint else "joint_stationarity_warning" if not stationary else "quadrature_warning" if quad else "weakly_identified" if weak else "ok"
        diagnostics={**base,"status":status,"converged":bool(stationary),
            "optimizer_converged":selected["converged"],"objective":objective,
            "residuals":r.tolist(),"population_moments":values.tolist(),"initializations":records,
            "selected_initialization":selected["kind"],"effective_gradient":gradient.tolist(),
            "joint_stationarity":{"applicable":not endpoint,"coordinates":coordinates,
                "active_coordinates":active,"full_objective_gradient":gradient.tolist(),
                "projected_gradient":projected.tolist(),"projected_gradient_inf_norm":norm,
                "passed":bool(stationary),"global_certificate":False,
                "reason":"zero-background endpoint lacks intensity stationarity certificate" if endpoint else "box first-order check in unfixed coordinates"},
            "quadrature_scaled_error":qerror.tolist(),"quadrature_warning":quad,
            "scaled_jacobian_singular_values":singular.tolist(),"near_optimal_b_spread":spread,
            "near_optimal_solutions":len(near),"weak_identification":weak,
            "boundary":{"b_zero":bool(b<=tol),"tau_zero":bool(tau<=tol),"zero_background":endpoint,
                "upper_b":bool(abs(b-upper[2])<=tol),"upper_tau":bool(abs(tau-upper[1])<=tol),
                "c_box":bool(not endpoint and min(abs(x[0]-lower[0]),abs(x[0]-upper[0]))<=tol)},
            "wall_seconds":time.perf_counter()-started,"wall_budget_exhausted":time.perf_counter()>=deadline}
        return SharedEstimate(n,alpha,tau,b,0. if endpoint else expected_background_degree(n,alpha,tau,order),
            f"RE3-ORACLE-{mode}",information_regime="EVAL/ORACLE",diagnostics=diagnostics)


def decompose_re3_error(n, observed_moments, estimated_theta, oracle_theta, *,
        quadrature_order=128, rcond=1e-10, variance_step=1e-4):
    """Exact finite Taylor remainder accounting, including all b cross terms.

    No local quadratic approximation is needed for the returned identity.
    Nonfinite endpoint parameters or rank failure remain explicitly undefined.
    """
    truth=_theta(oracle_theta);hat=np.asarray(estimated_theta,float);observed=np.asarray(observed_moments,float)[:3]
    base={"identity_is_exact_algebra":True,"is_regular_risk_approximation":False,
        "cross_terms_are_required":True,"quadrature_order":int(quadrature_order),
        "parameter_coordinates":["alpha","v=tau^2" if truth[1]==0 else "tau","b"]}
    if hat.shape!=(3,) or not np.isfinite(hat).all():
        return {**base,"status":"undefined_nonfinite_endpoint","reason":"No finite three-coordinate parameter error at this fitted endpoint"}
    if observed.shape!=(3,) or not np.isfinite(observed).all() or hat[1]<0 or hat[2]<0:
        raise ValueError("Finite RE3 observation and legal fitted parameters required")
    g0,J=population_moments_jacobian(n,*truth,quadrature_order);g0=g0[:3];J=J[:3].copy()
    delta=hat-truth
    if truth[1]==0:
        h=float(variance_step)
        if not math.isfinite(h) or h<=0:raise ValueError("Positive variance derivative step required")
        d1=(population_moments(n,truth[0],math.sqrt(h),truth[2],quadrature_order)[:3]-g0)/h
        d2=(population_moments(n,truth[0],math.sqrt(h/2),truth[2],quadrature_order)[:3]-g0)/(h/2)
        J[:,1]=2*d2-d1;delta[1]=hat[1]**2
        base["variance_derivative_method"]="one-sided Richardson, h and h/2"
        base["variance_derivative_step"]=h
    ghat=population_moments(n,*hat,quadrature_order)[:3]
    e=observed-g0;rfit=observed-ghat;remainder=ghat-g0-J@delta
    scaled=J/np.array([7.,70.,5.])[:,None];singular=np.linalg.svd(scaled,compute_uv=False)
    rank=int(np.sum(singular>float(rcond)*singular[0])) if singular[0]>0 else 0
    base.update(jacobian=J.tolist(),scaled_jacobian_singular_values=singular.tolist(),rank=rank,
        delta=delta.tolist(),observation_error=e.tolist(),fit_residual=rfit.tolist(),taylor_remainder=remainder.tolist(),
        observation_identity_max_error=float(np.max(np.abs(e-(J@delta+remainder+rfit)))))
    if rank<3:return {**base,"status":"undefined_singular_jacobian"}
    linear=np.linalg.solve(scaled,e/np.array([7.,70.,5.]))
    curvature=-np.linalg.solve(scaled,remainder/np.array([7.,70.,5.]))
    fitting=-np.linalg.solve(scaled,rfit/np.array([7.,70.,5.]))
    lb,cb,fb=linear[2],curvature[2],fitting[2]
    terms={"linear_squared":float(lb*lb),"curvature_squared":float(cb*cb),"fit_squared":float(fb*fb),
        "linear_curvature_cross":float(2*lb*cb),"linear_fit_cross":float(2*lb*fb),"curvature_fit_cross":float(2*cb*fb)}
    total=sum(terms.values());true_error=float(delta[2]**2)
    return {**base,"status":"ok","delta_linear":linear.tolist(),"curvature_component":curvature.tolist(),
        "fit_component":fitting.tolist(),"reconstructed_delta":(linear+curvature+fitting).tolist(),
        "reconstruction_max_error":float(np.max(np.abs(delta-linear-curvature-fitting))),
        "b_squared_error_terms":terms,"b_squared_error_terms_sum":total,"b_squared_error":true_error,
        "b_squared_error_identity_error":abs(total-true_error),
        "terms_are_not_an_additive_variance_decomposition":True}


def diagnose_re3_error(graph, historical_fit, oracle_theta, public_config=None):
    """Decompose an existing fit without rerunning or changing its optimization."""
    config=_public_config(public_config)
    fit=historical_fit
    hat=[fit.alpha,fit.tau,fit.kappa3] if isinstance(fit,SharedEstimate) else [fit.get("alpha"),fit.get("tau"),fit.get("kappa3",fit.get("b"))]
    result=decompose_re3_error(graph.n,network_moments(graph)["values"],hat,oracle_theta,
        quadrature_order=int(config.get("quadrature_audit_order",128)))
    quality=fit.diagnostics if isinstance(fit,SharedEstimate) else fit.get("diagnostics",{})
    result.update(fit_status=quality.get("status"),fit_boundary=quality.get("boundary"),
        weak_identification=quality.get("weak_identification"),
        regular_approximation_not_claimed_even_at_boundary=True)
    return result


def _metric(values):
    finite=np.asarray([v for v in values if v is not None and math.isfinite(v)],float)
    if not len(finite):return {"defined":0,"undefined":len(values),"bias":None,"mae":None,"rmse":None,"sd":None}
    mean_square=float(np.mean(finite*finite));N=len(finite)
    mean_se=lambda x:float(np.std(x,ddof=1)/math.sqrt(N)) if N>1 else None
    return {"defined":len(finite),"undefined":len(values)-len(finite),"bias":float(finite.mean()),
        "mae":float(np.mean(np.abs(finite))),"mse":mean_square,"rmse":float(np.sqrt(mean_square)),
        "sd":float(np.std(finite,ddof=1)) if N>1 else None,
        "bias_mcse":mean_se(finite),"mae_mcse":mean_se(np.abs(finite)),
        "mse_mcse":mean_se(finite*finite),
        "mcse_interpretation":"empirical independent-graph standard error on the explicitly defined finite subset; not exact coverage"}


def _term_summary(rows,names):
    """Means and graph-level MCSE on the common algebraically defined subset."""
    selected=[row for row in rows if all(name in row for name in names)]
    means={};se={}
    for name in names:
        x=np.asarray([r[name] for r in selected],float)
        means[name]=float(np.mean(x)) if len(x) else None
        se[name]=float(np.std(x,ddof=1)/math.sqrt(len(x))) if len(x)>1 else None
    return {"defined":len(selected),"undefined":len(rows)-len(selected),"mean":means,"mcse":se,
        "all_terms_share_defined_graph_subset":True,
        "mcse_interpretation":"independent-graph empirical mean standard errors; cross terms preserve dependence"}


def run_error_sources(root,directory,config,version):
    """Run only after the explicit trusted-evidence gate; reuse fixed EVAL prefix."""
    from .stage4_s1_experiments import find_run,load_series,read_gzip,save_gzip,seed_for
    from .stage4_s1_holdout import csv_rows
    root=Path(root);directory=Path(directory)
    C=find_run(root,"s1c_holdout",version["source_sha256"])
    gate=json.loads((C/"holdout_decision_inputs.json").read_text())
    if gate.get("gate_B_eligible_for_S1e") is not True:
        result={"status":"pending","reason":"S1a--c trusted-evidence gate has not passed",
            "fits_run":0,"gate_B_eligible_for_S1e":gate.get("gate_B_eligible_for_S1e"),"O4":"not_scheduled"}
        write_json(directory/"oracle_summary.json",result);return result
    B=find_run(root,"s1b_covariance",version["source_sha256"])
    plan=json.loads((B/"core_plan.json").read_text());rows=[];summaries=[];information={}
    first=config.get("first_evaluation_graphs",30)
    if isinstance(first,bool) or first!=30:raise ValueError("S1e freezes the first 30 EVAL graphs per scene")
    methods=list(config.get("methods",["O0","O1","O2","O3"]))
    if methods!=["O0","O1","O2","O3"]:raise ValueError("S1e requires exactly O0--O3 in fixed order")
    public={**dict(config.get("public_moment_config",{})),"mode":"MOM-RE3",
        "moment_scales":[7.,70.,5.],"time_limit":float(config.get("fit_seconds",30.))}
    _public_config(public)
    for sid,p in plan.items():
        s=p["scenario"]
        if s["tau"] not in (.5,1.5):continue
        series=load_series(B/p["evaluation"]["directory"])
        if series["role"]!="EVAL" or series["R"]<first:raise ValueError("Original independent EVAL prefix required")
        frozen=read_gzip(B/p["calibration"][0]["weights"])
        candidates=[f for f in frozen["fits"].values() if f.get("moment_set")=="RE3" and f.get("covariance_method")=="RAW" and f.get("calibration_R")==500 and f.get("batch",0)==0]
        if len(candidates)!=1:raise ValueError("One fixed main R500 RAW RE3 calibration reference required")
        fit=candidates[0];ix=[0,1,2];J=np.asarray(fit["jacobian"])[ix];S=np.asarray(fit["calibration_covariance"])[np.ix_(ix,ix)]
        information[sid]={mode:nuisance_adjusted_information(J,S,nuisance,2,moment_scales=[7.,70.,5.])
            for mode,nuisance in (("O0",[0,1]),("O1",[0]),("O2",[1]),("O3",[]))}
        information[sid]["interpretation"]="R500 RAW local Oracle working information; different from overidentified nonlinear Oracle fit risk"
        scene_rows=[]
        for rep in range(first):
            original=read_gzip(Path(series["directory"])/"records"/f"{rep:05d}.json.gz")
            graph=Graph(original["graph"]["n"],original["graph"]["edges"])
            if original["role"]!="EVAL" or original["replicate"]!=rep or original["scenario"]!=s:
                raise ValueError("Evaluation record metadata differ from predeclared graph")
            for mi,mode in enumerate(methods):
                seed=seed_for(config["seed"],s,"ORACLE",rep,mi)
                estimate=fit_re3_oracle(graph,s,public,np.random.default_rng(seed),mode=mode)
                decomposition=diagnose_re3_error(graph,estimate,s,public)
                raw={"scenario":s,"replicate":rep,"mode":mode,"fit":asdict(estimate),
                    "decomposition":decomposition,"original_record_hash":content_hash(original),
                    "graph_hash":original["graph_hash"],"evaluation_series_hash":series["evaluation_hash"],
                    "oracle_seed":seed,"graph_is_reused_EVAL":True,"source_sha256":version["source_sha256"]}
                save_gzip(directory/"fits"/sid/f"{rep:05d}_{mode}.json.gz",raw)
                d=estimate.diagnostics;bd=d.get("boundary",{})
                row={**s,"replicate":rep,"mode":mode,"fit_status":d.get("status"),
                    "converged":d.get("converged",False),"optimizer_converged":d.get("optimizer_converged",d.get("converged",False)),
                    "alpha":estimate.alpha,"tau_hat":estimate.tau,"b_hat":estimate.kappa3,
                    "alpha_is_zero_background_endpoint":estimate.alpha==-math.inf,
                    "b_error":None if estimate.kappa3 is None else estimate.kappa3-s["b"],
                    "alpha_error":None if estimate.alpha is None or not math.isfinite(estimate.alpha) else estimate.alpha-s["alpha"],
                    "tau_error":None if estimate.tau is None else estimate.tau-s["tau"],
                    "a_n_error":None if estimate.expected_dyad_degree is None else estimate.expected_dyad_degree-s["a_n"],
                    "objective":d.get("objective"),"wall_seconds":d.get("wall_seconds"),
                    "b_zero":bd.get("b_zero",False),"tau_zero":bd.get("tau_zero",False),"zero_background":bd.get("zero_background",False),
                    "weak_identification":d.get("weak_identification",False),"near_optimal_b_spread":d.get("near_optimal_b_spread"),
                    "decomposition_status":decomposition["status"],"decomposition_error":decomposition.get("reconstruction_max_error"),
                    **decomposition.get("b_squared_error_terms",{})}
                rows.append(row);scene_rows.append(row)
            if (rep+1)%10==0:print(f"S1e {sid}: {rep+1}/{first} original EVAL graphs",flush=True)
        for mode in methods:
            selected=[r for r in scene_rows if r["mode"]==mode]
            b_errors=_metric([r["b_error"] for r in selected])
            terms=_term_summary(selected,("linear_squared","curvature_squared","fit_squared","linear_curvature_cross","linear_fit_cross","curvature_fit_cross"))
            summary={**s,"scenario":s,"true_b":s["b"],"true_tau":s["tau"],"true_alpha":s["alpha"],
                "mode":mode,"planned_graphs":first,"fitted_graphs":len(selected),"b":b_errors,
                "alpha":_metric([r["alpha_error"] for r in selected]),"tau":_metric([r["tau_error"] for r in selected]),
                "a_n":_metric([r["a_n_error"] for r in selected]),
                "b_zero":sum(bool(r["b_zero"]) for r in selected),"zero_background":sum(bool(r["zero_background"]) for r in selected),
                "weak_identification":sum(bool(r["weak_identification"]) for r in selected),
                "nonconverged":sum(not bool(r["converged"]) for r in selected),
                "decomposition_defined":sum(r["decomposition_status"]=="ok" for r in selected),
                "b_squared_error_mean_terms":terms["mean"],"b_squared_error_term_mcse":terms["mcse"],
                "squared_error_terms_defined_graphs":terms["defined"],
                "terms_are_not_independent_variance_contributions":True}
            summaries.append(summary)
    if len(summaries)!=32:raise ValueError("All eight predeclared heterogeneous scenes are required")
    csv_rows(directory/"oracle_fit_summary.csv",rows)
    write_json(directory/"oracle_risk_summary.json",summaries);write_json(directory/"oracle_local_information.json",information)
    result={"status":"completed","scenarios":8,"unique_evaluation_graphs_reused":240,
        "new_independent_graphs":0,"fits_run":len(rows),"methods":methods,"O4":"not_scheduled",
        "gate_B_eligible_for_S1e":True,"original_graph_only_O0_unchanged":True,
        "decomposition_includes_cross_terms":True,"new_Stage4_estimators_trained":0,
        "S2_automatically_authorized":False}
    write_json(directory/"oracle_summary.json",result);return result
