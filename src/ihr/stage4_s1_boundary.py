"""S1d boundary diagnostics with explicit reuse and conditional-stratum roles.

Only the direct series are iid performance graphs. Fixed-count and b-specific
tail libraries are conditional simulation resources, never extra iid repeats.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from .io import content_hash,sha256_file,write_json
from .stage4_s1_experiments import (find_run,generate_series,load_series,
    read_gzip,save_gzip,scenario,seed_for)
from .stage4_s1_simulation import population_diagnostic,SCALES
from .stage4_s1_contrasts import MOMENT_SETS,evaluate_frozen_contrasts
from .stage4_s1_covariance import audit_information_bound
from .stage4_s1_core import _brief
from .stage4_s1_scores import null_score_upper_log
from .stage4_s1_strata import (common_kmax,binomial_stratum_weights,
    stratified_covariance,covariance_right_derivative,bootstrap_covariance_right_derivative)
from .stage4_s1_holdout import csv_rows


def boundary_grid(n,config):
    """Deduplicate the frozen lambda and fixed-b grids before any outcomes."""
    points=[]
    for source,values in (("lambda3",config["lambda3"]),("fixed_b",config["fixed_b"])):
        for value in values:
            b=3*float(value)/n if source=="lambda3" else float(value)
            same=next((p for p in points if math.isclose(p["b"],b,rel_tol=1e-13,abs_tol=1e-15)),None)
            label={"coordinate":source,"value":float(value)}
            if same is None:points.append({"b":b,"lambda3":n*b/3,"sources":[label]})
            else:same["sources"].append(label)
    for p in points:
        critical=any(math.isclose(p["lambda3"],float(x),rel_tol=1e-13,abs_tol=1e-15) for x in config["critical_lambda"])
        p["planned_direct_R"]=int(config["critical_lambda_R"] if critical else config["direct_R"])
        p["stratified_target"]=p["lambda3"]<=5+1e-12
    return sorted(points,key=lambda p:p["b"])


def mixture_power_upper(n,b,level=.05):
    """Rare-event mixture test-power upper bound, never measured test power."""
    K=math.comb(n-1,2);M=math.comb(n,3);pi=b/K
    if not 0<=pi<=1 or not 0<level<1:raise ValueError("Illegal b or test level")
    logp0=-math.inf if pi==1 else M*math.log1p(-pi)
    return {"level":level,"log_probability_no_triples":logp0,
        "probability_no_triples":math.exp(logp0),
        "power_upper":-math.expm1(math.log1p(-level)+logp0),
        "is_actual_COND_power":False,"is_theoretical_upper_bound":True}


def _describe(values):
    x=np.asarray(values,float)
    if not len(x):return {"count":0,"mean":None,"variance":None,"mse":None,"quantiles":None,"skewness":None}
    centered=x-x.mean();second=float(np.mean(centered**2))
    return {"count":len(x),"mean":float(x.mean()),"variance":float(x.var(ddof=1)) if len(x)>1 else None,
        "mse":float(np.mean(x*x)),"quantiles":np.quantile(x,[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist(),
        "quantile_probabilities":[0,.01,.05,.25,.5,.75,.95,.99,1],
        "skewness":float(np.mean(centered**3)/second**1.5) if second>0 else None}


def _cov(X):return np.atleast_2d(np.cov(X,rowvar=False,ddof=1))


def _series_source(series):
    return {k:series.get(k) for k in ("id","directory","role","R","batch","matrix_sha256","source_sha256")}


def _combine(parts,s):
    arrays={key:np.concatenate([p[key] for p in parts]) for key in
        ("X","N3","mass_total","mass_true","mass_false","graph_hashes","truth_hashes","seeds")}
    origins=[_series_source(p) for p in parts]
    return {**arrays,"R":len(arrays["X"]),"scenario":s,"sources":origins,
        "evaluation_hash":content_hash(origins),"independent_unit":"whole iid graph",
        "id":content_hash(origins),"originals_reused_without_regeneration":True}


def _core_entry(plan,n,tau,b):
    found=[(sid,p) for sid,p in plan.items() if p["scenario"]["n"]==n and p["scenario"]["tau"]==tau and p["scenario"]["b"]==b]
    if len(found)!=1:raise ValueError("Exactly one frozen core scenario required")
    return found[0]


def _anchor_fits(B,entry,config):
    cal=next((c for c in entry["calibration"] if c["batch"]==0),None)
    if cal is None or sha256_file(B/cal["weights"])!=cal["weights_sha256"]:
        raise ValueError("Frozen anchor calibration file changed or missing")
    result=read_gzip(B/cal["weights"]);fits={}
    for name in config["anchor_sets"]:
        candidates=[f for f in result["fits"].values() if f.get("moment_set")==name and
            f.get("covariance_method")==config["anchor_covariance"] and
            f.get("calibration_R")==config["anchor_R"] and f.get("batch",0)==0]
        if len(candidates)!=1:raise ValueError("Missing unique frozen boundary contrast")
        fits[name]=candidates[0]
    return fits,{"path":str(B/cal["weights"]),"sha256":cal["weights_sha256"]}


def _matrix_summary(samples):
    X=np.asarray(samples,float)
    return {"mean":X.mean(0),"covariance":_cov(X),"R":len(X)}


def _direct_uncertainty(X,draws,rng):
    matrices=np.asarray([_cov(X[rng.integers(len(X),size=len(X))]) for _ in range(draws)])
    return {"draws":draws,"covariance_sem":matrices.std(0,ddof=1),
        "covariance_interval":np.quantile(matrices,[.025,.975],axis=0),
        "resampling_unit":"whole independent iid graph","conditional_strata_pooled":False}


def _stratified(fixed,tail,weights):
    probabilities=[];samples=[];labels=[]
    for k,weight in enumerate(weights["fixed_weights"]):
        if weight>0:probabilities.append(weight);samples.append(fixed[k]["X"]);labels.append(str(k))
    if weights["tail_weight"]>0:
        if tail is None:raise ValueError("Positive target-specific tail requires its own sample")
        probabilities.append(weights["tail_weight"]);samples.append(tail["X"]);labels.append("tail")
    summary=[_matrix_summary(x) for x in samples]
    result=stratified_covariance(probabilities,[a["mean"] for a in summary],
        [a["covariance"] for a in summary],[a["R"] for a in summary])
    return result,labels


def _stratum_bootstrap(fixed,tail,weights,J,s,draws,fixed_seed,tail_seed,scales,options):
    # Reset the same fixed-library stream for every target b: shared strata
    # remain correlated, while each b gets an independent tail stream.
    fixed_rng=np.random.default_rng(fixed_seed);tail_rng=np.random.default_rng(tail_seed)
    positive=[k for k,p in enumerate(weights["fixed_weights"]) if p>0]
    probabilities=[weights["fixed_weights"][k] for k in positive]
    if weights["tail_weight"]>0:probabilities.append(weights["tail_weight"])
    plugin=[];corrected=[];information={f"{method}|{name}":[] for method in ("STRAT-PLUGIN","STRAT-CORRECTED") for name in ("RE3","EXT5-C10")}
    index_hashes=[]
    for _ in range(draws):
        summaries=[];draw_indices=[]
        for k in sorted(fixed):
            X=fixed[k]["X"];ix=fixed_rng.integers(len(X),size=len(X));draw_indices.append(ix)
            if k in positive:summaries.append(_matrix_summary(X[ix]))
        if weights["tail_weight"]>0:
            X=tail["X"];ix=tail_rng.integers(len(X),size=len(X));summaries.append(_matrix_summary(X[ix]))
        index_hashes.append(content_hash(draw_indices))
        estimate=stratified_covariance(probabilities,[z["mean"] for z in summaries],
            [z["covariance"] for z in summaries],[z["R"] for z in summaries])
        plugin.append(estimate["plugin"]);corrected.append(estimate["corrected"])
        for method,key in (("STRAT-PLUGIN","plugin"),("STRAT-CORRECTED","corrected")):
            for name in ("RE3","EXT5-C10"):
                ix=MOMENT_SETS[name];audit=audit_information_bound(J[ix],estimate[key][np.ix_(ix,ix)],s["n"],s["b"],scales[ix],**options)
                information[f"{method}|{name}"].append(_brief(audit))
    return {"draws":draws,"plugin_covariance_sem":np.std(plugin,axis=0,ddof=1),
        "corrected_covariance_sem":np.std(corrected,axis=0,ddof=1),
        "plugin_covariance_interval":np.quantile(plugin,[.025,.975],axis=0),
        "corrected_covariance_interval":np.quantile(corrected,[.025,.975],axis=0),
        "information_records":information,"fixed_library_seed":fixed_seed,"tail_seed":tail_seed,
        "fixed_library_indices_hash":content_hash(index_hashes),
        "resampling_unit":"whole graph within each independent conditional stratum",
        "fixed_library_resampling_shared_across_b":True,"strata_are_not_pooled_iid_graphs":True}


def _mass(s,series,reference):
    formula=reference["formula_C"];rows=[];details={};count_mass=3*series["N3"]/s["n"]
    for j,m in enumerate(formula["ms"]):
        total,true,false=(np.asarray(series[f"mass_{key}"])[:,j] for key in ("total","true","false"))
        t,f=float(true.sum()),float(false.sum());den=float(total.sum());latent=float(count_mass.sum())
        expected_true=float(formula["true"][j]);expected_false=float(formula["false"][j])
        row={**s,"lambda3":s["n"]*s["b"]/3,"m":int(m),"R":len(total),
            "mean_total":float(total.mean()),"mean_true":float(true.mean()),"mean_false":float(false.mean()),
            "sem_total":float(total.std(ddof=1)/math.sqrt(len(total))),
            "sem_true":float(true.std(ddof=1)/math.sqrt(len(true))),"sem_false":float(false.std(ddof=1)/math.sqrt(len(false))),
            "expected_total":float(formula["total"][j]),"expected_true":expected_true,"expected_false":expected_false,
            "pooled_precision":t/den if den>0 else None,"false_true_ratio":f/t if t>0 else None,
            "true_retention":t/latent if s["b"]>0 and latent>0 else None,
            "expected_true_retention":expected_true/s["b"] if s["b"]>0 else None,
            "expected_false_true_ratio":expected_false/expected_true if expected_true>0 else None,
            "zero_event_graphs":int(np.sum(series["N3"]==0)),"zero_weighted_total_graphs":int(np.sum(total==0)),
            "all_direct_graphs_retained":True}
        rows.append(row)
        precision=[float(a/c) if c>0 else None for a,c in zip(true,total)]
        retention=[float(a/c) if c>0 and s["b"]>0 else None for a,c in zip(true,count_mass)]
        details[str(m)]={"summary":row,"per_graph_precision":precision,"per_graph_true_retention":retention,
            "total":total,"true":true,"false":false,"N3":series["N3"]}
    return rows,details


def _risk(s,series,reference,anchor,anchor_ref,fits,config,seed):
    same=s["b"]==anchor
    result=evaluate_frozen_contrasts(fits,series["X"],anchor_ref["values"],s["b"],anchor_b=anchor,
        n=s["n"],N3=series["N3"] if same else None,comparisons=[(k,"RE3") for k in fits if k!="RE3"],
        bootstrap_draws=config["bootstrap_draws"],rng=np.random.default_rng(seed),evaluation_hash=series["evaluation_hash"])
    J=np.asarray(reference["jacobian"]);current=np.asarray(reference["values"]);g0=np.asarray(anchor_ref["values"]);rows=[]
    Vc=3*s["b"]*(1-s["b"]/math.comb(s["n"]-1,2))/s["n"]
    for name,method in result["methods"].items():
        base={**s,"lambda3":s["n"]*s["b"]/3,"anchor_b":anchor,"moment_set":name,
            "R":len(series["X"]),"status":method["status"],"var_eval":method.get("var_eval"),
            "bias":method.get("bias"),"mse":method.get("mse"),"weight_hash":fits[name].get("weight_hash"),
            "zero_event_graphs":int(np.sum(series["N3"]==0)),"positive_event_graphs":int(np.sum(series["N3"]>0))}
        if method["status"]!="ok":rows.append(base);continue
        w=np.asarray(fits[name]["weights"]);linear=np.asarray(method["linear_outputs"]);clipped=np.maximum(0,linear)
        response=float(w@J[:,2]);analytic_bias=float(anchor-s["b"]+w@(current-g0))
        clipped_error=clipped-s["b"];clip=_describe(clipped_error)
        response_bound=Vc*response**2 if s["b"]>0 else None
        method.update(analytic_bias=analytic_bias,current_target_response=response,
            current_complete_score_variance_lower_bound=response_bound,
            current_score_bound_status="interior_complete_score_response_bound" if s["b"]>0 else "null_requires_separate_one_sided_bound",
            current_response_adjusted_excess=method["var_eval"]-response_bound if response_bound is not None else None,
            clipped_errors=clipped_error.tolist(),clipped_summary=clip,
            linear_summary=_describe(linear),clipped_outputs=clipped.tolist(),
            zero_event_distribution={"linear":_describe(linear[series["N3"]==0]),"clipped":_describe(clipped[series["N3"]==0])},
            positive_event_distribution={"linear":_describe(linear[series["N3"]>0]),"clipped":_describe(clipped[series["N3"]>0])},
            clipping_uses_true_parameter=False,weights_unchanged=True)
        rows.append({**base,"analytic_bias":analytic_bias,"current_target_response":response,
            "current_complete_score_variance_lower_bound":response_bound,
            "clipped_bias":clip["mean"],"clipped_mse":clip["mse"],"clipped_variance":clip["variance"],
            "negative_linear_fraction":float(np.mean(linear<0))})
    return result,rows


def _overlap(null,current):
    # Fixed shared bins, with two unbounded terminal bins, retain every output.
    interior=np.linspace(-2.,3.,101);bins=np.r_[-np.inf,interior,np.inf]
    a=np.histogram(null,bins)[0]/len(null);b=np.histogram(current,bins)[0]/len(current)
    return {"histogram_overlap":float(np.minimum(a,b).sum()),"histogram_TV":float(np.abs(a-b).sum()/2),
        "KS_distance":float(ks_2samp(null,current).statistic),"interior_bin_edges":interior,
        "terminal_bins":"negative and positive infinity","all_outputs_retained":True,
        "is_exact_TV":False,"is_actual_test_power":False,"descriptive_and_bin_dependent":True}


def _archive_evaluation_count(B,plan):
    directories={p["evaluation"]["directory"] for p in plan.values()}
    return sum(int(json.loads((B/name/"series_manifest.json").read_text())["R"]) for name in directories)


def run_boundary(root,directory,config,version):
    directory=Path(directory);B=find_run(root,"s1b_covariance",version["source_sha256"])
    plan=json.loads((B/"core_plan.json").read_text());core_refs=json.loads((B/"population_references.json").read_text())
    insertion_file=B/"insertion_audit.json"
    insertion_audits=json.loads(insertion_file.read_text()) if insertion_file.exists() else {}
    covariance_rows=[];risk_rows=[];mass_rows=[];overlap_rows=[];new_iid=0;new_fixed=0;new_tail=0;reused=0;all_sources={};derivatives={};perturbations=[]
    draws=int(config["stratum_bootstrap_draws"])
    if draws<2:raise ValueError("At least two prespecified stratum bootstrap draws required")
    for n in config["n"]:
        n=int(n);tau=float(config["tau"]);grid=boundary_grid(n,config);anchors={};anchor_refs={};anchor_sources={}
        for anchor in config["anchors"]:
            sid,entry=_core_entry(plan,n,tau,float(anchor));anchor_refs[float(anchor)]=core_refs[sid]
            anchors[float(anchor)],anchor_sources[float(anchor)]=_anchor_fits(B,entry,config)
        low_b=[p["b"] for p in grid if p["stratified_target"]];cut=common_kmax(n,low_b,config["tail_tolerance"]);kmax=cut["k_max"]
        s0=scenario(n,tau,0.);fixed={};library={}
        for k in range(kmax+1):
            z=generate_series(directory,s0,"STRAT",config["stratum_R"],config,version,batch=k,fixed_count=k,
                smoke_prefix_R=config["smoke_prefix_R"] if n==100 else None)
            if np.any(z["N3"]!=k):raise RuntimeError("Fixed-count stratum support violation")
            fixed[k]=z;new_fixed+=len(z["X"]);library[str(k)]={**_series_source(z),"N3":z["N3"],"conditional_count":k}
        save_gzip(directory/"boundary"/str(n)/"fixed_library.json.gz",{"cut":cut,"strata":library,
            "same_library_reused_across_b":True,"counts_are_not_iid_performance_graphs":True})
        z0,z1=fixed[0]["X"],fixed[1]["X"]
        derivative=covariance_right_derivative(n,z0.mean(0),z1.mean(0),_cov(z0),_cov(z1),len(z0),len(z1))
        derivative["bootstrap"]=bootstrap_covariance_right_derivative(n,z0,z1,
            np.random.default_rng(seed_for(config["seed"],s0,"BOOT",0,batch=7000)),draws)
        jb0=np.asarray(anchor_refs[0.]["jacobian"])[:,2];sem=derivative["jb_sem"]
        derivative.update(analytic_jb0=jb0,jb_error=derivative["jb"]-jb0,
            jb_z=np.divide(derivative["jb"]-jb0,sem,out=np.full(9,np.nan),where=sem>0),
            standardized_corrected=derivative["corrected"]/SCALES[:,None]/SCALES[None,:])
        null_sid,_=_core_entry(plan,n,tau,0.)
        if null_sid in insertion_audits:
            insertion=insertion_audits[null_sid]
            difference=derivative["jb"]-np.asarray(insertion["mean"])
            difference_sem=np.sqrt(sem**2+np.asarray(insertion["mcse"])**2)
            derivative["independent_forced_insertion_comparison"]={"audit":insertion,
                "difference":difference,"difference_mcse":difference_sem,
                "difference_z":np.divide(difference,difference_sem,out=np.full(9,np.nan),where=difference_sem>0),
                "source":str(insertion_file),"source_sha256":sha256_file(insertion_file),
                "strata_and_insertion_backgrounds_independent":True}
        else:derivative["independent_forced_insertion_comparison"]={"status":"source_not_available"}
        derivatives[str(n)]=derivative;save_gzip(directory/"boundary"/str(n)/"right_derivative.json.gz",derivative)
        null_outputs={};n_sources=[]
        for point in grid:
            s=scenario(n,tau,point["b"]);b=s["b"];source=[]
            if b in (0.,1.):
                sid,entry=_core_entry(plan,n,tau,b);old=load_series(B/entry["evaluation"]["directory"])
                source.append(old);reused+=len(old["X"])
                if b==0 and len(old["X"])<point["planned_direct_R"]:
                    extra=generate_series(directory,s,"BOUNDARY",point["planned_direct_R"]-len(old["X"]),config,version,batch=99)
                    source.append(extra);new_iid+=len(extra["X"])
                reference=core_refs[sid]
            else:
                fresh=generate_series(directory,s,"BOUNDARY",point["planned_direct_R"],config,version)
                source.append(fresh);new_iid+=len(fresh["X"]);reference=population_diagnostic(n,s["alpha"],tau,b)
            if reference["status"]!="ok":raise RuntimeError("Boundary population integration warning")
            direct=_combine(source,s);X=direct["X"];S=_cov(X);J=np.asarray(reference["jacobian"])
            options={"null_log_bound":null_score_upper_log(n,s["alpha"],tau) if b==0 else None}
            covariance_sources={"direct":S};mean_sources={"direct":X.mean(0)};stratum=None;tail=None;weights=None;stratum_uncertainty=None
            if point["stratified_target"]:
                weights=binomial_stratum_weights(n,b,kmax)
                if weights["tail_status"]=="underflow_warning":raise FloatingPointError("Positive tail cannot be silently dropped")
                if weights["tail_weight"]>0:
                    tail=generate_series(directory,s,"TAIL",config["tail_R"],config,version,tail=kmax)
                    if np.any(tail["N3"]<=kmax):raise RuntimeError("Tail support violation")
                    new_tail+=len(tail["X"])
                stratum,labels=_stratified(fixed,tail,weights)
                covariance_sources.update({"STRAT-PLUGIN":stratum["plugin"],"STRAT-CORRECTED":stratum["corrected"]})
                mean_sources.update({"STRAT-PLUGIN":stratum["mean"],"STRAT-CORRECTED":stratum["mean"]})
                stratum_uncertainty=_stratum_bootstrap(fixed,tail,weights,J,s,draws,
                    seed_for(config["seed"],s0,"BOOT",0,batch=5000),seed_for(config["seed"],s,"BOOT",0,batch=6000),SCALES,options)
            direct_uncertainty=_direct_uncertainty(X,draws,np.random.default_rng(seed_for(config["seed"],s,"BOOT",0,batch=8000)))
            audits={}
            for method,matrix in covariance_sources.items():
                audits[method]={}
                for name,ix in MOMENT_SETS.items():
                    audit=audit_information_bound(J[ix],matrix[np.ix_(ix,ix)],n,b,SCALES[ix],**options);audits[method][name]=audit
                    variance_sem=(direct_uncertainty["covariance_sem"] if method=="direct" else
                        stratum_uncertainty["plugin_covariance_sem"] if method=="STRAT-PLUGIN" else stratum_uncertainty["corrected_covariance_sem"])
                    mean_sem=np.sqrt(np.diag(S)/len(X)) if method=="direct" else stratum["mean_sem"]
                    covariance_rows.append({**s,"lambda3":point["lambda3"],"source":method,"moment_set":name,
                        "R_direct":len(X),"stratum_R":config["stratum_R"] if method!="direct" else None,
                        "C10_mean":float(mean_sources[method][7]),"C10_variance":float(matrix[7,7]),
                        "C20_mean":float(mean_sources[method][8]),"C20_variance":float(matrix[8,8]),
                        "C10_expected_mean":float(reference["values"][7]),"C20_expected_mean":float(reference["values"][8]),
                        "C10_mean_sem":float(mean_sem[7]),"C20_mean_sem":float(mean_sem[8]),
                        "C10_variance_sem":float(variance_sem[7,7]),"C20_variance_sem":float(variance_sem[8,8]),**_brief(audit)})
            taylor=None
            if point["stratified_target"]:
                prediction=_cov(z0)+b*derivative["corrected"];error=(S-prediction)/SCALES[:,None]/SCALES[None,:]
                taylor={"first_order_covariance":prediction,"error_scaled":error,"frobenius_error_scaled":float(np.linalg.norm(error)),
                    "prediction_min_eigenvalue_scaled":float(np.linalg.eigvalsh(prediction/SCALES[:,None]/SCALES[None,:]).min()),
                    "derivative_is_not_required_to_be_psd":True,"prediction_not_projected_to_psd":True}
            risk={};seed=seed_for(config["seed"],s,"BOOT",0,batch=9000)
            for anchor,fits in anchors.items():
                result,rows=_risk(s,direct,reference,anchor,anchor_refs[anchor],fits,config,seed)
                risk[str(anchor)]=result;risk_rows.extend(rows)
                if anchor==0:
                    for name,method in result["methods"].items():
                        if method["status"]!="ok":continue
                        linear=np.asarray(method["linear_outputs"])
                        if b==0:null_outputs[name]=linear
                        ovl=_overlap(null_outputs[name],linear)
                        overlap_rows.append({**s,"lambda3":point["lambda3"],"moment_set":name,
                            **{k:v for k,v in ovl.items() if isinstance(v,(int,float,bool))},**mixture_power_upper(n,b)})
                        method["null_distribution_overlap"]=ovl
            mass,mdetail=_mass(s,direct,reference);mass_rows.extend(mass)
            provenance={"scenario":s,"point_plan":point,"direct_sources":direct["sources"],
                "direct_R":len(X),"tail_source":_series_source(tail) if tail is not None else None,
                "tail_counts":tail["N3"] if tail is not None else None,"stratum_weights":weights,
                "fixed_library":str(directory/"boundary"/str(n)/"fixed_library.json.gz"),"anchor_sources":anchor_sources}
            n_sources.append(provenance)
            save_gzip(directory/"boundary"/str(n)/f"point_{s['id']}.json.gz",{
                "provenance":provenance,"population_reference":reference,"direct_mean":X.mean(0),"direct_covariance":S,
                "direct_uncertainty":direct_uncertainty,"stratified_covariance":stratum,
                "stratum_uncertainty":stratum_uncertainty,"information_audits":audits,"taylor":taylor,
                "risk":risk,"risk_bootstrap_resamples_shared_across_anchors":True,"mass":mdetail,
                "rare_event_power_upper":mixture_power_upper(n,b),"actual_COND_power_run":False})
        all_sources[str(n)]=n_sources
        for anchor,fits in anchors.items():
            baseline=anchor_refs[anchor];g0=np.asarray(baseline["values"])
            for coordinate in ("alpha","tau"):
                for offset in (-.1,.1):
                    alpha=baseline["alpha"]+(offset if coordinate=="alpha" else 0)
                    spread=tau+(offset if coordinate=="tau" else 0)
                    perturbed=population_diagnostic(n,alpha,spread,anchor)
                    if perturbed["status"]!="ok":raise RuntimeError("Background perturbation integration warning")
                    for name,fit in fits.items():
                        w=fit.get("weights");bias=None if w is None else float(np.asarray(w)@(np.asarray(perturbed["values"])-g0))
                        perturbations.append({"n":n,"tau":tau,"anchor_b":anchor,"moment_set":name,
                            "coordinate":coordinate,"offset":offset,"alpha_evaluated":alpha,"tau_evaluated":spread,
                            "analytic_bias":bias,"weight_hash":fit.get("weight_hash"),"new_graphs":0,
                            "population_reference_hash":content_hash(perturbed),"fixed_alpha_not_recalibrated":True})
    for filename,rows in (("boundary_covariance.csv",covariance_rows),("boundary_risk.csv",risk_rows),
        ("boundary_mass.csv",mass_rows),("boundary_overlap.csv",overlap_rows),("boundary_background_bias.csv",perturbations)):
        csv_rows(directory/filename,rows)
    save_gzip(directory/"boundary_provenance.json.gz",all_sources)
    summary={"status":"completed","grid_points":sum(len(v) for v in all_sources.values()),
        "new_unique_iid_direct_graphs":new_iid,"new_unique_fixed_stratum_graphs":new_fixed,
        "new_unique_target_specific_tail_graphs":new_tail,"new_unique_graphs":new_iid+new_fixed+new_tail,
        "actual_reused_core_evaluation_graphs":reused,
        "core_evaluation_archive_graphs":_archive_evaluation_count(B,plan),
        "conditional_strata_are_iid_performance_repetitions":False,"fixed_libraries_counted_once":True,
        "tail_law_sampled_separately_for_each_positive_low_lambda_b":True,
        "direct_performance_graphs":new_iid+reused,"weights_retrained":False,"actual_COND_power_run":False,
        "S2_automatically_authorized":False,"right_derivative_n":list(derivatives),
        "covariance_summary_rows":len(covariance_rows),"risk_summary_rows":len(risk_rows),"mass_summary_rows":len(mass_rows)}
    write_json(directory/"boundary_summary.json",summary)
    return summary
