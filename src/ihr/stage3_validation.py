"""Independent D0 identities and graph-level Monte Carlo formula validation.

This module records evidence only. It never writes or approves a G0 gate, never
fits parameters, and never counts motifs or methods as independent networks.
"""
from __future__ import annotations

from itertools import product
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.special import expit
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from .data import Graph, all_pairs
from .io import content_hash, sha256_file, write_json, save_graph, save_truth
from .moment_estimation import invert_population_moments
from .pooled_moments import (network_moments, population_moments,
    population_moments_discrete, population_moments_jacobian, gaussian_quadrature)
from .random_effects_generator import generate_random_effects_instance

MOMENT_NAMES = ("mu", "f2", "t_star", "f3")


def exact_identity_checks(config):
    from .cavity_inference import validate_exact_case
    tolerance = float(config.get("formula_absolute_tolerance", 1e-10))
    checks = []
    for n in (3, 4):
        for label, effects, probabilities, pi in (
            ("heterogeneous_positive", [-.6, .9], [.7, .3], .12),
            ("uniform_positive", [0.], [1.], .12),
            ("heterogeneous_null", [-.6, .9], [.7, .3], 0.),
        ):
            reference = validate_exact_case(n, -2.1, pi, effects, probabilities,
                                            config.get("exact_reference", {}))
            analytic = population_moments_discrete(n, -2.1, effects, probabilities,
                                                  pi*math.comb(n-1, 2))
            error = float(np.max(np.abs(analytic-np.asarray(reference["population_moments"]))))
            required = ("max_cavity_error", "max_rb_error", "max_conditional_error", "normalization_error")
            passed = reference["status"] == "passed" and error <= tolerance and all(
                math.isfinite(reference[k]) and reference[k] <= tolerance for k in required)
            checks.append({"case": label, "n": n, "alpha": -2.1, "pi": pi,
                "effects": effects, "effect_probabilities": probabilities,
                "analytic_moments": analytic.tolist(), "moment_max_absolute_error": error,
                "passed": passed, "reference": reference})
    return {"status": "passed" if all(c["passed"] for c in checks) else "failed", "checks": checks,
            "formula_absolute_tolerance": tolerance, "all_supported_graphs_checked": True}


def numerical_identity_checks(config):
    tolerance = float(config.get("formula_absolute_tolerance", 1e-10))
    orders = [int(q) for q in config.get("quadrature_orders", [16,32,64,128])]
    checks = []
    for n, alpha, tau, b in ((10,-2.1,0.,0.), (10,-2.1,.5,.3), (30,-2.1,1.5,1.)):
        previous = None
        for order in orders:
            z,w = gaussian_quadrature(order)
            P = expit(alpha+tau*z[:,None]+tau*z[None,:])
            pi = b/math.comb(n-1,2)
            R = 1-(1-P)*(1-pi)**(n-3)
            # Explicit three-index contraction, independent of matrix trace code.
            direct = float(np.einsum("i,j,k,ij,ik,jk->",w,w,w,R,R,R,optimize=False))
            moments = population_moments(n,alpha,tau,b,order)
            trace_value = (moments[2]-b)/(math.comb(n-1,2)*(1-pi))
            error = abs(trace_value-direct)
            normal_errors = np.abs([w.sum()-1,w@z,w@(z*z)-1])
            checks.append({"check":"direct_triple_vs_trace", "n":n, "alpha":alpha,"tau":tau,"b":b,
                "quadrature_order":order,"direct":direct,"trace":float(trace_value),
                "absolute_error":error,"normal_moment_errors":normal_errors.tolist(),
                "moments":moments.tolist(),"moment_change_from_previous_order":None if previous is None else np.abs(moments-previous).tolist(),
                "passed":bool(error<=tolerance and normal_errors.max()<=tolerance)})
            previous = moments
    for n, alpha, b in ((3,-2.1,0.),(4,-2.1,.36),(30,-2.1,1.)):
        rho=expit(alpha);K=math.comb(n-1,2);pi=b/K;q=1-pi
        m=1-(1-rho)*q**(n-2);r=1-(1-rho)*q**(n-3)
        uniform=np.array([(n-1)*m,(n-1)*(n-2)*(pi+q*r*r),K*(pi+q*r**3)])
        predicted=population_moments(n,alpha,0.,b)[:3]
        inverse=invert_population_moments(n,m,t=uniform[2]/K,method="triangle")
        error=max(float(np.max(np.abs(uniform-predicted))),abs(inverse["rho"]-rho),abs(inverse["pi"]-pi))
        checks.append({"check":"tau_zero_old_uniform_moments", "n":n,"alpha":alpha,"b":b,
                       "absolute_error":error,"old_uniform_inverse":inverse,"passed":error<=tolerance})
    for tau in (0.,.5,1.5):
        n=30;alpha=-2.1;z,w=gaussian_quadrature(128)
        h=expit(alpha+tau*z[:,None]+tau*z[None,:])@w
        moments=population_moments(n,alpha,tau,0.,128)
        covariance=moments[1]/((n-1)*(n-2))-(moments[0]/(n-1))**2
        variance=float(w@(h*h)-(w@h)**2)
        error=abs(covariance-variance)
        checks.append({"check":"pure_dyad_shared_node_covariance", "tau":tau,
            "covariance":float(covariance),"variance_h":variance,"absolute_error":error,"passed":error<=tolerance})
    for n in (3,4,10):
        maximum=np.array([n-1,(n-1)*(n-2),math.comb(n-1,2),(n-1)*(n-2)*(n-3)],float)
        for label,alpha,tau,b,expected in (
            ("zero_background_null",-math.inf,2.,0.,np.zeros(4)),
            ("one_background",math.inf,2.,.3,maximum),
            ("all_triples",-2.1,1.,math.comb(n-1,2),maximum)):
            value=population_moments(n,alpha,tau,b)
            error=float(np.max(np.abs(value-expected)))
            checks.append({"check":"exact_probability_boundary","case":label,"n":n,
                "background_endpoint":"zero" if alpha==-math.inf else "one" if alpha==math.inf else None,
                "moments":value.tolist(),"absolute_error":error,"passed":bool(np.isfinite(value).all() and error<=tolerance)})
    x=np.array([-2.1,.8,.5]);n=9
    _,jac=population_moments_jacobian(n,*x)
    numerical=np.zeros_like(jac)
    for j in range(3):
        delta=np.zeros(3);delta[j]=1e-5
        numerical[:,j]=(population_moments(n,*(x+delta))-population_moments(n,*(x-delta)))/2e-5
    error=np.abs(jac-numerical)/np.maximum(1.,np.abs(jac))
    checks.append({"check":"analytic_moment_jacobian", "coordinates":["alpha","tau","b"],
        "analytic":jac.tolist(),"finite_difference":numerical.tolist(),"scaled_absolute_errors":error.tolist(),
        "tolerance":1e-6,"passed":bool(error.max()<=1e-6)})
    return {"status":"passed" if all(c["passed"] for c in checks) else "failed","checks":checks,
        "quadrature_convergence_is_separate_from_algebraic_identity":True}


def old_objective_checks(config):
    from .stage3_diagnostics import composite_decomposition, zero_score_diagnostics
    tolerance=float(config.get("formula_absolute_tolerance",1e-10));checks=[]
    for n in (3,4):
        pairs=all_pairs(n)
        rho=dict(zip(pairs,np.linspace(.09,.77,len(pairs))))
        for code,bits in enumerate(product((0,1),repeat=len(pairs))):
            graph=Graph(n,{a for a,bit in zip(pairs,bits) if bit})
            for omega in (0.,.5,1.):
                decomposition=composite_decomposition(graph,rho,.3,omega=omega)
                score=zero_score_diagnostics(graph,rho,omega=omega)
                analytic=max(score["analytic_absolute_errors"].values())
                fd={k:min(row["derivatives"][k]["scaled_absolute_error"] for row in score["finite_differences"]) for k in ("S_E","S_D","total")}
                passed=decomposition["identity_absolute_error"]<=tolerance and decomposition["objective_identity_absolute_error"]<=tolerance and analytic<=tolerance and max(fd.values())<=1e-6
                checks.append({"n":n,"graph_code":code,"omega":omega,"passed":passed,
                    "decomposition":decomposition,"zero_scores":score,"best_fd_scaled_errors":fd})
    return {"status":"passed" if all(c["passed"] for c in checks) else "failed","checks":checks,
            "background_held_fixed":True,"profile_envelope_verified":False,"global_optimum_certified":False}


def _validated_record(path, identity, expected_sha=None):
    if not path.exists():
        if expected_sha is not None: raise ValueError("Indexed MC record is missing")
        return None
    if expected_sha is not None and sha256_file(path)!=expected_sha:
        raise ValueError("MC record hash mismatch")
    row=json.loads(path.read_text())
    if row["cache_identity"]!=identity: raise ValueError("MC record source/config/seed identity changed")
    for name,digest in row["artifacts"].items():
        if sha256_file(path.parent/name)!=digest: raise ValueError(f"MC input artifact changed: {name}")
    return {**row,"record_sha256":sha256_file(path)}


def monte_carlo_statistics(config, root, directory, version):
    from .stage3_experiments import stage3_seed
    scenarios=config.get("monte_carlo_scenarios",[])
    repetitions=int(config.get("monte_carlo_repetitions",200))
    if repetitions<2: raise ValueError("MC means/SE require at least two independent graphs per setting")
    rows=[]
    index_path=directory/"mc_record_index.json"
    record_index=json.loads(index_path.read_text()) if index_path.exists() else {}
    for s,scenario in enumerate(scenarios):
        if scenario.get("generator")!="GEN-IID": raise ValueError("Exact unconditional MC validation requires GEN-IID")
        for rep in range(repetitions):
            seed=stage3_seed(config["seed"],config.get("seed_namespace",30),s,rep,0)
            output=directory/"mc_instances"/f"s{s:03d}-{rep:04d}"
            record_path=output/"record.json"
            identity=content_hash({"source_sha256":version["source_sha256"],"config_hash":content_hash(config),
                                   "scenario_id":s,"replicate":rep,"graph_seed":seed})
            relative=str(record_path.relative_to(directory))
            cached=_validated_record(record_path,identity,record_index.get(relative))
            if cached is not None:
                rows.append(cached)
                if relative not in record_index:
                    record_index[relative]=cached["record_sha256"];write_json(index_path,record_index)
                continue
            started=time.perf_counter();cpu_started=time.process_time()
            row={"stage":"d0_validation","split":config.get("split","validation"),
                "scenario_id":s,"scenario":scenario["id"],"replicate":rep,"graph_seed":seed,
                "generator":"GEN-IID","method_id":"STATISTICS-MC","n":int(scenario["n"]),
                "source_sha256":version["source_sha256"],"config_hash":content_hash(config),
                "cache_identity":identity,"status":"generated","quality_status":"not_applicable_statistics_only",
                "fit_performed":False,"fit_seed":None,"oracle_access":True,
                "information_regime":"known_generation_parameters_for_formula_validation"}
            try:
                graph,truth,rho,pi,latent=generate_random_effects_instance(scenario,seed)
                save_graph(output/"graph.json",graph);save_truth(output/"truth.json",truth)
                write_json(output/"generator_parameters.json",latent)
                observed=network_moments(graph)
                write_json(output/"statistics.json",observed)
                theory=population_moments(graph.n,latent["alpha"],float(scenario["tau"]),float(scenario["b"]),128)
                coarse=population_moments(graph.n,latent["alpha"],float(scenario["tau"]),float(scenario["b"]),64)
                real_triples=sum(len(e)==3 for e in truth.edges)
                row.update(graph_hash=content_hash({"n":graph.n,"edges":sorted(graph.edges)}),
                    truth_hash=content_hash({"n":truth.n,"hyperedges":sorted(truth.edges)}),
                    observed_values=observed["values"],population_values=theory.tolist(),
                    quadrature_64_128_difference=np.abs(theory-coarse).tolist(),
                    M=observed["M"],W=observed["W"],T=observed["T"],
                    generated_triads=real_triples,generated_dyads=sum(len(e)==2 for e in truth.edges),
                    false_triangles=observed["T"]-real_triples,
                    **{name:observed[name] for name in MOMENT_NAMES})
                if row["false_triangles"]<0: raise ValueError("True triples exceed observed triangles")
            except Exception as exc:
                row.update(status="generation_failed",quality_status="failed",error_type=type(exc).__name__,error_reason=str(exc))
                write_json(output/"failure.json",{"error_type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc()})
            row.update(runtime_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu_started,
                       peak_memory_bytes=None,memory_scope="not measured per statistics-only graph")
            row["artifacts"]={p.name:sha256_file(p) for p in sorted(output.iterdir()) if p.is_file() and p.name!="record.json"}
            write_json(record_path,row)
            digest=sha256_file(record_path)
            rows.append({**row,"record_sha256":digest})
            record_index[relative]=digest
            write_json(index_path,record_index)
    family_tests=4*len(scenarios);family_alpha=.01
    summaries=[]
    for s,scenario in enumerate(scenarios):
        selected=[r for r in rows if r["scenario_id"]==s and r["status"]=="generated"]
        if not selected:
            summaries.append({"scenario":scenario["id"],"valid_independent_graphs":0,"status":"failed"});continue
        values=np.asarray([r["observed_values"] for r in selected]);targets=np.asarray([r["population_values"] for r in selected])
        if not np.allclose(targets,targets[0],atol=1e-12,rtol=1e-12):
            raise ValueError("MC setting changed its fixed iid population target across graphs")
        R=len(selected);mean=values.mean(axis=0);se=values.std(axis=0,ddof=1)/math.sqrt(R) if R>1 else np.full(4,np.nan)
        critical=float(student_t.ppf(1-family_alpha/(2*family_tests),R-1)) if R>1 else None
        for j,name in enumerate(MOMENT_NAMES):
            lo=float(mean[j]-critical*se[j]) if critical is not None else None
            hi=float(mean[j]+critical*se[j]) if critical is not None else None
            target=float(targets[0,j]);inside=lo<=target<=hi if lo is not None else None
            summaries.append({"scenario_id":s,"scenario":scenario["id"],"moment":name,
                "planned_independent_graphs":repetitions,"valid_independent_graphs":R,
                "empirical_mean":float(mean[j]),"standard_error":float(se[j]) if R>1 else None,
                "population_value":target,"signed_error":float(mean[j]-target),"absolute_error":float(abs(mean[j]-target)),
                "ci_lower":lo,"ci_upper":hi,"population_inside_interval":inside,"critical_value":critical,
                "family_confidence_target":.99,"family_tests":family_tests,"marginal_alpha":family_alpha/family_tests,
                "ci_method":"Bonferroni Student-t intervals for independent graph means; approximate",
                "finite_sample_simultaneous_coverage_guaranteed":False,
                "max_quadrature_64_128_difference":max(r["quadrature_64_128_difference"][j] for r in selected)})
    return rows,summaries


def run_validation(config, root, directory):
    from .stage3_experiments import stage3_version
    root,directory=Path(root),Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    version=stage3_version(root);started=time.perf_counter()
    report={"status":"failed","records":[],"source_sha256":version["source_sha256"],
        "config_hash":content_hash(config),"manual_g0_review_required":True,"g0_approved":False,
        "g0_gate_written":False,"statistical_unit":"independent generated graph, never a fit/motif/MCMC draw"}
    with threadpool_limits(limits=1):
        for label,callback in (("exact_identities",exact_identity_checks),("numerical_identities",numerical_identity_checks),("old_objective_identities",old_objective_checks)):
            try: report[label]=callback(config)
            except Exception as exc:
                report[label]={"status":"failed","error_type":type(exc).__name__,"error_reason":str(exc),"traceback":traceback.format_exc()}
        report["deterministic_checks_passed"]=all(report[k]["status"]=="passed" for k in ("exact_identities","numerical_identities","old_objective_identities"))
        if report["deterministic_checks_passed"]:
            try:
                rows,summaries=monte_carlo_statistics(config,root,directory,version)
                report.update(records=rows,monte_carlo_summaries=summaries,
                    planned_independent_graphs=len(config.get("monte_carlo_scenarios",[]))*int(config.get("monte_carlo_repetitions",200)),
                    valid_independent_graphs=sum(r["status"]=="generated" for r in rows),
                    fit_records=0,monte_carlo_interval_warnings=sum(r.get("population_inside_interval") is False for r in summaries),
                    monte_carlo_ci_is_approximate=True)
                report["status"]="completed" if all(r["status"]=="generated" for r in rows) else "failed"
            except Exception as exc:
                report["monte_carlo_failure"]={"error_type":type(exc).__name__,"error_reason":str(exc),"traceback":traceback.format_exc()}
        else:
            report["monte_carlo_skipped_reason"]="Deterministic formula validation failed; no simulation study started"
    report["wall_seconds"]=time.perf_counter()-started
    write_json(directory/"validation.json",report)
    return report
