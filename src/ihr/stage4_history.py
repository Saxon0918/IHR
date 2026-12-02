"""S0 historical-input verification and graph-only statistics/evaluation.

No new graphs or parameter fits are produced. Latent labels are used only in
the explicit evaluation branch and known-parameter population diagnostics.
"""
from __future__ import annotations

import csv
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

from .data import Graph, Hypergraph, project
from .io import content_hash, sha256_file, write_json
from .pooled_moments import network_moments, population_moments_jacobian
from .stage4_bounded_moments import observed_absence_moments, population_absence_moments
from .stage4_weighted_triangles import (
    observed_weighted_triangle_moments, population_weighted_triangle_moments,
    evaluate_weighted_triangle_masses,
)


MOMENT_NAMES = ("mu", "f2", "t_star", "f3", "A10", "A30", "C05", "C10", "C20")
TABLE_NAMES = ("data_units.csv", "numerical_quality.csv", "parameter_summary.csv", "paired_b_mae_differences.csv")


def _read(path):
    return json.loads(Path(path).read_text())


def _inside(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Historical reference escapes the project root")
    return path


def rounded_marks(n, config):
    """Public half-up rounding, including legitimate duplicate/zero m values."""
    if config.get("rounding", "half-up") != "half-up":
        raise ValueError("S0 marks require predeclared half-up rounding")
    af = list(config.get("absence_fractions", [.1, .3]))
    cf = list(config.get("triangle_fractions", [.05, .1, .2]))
    if len(af) != 2 or len(cf) != 3 or any(not math.isfinite(float(s)) or not 0 <= s <= 1 for s in af+cf):
        raise ValueError("S0 requires two A fractions and three C fractions in [0,1]")
    half = lambda fraction, size: min(size, max(0, int(math.floor(float(fraction)*size+.5))))
    return [half(s, n-1) for s in af], [half(s, n-3) for s in cf]


def read_historical_tables(root, config):
    directory = _inside(root, config["historical_analysis"])
    audit_path = directory / "analysis_audit.json"
    audit = _read(audit_path)
    tables, hashes = {}, {}
    for name in TABLE_NAMES:
        path = directory / name
        digest = sha256_file(path)
        if audit["output_hashes"].get(name) != digest:
            raise ValueError(f"Historical analysis table checksum mismatch: {name}")
        with path.open(newline="") as stream:
            tables[name] = list(csv.DictReader(stream))
        hashes[name] = {"path": str(path.relative_to(root)), "sha256": digest,
                        "bytes": path.stat().st_size, "rows": len(tables[name])}
    selected = [row for row in tables["data_units.csv"] if row["experiment"] == config.get("cohort_experiment", "d1_core")]
    if len(selected) != int(config.get("expected_graphs", 260)):
        raise ValueError("Historical cohort does not contain the declared number of graphs")
    for generator, key, default in (("GEN-IID", "expected_iid_graphs", 200), ("GEN-CAL", "expected_cal_graphs", 60)):
        if sum(row["generator"] == generator for row in selected) != int(config.get(key, default)):
            raise ValueError(f"Historical {generator} cohort count mismatch")
    identities = {(row["run_id"], row["scenario_id"], row["replicate"]) for row in selected}
    if len(identities) != len(selected):
        raise ValueError("Repeated historical network identities")
    repetitions = int(config.get("expected_repetitions_per_group", 20))
    counts = Counter((row["run_id"],row["scenario"]) for row in selected)
    if any(value != repetitions for value in counts.values()):
        raise ValueError("Historical condition replication count differs from the declaration")
    return selected, {"analysis_audit_path": str(audit_path.relative_to(root)),
        "analysis_audit_sha256": sha256_file(audit_path), "tables": hashes,
        "reference_source_hashes": sorted({row["source_sha256"] for row in audit["run_counts"]})}


def verify_historical_instance(root, row, index_cache=None):
    """Verify file and semantic hashes, raw projection and historical moments."""
    root = Path(root).resolve()
    directory = _inside(root, row["instance_path"])
    run = _inside(root, row["run_id"])
    cache = {} if index_cache is None else index_cache
    if str(run) not in cache:
        manifest = _read(run / "run_manifest.json")
        if manifest["status"] != "completed" or sha256_file(run / "artifact_index.json") != manifest["artifact_index_sha256"]:
            raise ValueError("Historical run is not closed or its index changed")
        cache[str(run)] = (_read(run / "artifact_index.json"), manifest)
    index, manifest = cache[str(run)]
    expected = json.loads(row["input_files_sha256"])
    if set(expected) != {"graph.json", "truth.json", "generator_parameters.json"}:
        raise ValueError("Historical instance input contract changed")
    for name, digest in expected.items():
        path = directory / name
        relative = str(path.relative_to(run))
        if sha256_file(path) != digest or index.get(relative) != digest:
            raise ValueError(f"Historical input checksum mismatch: {path}")
    instance_path = directory / "instance.json"
    if sha256_file(instance_path) != index.get(str(instance_path.relative_to(run))):
        raise ValueError("Historical instance metadata checksum mismatch")
    instance = _read(instance_path)
    if instance["graph_hash"] != row["graph_hash"] or instance["truth_hash"] != row["truth_hash"] or instance["input_files_sha256"] != expected:
        raise ValueError("Historical instance and analysis references disagree")
    for name in ("n", "replicate", "graph_seed", "scenario_id"):
        if int(instance[name]) != int(row[name]):
            raise ValueError(f"Historical instance {name} differs from its table identity")
    for name in ("scenario", "generator"):
        if instance[name] != row[name]:
            raise ValueError(f"Historical instance {name} differs from its table identity")
    graph_doc, truth_doc = _read(directory / "graph.json"), _read(directory / "truth.json")
    graph = Graph(graph_doc["n"], graph_doc["edges"])
    truth = Hypergraph(truth_doc["n"], truth_doc["hyperedges"])
    if graph.n != int(row["n"]) or truth.n != graph.n or any(len(e) not in (2, 3) for e in truth.edges):
        raise ValueError("Historical n/order contract mismatch")
    graph_hash = content_hash({"n": graph.n, "edges": sorted(graph.edges)})
    truth_hash = content_hash({"n": truth.n, "hyperedges": sorted(truth.edges)})
    if graph_hash != row["graph_hash"] or truth_hash != row["truth_hash"]:
        raise ValueError("Historical semantic graph/truth hash mismatch")
    if project(truth)[0] != graph:
        raise ValueError("Historical truth projection differs from G")
    old = network_moments(graph)
    errors = {}
    for name in ("M", "W", "T", "mu", "f2", "t_star", "f3"):
        if row.get(name, "") == "":
            raise ValueError(f"Historical core table has no {name} reference")
        errors[name] = abs(float(old[name])-float(row[name]))
        if errors[name] > 1e-10:
            raise ValueError(f"Historical moment {name} was not reproduced")
    true_count = sum(len(e) == 3 for e in truth.edges)
    if int(row["generated_triads"]) != true_count or int(row["false_triangles"]) != old["T"]-true_count:
        raise ValueError("Historical true/false triangle accounting differs")
    latent = _read(directory / "generator_parameters.json")
    for name, reference in (("tau", float(row["tau"])), ("b", float(row["b"]))):
        for alias in (name, "shared_"+name):
            observed = latent.get(alias)
            if observed is not None and abs(float(observed)-reference) > 1e-12:
                raise ValueError("Historical latent shared parameters differ from scenario")
    if row["generator"] == "GEN-IID" and ("alpha" not in latent or not math.isfinite(float(latent["alpha"]))):
        raise ValueError("Historical IID information requires the fixed finite population alpha")
    return graph, truth, latent, old, {"input_files_sha256": expected,
        "instance_metadata_sha256": sha256_file(instance_path), "old_moment_absolute_errors": errors,
        "historical_run_source_sha256": manifest["source_sha256"], "graph_hash": graph_hash,
        "truth_hash": truth_hash, "projection_equal": True}


def _population_vector(n, alpha, tau, b, ams, cms, order, jacobian=True):
    old_values, old_jacobian = population_moments_jacobian(n, alpha, tau, b, order)
    absence = population_absence_moments(n, alpha, tau, b, ams, order, return_jacobian=jacobian)
    triangles = population_weighted_triangle_moments(n, alpha, tau, b, [0, *cms], order, return_jacobian=jacobian)
    triangles["absence_numerical_status"] = absence.get("status", "ok")
    triangles["absence_numerical_diagnostics"] = absence.get("numerical_diagnostics")
    values = np.r_[old_values, absence["values"], triangles["total"][1:]]
    J = np.vstack([old_jacobian, absence["jacobian"], triangles["jacobian"]["total"][1:]]) if jacobian else None
    return values, J, triangles


def population_reference(record, config):
    """Known-parameter IID diagnostic; never applied as an exact CAL model."""
    if record["generator"] != "GEN-IID":
        return {"status": "not_applicable_calibration_generator", "values": None,
            "jacobian": None, "coordinates": None, "quadrature_warning": False,
            "reason": "IID finite moments/Jacobian are not exact for per-graph calibrated effects"}
    n, tau, b, alpha = record["n"], record["tau"], record["b"], record["oracle_population_alpha"]
    ams, cms = record["absence_ms"], record["triangle_ms"]
    orders = list(map(int, config.get("quadrature_orders", [32, 64, 128])))
    primary = int(config.get("primary_quadrature_order", 128))
    if primary not in orders or len(orders) < 2 or sorted(set(orders)) != orders:
        raise ValueError("Historical quadrature orders must be distinct increasing and include primary")
    scales = np.asarray(config.get("moment_scales", [7,70,5,1000,1,1,5,5,5]), float)
    if scales.shape != (9,) or np.any(scales <= 0) or not np.isfinite(scales).all():
        raise ValueError("Nine positive fixed moment scales are required")
    by_order = {}
    for order in orders:
        started = time.perf_counter()
        values, J, triangle = _population_vector(n,alpha,tau,b,ams,cms,order)
        variance_audit = None
        coordinates = ["alpha", "tau", "b"]
        if tau == 0:
            h, half = 1e-4, 5e-5
            first = _population_vector(n,alpha,math.sqrt(h),b,ams,cms,order,False)[0]
            second = _population_vector(n,alpha,math.sqrt(half),b,ams,cms,order,False)[0]
            D1, D2 = (first-values)/h, (second-values)/half
            J[:,1] = 2*D2-D1
            variance_audit = {"h": h, "h_half": half, "first_difference": D1,
                "half_difference": D2, "richardson": J[:,1],
                "richardson_minus_half": J[:,1]-D2,
                "is_boundary_risk_theorem": False}
            coordinates = ["alpha", "v=tau^2 (one-sided Richardson)", "b"]
        by_order[str(order)] = {"values": values, "jacobian": J,
            "weighted_total_with_C0": triangle["total"], "weighted_true_with_C0": triangle["true"],
            "weighted_false_with_C0": triangle["false"], "true_retention_with_C0": triangle["true_retention"],
            "true_retention_coefficient_with_C0": triangle["true_retention_coefficient"],
            "provider_numerical_status": triangle.get("status", "ok"),
            "provider_numerical_diagnostics": triangle.get("numerical_diagnostics"),
            "absence_numerical_status": triangle["absence_numerical_status"],
            "absence_numerical_diagnostics": triangle["absence_numerical_diagnostics"],
            "variance_coordinate_audit": variance_audit, "runtime_seconds": time.perf_counter()-started}
    high, low = by_order[str(orders[-1])], by_order[str(orders[-2])]
    errors = np.abs(high["values"]-low["values"])/scales
    changes = []
    for first, second in zip(orders[:-1], orders[1:]):
        changes.append({"orders": [first,second], "scaled_moment_difference": np.abs(by_order[str(second)]["values"]-by_order[str(first)]["values"])/scales,
            "scaled_jacobian_difference": np.abs(by_order[str(second)]["jacobian"]-by_order[str(first)]["jacobian"])/scales[:,None]})
    if any(not np.isfinite(item["values"]).all() or not np.isfinite(item["jacobian"]).all() for item in by_order.values()):
        raise FloatingPointError("Nonfinite historical population moment/Jacobian")
    numerical_warning = any(by_order[str(primary)].get(name) == "underflow_warning" for name in ("provider_numerical_status", "absence_numerical_status"))
    return {"status": "underflow_warning" if numerical_warning else "quadrature_warning" if errors.max()>float(config.get("quadrature_scaled_tolerance",1e-4)) else "ok",
        "values": by_order[str(primary)]["values"], "jacobian": by_order[str(primary)]["jacobian"],
        "coordinates": coordinates, "primary_quadrature_order": primary, "by_order": by_order,
        "quadrature_changes": changes, "quadrature_scaled_error": errors,
        "quadrature_warning": bool(errors.max()>float(config.get("quadrature_scaled_tolerance",1e-4))),
        "numerical_warning": numerical_warning,
        "formula_C": {"ms": [0,*cms], "total": by_order[str(primary)]["weighted_total_with_C0"],
            "true": by_order[str(primary)]["weighted_true_with_C0"], "false": by_order[str(primary)]["weighted_false_with_C0"],
            "retention": by_order[str(primary)]["true_retention_with_C0"]},
        "information_regime": "oracle_true_shared_parameters_for_local_diagnostic", "oracle_access": True,
        "n":n,"alpha":alpha,"tau":tau,"b":b,"absence_ms":ams,"triangle_ms":cms,
        "moment_names":MOMENT_NAMES, "moment_scales":scales, "boundary_directional_diagnostic": tau==0 or b==0}


def run_history(root, output, config, version):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected, table_audit = read_historical_tables(root, config)
    write_json(output/"historical_table_audit.json", table_audit)
    records, references, index_cache = [], {}, {}
    for index,row in enumerate(selected):
        started = time.perf_counter()
        group_id = content_hash({"run_id":row["run_id"],"scenario":row["scenario"]})[:16]
        destination = output/"history_instances"/f"g{index:04d}"
        destination.mkdir(parents=True,exist_ok=True)
        record = {"group_id":group_id,"scenario":row["scenario"],"generator":row["generator"],
            "n":int(row["n"]),"tau":float(row["tau"]),"b":float(row["b"]),"a_n":float(row["a_n"]),
            "replicate":int(row["replicate"]),"graph_seed":int(row["graph_seed"]),
            "historical_run_id":row["run_id"],"historical_instance_path":row["instance_path"],
            "graph_hash":row["graph_hash"],"truth_hash":row["truth_hash"],
            "source_sha256":version["source_sha256"],"config_hash":content_hash(config),
            "stage":"s0_history","split":"historical_development_diagnostic", "new_independent_network":False,
            "information_regime":"historical_graph_statistics_and_explicit_evaluation"}
        try:
            graph,truth,latent,old,audit=verify_historical_instance(root,row,index_cache)
            ams,cms=rounded_marks(graph.n,config)
            absence=observed_absence_moments(graph,ams)
            triangles=observed_weighted_triangle_moments(graph,[0,*cms],True)
            evaluation=evaluate_weighted_triangle_masses(graph,truth,[0,*cms])
            candidates=triangles["candidate_weights"]
            zeros=[sum(candidate["weights"][j]==0 for candidate in candidates) for j in range(4)]
            evaluation.update(zero_weight_counts=zeros,
                zero_weight_fraction=[value/len(candidates) if candidates else None for value in zeros],
                realized_false_true_ratio=[float(f/t) if t>0 else None for t,f in zip(evaluation["true"],evaluation["false"])])
            if triangles["total"][0] != old["t_star"] or np.max(np.abs(evaluation["true"]+evaluation["false"]-triangles["total"]))>1e-10:
                raise ValueError("Historical C0 or true/false mass identity failed")
            true_edges={e for e in truth.edges if len(e)==3}
            details=[{**candidate,"is_true_triad":candidate["edge"] in true_edges} for candidate in candidates]
            write_json(destination/"candidate_evaluation.json",{"ms":[0,*cms],"candidates":details,
                "information_regime":"evaluation_truth_only","weights_are_posteriors":False})
            # Preserve input bytes independently of the Stage3 archive location.
            for name in ("graph.json","truth.json","generator_parameters.json"):
                shutil.copyfile(_inside(root,row["instance_path"])/name,destination/name)
            record.update(status="ok",observed_moments=np.r_[old["values"],absence["values"],triangles["total"][1:]],
                moment_names=MOMENT_NAMES,absence_ms=ams,triangle_ms=cms,
                old_moments={name:old[name] for name in ("M","W","T","mu","f2","t_star","f3")},
                evaluation=evaluation,input_audit=audit,
                oracle_population_alpha=float(latent["alpha"]) if row["generator"]=="GEN-IID" else None,
                candidate_evaluation_sha256=sha256_file(destination/"candidate_evaluation.json"))
            if group_id not in references:
                with threadpool_limits(limits=int(config.get("native_threads",1))):
                    references[group_id]=population_reference(record,config)
            elif row["generator"]=="GEN-IID" and not math.isclose(record["oracle_population_alpha"],references[group_id]["alpha"],rel_tol=0,abs_tol=1e-12):
                raise ValueError("A supposedly fixed-IID historical group changed its population alpha")
        except Exception as exc:
            record.update(status="failed",error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        record["runtime_seconds"]=time.perf_counter()-started
        write_json(destination/"diagnostic.json",record)
        records.append(record)
    write_json(output/"history_records.json",records)
    write_json(output/"population_references.json",references)
    failed=sum(row["status"]!="ok" for row in records)
    if failed:
        result={"status":"failed","records":records,"groups":[],
            "summary":{"historical_graphs_planned":len(selected),"historical_graphs_verified":len(records)-failed,
                "failed_graphs":failed,"new_independent_graphs":0,"group_analysis_skipped":"Strict historical input/statistic verification failed"},
            "source_sha256":version["source_sha256"],"config_hash":content_hash(config),"table_audit":table_audit}
        write_json(output/"history_summary.json",{k:v for k,v in result.items() if k!="records"})
        return result
    from .stage4_history_summary import summarize_history
    aggregate=summarize_history(records,references,config,output)
    warnings=sum(bool(item.get("quadrature_warning")) for item in references.values())
    numeric=sum(bool(item.get("numerical_warning")) for item in references.values())
    status="completed" if failed==0 and warnings==0 and numeric==0 and aggregate.get("status") in {"completed","passed"} else "failed"
    summary={"historical_graphs_planned":len(selected),"historical_graphs_verified":len(records)-failed,
        "failed_graphs":failed,"quadrature_warning_groups":warnings,"numerical_warning_groups":numeric,"new_independent_graphs":0,
        "historical_iid_graphs":sum(r["generator"]=="GEN-IID" for r in records),
        "historical_cal_graphs":sum(r["generator"]=="GEN-CAL" for r in records),
        "historical_covariance_is_independently_validated":False,**aggregate.get("summary",{})}
    result={"status":status,"records":records,"groups":aggregate.get("groups",[]),
        "summary":summary,"source_sha256":version["source_sha256"],"config_hash":content_hash(config),
        "table_audit":table_audit,"oracle_access_for_information":True,
        "research_scope":"S0 historical diagnosis only; no S1 simulation or parameter fits"}
    write_json(output/"history_summary.json",{k:v for k,v in result.items() if k!="records"})
    return result
