"""Source-frozen S1 phases with role-separated compressed original graphs."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from .io import content_hash,sha256_file,write_json,jsonable
from .provenance import environment,utc_now,_manifest_lock
from .experiments import monitored_budget
from .stage4_experiments import stage4_version,verify_run
from .stage4_s1_simulation import simulation_record,population_alpha,population_diagnostic,simulate_iid,observed_statistics,SCALES

ROLES={"CAL":1,"EVAL":2,"INSERT":3,"STRAT":4,"TAIL":5,"BOOT":6,"ORACLE":7,"BOUNDARY":8}


def s1_version(root):
    root=Path(root);v=stage4_version(root);files=dict(v["source_files"])
    for name in ("docs/stage4_s1_protocol.md","STAGE4_S1_CONTRACT.md","reports/stage4/s1/preregistration.md","reports/stage4/s1/theory_audit.md"):
        files[name]=sha256_file(root/name)
    return {**v,"source_files":files,"source_sha256":content_hash(files)}


def scenario(n,tau,b):
    n=int(n);tau=float(tau);b=float(b)
    return {"n":n,"tau":tau,"b":b,"alpha":population_alpha(n,tau),"a_n":5.,
        "id":content_hash({"n":n,"tau":tau,"b":b})[:16],"lambda3":n*b/3}


def seed_for(master,s,role,replicate,batch=0):
    return int(np.random.SeedSequence([int(master),41,int(s["id"][:8],16),ROLES[role],int(replicate),int(batch)]).generate_state(1,dtype=np.uint64)[0])


def save_gzip(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as stream:
        stream.write(json.dumps(jsonable(value),sort_keys=True,allow_nan=False).encode())


def read_gzip(path):
    with gzip.open(path,"rt") as stream:return json.load(stream)


def generate_series(directory,s,role,R,config,version,*,batch=0,fixed_count=None,tail=None,smoke_prefix_R=None):
    """Each original record is persisted before matrix aggregation; no silent retry."""
    key=content_hash({"scenario":s,"role":role,"R":R,"batch":batch,"fixed_count":fixed_count,"tail":tail})[:20]
    output=Path(directory)/"series"/key
    if (output/"series_manifest.json").exists():return load_series(output)
    if output.exists() and any(output.iterdir()):raise ValueError("Partial series preserved; inspect before retry")
    output.mkdir(parents=True,exist_ok=True);records=[];index={};started=time.perf_counter()
    for rep in range(R):
        seed=seed_for(config["seed"],s,role,rep,batch)
        k=fixed_count
        if tail is not None:
            from .stage4_s1_strata import sample_tail_count
            k=sample_tail_count(s["n"],s["b"],tail,np.random.default_rng(seed_for(config["seed"],s,role,rep,batch+100000)))
        row=simulation_record(s["n"],s["alpha"],s["tau"],s["b"],seed,fixed_triple_count=k)
        row.update(scenario=s,role=role,batch=batch,replicate=rep,source_sha256=version["source_sha256"])
        path=output/"records"/f"{rep:05d}.json.gz";save_gzip(path,row)
        index[str(path.relative_to(output))]=sha256_file(path);records.append(row)
        if smoke_prefix_R is not None and rep+1==smoke_prefix_R:
            valid=all(np.isfinite(r["observed_moments"]).all() and
                (fixed_count is None or r["N3"]==fixed_count) and (tail is None or r["N3"]>tail) for r in records)
            write_json(output/"smoke_checkpoint.json",{"graphs":rep+1,"status":"passed" if valid else "failed",
                "checks":"finite statistics, declared fixed count/tail support; no performance selection",
                "prefix_reused_in_final_series":True,"planned_total":R})
            index["smoke_checkpoint.json"]=sha256_file(output/"smoke_checkpoint.json")
            if not valid:raise ValueError("Technical series smoke checkpoint failed")
        if (rep+1)%100==0:print(f"{role} n{s['n']} tau{s['tau']} b{s['b']:.7g} batch{batch}: {rep+1}/{R}",flush=True)
    X=np.asarray([r["observed_moments"] for r in records]);N3=np.array([r["N3"] for r in records])
    mass={k:np.array([r["mass"][k] for r in records],float) for k in ("total","true","false")}
    np.savez_compressed(output/"matrix.npz",X=X,N3=N3,**{f"mass_{k}":v for k,v in mass.items()},
        graph_hashes=np.array([r["graph_hash"] for r in records]),truth_hashes=np.array([r["truth_hash"] for r in records]),
        seeds=np.array([r["generation"]["seed"] for r in records],dtype=np.uint64))
    index["matrix.npz"]=sha256_file(output/"matrix.npz")
    manifest={"id":key,"scenario":s,"role":role,"R":R,"batch":batch,"fixed_count":fixed_count,"tail":tail,
        "files":index,"matrix_sha256":index["matrix.npz"],"source_sha256":version["source_sha256"],
        "wall_seconds":time.perf_counter()-started,"independent_graphs":R,"seed_role_code":ROLES[role]}
    write_json(output/"series_manifest.json",manifest)
    return load_series(output)


def load_series(output):
    output=Path(output);m=json.loads((output/"series_manifest.json").read_text())
    for name,h in m["files"].items():
        if sha256_file(output/name)!=h:raise ValueError("Series record/matrix checksum changed")
    with np.load(output/"matrix.npz",allow_pickle=False) as file:arrays={k:file[k] for k in file.files}
    return {**m,**arrays,"directory":str(output),"calibration_hash":content_hash(m),"evaluation_hash":content_hash(m)}


def _core_scenarios():
    all_s=[scenario(n,t,b) for n in (100,300) for t in (0.,.5,1.5) for b in (0.,1.)]
    p1=lambda s:s["tau"]==1.5 or (s["n"]==300 and s["tau"]==0 and s["b"]==1)
    return [s for s in all_s if p1(s)]+[s for s in all_s if not p1(s)]


def run_covariance(directory,config,version):
    from .stage4_s1_core import calibrate_core
    directory=Path(directory);started=time.perf_counter();references={};series_map={};calibration_graphs=0;evaluation_graphs=0
    for si,s in enumerate(_core_scenarios()):
        if si==5:
            # Admission depends only on throughput/storage, never estimated advantage.
            projected=(time.perf_counter()-started)/5*7
            write_json(directory/"P2_resource_admission.json",{"elapsed_seconds":time.perf_counter()-started,
                "projected_P2_seconds":projected,"disk_free_bytes":shutil.disk_usage(directory).free,
                "rule":"projected remaining calibration time fits phase budget and free disk>=2GB; no performance input"})
            if projected>config["wall_budget_seconds"]-(time.perf_counter()-started) or shutil.disk_usage(directory).free<2_000_000_000:
                raise RuntimeError("P2 resource admission pending: projected wall/disk budget")
        ref=population_diagnostic(s["n"],s["alpha"],s["tau"],s["b"])
        if ref["status"]!="ok":raise RuntimeError("Population quadrature/derivative warning")
        references[s["id"]]=ref;series_map[s["id"]]={"scenario":s,"calibration":[],"evaluation":None}
        repeats=3 if [s["n"],s["tau"],s["b"]] in config["extra_conditions"] else 0
        for batch in range(repeats+1):
            R=config["calibration_R"] if batch==0 else config["extra_calibration_R"]
            cal=generate_series(directory,s,"CAL",R,config,version,batch=batch)
            calibration_graphs+=len(cal["X"])
            dest=directory/"calibrations"/s["id"]/f"batch{batch}"
            result=calibrate_core(cal,ref,config,dest)
            save_gzip(dest/"calibration_result.json.gz",result)
            entry={"series":cal["id"],"directory":str(Path(cal["directory"]).relative_to(directory)),"batch":batch,
                "weights":str((dest/"calibration_result.json.gz").relative_to(directory)),"weights_sha256":sha256_file(dest/"calibration_result.json.gz")}
            series_map[s["id"]]["calibration"].append(entry)
    # All training results frozen before any EVAL graph is generated or read.
    write_json(directory/"weight_freeze.json",series_map)
    weight_hash=sha256_file(directory/"weight_freeze.json")
    for s in _core_scenarios():
        ev=generate_series(directory,s,"EVAL",config["evaluation_R"],config,version,smoke_prefix_R=100)
        evaluation_graphs+=len(ev["X"])
        series_map[s["id"]]["evaluation"]={"directory":str(Path(ev["directory"]).relative_to(directory)),"series":ev["id"]}
        hashes=set(ev["graph_hashes"])
        for c in series_map[s["id"]]["calibration"]:
            ca=load_series(directory/c["directory"])
            if hashes.intersection(ca["graph_hashes"]):raise RuntimeError("Calibration/evaluation graph overlap")
    write_json(directory/"core_plan.json",series_map);write_json(directory/"population_references.json",references)
    insertions={}
    from .stage4_s1_scores import forced_insertion_pair
    from .data import Graph,Hypergraph,sample_indices,combination_unrank
    for s in _core_scenarios()[:5]:
        deltas=[]
        for rep in range(config["insertion_R"]):
            seed=seed_for(config["seed"],s,"INSERT",rep)
            graph,h,meta=simulate_iid(s["n"],s["alpha"],s["tau"],s["b"],seed)
            D=Graph(h.n,[e for e in h.edges if len(e)==2]);Z=Hypergraph(h.n,[e for e in h.edges if len(e)==3])
            candidates=[combination_unrank(h.n,3,i) for i in sample_indices(math.comb(h.n,3),config["insertion_candidates"],np.random.default_rng(seed+1))]
            values=[]
            for e in candidates:
                gm,gp=forced_insertion_pair(D,Z,e);values.append(s["n"]/3*(observed_statistics(gp)-observed_statistics(gm)))
            delta=np.mean(values,axis=0);deltas.append(delta)
            save_gzip(directory/"insertions"/s["id"]/f"{rep:05d}.json.gz",{"generation":meta,"dyads":sorted(D.edges),"triples":sorted(Z.edges),
                "candidates":candidates,"candidate_derivative_contributions":values,"whole_graph_mean":delta,"seed":seed})
        A=np.asarray(deltas);jb=np.asarray(references[s["id"]]["jacobian"])[:,2];se=A.std(axis=0,ddof=1)/math.sqrt(len(A))
        insertions[s["id"]]={"scenario":s,"graphs":len(A),"candidates_per_graph":config["insertion_candidates"],"analytic":jb,"mean":A.mean(axis=0),
            "mcse":se,"z":np.divide(A.mean(axis=0)-jb,se,out=np.full(9,np.nan),where=se>0),"candidate_count_is_not_graph_count":True}
    write_json(directory/"insertion_audit.json",insertions)
    generator_audit={}
    for sid,p in series_map.items():
        ev=load_series(directory/p["evaluation"]["directory"]);s=p["scenario"];K=math.comb(s["n"]-1,2);M=math.comb(s["n"],3)
        generator_audit[sid]={"scenario":s,"evaluation_R":len(ev["X"]),"fixed_alpha":True,"cal_eval_disjoint":True,
            "expected_N3":M*s["b"]/K,"expected_variance_N3":M*s["b"]/K*(1-s["b"]/K),
            "observed_N3_mean":float(ev["N3"].mean()),"observed_N3_variance":float(ev["N3"].var(ddof=1)),
            "observed_mean_moments":ev["X"].mean(axis=0),"mean_moment_mcse":ev["X"].std(axis=0,ddof=1)/math.sqrt(len(ev["X"])),
            "population_moments":references[sid]["values"],"distribution_verified_by_exact_same_seed_old_generator_tests":True}
    write_json(directory/"generator_audit.json",generator_audit)
    return {"status":"completed","scenarios":len(series_map),"core_independent_graphs":calibration_graphs+evaluation_graphs,
        "calibration_graphs":calibration_graphs,"evaluation_graphs":evaluation_graphs,
        "insertion_backgrounds":sum(x["graphs"] for x in insertions.values()),
        "weight_freeze_sha256":weight_hash,"no_evaluation_used_for_weight_selection":True,"fit_stage4_nonlinear_estimators":0}


def find_run(root,experiment,source_hash):
    registry=json.loads((Path(root)/"reports/stage4/s1/results_manifest.json").read_text())
    found=[r for r in registry["experiments"] if r["experiment"]==experiment and r["source_sha256"]==source_hash and r["status"]=="completed"]
    if len(found)!=1:raise ValueError(f"Exactly one passing prior {experiment} required")
    p=Path(root)/found[0]["run_id"]
    if content_hash(verify_run(p))!=content_hash(found[0]):raise ValueError("Prior run manifest disagrees")
    return p


def audit_historical_bounds(root):
    import csv
    from .stage4_s1_scores import complete_b_information,null_score_upper_log
    rows=[]
    with (Path(root)/"reports/stage4/information_summary.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["generator"]!="GEN-IID" or r["status"]!="ok":continue
            n=int(r["n"]);b=float(r["b"]);tau=float(r["tau"]);I=float(r["information"])
            logbound=(math.log(complete_b_information(n,b)) if b>0 else null_score_upper_log(n,population_alpha(n,tau),tau))
            rows.append({"n":n,"tau":tau,"b":b,"moment_set":r["moment_set"],"historical_information":I,
                "log_bound":logbound,"log_information_ratio":math.log(I)-logbound,"bound_violated":math.log(I)>logbound,
                "bound_type":"complete_internal" if b>0 else "observed_U_G_null_upper","information_clipped":False})
    return {"rows":rows,"internal_rows":sum(r["b"]>0 for r in rows),
        "internal_violations":sum(r["b"]>0 and r["bound_violated"] for r in rows),
        "historical_source_file_sha256":sha256_file(Path(root)/"reports/stage4/information_summary.csv")}


def register_s1_manifest(path,manifest):
    """Publish against fresh state under a lock; concurrent phases retain both."""
    path=Path(path)
    with _manifest_lock(path.with_name(".manifest.lock")):
        registry=json.loads(path.read_text()) if path.exists() else {"schema_version":1,"experiments":[]}
        existing=[r for r in registry["experiments"] if r["run_id"]==manifest["run_id"]]
        if existing:
            if len(existing)!=1 or content_hash(existing[0])!=content_hash(manifest):
                raise ValueError("Registered completed manifest differs; no overwrite allowed")
            return
        registry["experiments"].append(manifest);write_json(path,registry)


def run_s1(config_path,root):
    root=Path(root).resolve();config=yaml.safe_load(Path(config_path).read_text());exp=config.get("experiment")
    allowed=("s1a_validation","s1b_covariance","s1c_holdout","s1d_boundary","s1e_error_sources")
    if config.get("scope")!="S1-only" or exp not in allowed:raise ValueError("Only S1 phases authorized")
    report=root/"reports/stage4/s1";v=s1_version(root);freeze=json.loads((report/"source_freeze.json").read_text());tests=json.loads((report/"source_tests.json").read_text())
    if v["source_sha256"]!=freeze["source_sha256"] or v["source_sha256"]!=tests["source_sha256"] or sha256_file(report/"source_tests.json")!=freeze["source_tests_sha256"]:raise ValueError("Frozen S1 source/tests changed")
    for key,name in (("pytest_log_sha256","pytest.log"),("junit_sha256","tests.xml")):
        if sha256_file(report/name)!=tests[key]:raise ValueError("Frozen S1 regression evidence changed")
    if tests["status"]!="passed" or any(tests["counts"][k] for k in ("failures","errors","skipped")):raise ValueError("Complete regression required")
    predecessors={"s1b_covariance":"s1a_validation","s1c_holdout":"s1b_covariance","s1d_boundary":"s1c_holdout","s1e_error_sources":"s1c_holdout"}
    if exp in predecessors:find_run(root,predecessors[exp],v["source_sha256"])
    run_id=f"stage4_s1_runs/{exp}/{content_hash(config)[:12]}/{v['source_sha256'][:12]}";directory=root/run_id
    registry_path=report/"results_manifest.json";registry=json.loads(registry_path.read_text()) if registry_path.exists() else {"schema_version":1,"experiments":[]}
    if (directory/"run_manifest.json").exists():
        previous=verify_run(directory)
        if previous["status"]!="completed":raise ValueError("Preserved failed run; inspect before a different source/config run")
        return directory
    if any(r["run_id"]==run_id for r in registry["experiments"]):raise ValueError("Restore registered missing raw results before resuming")
    if directory.exists() and any(directory.iterdir()):raise ValueError("Preserved partial run; inspect before retry")
    directory.mkdir(parents=True)
    for name,obj in (("config.json",config),("source_version.json",v),("source_freeze.json",freeze),("environment.json",environment())):write_json(directory/name,obj)
    started=time.perf_counter();status="completed";summary=None;error=None
    with threadpool_limits(limits=1),monitored_budget(config["wall_budget_seconds"]) as resources:
        try:
            if exp=="s1a_validation":
                from .stage4_s1_exact import run_exact_validation
                summary=run_exact_validation(config)
                if summary["status"] not in ("passed","completed"):raise RuntimeError("S1a mathematical reference failed")
                write_json(directory/"historical_bound_audit.json",audit_historical_bounds(root))
                from .stage4_weighted_triangles import population_weighted_triangle_moment
                from scipy.special import expit
                tiny=[]
                for n in (3,100):
                    value=population_weighted_triangle_moment(n,-40.,0.,0.,0)
                    expected=math.comb(n-1,2)*float(expit(-40.))**3
                    err=abs(value["false"]/expected-1)
                    tiny.append({"n":n,"alpha":-40.,"moment":value,"independent_uniform_expectation":expected,"relative_error":err})
                    if err>1e-12 or value["false"]<=0:raise RuntimeError("Sparse logmissing R regression failed")
                write_json(directory/"sparse_probability_audit.json",tiny)
            elif exp=="s1b_covariance":summary=run_covariance(directory,config,v)
            elif exp=="s1c_holdout":
                from .stage4_s1_holdout import run_holdout
                summary=run_holdout(root,directory,config,v)
            elif exp=="s1d_boundary":
                from .stage4_s1_boundary import run_boundary
                summary=run_boundary(root,directory,config,v)
            else:
                from .stage4_s1_diagnostics import run_error_sources
                summary=run_error_sources(root,directory,config,v)
            write_json(directory/"summary.json",summary)
        except Exception as exc:
            status="failed";error=str(exc);write_json(directory/"failure.json",{"error_type":type(exc).__name__,"error":error,"traceback":traceback.format_exc()})
    index={str(p.relative_to(directory)):sha256_file(p) for p in sorted(directory.rglob("*")) if p.is_file()}
    write_json(directory/"artifact_index.json",index)
    manifest={"run_id":run_id,"experiment":exp,"source_sha256":v["source_sha256"],"code_commit":v["code_commit"],"config_hash":content_hash(config),
        "status":status,"error":error,"created_at":utc_now(),"wall_seconds":time.perf_counter()-started,"resources":resources,
        "artifact_index_sha256":sha256_file(directory/"artifact_index.json"),"raw_artifacts":len(index),"scope":"S1-only"}
    write_json(directory/"run_manifest.json",manifest);register_s1_manifest(registry_path,manifest)
    if status!="completed":raise RuntimeError(f"{error}; failed evidence preserved at {directory}")
    return directory
