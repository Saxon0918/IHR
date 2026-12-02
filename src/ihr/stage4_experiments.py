"""Frozen and hashed S0-only execution; no automatic expansion to S1–S6."""
from __future__ import annotations

import json
from pathlib import Path
import time
import traceback

import yaml
from threadpoolctl import threadpool_limits

from .experiments import monitored_budget
from .io import content_hash, sha256_file, write_json
from .provenance import environment, utc_now
from .stage3_experiments import stage3_version


def stage4_version(root):
    root=Path(root);base=stage3_version(root);files=dict(base["source_files"])
    paths=list((root/"scripts").rglob("*.py"))+[root/p for p in (
        "docs/stage4_protocol.md","STAGE4_CONTRACT.md","reports/stage4/preregistration.md","reports/stage4/theory_audit.md")]
    files.update({str(p.relative_to(root)):sha256_file(p) for p in paths if p.is_file()})
    return {**base,"source_files":files,"source_sha256":content_hash(files)}


def verify_run(directory):
    directory=Path(directory);manifest=json.loads((directory/"run_manifest.json").read_text())
    index=directory/"artifact_index.json"
    if sha256_file(index)!=manifest["artifact_index_sha256"]:raise ValueError("Artifact index changed")
    expected=json.loads(index.read_text())
    actual={str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}-{"run_manifest.json","artifact_index.json"}
    if actual!=set(expected):raise ValueError("Unindexed or missing raw output")
    for name,digest in expected.items():
        if sha256_file(directory/name)!=digest:raise ValueError(f"Raw output changed: {name}")
    return manifest


def run_stage4(config_path,root):
    root=Path(root).resolve();path=Path(config_path)
    config=yaml.safe_load(path.read_text())
    if config.get("scope")!="S0-only" or config.get("experiment") not in ("s0_validation","s0_history"):
        raise ValueError("This delivery implements S0 only; S1–S6 are not authorized")
    version=stage4_version(root);report=root/"reports/stage4"
    frozen=json.loads((report/"source_freeze.json").read_text())
    tests=json.loads((report/"source_tests.json").read_text())
    if sha256_file(report/"source_tests.json")!=frozen["source_tests_sha256"]:
        raise ValueError("Frozen regression evidence changed")
    for key,name in (("pytest_log_sha256","pytest.log"),("junit_sha256","tests.xml")):
        if sha256_file(report/name)!=tests[key]:raise ValueError("Regression log/XML evidence changed")
    if frozen["source_sha256"]!=version["source_sha256"] or tests["source_sha256"]!=version["source_sha256"]:
        raise ValueError("Source/config/tests changed after frozen regression; no research run allowed")
    if tests["status"]!="passed" or any(tests["counts"][k] for k in ("failures","errors","skipped")):
        raise ValueError("Complete passing regression required")
    if config["experiment"]=="s0_history":
        registry=json.loads((report/"results_manifest.json").read_text())
        valid=[r for r in registry["experiments"] if r["experiment"]=="s0_validation" and r["source_sha256"]==version["source_sha256"] and r["status"]=="completed"]
        if not valid or any(content_hash(verify_run(root/r["run_id"]))!=content_hash(r) for r in valid):
            raise ValueError("Passing mathematical S0-A/B required before S0-C")
    cfg_hash=content_hash(config);run_id=f"stage4_runs/{config['experiment']}/{cfg_hash[:12]}/{version['source_sha256'][:12]}"
    directory=root/run_id
    registry_path=report/"results_manifest.json"
    registry=json.loads(registry_path.read_text()) if registry_path.exists() else {"schema_version":1,"experiments":[]}
    registered=[r for r in registry["experiments"] if r["run_id"]==run_id]
    if (directory/"run_manifest.json").exists():
        old=verify_run(directory)
        if registered and (len(registered)!=1 or content_hash(old)!=content_hash(registered[0])):
            raise ValueError("Raw run and results registry disagree")
        if old["status"]!="completed":raise ValueError("Previous failure preserved; inspect before a new source/config execution")
        return directory
    if registered:
        raise ValueError("Registered raw run is missing: restore results/stage4/archive_manifest.json before resuming")
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Partial raw run exists; preserve and inspect before retrying")
    directory.mkdir(parents=True,exist_ok=True)
    for name,obj in (("config.json",config),("source_version.json",version),("environment.json",environment()),("source_freeze.json",frozen)):
        write_json(directory/name,obj)
    started=time.perf_counter();status="completed";error=None
    with threadpool_limits(limits=int(config["native_threads"])):
        with monitored_budget(config["wall_budget_seconds"]) as resources:
            try:
                if config["experiment"]=="s0_validation":
                    from .stage4_validation import exact_probability_checks,motif_checks,gaussian_checks,kernel_checks
                    for name,fn in (("exact_probability",exact_probability_checks),("motifs",motif_checks),
                                    ("gaussian",gaussian_checks),("kernel",kernel_checks)):
                        print(f"S0 validation: {name}",flush=True)
                        out=fn(config);write_json(directory/f"{name}.json",out)
                        if out["status"]!="passed":raise RuntimeError(f"S0 {name} validation failed")
                    write_json(directory/"summary.json",{"status":"passed","sections":["exact_probability","motifs","gaussian","kernel"],"new_performance_graphs":0})
                else:
                    from .stage4_history import run_history
                    out=run_history(root,directory,config,version)
                    write_json(directory/"summary.json",out)
                    if out["status"] not in ("passed","completed"):raise RuntimeError("Historical verification failed")
            except Exception as exc:
                status="failed";error=str(exc)
                write_json(directory/"failure.json",{"error_type":type(exc).__name__,"reason":str(exc),"traceback":traceback.format_exc()})
    index={str(p.relative_to(directory)):sha256_file(p) for p in sorted(directory.rglob("*")) if p.is_file()}
    write_json(directory/"artifact_index.json",index)
    manifest={"run_id":run_id,"experiment":config["experiment"],"status":status,"source_sha256":version["source_sha256"],
        "code_commit":version["code_commit"],"source_freeze_commit":frozen["code_commit"],"config_hash":cfg_hash,"created_at":utc_now(),
        "artifact_index_sha256":sha256_file(directory/"artifact_index.json"),"raw_artifacts":len(index),
        "wall_seconds":time.perf_counter()-started,"resources":resources,"new_performance_graphs":0,"scope":"S0-only","error":error}
    write_json(directory/"run_manifest.json",manifest)
    registry["experiments"].append(manifest);write_json(registry_path,registry)
    if status!="completed":raise RuntimeError(f"{error}; raw failure preserved in {directory}")
    return directory
