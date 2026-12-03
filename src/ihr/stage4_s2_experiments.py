"""Source-frozen S2 studies, with immutable histories and explicit gates."""
from __future__ import annotations

import json
from pathlib import Path
import time
import traceback

import yaml
from threadpoolctl import threadpool_limits

from .io import content_hash, sha256_file, write_json
from .provenance import environment, utc_now, _manifest_lock
from .experiments import monitored_budget
from .stage4_s1_experiments import s1_version
from .stage4_experiments import verify_run

BASELINE = "1a06e7a6bd2640249bbddd2d089c8e8d0d924397"
PHASES = ("s2a_validation", "s2b_geometry", "s2c_oracle", "s2d_development")


def s2_version(root):
    root = Path(root); version = s1_version(root); files = dict(version["source_files"])
    for name in ("docs/stage4_s2_protocol.md", "STAGE4_S2_CONTRACT.md",
                 "reports/stage4/s2/preregistration.md", "reports/stage4/s2/theory_audit.md"):
        files[name] = sha256_file(root/name)
    return {**version, "source_files": files, "source_sha256": content_hash(files)}


def verify_frozen_source(root, version):
    root = Path(root); report = root/"reports/stage4/s2"
    frozen = json.loads((report/"source_freeze.json").read_text())
    tests = json.loads((report/"source_tests.json").read_text())
    if (frozen["source_sha256"] != version["source_sha256"] or
        tests["source_sha256"] != version["source_sha256"]):
        raise ValueError("S2 source/config/tests changed after full frozen regression")
    if frozen["source_tests_sha256"] != sha256_file(report/"source_tests.json"):
        raise ValueError("S2 frozen regression evidence changed")
    for field, name in (("pytest_log_sha256", "pytest.log"), ("junit_sha256", "tests.xml")):
        if tests[field] != sha256_file(report/name): raise ValueError("S2 regression log changed")
    if tests["status"] != "passed" or any(tests["counts"][k] for k in ("failures", "errors", "skipped")):
        raise ValueError("Complete passing S2 regression required")
    return frozen


def find_s2_run(root, experiment, source_hash):
    root = Path(root); path = root/"reports/stage4/s2/results_manifest.json"
    registry = json.loads(path.read_text()) if path.exists() else {"experiments": []}
    matches = [r for r in registry["experiments"] if r["experiment"] == experiment
               and r["source_sha256"] == source_hash and r["status"] == "completed"]
    if len(matches) != 1: raise ValueError(f"One completed frozen {experiment} required; found {len(matches)}")
    row = matches[0]; directory = root/row["run_id"]
    if content_hash(verify_run(directory)) != content_hash(row):
        raise ValueError("S2 result registry differs from its closed run")
    return directory, json.loads((directory/"summary.json").read_text())


def check_phase_gate(root, experiment, version):
    if experiment == "s2a_validation": return {}
    _, a = find_s2_run(root, "s2a_validation", version["source_sha256"])
    if a.get("status") != "passed" or not a.get("gate_A_mathematical_harness_passed"):
        raise ValueError("Passing complete S2a mathematics required")
    if experiment == "s2b_geometry": return {"gate_A": "passed"}
    _, b = find_s2_run(root, "s2b_geometry", version["source_sha256"])
    # Oracle mechanism studies can continue for an accessible EXT5 while the
    # affected EXT3 candidate stays explicitly paused. No gate is relabelled.
    per = b.get("per_candidate", {})
    if not per or per.get("EXT5-C10", {}).get("status") != "supported":
        raise ValueError("S2b must establish EXT5 main-region root accessibility before Oracle expansion")
    gates = {"gate_A": "passed", "gate_B": b.get("gate_B"), "per_candidate": per}
    if experiment == "s2c_oracle": return gates
    cdir, c = find_s2_run(root, "s2c_oracle", version["source_sha256"])
    if not c.get("Gate_C_statistical_screen_passed"):
        raise ValueError("S2c actual nonlinear improvement screen required; explanation alone cannot pass")
    path = Path(root)/"reports/stage4/s2/development_admission.json"
    if not path.exists(): raise ValueError("Expert review of the concrete A–C evidence required before S2d")
    review = json.loads(path.read_text())
    if review.get("source_sha256") != version["source_sha256"] or review.get("approved_for_S2d") is not True:
        raise ValueError("No matching reviewed S2d admission")
    if (review.get("reviewed_oracle_summary_sha256") != sha256_file(cdir/"oracle_summary.json") or
        review.get("reviewed_oracle_run_id") != str(cdir.relative_to(Path(root)))):
        raise ValueError("Reviewed Oracle evidence changed")
    return {**gates, "gate_C": "supported_for_development", "expert_review": review}


def register_s2_manifest(path, manifest):
    path = Path(path)
    with _manifest_lock(path.with_name(".manifest.lock")):
        registry = json.loads(path.read_text()) if path.exists() else {"schema_version": 1, "experiments": []}
        found = [r for r in registry["experiments"] if r["run_id"] == manifest["run_id"]]
        if found:
            if len(found) != 1 or content_hash(found[0]) != content_hash(manifest):
                raise ValueError("Conflicting immutable S2 registration")
            return
        registry["experiments"].append(manifest); write_json(path, registry)


def run_s2(config_path, root):
    root = Path(root).resolve(); config = yaml.safe_load(Path(config_path).read_text())
    exp = config.get("experiment")
    if exp == "s2e_holdout":
        raise ValueError("S2e requires separate human authorization after frozen S2d review (protocol section16 step5); no EVAL2 generated")
    if config.get("scope") != "S2-only" or exp not in PHASES:
        raise ValueError("Only the gated S2a–d scope is implemented; S3–S6 are not scheduled")
    version = s2_version(root); frozen = verify_frozen_source(root, version)
    cfg_hash = content_hash(config)
    if cfg_hash not in set(frozen.get("allowed_config_hashes", {}).values()):
        raise ValueError("Actual study configuration is not in the frozen configuration set")
    gates = check_phase_gate(root, exp, version)
    run_id = f"stage4_s2_runs/{exp}/{cfg_hash[:12]}/{version['source_sha256'][:12]}"
    directory = root/run_id; registry_path = root/"reports/stage4/s2/results_manifest.json"
    if (directory/"run_manifest.json").exists():
        manifest = verify_run(directory)
        if manifest["status"] != "completed": raise ValueError("Earlier failed S2 run preserved; inspect before any changed execution")
        register_s2_manifest(registry_path, manifest)
        return directory
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Unclosed S2 evidence exists; preserve and inspect before explicit checkpoint recovery")
    directory.mkdir(parents=True, exist_ok=True)
    for name, obj in (("config.json", config), ("source_version.json", version),
                      ("environment.json", environment()), ("source_freeze.json", frozen), ("admission.json", gates)):
        write_json(directory/name, obj)
    evidence = directory/"test_evidence"; evidence.mkdir()
    for name in ("source_tests.json", "pytest.log", "tests.xml"):
        (evidence/name).write_bytes((root/"reports/stage4/s2"/name).read_bytes())
    started = time.perf_counter(); status = "completed"; error = None
    # Dispatch stops at the study limit. Grace only lets already admitted
    # per-method bounded jobs close their evidence, rather than dropping rows.
    outer_wall = float(config.get("phase_wall_budget_seconds", 14400.))+900.
    with threadpool_limits(limits=1), monitored_budget(outer_wall) as resources:
        try:
            if exp == "s2a_validation":
                from .stage4_s2_validation import run_validation
                summary = run_validation(config.get("validation"))
            elif exp == "s2b_geometry":
                from .stage4_s2_geometry_study import run_geometry
                summary = run_geometry(root, directory, config, version)
            elif exp == "s2c_oracle":
                from .stage4_s2_oracle import run_oracle
                summary = run_oracle(root, directory, config, version)
            else:
                from .stage4_s2_development import run_development
                summary = run_development(root, directory, config, version)
            write_json(directory/"summary.json", summary)
            if summary.get("status") not in ("passed", "completed"):
                status = "partial" if str(summary.get("status", "")).startswith("partial") else "failed"
                error = f"S2 phase returned {summary.get('status')}"
        except Exception as exc:
            status = "failed"; error = str(exc)
            write_json(directory/"failure.json", {"type": type(exc).__name__, "error": error, "traceback": traceback.format_exc()})
    index = {str(p.relative_to(directory)): sha256_file(p) for p in sorted(directory.rglob("*")) if p.is_file()}
    write_json(directory/"artifact_index.json", index)
    manifest = {"run_id": run_id, "experiment": exp, "status": status, "error": error,
        "source_sha256": version["source_sha256"], "code_commit": version["code_commit"], "config_hash": cfg_hash,
        "artifact_index_sha256": sha256_file(directory/"artifact_index.json"), "raw_artifacts": len(index),
        "created_at": utc_now(), "wall_seconds": time.perf_counter()-started, "resources": resources,
        "scope": "S2-only", "S2e_executed": False, "S3_through_S6_executed": False}
    write_json(directory/"run_manifest.json", manifest); register_s2_manifest(registry_path, manifest)
    if status != "completed": raise RuntimeError(f"{error}; complete failed/partial evidence preserved at {directory}")
    return directory
