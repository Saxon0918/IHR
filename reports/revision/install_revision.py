"""Guarded fast-forward delivery to the user's existing IHR/main checkout.

Default is a read-only preflight. --apply performs the already prepared
fast-forward, lossless result restoration and target installation checks.
It never pushes, resets, deletes files or rewrites original study evidence.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

BASE = "bbf28e4f160963659771ebce36531c25ecca0f73"
STUDY = "2b5ce0fd814d224f228aba08241c729b7aff6dc9212546187bfb7bbdff05b0a1"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def safe(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Unsafe relative path: {name}")
    path = root
    for component in rel.parts:
        path = path / component
        if path.is_symlink():
            raise ValueError(f"Refusing symbolic link: {path}")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes root: {name}")
    return path


def current_source(root, env):
    result = subprocess.check_output([sys.executable, "-c",
        "import json; from pathlib import Path; from ihr.revision_experiments import revision_version; "
        "print(json.dumps(revision_version(Path.cwd())))"], cwd=root, env=env, text=True)
    return json.loads(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, default=Path("/Users/saxon.zhu/PycharmProjects/IHR"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if source == target:
        raise ValueError("Source and target must be distinct checkouts")
    if git(source, "branch", "--show-current") != "main" or git(target, "branch", "--show-current") != "main":
        raise ValueError("Both checkouts must be on main")
    if git(source, "rev-parse", "HEAD") != args.source_commit:
        raise ValueError("Source HEAD changed since the delivery plan")
    if git(target, "rev-parse", "HEAD") != BASE:
        raise ValueError("Target HEAD changed from audited baseline; re-review required")
    if git(source, "status", "--porcelain") or git(target, "status", "--porcelain"):
        raise ValueError("A checkout has uncommitted/untracked changes; refusing to overwrite")
    subprocess.run(["git", "-C", str(source), "merge-base", "--is-ancestor", BASE, args.source_commit], check=True)
    env_source = {**os.environ, "PYTHONPATH": str(source / "src"), "OMP_NUM_THREADS": "1",
                  "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    env_target = {**env_source, "PYTHONPATH": str(target / "src")}
    version = current_source(source, env_source)
    verification = json.loads((source / "reports/revision/release_source_tests.json").read_text())
    compatibility = json.loads((source / "reports/revision/release_compatibility_manifest.json").read_text())
    if verification["status"] != "passed" or verification["source_sha256"] != version["source_sha256"]:
        raise ValueError("No passing release verification for current source")
    if compatibility["status"] != "passed" or compatibility["release_source_sha256"] != version["source_sha256"]:
        raise ValueError("Default-one compatibility was not verified for current source")
    for field, filename in (("pytest_log_sha256", "release_pytest.log"), ("junit_sha256", "release_tests.xml"),
                            ("compatibility_manifest_sha256", "release_compatibility_manifest.json")):
        if sha(source / "reports/revision" / filename) != verification[field]:
            raise ValueError(f"Release verification file changed: {filename}")
    baseline = json.loads(args.baseline.read_text())
    for name, expected in baseline.items():
        path = safe(target, name)
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Target baseline file changed: {name}")
    # Check new tracked paths too, including ignored paths that Git might overwrite.
    added = subprocess.check_output(["git", "-C", str(source), "diff", "--name-only", "--diff-filter=A", "-z",
                                     BASE, args.source_commit]).decode().split("\0")
    for name in filter(None, added):
        path = safe(target, name)
        if path.exists() and (not path.is_file() or sha(path) != sha(safe(source, name))):
            raise ValueError(f"New tracked path conflicts with target: {name}")
    runs = json.loads((source / "reports/revision/results_manifest.json").read_text())["experiments"]
    if len(runs) != 7 or sum(r["records"] for r in runs) != 2320:
        raise ValueError("Unexpected study coverage")
    if any(r["source_sha256"] != STUDY or not r["status"].startswith("completed") for r in runs):
        raise ValueError("Study source or completion status mismatch")
    archive = json.loads((source / "results/revision/archive_manifest.json").read_text())
    index_path = source / archive["file_index"]["path"]
    if sha(index_path) != archive["file_index"]["sha256"]:
        raise ValueError("Result index changed")
    with gzip.open(index_path, "rt") as stream:
        entries = [json.loads(line) for line in stream]
    if len(entries) != 8201 or len({row["path"] for row in entries}) != 8201:
        raise ValueError("Unexpected raw result coverage")
    for row in entries:
        if not row["path"].startswith("revision_runs/"):
            raise ValueError("Revision archive contains a non-revision path")
        raw = safe(source, row["path"])
        if not raw.is_file() or raw.stat().st_size != row["size_bytes"] or sha(raw) != row["sha256"]:
            raise ValueError(f"Source result changed: {row['path']}")
        destination = safe(target, row["path"])
        if destination.exists() and (not destination.is_file() or sha(destination) != row["sha256"]):
            raise ValueError(f"Target result conflicts: {row['path']}")
    preserved_names = [name for name in baseline
                       if name.startswith(("results/", "data/", "reports/archive/"))
                       and name != "results/restore_results.py"]
    preserved_names += ["reports/oracle_gate.json", "results_manifest.json", "reports/continuation_report.md"]
    preserved = {name: baseline[name] for name in preserved_names}
    plan = {"status": "preflight_passed", "source": str(source), "target": str(target),
            "source_commit": args.source_commit, "target_base": BASE,
            "release_source_sha256": version["source_sha256"], "study_source_sha256": STUDY,
            "baseline_manifest_sha256": sha(args.baseline), "baseline_files_verified": len(baseline),
            "complete_runs": 7, "record_units": 2320, "raw_files_preflight_verified": len(entries),
            "release_tests": verification["tests"], "apply": args.apply}
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if not args.apply:
        return
    started = time.perf_counter()
    subprocess.run(["git", "-C", str(target), "fetch", "--no-tags", str(source), "main"], check=True)
    if git(target, "rev-parse", "FETCH_HEAD") != args.source_commit:
        raise ValueError("Fetched HEAD differs from reviewed source")
    subprocess.run(["git", "-C", str(target), "merge", "--ff-only", "FETCH_HEAD"], check=True)
    report = target / "reports/revision"
    def checked(command, log, timeout=300):
        with (report / log).open("w") as stream:
            result = subprocess.run(command, cwd=target, env=env_target, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f"Target verification failed: {log}; source and original results retained")
    checked([sys.executable, "results/restore_results.py", "--manifest", "results/revision/archive_manifest.json"],
            "installation_restore.log")
    for row in entries:
        path = safe(target, row["path"])
        if sha(path) != row["sha256"]:
            raise ValueError(f"Delivered raw file differs: {row['path']}")
    installed = current_source(target, env_target)
    if installed["source_sha256"] != version["source_sha256"]:
        raise ValueError("Installed source differs")
    checked([sys.executable, "-m", "pytest", "-q", "--junitxml", str(report / "installation_tests.xml")],
            "installation_pytest.log")
    suites = ET.parse(report / "installation_tests.xml").getroot()
    test_count = sum(int(s.attrib.get("tests", 0)) for s in suites.iter("testsuite"))
    if test_count != verification["tests"]:
        raise ValueError("Target test count differs from release verification")
    checked([sys.executable, "-m", "ihr", "--help"], "installation_cli_help.log")
    checked([sys.executable, "-m", "ihr", "reconstruct", "data/example_graph.json", "--config",
             "configs/reconstruct.yaml", "--output", "reports/revision/installation_cli_smoke", "--seed", "0"],
            "installation_cli_smoke.log")
    for name, expected in preserved.items():
        if sha(target / name) != expected:
            raise ValueError(f"Original evidence changed: {name}")
    if current_source(target, env_target)["source_sha256"] != installed["source_sha256"]:
        raise ValueError("Source changed during target checks")
    result = {**plan, "status": "passed", "target_tests_passed": test_count,
              "target_raw_files_verified": len(entries), "original_evidence_files_unchanged": len(preserved),
              "original_oracle_gate": json.loads((target / "reports/oracle_gate.json").read_text()),
              "wall_seconds": time.perf_counter() - started,
              "logs": {name: sha(report / name) for name in (
                  "installation_restore.log", "installation_pytest.log", "installation_tests.xml",
                  "installation_cli_help.log", "installation_cli_smoke.log")}}
    (report / "installation_manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "target_tests_passed", "target_raw_files_verified", "wall_seconds")}))


if __name__ == "__main__":
    main()
