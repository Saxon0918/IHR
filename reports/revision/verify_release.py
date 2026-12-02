"""Verify a post-study release without modifying frozen research evidence."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ihr.data import Graph
from ihr.io import sha256_file, write_json
from ihr.provenance import environment
from ihr.revision_experiments import estimate_parameters, revision_version, rho_values
import numpy as np

STUDY_COMMIT = "97ad2ad5e16256049821db1ac096683b4d1baf25"
STUDY_SOURCE = "2b5ce0fd814d224f228aba08241c729b7aff6dc9212546187bfb7bbdff05b0a1"


def main():
    report = ROOT / "reports/revision"
    immutable = ["current_source_tests.json", "revision_pytest.log", "revision_tests.xml",
                 "r0_report.json", "r0_report.md", "r0_gate.json", "results_manifest.json",
                 "source_increment.bundle"]
    before = {p: sha256_file(report / p) for p in immutable}
    version = revision_version(ROOT)
    study = json.loads((report / "current_source_tests.json").read_text())
    assert study["status"] == "passed" and study["source_sha256"] == STUDY_SOURCE
    frozen = subprocess.check_output(
        ["git", "show", f"{STUDY_COMMIT}:src/ihr/revision_experiments.py"], cwd=ROOT)
    namespace = {"__name__": "ihr._frozen_revision_experiments", "__package__": "ihr"}
    exec(compile(frozen, "97ad2ad:src/ihr/revision_experiments.py", "exec"), namespace)
    # Two disconnected observed triangles and isolated/background vertices.
    # Both functions really fit the same graph with identical random streams.
    graph = Graph(8, ((0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)))
    config = {"public_kappa3": 1.0, "lambda_u": 1.0, "legacy_fit": {
        "initializations": ["no_high", "greedy"], "outer_iterations": 3,
        "stable_iterations": 2, "time_limit": 60,
        "inference": {"exact_limit": 20}, "inner_inference": {"exact_limit": 20}}}
    rows = []
    for method in ("PE01-U", "PE01-D", "PE03-U", "PE03-D"):
        seed = 2026120209
        old = namespace["estimate_parameters"](graph, method, copy.deepcopy(config), np.random.default_rng(seed))
        new = estimate_parameters(graph, method, copy.deepcopy(config), np.random.default_rng(seed))
        pairs = tuple((i, j) for i in range(graph.n) for j in range(i + 1, graph.n))
        old_rho, new_rho = rho_values(old.rho, pairs), rho_values(new.rho, pairs)
        assert np.array_equal(old_rho, new_rho), method
        assert old.pi == new.pi and old.parameters == new.parameters, method
        assert old.diagnostics["pi_initial"] == new.diagnostics["pi_initial"], method
        assert old.diagnostics["pi_prior_shapes"] == new.diagnostics["pi_prior_shapes"], method
        rows.append({"method": method, "seed": seed, "actual_fits": 2,
                     "rho_exact_equal": True, "pi_exact_equal": True,
                     "parameters_exact_equal": True, "prior_initial_and_shapes_equal": True,
                     "max_abs_rho_difference": float(np.max(np.abs(old_rho - new_rho))),
                     "pi": new.pi, "scope": "technical_default_one_compatibility_not_research"})
    write_json(report / "release_compatibility_manifest.json", {
        "status": "passed", "study_commit": STUDY_COMMIT, "study_source_sha256": STUDY_SOURCE,
        "release_code_commit": version["code_commit"], "release_source_sha256": version["source_sha256"],
        "frozen_dispatch_file_sha256": hashlib.sha256(frozen).hexdigest(),
        "default_public_kappa3": 1.0, "comparisons": rows,
        "excluded_from_comparison": "wall-clock and timing diagnostics",
        "studies_rerun": False, "original_study_artifact_hashes": before})
    started = time.perf_counter()
    with (report / "release_pytest.log").open("w") as stream:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "--junitxml",
                                 str(report / "release_tests.xml")], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    import xml.etree.ElementTree as ET
    suites = ET.parse(report / "release_tests.xml").getroot()
    count = sum(int(s.attrib.get("tests", 0)) for s in suites.iter("testsuite"))
    current = revision_version(ROOT)
    assert current["source_sha256"] == version["source_sha256"], "Source changed during verification"
    assert {p: sha256_file(report / p) for p in immutable} == before, "Frozen evidence changed"
    manifest = {**version, "status": "passed" if result.returncode == 0 else "failed",
                "exit_code": result.returncode, "tests": count,
                "wall_seconds": time.perf_counter() - started, "environment": environment(),
                "source_unchanged_during_tests": True, "original_study_evidence_unchanged": True,
                "study_source_sha256": STUDY_SOURCE,
                "pytest_log_sha256": sha256_file(report / "release_pytest.log"),
                "junit_sha256": sha256_file(report / "release_tests.xml"),
                "compatibility_manifest_sha256": sha256_file(report / "release_compatibility_manifest.json")}
    write_json(report / "release_source_tests.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("status", "tests", "code_commit", "source_sha256", "wall_seconds")}))
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
