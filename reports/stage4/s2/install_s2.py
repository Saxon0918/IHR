"""Reviewed local main delivery. Default preflight never writes the target.

--apply is intended to be invoked by the controller through its permission
tool. It performs only a local fetch and ff-only merge, restores S2 originals,
then verifies the installed source, full regression, CLI and old file bytes.
It never commits, pushes, resets, stashes, or overwrites target edits.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import traceback
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True

BASE = "1a06e7a6bd2640249bbddd2d089c8e8d0d924397"
ALLOWED_OLD_CHANGES = {".gitignore", "README.md", "pyproject.toml", "src/ihr/__init__.py", "src/ihr/cli.py"}
PHASES = {"s2a_validation", "s2b_geometry", "s2c_oracle", "s2d_development"}
LIMIT = 48 * 1024 ** 2


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True,
                                   env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).strip()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def safe(root, name):
    root = Path(root).resolve()
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Unsafe delivery path: {name}")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Delivery path escapes root: {name}")
    for ancestor in (path, *path.parents):
        if ancestor == root.parent:
            break
        if ancestor.is_symlink():
            raise ValueError(f"Delivery symlink refused: {name}")
    return path


def environment(root):
    return {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "MPLBACKEND": "Agg"}


def read_json(path):
    return json.loads(Path(path).read_text())


def archive_module(source):
    path = source / "reports/stage4/s2/archive_s2.py"
    spec = importlib.util.spec_from_file_location("reviewed_s2_archive_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_archive(root, relative):
    """Read every gzip/tar member; no restoration occurs in preflight."""
    manifest_path = safe(root, relative)
    manifest = read_json(manifest_path)
    index_path = safe(root, manifest["file_index"]["path"])
    if sha(index_path) != manifest["file_index"]["sha256"]:
        raise ValueError("Raw file-index checksum changed")
    with gzip.open(index_path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    expected = {row["path"]: row for row in rows}
    if len(expected) != len(rows) or len(rows) != manifest["total_files"]:
        raise ValueError("Duplicate/missing archive index rows")
    seen = set()
    for archive in manifest["archives"]:
        path = safe(root, archive["path"])
        if path.stat().st_size != archive["compressed_bytes"] or sha(path) != archive["sha256"]:
            raise ValueError("Compressed archive checksum/size changed")
        if relative == "results/stage4/s2/archive_manifest.json" and (
                path.stat().st_size >= LIMIT or archive.get("tar_stream_bytes", LIMIT) >= LIMIT):
            raise ValueError("S2 archive violates the <48MiB part contract")
        tar_bytes = 0
        with gzip.open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                tar_bytes += len(block)
                if relative == "results/stage4/s2/archive_manifest.json" and tar_bytes >= LIMIT:
                    raise ValueError("Actual S2 tar stream violates the <48MiB part contract")
        if tar_bytes != archive.get("tar_stream_bytes"):
            raise ValueError("Actual tar stream size differs from the archive manifest")
        archive_count = 0
        with tarfile.open(path, "r:gz") as stream:
            for member in stream:
                row = expected.get(member.name)
                if (not member.isfile() or row is None or member.name in seen or row["archive"] != path.name
                        or row["size_bytes"] != member.size):
                    raise ValueError("Unexpected/duplicate/mismatched archive member")
                safe(root, member.name)
                digest = hashlib.sha256()
                with stream.extractfile(member) as content:
                    for block in iter(lambda: content.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != row["sha256"]:
                    raise ValueError("Archived original checksum changed")
                seen.add(member.name)
                archive_count += 1
        if archive_count != archive["file_count"]:
            raise ValueError("Archive member count differs")
    if seen != set(expected):
        raise ValueError("Archive coverage differs from the original file index")
    return manifest, rows


def verify_analysis(source, runs, review):
    report = source / "reports/stage4/s2"
    manifests = sorted((report / "analysis").glob("*/output_manifest.json"))
    data_runs = [row for row in runs if row["experiment"] != "s2a_validation"]
    if not manifests:
        if data_runs or review.get("analysis_status") != "not_applicable" or not review.get("analysis_not_applicable_reason"):
            raise ValueError("Final analysis/review is missing; an unfinished report cannot be delivered as complete")
        return {"status": "explicitly_not_applicable", "reason": review["analysis_not_applicable_reason"], "manifests": []}
    if len(manifests) != 1:
        raise ValueError("Exactly one final analysis is required; keep draft previews outside the delivered analysis directory")
    frozen_source = read_json(report / "source_freeze.json")["source_sha256"]
    expected_runs = {}
    for row in sorted(runs, key=lambda row: row["created_at"]):
        if row["source_sha256"] == frozen_source:
            expected_runs[row["experiment"]] = row["run_id"]
    expected_registry = sha(report / "results_manifest.json")
    required_inputs = {"reports/stage4/s2/results_manifest.json": expected_registry}
    for row in runs:
        for name in ("run_manifest.json", "artifact_index.json"):
            relative = row["run_id"] + "/" + name
            required_inputs[relative] = sha(safe(source, relative))
    recorded_manifests = review.get("analysis_output_manifest_sha256")
    if not isinstance(recorded_manifests, dict) or set(recorded_manifests) != {
            path.relative_to(source).as_posix() for path in manifests}:
        raise ValueError("Delivery review must bind every final output manifest exactly")
    details = []
    for manifest_path in manifests:
        analysis = manifest_path.parent
        safe(source, analysis.relative_to(source).as_posix())
        safe(source, manifest_path.relative_to(source).as_posix())
        manifest = read_json(manifest_path)
        if (manifest.get("status") != "reviewed_final" or manifest.get("source_sha256") != frozen_source
                or manifest.get("selected_runs") != expected_runs
                or manifest.get("closed_registry_sha256") != expected_registry):
            raise ValueError("Final analysis must bind the current source and every closed current-source phase")
        files = manifest["files"]
        if isinstance(files, list):
            names = [row["path"] for row in files]
            if len(names) != len(set(names)):
                raise ValueError("Final analysis output manifest repeats file paths")
            files = {row["path"]: row for row in files}
        if not files:
            raise ValueError("Empty final analysis output manifest")
        actual = {path.relative_to(analysis).as_posix() for path in analysis.rglob("*") if path.is_file()}
        if actual - {"output_manifest.json", "visual_review.json"} != set(files):
            raise ValueError("Final analysis contains missing or unindexed output files")
        figures = []
        for name, row in files.items():
            path = safe(analysis, name)
            expected_size = row.get("bytes", row.get("size_bytes"))
            if not path.is_file() or sha(path) != row["sha256"] or path.stat().st_size != expected_size:
                raise ValueError(f"Final analysis output changed: {name}")
            if path.suffix.lower() in {".png", ".pdf", ".svg"}:
                figures.append(name)
        analysis_manifest = read_json(analysis / "analysis_manifest.json")
        figure_manifest = read_json(analysis / "figure_manifest.json")
        if (analysis_manifest.get("analysis_status") != "reviewed_final"
                or analysis_manifest.get("selected_source_sha256") != frozen_source
                or analysis_manifest.get("selected_runs") != expected_runs
                or figure_manifest.get("source_sha256") != frozen_source):
            raise ValueError("Final figure provenance is draft, incomplete, or bound to another source")
        inputs = analysis_manifest.get("input_sha256", {})
        if figure_manifest.get("input_sha256") != inputs:
            raise ValueError("Analysis and figure manifests must bind exactly the same inputs")
        if not all(inputs.get(name) == digest for name, digest in required_inputs.items()):
            raise ValueError("Final analysis omitted a closed-run manifest/index or used a stale registry")
        for name, digest in inputs.items():
            if sha(safe(source, name)) != digest:
                raise ValueError(f"Final analysis input changed: {name}")
        for document in (analysis_manifest, figure_manifest):
            if document.get("manual_visual_review", {}).get("status") != "reviewed":
                raise ValueError("Analysis and figure manifests need complete visual-review status")
        figure_ids = [row["id"] for row in analysis_manifest.get("figures", [])]
        if len(figure_ids) != len(set(figure_ids)) or figure_ids != [row["id"] for row in figure_manifest.get("figures", [])]:
            raise ValueError("Analysis and figure-manifest figure IDs disagree or repeat")
        expected_figure_files = {figure_id + suffix for figure_id in figure_ids for suffix in (".png", ".pdf")}
        if set(figures) != expected_figure_files:
            raise ValueError("Every image/PDF output must belong to a declared and visually reviewed figure")
        for figure_id in figure_ids:
            if not all(figure_id + suffix in files for suffix in (".png", ".pdf", ".csv", ".caption.md", ".alt.txt")):
                raise ValueError("A final figure is missing its image, PDF, data, caption or alt text")
        visual_path = analysis / "visual_review.json"
        visual = read_json(visual_path)
        if (visual.get("status") != "reviewed" or visual.get("source_sha256") != frozen_source
                or sorted(visual.get("reviewed_figure_ids", [])) != sorted(figure_ids)
                or visual.get("figures_reviewed") != len(figure_ids)):
            raise ValueError("Final analysis has no completed visual review")
        if data_runs and (not figures or not isinstance(visual.get("figures_reviewed"), int) or visual["figures_reviewed"] < 1):
            raise ValueError("Numerical study data require reviewed final figures")
        if visual.get("output_manifest_sha256") != sha(manifest_path):
            raise ValueError("Visual review is bound to a different output manifest")
        relative = manifest_path.relative_to(source).as_posix()
        if recorded_manifests[relative] != sha(manifest_path):
            raise ValueError("Delivery review analysis digest changed")
        details.append({"path": relative, "sha256": sha(manifest_path), "files": len(files), "figure_files": len(figures),
                        "visual_review_sha256": sha(visual_path), "figures_reviewed": visual.get("figures_reviewed")})
    return {"status": "reviewed", "manifests": details}


def preflight(source, target, source_commit, review_name="reports/stage4/s2/delivery_review.json"):
    source, target = Path(source).resolve(), Path(target).resolve()
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("--source-commit must be the reviewed full lowercase40-hex Git commit")
    if source == target:
        raise ValueError("Source and installation target must differ")
    for root in (source, target):
        if git(root, "branch", "--show-current") != "main" or git(root, "status", "--porcelain"):
            raise ValueError("Both main checkouts must be clean; target edits are never replaced")
    if git(source, "rev-parse", "HEAD") != source_commit or git(target, "rev-parse", "HEAD") != BASE:
        raise ValueError("Reviewed source or baseline target head changed")
    subprocess.run(["git", "-C", str(source), "merge-base", "--is-ancestor", BASE, source_commit], check=True)
    old = set(filter(None, git(target, "ls-tree", "-r", "--name-only", "-z", BASE).split("\0")))
    changed = set(filter(None, git(source, "diff", "--name-only", "--no-renames", "-z", BASE, source_commit).split("\0")))
    unexpected = (old & changed) - ALLOWED_OLD_CHANGES
    if unexpected:
        raise ValueError(f"Unexpected historical tracked changes: {sorted(unexpected)}")
    preserved = {name: sha(safe(target, name)) for name in sorted(old - ALLOWED_OLD_CHANGES)}
    for name, digest in preserved.items():
        if not safe(source, name).is_file() or sha(safe(source, name)) != digest:
            raise ValueError(f"Historical source file changed: {name}")
    for name in sorted(changed - old):
        existing = safe(target, name)
        if existing.exists() and (not existing.is_file() or sha(existing) != sha(safe(source, name))):
            raise ValueError(f"New tracked path conflicts with target content: {name}")
    report = source / "reports/stage4/s2"
    frozen, tests = read_json(report / "source_freeze.json"), read_json(report / "source_tests.json")
    if frozen.get("baseline_commit") != BASE or frozen.get("scope") != "S2-only":
        raise ValueError("Unexpected S2 freeze baseline/scope")
    if tests.get("status") != "passed" or tests["source_sha256"] != frozen["source_sha256"]:
        raise ValueError("Matching complete frozen source regression required")
    counts = tests["counts"]
    if counts["tests"] < 1 or any(counts[key] for key in ("failures", "errors", "skipped")):
        raise ValueError("Full passing regression required, without hard-coded test counts")
    if sha(report / "source_tests.json") != frozen["source_tests_sha256"]:
        raise ValueError("Frozen regression JSON changed")
    for name, digest in frozen["source_files"].items():
        if sha(safe(source, name)) != digest:
            raise ValueError(f"Frozen source/config changed: {name}")
    for key, name in (("pytest_log_sha256", "pytest.log"), ("junit_sha256", "tests.xml")):
        if sha(report / name) != tests[key]:
            raise ValueError("Frozen test log/XML changed")
    xml_counts = {key: sum(int(suite.get(key, 0)) for suite in ET.parse(report / "tests.xml").iter("testsuite"))
                  for key in ("tests", "failures", "errors", "skipped")}
    if xml_counts != {key: counts[key] for key in xml_counts}:
        raise ValueError("Frozen JUnit counts disagree with regression JSON")
    # Detect added source/test/config files absent from the recorded map too.
    query = "from pathlib import Path;import json;from ihr.stage4_s2_experiments import s2_version,verify_frozen_source;r=Path.cwd();v=s2_version(r);verify_frozen_source(r,v);print(json.dumps({'source_sha256':v['source_sha256'],'source_file_count':len(v['source_files'])}))"
    current = json.loads(subprocess.check_output([sys.executable, "-c", query], cwd=source, env=environment(source), text=True))
    if current["source_sha256"] != frozen["source_sha256"]:
        raise ValueError("Actual source enumeration differs from the frozen source")
    import yaml
    allowed = frozen.get("allowed_config_hashes")
    if not allowed:
        raise ValueError("Frozen allowed configuration hashes are missing")
    for name, digest in allowed.items():
        path = safe(source, name)
        if canonical_hash(yaml.safe_load(path.read_text())) != digest or name not in frozen["source_files"]:
            raise ValueError("An allowed frozen configuration changed")
    registry_path = report / "results_manifest.json"
    runs = read_json(registry_path)["experiments"]
    if not runs or len({row["run_id"] for row in runs}) != len(runs):
        raise ValueError("Unique closed S2 registry required")
    helper = archive_module(source)
    helper.reject_unclosed(source, {row["run_id"] for row in runs})
    actual_gates, passed_a, original_s2_files = [], [], {}
    for row in runs:
        directory = helper.verify_closed_run(source, row)
        original_s2_files.update({path.relative_to(source).as_posix(): path for path in directory.rglob("*") if path.is_file()})
        summary = read_json(directory / "summary.json") if (directory / "summary.json").exists() else {}
        if row["source_sha256"] == frozen["source_sha256"]:
            if row["config_hash"] not in set(allowed.values()):
                raise ValueError("Current source run used an unapproved configuration")
            if row["experiment"] == "s2a_validation" and row["status"] == "completed":
                if summary.get("status") != "passed" or not summary.get("gate_A_mathematical_harness_passed"):
                    raise ValueError("Current completed A does not pass the mathematical harness")
                passed_a.append(row["run_id"])
        actual_gates.append({"run_id": row["run_id"], "source_sha256": row["source_sha256"], "status": row["status"],
            "phase_summary_status": summary.get("status"), "gate_A": summary.get("gate_A_mathematical_harness_passed"),
            "gate_B": summary.get("gate_B"), "per_candidate": summary.get("per_candidate"),
            "gate_C": summary.get("Gate_C_statistical_screen_passed"), "gate_D": summary.get("Gate_D_supported", summary.get("gate_D"))})
    if len(passed_a) != 1:
        raise ValueError("Exactly one completed passing A for the current source is required")
    manifest, s2_rows = verify_archive(source, "results/stage4/s2/archive_manifest.json")
    if manifest.get("registry_sha256") != sha(registry_path) or canonical_hash(manifest.get("closed_runs")) != canonical_hash(runs):
        raise ValueError("S2 archive omitted or changed a closed attempt, including historical failed A")
    if {row["path"] for row in s2_rows} != set(original_s2_files):
        raise ValueError("Archive file coverage differs from the actual registered originals")
    for row in s2_rows:
        if not row["path"].startswith("stage4_s2_runs/"):
            raise ValueError("S2 restore would modify historical data outside its namespace")
        original = original_s2_files[row["path"]]
        if original.stat().st_size != row["size_bytes"] or sha(original) != row["sha256"]:
            raise ValueError("Archived bytes differ from the source closed original")
        existing = safe(target, row["path"])
        if existing.exists() and (not existing.is_file() or sha(existing) != row["sha256"]):
            raise ValueError("Target S2 raw result conflict; no overwrite allowed")
    # Existing S1 originals are verified and preserved, never re-restored.
    s1_manifest = read_json(source / "results/stage4/s1/archive_manifest.json")
    s1_index = safe(source, s1_manifest["file_index"]["path"])
    if sha(s1_index) != s1_manifest["file_index"]["sha256"]:
        raise ValueError("Historical S1 file index changed")
    with gzip.open(s1_index, "rt") as stream:
        s1_rows = [json.loads(line) for line in stream]
    old_raw = {}
    for row in s1_rows:
        path = safe(target, row["path"])
        if not path.is_file() or sha(path) != row["sha256"]:
            raise ValueError(f"Existing S1 raw result missing/changed: {row['path']}")
        old_raw[row["path"]] = row["sha256"]
    review_path = safe(source, review_name)
    review = read_json(review_path)
    if review.get("status") != "reviewed" or review.get("source_sha256") != frozen["source_sha256"]:
        raise ValueError("Matching reviewed S2 delivery metadata required")
    if review.get("archive_manifest_sha256") != sha(source / "results/stage4/s2/archive_manifest.json"):
        raise ValueError("Delivery review archive digest differs")
    final_report = report / "development_report.md"
    if not final_report.is_file() or not final_report.read_text().strip():
        raise ValueError("Concrete final S2 report required")
    if review.get("report_sha256") != sha(final_report):
        raise ValueError("Reviewed final report changed")
    analysis = verify_analysis(source, runs, review)
    plan = {"status": "preflight_passed", "source_commit": source_commit, "base_commit": BASE,
        "source_sha256": frozen["source_sha256"], "source_file_count": current["source_file_count"],
        "regression_counts": counts, "allowed_old_changes": sorted(ALLOWED_OLD_CHANGES),
        "historical_tracked_files_preserved": len(preserved), "historical_S1_raw_files_preserved": len(old_raw),
        "closed_S2_runs": len(runs), "closed_failed_runs_retained": sum(row["status"] == "failed" for row in runs),
        "closed_partial_runs_retained": sum(row["status"] == "partial" for row in runs), "S2_raw_files": len(s2_rows),
        "actual_phase_gates": actual_gates, "analysis": analysis, "S2e_executed": False, "S3_through_S6_executed": False,
        "archive_manifest_sha256": sha(source / "results/stage4/s2/archive_manifest.json"),
        "delivery_review_sha256": sha(review_path), "final_report_sha256": sha(final_report),
        "negative_results_are_valid_delivery": True, "target_writes_performed": False}
    return plan, {"source": source, "target": target, "source_commit": source_commit, "tests": tests,
                  "preserved": preserved, "old_raw": old_raw, "frozen": frozen, "runs": runs}


def apply_installation(plan, state):
    source, target = state["source"], state["target"]
    # Recheck mutation-sensitive Git state immediately before the local fetch.
    if any(git(root, "branch", "--show-current") != "main" for root in (source, target)):
        raise ValueError("Source and target must still be on main before installation")
    if git(source, "rev-parse", "HEAD") != state["source_commit"] or git(target, "rev-parse", "HEAD") != BASE:
        raise ValueError("Heads changed after preflight")
    if any(git(root, "status", "--porcelain") for root in (source, target)):
        raise ValueError("Edits appeared after preflight; no installation performed")
    subprocess.run(["git", "-C", str(target), "fetch", "--no-tags", str(source), "main"], check=True)
    if git(target, "rev-parse", "FETCH_HEAD") != state["source_commit"]:
        raise ValueError("Local fetched source changed")
    if any(git(root, "branch", "--show-current") != "main" for root in (source, target)):
        raise ValueError("Source and target must still be on main before ff-only merge")
    subprocess.run(["git", "-C", str(target), "merge", "--ff-only", "--quiet", "FETCH_HEAD"], check=True)
    report = target / "reports/stage4/s2"
    report.mkdir(parents=True, exist_ok=True)
    (report / "installation_preflight.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    with gzip.open(report / "installation_historical_file_hashes.json.gz", "wt") as stream:
        json.dump({"tracked": state["preserved"], "S1_raw": state["old_raw"]}, stream, sort_keys=True)
    env = environment(target)
    env["MPLCONFIGDIR"] = str(target / ".mpl")

    def checked(command, name, timeout=1800):
        print(f"Running target check: {name}", flush=True)
        with (report / name).open("w") as output:
            run = subprocess.run(command, cwd=target, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=timeout)
        if run.returncode:
            raise RuntimeError(f"Target check failed; evidence preserved in {name}")

    try:
        checked([sys.executable, "results/restore_results.py", "--manifest", "results/stage4/s2/archive_manifest.json"], "installation_restore.log")
        checked([sys.executable, "-m", "pytest", "-q", "--junitxml", str(report / "installation_tests.xml")], "installation_pytest.log")
        counts = {key: sum(int(suite.get(key, 0)) for suite in ET.parse(report / "installation_tests.xml").iter("testsuite"))
                  for key in ("tests", "failures", "errors", "skipped")}
        expected = {key: state["tests"]["counts"][key] for key in counts}
        if counts != expected:
            raise ValueError("Installed full regression counts differ from the frozen regression")
        checked([sys.executable, "-m", "ihr", "stage4-s2", "--help"], "installation_cli.log", 60)
        checked([sys.executable, "-m", "ihr", "--help"], "installation_main_cli.log", 60)
        query = "from pathlib import Path;import json;from ihr.stage4_s2_experiments import s2_version,verify_frozen_source;from ihr.stage4_experiments import verify_run;r=Path.cwd();reg=json.loads((r/'reports/stage4/s2/results_manifest.json').read_text());[verify_run(r/x['run_id']) for x in reg['experiments']];v=s2_version(r);verify_frozen_source(r,v);print(v['source_sha256'])"
        checked([sys.executable, "-c", query], "installation_raw_verify.log", 600)
        if (report / "installation_raw_verify.log").read_text().strip().splitlines()[-1] != state["frozen"]["source_sha256"]:
            raise ValueError("Installed numerical source hash differs")
        for name, digest in {**state["preserved"], **state["old_raw"]}.items():
            if sha(safe(target, name)) != digest:
                raise ValueError(f"Historical file changed during delivery: {name}")
        manifest = {**plan, "status": "passed", "target_writes_performed": True,
            "target_head": git(target, "rev-parse", "HEAD"), "target_tests": counts,
            "historical_tracked_unchanged": len(state["preserved"]), "historical_S1_raw_unchanged": len(state["old_raw"]),
            "git_commit_or_push_performed": False,
            "logs": {path.name: sha(path) for path in sorted(report.glob("installation_*"))
                     if path.is_file() and path.name != "installation_manifest.json"}}
        (report / "installation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        return manifest
    except Exception as exc:
        failure = {**plan, "status": "failed", "target_writes_performed": True, "reason": str(exc),
                   "traceback": traceback.format_exc(), "target_head": git(target, "rev-parse", "HEAD"),
                   "automatic_rollback_performed": False, "git_commit_or_push_performed": False}
        (report / "installation_manifest.json").write_text(json.dumps(failure, indent=2, ensure_ascii=False) + "\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--target", type=Path, default=Path("/Users/saxon.zhu/PycharmProjects/IHR"))
    parser.add_argument("--review", default="reports/stage4/s2/delivery_review.json", help="Source-project-relative review metadata")
    parser.add_argument("--apply", action="store_true", help="Explicitly authorize local fetch/ff-only install and target verification")
    args = parser.parse_args()
    plan, state = preflight(args.source, args.target, args.source_commit, args.review)
    print(json.dumps({**plan, "apply_requested": args.apply}, indent=2, ensure_ascii=False), flush=True)
    if args.apply:
        print(json.dumps(apply_installation(plan, state), indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
