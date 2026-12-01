"""Read-only audit of completed continuation records and exported figure hashes."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ihr.provenance import source_version

FROZEN = "592d2c2113d19e59dc484bb7694dd4014aa274ac0c539a556bd388c392eb7615"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    index = json.loads((ROOT / "results_manifest.json").read_text())
    runs = [r for r in index["experiments"]
            if r.get("research_stage") == "user_authorized_exploratory_continuation"]
    assert len(index["experiments"]) == 12, "Old and new manifest entries must be retained"
    assert len(runs) == 7, "All seven declared continuation configurations are required"
    assert len({r["run_id"] for r in index["experiments"]}) == 12
    assert source_version(ROOT)["source_sha256"] == FROZEN
    assert json.loads((ROOT / "reports/e0/run_manifest.json").read_text())["status"] == "passed"
    gate = json.loads((ROOT / "reports/oracle_gate.json").read_text())
    assert gate["status"] == "inconclusive_or_no_go"
    statuses, quality, audit = Counter(), Counter(), []
    for run in runs:
        directory = ROOT / run["relative_path"]
        saved = json.loads((directory / "run_manifest.json").read_text())
        assert saved == run
        assert run["status"] in {"completed", "completed_with_failures"}
        assert run["source_sha256"] == FROZEN
        assert run["original_oracle_gate_overridden"] is False
        assert run["original_oracle_gate_status"] == gate["status"]
        rows = json.loads((directory / "records.json").read_text())
        assert len(rows) == run["method_decision_records"]
        calls = {}
        for row in rows:
            key = (row["instance_id"], row["method"], row.get("method_seed"))
            if key in calls:
                for field in ("status", "quality_status", "input_sha256", "source_sha256"):
                    assert calls[key].get(field) == row.get(field), (key, field)
            calls[key] = row
        actual_status = Counter(r["status"] for r in calls.values())
        actual_quality = Counter(str(r.get("quality_status")) for r in calls.values())
        statuses.update(actual_status)
        quality.update(actual_quality)
        config = json.loads((directory / "config.json").read_text())
        method_seeds = int(config.get("method_repetitions", 1))
        expected = run["planned_networks"] * len(config["methods"]) * method_seeds
        assert len(calls) == expected, (run["run_id"], len(calls), expected)
        assert len({r["instance_id"] for r in rows}) == run["generated_networks"]
        audit.append({"run_id": run["run_id"], "planned_method_calls": expected,
                      "recorded_method_calls": len(calls), "decision_records": len(rows),
                      "status_counts": dict(actual_status), "quality_counts": dict(actual_quality)})
    assert sum(a["planned_method_calls"] for a in audit) == 1664
    figure_checks = []
    for manifest in sorted((ROOT / "reports").rglob("*.manifest.json")):
        data = json.loads(manifest.read_text())
        files = data.get("files", {})
        if not isinstance(files, dict):
            continue
        checked = 0
        for file in files.values():
            if not isinstance(file, dict) or "path" not in file or "sha256" not in file:
                continue
            path = Path(file["path"])
            assert not path.is_absolute(), (manifest, "export path must be project-relative")
            assert ".." not in path.parts
            path = ROOT / path
            assert path.is_file(), (manifest, path)
            assert sha(path) == file["sha256"], (manifest, path, "hash mismatch")
            checked += 1
        if checked:
            figure_checks.append({"manifest": str(manifest.relative_to(ROOT)), "verified_files": checked})
    report = {"status": "passed", "source_sha256": FROZEN,
              "manifest_entries": len(index["experiments"]), "completed_continuation_runs": len(runs),
              "planned_method_calls": sum(a["planned_method_calls"] for a in audit),
              "recorded_method_calls": sum(a["recorded_method_calls"] for a in audit),
              "decision_records": sum(a["decision_records"] for a in audit),
              "status_counts": dict(statuses), "quality_counts": dict(quality),
              "original_gate_status": gate["status"], "runs": audit,
              "figure_manifests_checked": len(figure_checks), "figure_checks": figure_checks}
    output = ROOT / "reports/continuation_delivery_audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in {"runs", "figure_checks"}}, indent=2))


if __name__ == "__main__":
    main()
