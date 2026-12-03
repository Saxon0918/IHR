"""Bind a completed human/agent visual review to the closed S2 analysis.

This changes review metadata only, never figures, numerical CSVs or raw runs.
Supply a saved review-note JSON listing every figure actually inspected.
The installation helper independently rechecks the resulting final package.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def finalize(directory, notes_path):
    directory = Path(directory).resolve()
    if directory.parent != ROOT / "reports/stage4/s2/analysis":
        raise ValueError("Expected one immediate S2 analysis output directory")
    if any((directory / name).exists() for name in ("output_manifest.json", "visual_review.json")):
        raise FileExistsError("A final review already exists; preserve it")
    notes = read(notes_path)
    analysis = read(directory / "analysis_manifest.json")
    figures = read(directory / "figure_manifest.json")
    ids = [row["id"] for row in analysis["figures"]]
    if (notes.get("status") != "reviewed" or sorted(notes.get("reviewed_figure_ids", [])) != sorted(ids)
            or not notes.get("review_notes") or len(ids) != len(set(ids))):
        raise ValueError("Saved visual notes must cover every actual figure and state the observations")
    if analysis["analysis_status"] != "unreviewed_analysis":
        raise ValueError("Only the final full-scope export can be finalized; drafts stay separate")
    freeze = read(ROOT / "reports/stage4/s2/source_freeze.json")
    source = freeze["source_sha256"]
    if analysis["selected_source_sha256"] != source or figures["source_sha256"] != source:
        raise ValueError("Analysis source differs from the frozen study source")
    for relative, digest in analysis["input_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Analysis input changed after export: {relative}")
    for relative, digest in analysis["output_sha256"].items():
        if sha(directory / relative) != digest:
            raise ValueError(f"Export changed before visual review: {relative}")
    history = ROOT / "reports/stage4/s2/analysis_review_history" / directory.name
    history.mkdir(parents=True, exist_ok=False)
    for name in ("analysis_manifest.json", "figure_manifest.json", "README.md"):
        (history / ("unreviewed_" + name)).write_bytes((directory / name).read_bytes())
    stamp = datetime.now(timezone.utc).isoformat()
    review = {"status": "reviewed", "reviewed_figures": ids, "review_notes": notes["review_notes"],
        "review_notes_sha256": sha(notes_path), "reviewed_at_UTC": stamp,
        "review_scope": notes.get("review_scope"), "numerical_or_raw_data_modified": False}
    for document in (analysis, figures):
        document["manual_visual_review"] = review
        for row in document["figures"]:
            row["manual_visual_review"] = "reviewed"
    analysis["analysis_status"] = "reviewed_final"
    analysis["review_finalizer_sha256"] = sha(__file__)
    write(directory / "figure_manifest.json", figures)
    readme = directory / "README.md"
    text = readme.read_text().replace("Status: unreviewed_analysis.", "Status: reviewed_final.")
    text = text.replace("Manual visual review is pending; its explicit status is recorded in analysis_manifest.json.",
        "All exported figures were visually reviewed; observations and complete figure IDs are bound in visual_review.json.")
    readme.write_text(text)
    analysis["output_sha256"] = {path.name: sha(path) for path in sorted(directory.iterdir())
        if path.is_file() and path.name != "analysis_manifest.json"}
    write(directory / "analysis_manifest.json", analysis)
    registry = ROOT / "reports/stage4/s2/results_manifest.json"
    output = {"schema_version": 1, "status": "reviewed_final", "source_sha256": source,
        "selected_runs": analysis["selected_runs"], "closed_registry_sha256": sha(registry),
        "created_at_UTC": stamp, "files": {path.name: {"sha256": sha(path), "bytes": path.stat().st_size}
            for path in sorted(directory.iterdir()) if path.is_file()}}
    output_path = directory / "output_manifest.json"
    write(output_path, output)
    write(directory / "visual_review.json", {**review, "source_sha256": source,
        "reviewed_figure_ids": ids, "figures_reviewed": len(ids), "output_manifest_sha256": sha(output_path)})
    spec = importlib.util.spec_from_file_location("final_review_install_guard", ROOT / "reports/stage4/s2/install_s2.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    binding = {"analysis_output_manifest_sha256": {output_path.relative_to(ROOT).as_posix(): sha(output_path)}}
    result = helper.verify_analysis(ROOT, read(registry)["experiments"], binding)
    write(history / "finalization_result.json", {"status": "passed", "analysis": result,
        "review_notes_sha256": sha(notes_path), "finalizer_sha256": sha(__file__),
        "raw_runs_modified": False, "numerical_figures_or_tables_modified": False})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--review-notes", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.directory, args.review_notes), indent=2))
