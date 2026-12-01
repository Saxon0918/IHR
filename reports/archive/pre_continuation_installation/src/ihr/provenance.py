"""Run provenance without environment-variable dumps or user identifiers."""
from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .io import content_hash, sha256_file, write_json


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def source_version(root: Path) -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, text=True))
    except (subprocess.SubprocessError, OSError):
        commit, dirty = None, None
    paths = sorted(list((root / "src").rglob("*.py")) + list((root / "tests").rglob("*.py")) + list((root / "scripts").rglob("*.py")) +
                   list((root / "configs").glob("*.yaml")) +
                   [p for p in [root / "pyproject.toml", root / "requirements.lock", root / "docs/research_protocol.md"] if p.exists()])
    files = {str(p.relative_to(root)): sha256_file(p) for p in paths}
    return {"code_commit": commit, "code_dirty": dirty, "source_sha256": content_hash(files), "source_files": files}


def environment():
    packages = {}
    for name in ["numpy", "scipy", "networkx", "pandas", "matplotlib", "PyYAML", "scikit-learn", "psutil", "pytest", "threadpoolctl"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "platform": platform.system(), "machine": platform.machine(),
            "packages": packages, "recorded_at": utc_now()}


def register_manifest(root: Path, experiment: dict):
    import json
    path = root / "results_manifest.json"
    data = json.loads(path.read_text()) if path.exists() else {"schema_version": 1, "experiments": []}
    data["experiments"] = [x for x in data["experiments"] if x.get("run_id") != experiment["run_id"]]
    data["experiments"].append(experiment)
    data["updated_at"] = utc_now()
    write_json(path, data)
