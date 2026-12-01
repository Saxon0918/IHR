"""Run provenance without environment-variable dumps or user identifiers."""
from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from contextlib import contextmanager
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
                   list(root.glob("requirements*.lock")) +
                   [p for p in [root / "pyproject.toml", root / "docs/research_protocol.md"] if p.exists()])
    files = {str(p.relative_to(root)): sha256_file(p) for p in paths}
    return {"code_commit": commit, "code_dirty": dirty, "source_sha256": content_hash(files), "source_files": files}


def environment():
    packages = {}
    for name in ["numpy", "scipy", "networkx", "pandas", "matplotlib", "PyYAML", "scikit-learn", "psutil", "pytest", "threadpoolctl", "numba"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "platform": platform.system(), "machine": platform.machine(),
            "packages": packages, "recorded_at": utc_now()}


def register_manifest(root: Path, experiment: dict):
    import json
    path = root / "results_manifest.json"
    with _manifest_lock(root / ".results_manifest.lock"):
        data = json.loads(path.read_text()) if path.exists() else {"schema_version": 1, "experiments": []}
        data["experiments"] = [x for x in data["experiments"] if x.get("run_id") != experiment["run_id"]]
        data["experiments"].append(experiment)
        data["updated_at"] = utc_now()
        write_json(path, data)


@contextmanager
def _manifest_lock(path):
    """Serialize independent experiment writers; never lose an older manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if sys.platform == "win32":
            import msvcrt
            stream.seek(0); stream.write(b"0"); stream.flush(); stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
