"""Lossless registered S2 archives, including closed failed/partial attempts.

Run only after the study controller has closed all S2 runs. --preflight reads
and validates without writing. The standard results/restore_results.py format
is retained; every original file has a size and SHA256 entry.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile

LIMIT = 48 * 1024 ** 2
TAR_LIMIT = 47 * 1024 ** 2  # also leaves room for worst-case gzip overhead
DEFAULT_ROOT = Path(__file__).resolve().parents[3]
PHASES = {"s2a_validation", "s2b_geometry", "s2c_oracle", "s2d_development"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def content_hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def safe(root, name):
    root = Path(root).resolve()
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Unsafe archive path: {name}")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Archive path escapes root: {name}")
    for ancestor in (path, *path.parents):
        if ancestor == root.parent:
            break
        if ancestor.is_symlink():
            raise ValueError(f"Archive symlink refused: {name}")
    return path


def verify_closed_run(root, row):
    if row.get("experiment") not in PHASES or row.get("status") not in {"completed", "failed", "partial"}:
        raise ValueError("Only closed S2a-d attempts may be archived")
    if row.get("scope") != "S2-only" or row.get("S2e_executed") is not False or row.get("S3_through_S6_executed") is not False:
        raise ValueError("Unexpected study scope in closed run")
    if not str(row["run_id"]).startswith("stage4_s2_runs/"):
        raise ValueError("S2 run is outside its raw namespace")
    directory = safe(root, row["run_id"])
    manifest_path = directory / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if content_hash(manifest) != content_hash(row):
        raise ValueError(f"Registry and closed run disagree: {row['run_id']}")
    index_path = directory / "artifact_index.json"
    if sha(index_path) != manifest["artifact_index_sha256"]:
        raise ValueError("Closed artifact index changed")
    index = json.loads(index_path.read_text())
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()} - {"run_manifest.json", "artifact_index.json"}
    if actual != set(index):
        raise ValueError("Closed run has missing or unindexed files")
    for name, digest in index.items():
        path = safe(directory, name)
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Closed raw file changed: {name}")
    return directory


def reject_unclosed(root, registered):
    directory = root / "stage4_s2_runs"
    if not directory.exists():
        return
    for config in directory.rglob("config.json"):
        run = config.parent
        relative = run.relative_to(root).as_posix()
        if relative not in registered or not (run / "run_manifest.json").is_file():
            raise ValueError(f"Unclosed/unregistered S2 evidence remains; do not archive a running phase: {relative}")


def info_for(root, path):
    info = tarfile.TarInfo(path.relative_to(root).as_posix())
    info.size = path.stat().st_size
    info.mode, info.mtime, info.uid, info.gid = 0o644, 0, 0, 0
    info.uname = info.gname = ""
    return info


def chunks_for(root, files):
    chunks, current, total = [], [], 10240
    for path in files:
        info = info_for(root, path)
        contribution = len(info.tobuf(format=tarfile.PAX_FORMAT)) + 512 * ((info.size + 511) // 512)
        if contribution + 10240 >= TAR_LIMIT:
            raise ValueError(f"Single file cannot meet the <48MiB part contract: {path}")
        if current and total + contribution >= TAR_LIMIT:
            chunks.append(current)
            current, total = [], 10240
        current.append(path)
        total += contribution
    if current:
        chunks.append(current)
    return chunks


def verify_part_stream(root, record):
    """Read a saved part without extraction; enforce its actual gzip/tar sizes."""
    path = safe(root, record["path"])
    compressed_bytes = path.stat().st_size
    if compressed_bytes != record["compressed_bytes"] or sha(path) != record["sha256"]:
        raise ValueError("Compressed archive checksum/size changed")
    if compressed_bytes >= LIMIT or record.get("tar_stream_bytes", LIMIT) >= LIMIT:
        raise ValueError("S2 archive violates the <48MiB part contract")
    tar_bytes = 0
    with gzip.open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            tar_bytes += len(block)
            if tar_bytes >= LIMIT:
                raise ValueError("Actual S2 tar stream violates the <48MiB part contract")
    if tar_bytes != record.get("tar_stream_bytes"):
        raise ValueError("Actual tar stream size differs from the archive manifest")
    return tar_bytes


def archive(root, *, preflight=False):
    root = Path(root).resolve()
    registry_path = root / "reports/stage4/s2/results_manifest.json"
    registry_hash = sha(registry_path)
    registry = json.loads(registry_path.read_text())
    runs = registry["experiments"]
    if not runs or len({r["run_id"] for r in runs}) != len(runs):
        raise ValueError("Nonempty unique closed S2 registry required")
    reject_unclosed(root, {r["run_id"] for r in runs})
    plans = []
    for row in runs:  # preserve registry chronology, including the old failed A
        directory = verify_closed_run(root, row)
        files = [safe(root, p.relative_to(root).as_posix()) for p in sorted(directory.rglob("*")) if p.is_file()]
        plans.append((row, chunks_for(root, files)))
    base = root / "results/stage4/s2"
    old_manifest = base / "archive_manifest.json"
    if old_manifest.exists():
        old = json.loads(old_manifest.read_text())
        if old.get("registry_sha256") != registry_hash:
            raise ValueError("An earlier archive snapshot exists; preserve it rather than overwrite with a different registry")
        index_path = safe(root, old["file_index"]["path"])
        if sha(index_path) != old["file_index"]["sha256"]:
            raise ValueError("Existing archive file index changed")
        with gzip.open(index_path, "rt") as stream:
            indexed = [json.loads(line) for line in stream]
        expected = {path.relative_to(root).as_posix(): path for _, chunks in plans for chunk in chunks for path in chunk}
        if len(indexed) != len(expected) or {row["path"] for row in indexed} != set(expected):
            raise ValueError("Existing archive omitted/added registered originals")
        for row in indexed:
            original = expected[row["path"]]
            if original.stat().st_size != row["size_bytes"] or sha(original) != row["sha256"]:
                raise ValueError("Existing archive index differs from the closed originals")
        for record in old["archives"]:
            verify_part_stream(root, record)
        # Verification reads every member and hash; it never restores raw files,
        # including when the caller requested the read-only preflight path.
        subprocess.run([sys.executable, str(root / "results/restore_results.py"), "--manifest",
                        "results/stage4/s2/archive_manifest.json", "--verify-only"], cwd=root, check=True)
        return {"status": "existing_archive_validated" if not preflight else "preflight_passed",
                "closed_runs": len(runs), "registry_sha256": registry_hash, "archive_manifest": str(old_manifest),
                "archive_part_bytes_verified": True, "archive_members_verified_without_restoring": True}
    plan = {"status": "preflight_passed", "closed_runs": len(runs),
            "failed_runs_retained": sum(row["status"] == "failed" for row in runs),
            "partial_runs_retained": sum(row["status"] == "partial" for row in runs),
            "archive_parts": sum(len(chunks) for _, chunks in plans),
            "raw_files": sum(len(chunk) for _, chunks in plans for chunk in chunks), "registry_sha256": registry_hash}
    if preflight:
        return plan
    if base.exists() and any(base.iterdir()):
        raise ValueError("Partial S2 archive output preserved; inspect before retry")
    (base / "archives").mkdir(parents=True)
    entries, archives = [], []
    for row, chunks in plans:
        for part, files in enumerate(chunks):
            name = row["run_id"].replace("/", "__") + f"__part{part:03d}.tar.gz"
            path = base / "archives" / name
            rows = []
            with path.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed, \
                    tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar:
                for original in files:
                    info = info_for(root, original)
                    digest = sha(original)
                    with original.open("rb") as stream:
                        tar.addfile(info, stream)
                    if sha(original) != digest:
                        raise ValueError("Raw input changed while archiving")
                    rows.append({"path": info.name, "archive": name, "size_bytes": info.size, "sha256": digest})
            # Measure actual tar stream, not just file payloads.
            tar_bytes = 0
            with gzip.open(path, "rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    tar_bytes += len(block)
            if tar_bytes >= LIMIT or path.stat().st_size >= LIMIT:
                raise ValueError("An archive part exceeded the strict <48MiB contract")
            entries.extend(rows)
            archives.append({"path": path.relative_to(root).as_posix(), "root": row["run_id"], "run_id": row["run_id"],
                "status": row["status"], "source_sha256": row["source_sha256"], "file_count": len(rows),
                "uncompressed_bytes": sum(r["size_bytes"] for r in rows), "tar_stream_bytes": tar_bytes,
                "compressed_bytes": path.stat().st_size, "sha256": sha(path)})
    index = base / "file_index.jsonl.gz"
    with index.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        for entry in entries:
            stream.write((canonical(entry) + "\n").encode())
    if sha(registry_path) != registry_hash:
        raise ValueError("Closed registry changed during archiving")
    reject_unclosed(root, {r["run_id"] for r in runs})
    manifest = {"schema_version": 1, "purpose": "All closed S2 evidence, including superseded failed validation; lossless originals",
        "registry_path": "reports/stage4/s2/results_manifest.json", "registry_sha256": registry_hash,
        "closed_runs": runs, "file_index": {"path": index.relative_to(root).as_posix(), "sha256": sha(index), "file_count": len(entries)},
        "archives": archives, "total_files": len(entries), "total_uncompressed_bytes": sum(e["size_bytes"] for e in entries),
        "total_compressed_bytes": sum(a["compressed_bytes"] for a in archives), "part_limit_bytes_exclusive": LIMIT,
        "study_source_sha256": sorted({r["source_sha256"] for r in runs}), "historical_results_modified": False}
    temporary = old_manifest.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(old_manifest)
    subprocess.run([sys.executable, str(root / "results/restore_results.py"), "--manifest",
                    "results/stage4/s2/archive_manifest.json", "--verify-only"], cwd=root, check=True)
    return {**plan, "status": "archived_and_verified", "archive_manifest_sha256": sha(old_manifest),
            "total_uncompressed_bytes": manifest["total_uncompressed_bytes"], "total_compressed_bytes": manifest["total_compressed_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--preflight", action="store_true", help="Read-only plan and closed-input validation")
    args = parser.parse_args()
    print(json.dumps(archive(args.root, preflight=args.preflight), indent=2), flush=True)


if __name__ == "__main__":
    main()
