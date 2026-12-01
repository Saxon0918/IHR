"""Download the author's pinned Cornell-format event files, with provenance.

Run from any directory. Google Drive links on Cornell's landing pages are kept
as canonical sources; the working download mirror is the same author's public
ScHoLP-Data repository, not a third-party synthetic replacement.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

REPOSITORY = "https://github.com/arbenson/ScHoLP-Data"
COMMIT = "c830836d89870e41c665bfbac60adac42c766970"
DATASETS = {
    "contact-primary-school": {"drive_id": "1sBHSEIyvVKavAho524Ro4cKL66W6rn-t", "expected_nodes": 242, "expected_events": 106879},
    "contact-high-school": {"drive_id": "1VA2P62awVYgluOIh1W4NZQQgkQCBk-Eu", "expected_nodes": 327, "expected_events": 172035},
    "email-Eu": {"drive_id": "1amLeVudLBDRglCXKlieg6HHE-vu81EVF", "expected_nodes": 998, "expected_events": 234760},
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path):
    path = Path(path)
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, destination, expected_blob=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (expected_blob is None or git_blob_sha1(destination) == expected_blob):
        return {"url": url, "status": "verified_cached", "path": str(destination),
                "bytes": destination.stat().st_size, "sha256": sha256(destination),
                "git_blob_sha1": git_blob_sha1(destination)}
    part = destination.with_suffix(destination.suffix + ".part")
    headers = destination.with_suffix(destination.suffix + ".headers")
    result = subprocess.run(
        ["curl", "-sS", "-L", "--fail", "--connect-timeout", "15", "--max-time", "60",
         "-D", str(headers), "-o", str(part), "--write-out", "%{http_code}\n%{url_effective}\n", url],
        capture_output=True, text=True, timeout=75)
    if result.returncode:
        raise RuntimeError(f"curl {result.returncode}: {url}: {result.stderr.strip()}")
    actual_blob = git_blob_sha1(part)
    if expected_blob is not None and actual_blob != expected_blob:
        raise ValueError(f"Git blob checksum mismatch for {url}; expected {expected_blob}, got {actual_blob}")
    part.replace(destination)
    return {"url": url, "status": "downloaded", "path": str(destination),
            "http_response": result.stdout.strip().splitlines(), "headers": str(headers),
            "bytes": destination.stat().st_size, "sha256": sha256(destination),
            "git_blob_sha1": actual_blob}


def decompress(source, destination, max_bytes=512 * 1024 * 1024):
    """Keep original compressed bytes and reject corrupt/oversized payloads."""
    source, destination = Path(source), Path(destination)
    part = destination.with_suffix(destination.suffix + ".part")
    count = 0
    with gzip.open(source, "rb") as incoming, part.open("wb") as outgoing:
        for block in iter(lambda: incoming.read(1024 * 1024), b""):
            count += len(block)
            if count > max_bytes:
                raise ValueError(f"decompressed payload exceeds {max_bytes} bytes")
            outgoing.write(block)
    part.replace(destination)
    return {"path": str(destination), "bytes": count, "sha256": sha256(destination)}


def download(root, dataset_names):
    root = Path(root).resolve()
    raw = root / "data/raw/cornell"
    pages = raw / "source_pages"
    pages.mkdir(parents=True, exist_ok=True)
    tree_path = pages / "scholp_repository.json"
    tree_record = fetch(f"https://api.github.com/repos/arbenson/ScHoLP-Data/git/trees/{COMMIT}?recursive=1", tree_path)
    tree = json.loads(tree_path.read_text())
    if tree.get("truncated"):
        raise ValueError("repository tree is truncated")
    entries = {item["path"]: item for item in tree["tree"] if item["type"] == "blob"}
    manifest = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "repository": REPOSITORY, "commit": COMMIT,
                "tree_response": tree_record, "datasets": {}, "failures": [],
                "license": {"status": "not_identified_on_cornell_pages_or_repository_metadata",
                            "repository_license_field": None,
                            "note": "No explicit license was found; citation requests are not treated as a license."}}
    readme = raw / "repository_README.md"
    fetch(f"https://raw.githubusercontent.com/arbenson/ScHoLP-Data/{COMMIT}/README.md", readme, entries["README.md"]["sha"])
    for name in dataset_names:
        spec = DATASETS[name]
        landing = f"https://www.cs.cornell.edu/~arb/data/{name}/"
        try:
            page = pages / f"{name}.html"
            page_record = fetch(landing, page)
            if spec["drive_id"] not in page.read_text():
                raise ValueError("official landing-page archive ID differs from the pinned specification")
            directory = raw / name
            directory.mkdir(exist_ok=True)
            files = {}
            for suffix in ["nverts", "simplices", "times"]:
                relative = f"{name}/{name}-{suffix}.txt.gz"
                compressed = directory / f"{name}-{suffix}.txt.gz"
                record = fetch(f"https://raw.githubusercontent.com/arbenson/ScHoLP-Data/{COMMIT}/{relative}",
                               compressed, entries[relative]["sha"])
                record["uncompressed"] = decompress(compressed, directory / f"{name}-{suffix}.txt")
                files[suffix] = record
            auxiliary = {}
            for label in ["README.txt", "DATA-DESCRIPTION.txt", "DATA-DESCRIPTION.txt.gz"]:
                relative = f"{name}/{label}"
                if relative in entries:
                    dest = directory / label
                    auxiliary[label] = fetch(f"https://raw.githubusercontent.com/arbenson/ScHoLP-Data/{COMMIT}/{relative}", dest, entries[relative]["sha"])
                    if label.endswith(".gz"):
                        auxiliary[label]["uncompressed"] = decompress(dest, directory / label[:-3])
            manifest["datasets"][name] = {
                "canonical_landing_url": landing, "canonical_archive_url": f"https://drive.google.com/open?id={spec['drive_id']}",
                "download_source": "original_author_pinned_git_repository_mirror", "landing_page": page_record,
                "expected_from_landing_page": {"nodes": spec["expected_nodes"], "events": spec["expected_events"]},
                "files": files, "auxiliary": auxiliary}
            print(json.dumps({"dataset": name, "status": "downloaded_and_checksums_verified"}), flush=True)
        except Exception as exc:
            failure = {"dataset": name, "error": f"{type(exc).__name__}: {exc}"}
            manifest["failures"].append(failure)
            print(json.dumps(failure), flush=True)
    # Paths are portable within the delivered project.
    def relative_paths(value):
        if isinstance(value, dict): return {k: relative_paths(v) for k, v in value.items()}
        if isinstance(value, list): return [relative_paths(v) for v in value]
        if isinstance(value, str) and value.startswith(str(root) + "/"): return str(Path(value).relative_to(root))
        return value
    manifest = relative_paths(manifest)
    (raw / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    result = download(args.root, args.datasets)
    raise SystemExit(1 if result["failures"] else 0)


if __name__ == "__main__":
    main()
