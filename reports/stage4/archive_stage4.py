"""Losslessly pack all registered Stage4 runs, including failures, for Git."""
from pathlib import Path
import gzip
import io
import json
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from ihr.io import content_hash,sha256_file,write_json
from ihr.stage4_experiments import verify_run


def main():
    registry=json.loads((ROOT/"reports/stage4/results_manifest.json").read_text())
    base=ROOT/"results/stage4";(base/"archives").mkdir(parents=True,exist_ok=True)
    entries=[];archives=[]
    for run in registry["experiments"]:
        directory=ROOT/run["run_id"]
        if content_hash(verify_run(directory))!=content_hash(run):raise ValueError("Raw run differs from registry")
        name=run["run_id"].replace("/","__")+".tar.gz";archive=base/"archives"/name
        rows=[]
        with archive.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped,tarfile.open(fileobj=zipped,mode="w") as tar:
            for p in sorted(directory.rglob("*")):
                if not p.is_file():continue
                rel=p.relative_to(ROOT).as_posix();info=tarfile.TarInfo(rel);info.size=p.stat().st_size;info.mode=0o644;info.mtime=0
                with p.open("rb") as stream:tar.addfile(info,stream)
                rows.append({"path":rel,"archive":name,"size_bytes":info.size,"sha256":sha256_file(p)})
        entries.extend(rows)
        archives.append({"path":str(archive.relative_to(ROOT)),"root":run["run_id"],"run_id":run["run_id"],"status":run["status"],
            "source_sha256":run["source_sha256"],"file_count":len(rows),"uncompressed_bytes":sum(r["size_bytes"] for r in rows),
            "compressed_bytes":archive.stat().st_size,"sha256":sha256_file(archive)})
    index=base/"file_index.jsonl.gz"
    with index.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as stream:
        stream.write("".join(json.dumps(r,sort_keys=True)+"\n" for r in entries).encode())
    manifest={"schema_version":1,"purpose":"Stage4 S0-only raw evidence; no new performance graphs","archive_format":"normalized regular project-relative tar.gz files",
        "file_index":{"path":str(index.relative_to(ROOT)),"sha256":sha256_file(index),"file_count":len(entries)},"archives":archives,
        "total_files":len(entries),"total_uncompressed_bytes":sum(r["size_bytes"] for r in entries),"total_compressed_bytes":sum(r["compressed_bytes"] for r in archives),
        "study_source_sha256":sorted(set(r["source_sha256"] for r in registry["experiments"]))}
    write_json(base/"archive_manifest.json",manifest);print(json.dumps(manifest,indent=2))


if __name__=="__main__":main()
