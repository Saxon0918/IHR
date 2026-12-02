"""Pack registered S1 originals in <48MiB raw chunks with per-file SHA256."""
from pathlib import Path
import gzip,json,sys,tarfile
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/"src"))
from ihr.io import write_json,sha256_file,content_hash
from ihr.stage4_experiments import verify_run


def main():
    registry=json.loads((ROOT/"reports/stage4/s1/results_manifest.json").read_text());base=ROOT/"results/stage4/s1"
    (base/"archives").mkdir(parents=True,exist_ok=True);entries=[];archives=[]
    for run in registry["experiments"]:
        directory=ROOT/run["run_id"]
        if content_hash(verify_run(directory))!=content_hash(run):raise ValueError("Registry/raw run mismatch")
        chunks=[];chunk=[];size=0
        for p in sorted(directory.rglob("*")):
            if not p.is_file():continue
            if chunk and size+p.stat().st_size>48*1024**2:chunks.append(chunk);chunk=[];size=0
            chunk.append(p);size+=p.stat().st_size
        if chunk:chunks.append(chunk)
        for ci,files in enumerate(chunks):
            name=run["run_id"].replace("/","__")+f"__part{ci:03d}.tar.gz";archive=base/"archives"/name;rows=[]
            with archive.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as out,tarfile.open(fileobj=out,mode="w") as tar:
                for p in files:
                    rel=p.relative_to(ROOT).as_posix();info=tarfile.TarInfo(rel);info.size=p.stat().st_size;info.mode=0o644;info.mtime=0
                    with p.open("rb") as f:tar.addfile(info,f)
                    rows.append({"path":rel,"archive":name,"size_bytes":info.size,"sha256":sha256_file(p)})
            entries.extend(rows);archives.append({"path":str(archive.relative_to(ROOT)),"root":run["run_id"],"run_id":run["run_id"],"status":run["status"],
                "source_sha256":run["source_sha256"],"file_count":len(rows),"uncompressed_bytes":sum(r["size_bytes"] for r in rows),"compressed_bytes":archive.stat().st_size,"sha256":sha256_file(archive)})
    index=base/"file_index.jsonl.gz"
    with index.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as f:
        f.write("".join(json.dumps(e,sort_keys=True)+"\n" for e in entries).encode())
    manifest={"schema_version":1,"purpose":"S1 source-frozen independent information and boundary diagnostics; previous stages untouched",
        "file_index":{"path":str(index.relative_to(ROOT)),"sha256":sha256_file(index),"file_count":len(entries)},"archives":archives,
        "total_files":len(entries),"total_uncompressed_bytes":sum(e["size_bytes"] for e in entries),"total_compressed_bytes":sum(a["compressed_bytes"] for a in archives),
        "study_source_sha256":sorted(set(r["source_sha256"] for r in registry["experiments"]))}
    write_json(base/"archive_manifest.json",manifest);print(json.dumps({k:manifest[k] for k in ("total_files","total_uncompressed_bytes","total_compressed_bytes")}),flush=True)


if __name__=="__main__":main()
