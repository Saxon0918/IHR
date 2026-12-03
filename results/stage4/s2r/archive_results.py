"""Package immutable S2r raw runs for the existing standard-library restorer.

This packaging utility is separately hashed; it does not change estimator
source freezes. Archive parts stay below 48 MiB and every original byte is
indexed, including failed quality outcomes.
"""
from pathlib import Path
import gzip
import hashlib
import io
import json
import tarfile


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    root=Path(__file__).resolve().parents[3]
    output=root/'results/stage4/s2r';directory=output/'archives';directory.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in (root/'stage4_s2r_runs').rglob('*') if p.is_file() and not p.name.endswith(('.tmp','.lock')))
    if not files:raise ValueError('No actual S2r runs to archive')
    groups=[];batch=[];size=0
    for path in files:
        amount=path.stat().st_size
        if amount>=40*1024**2:raise ValueError('A single raw file exceeds the conservative part size')
        if batch and size+amount>=40*1024**2:groups.append(batch);batch=[];size=0
        batch.append(path);size+=amount
    if batch:groups.append(batch)
    archives=[];index=[]
    for j,group in enumerate(groups):
        archive=directory/f'stage4_s2r_runs__part{j:03d}.tar.gz'
        with archive.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed,tarfile.open(fileobj=compressed,mode='w|') as tar:
            for path in group:
                name=str(path.relative_to(root));data=path.read_bytes()
                info=tarfile.TarInfo(name);info.size=len(data);info.mtime=0;info.mode=0o644
                tar.addfile(info,io.BytesIO(data))
                index.append({'path':name,'archive':archive.name,'size_bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
        if archive.stat().st_size>=48*1024**2:raise ValueError('Archive part exceeds 48 MiB')
        archives.append({'path':str(archive.relative_to(root)),'file_count':len(group),
            'compressed_bytes':archive.stat().st_size,'sha256':sha(archive),
            'uncompressed_bytes':sum(p.stat().st_size for p in group)})
    indexfile=output/'file_index.jsonl.gz'
    with indexfile.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as stream:
        for row in index:stream.write((json.dumps(row,sort_keys=True)+'\n').encode())
    manifest={'schema_version':1,'purpose':'All actual closed S2r raw runs; quality failures retained; no later stages fabricated',
        'file_index':{'path':str(indexfile.relative_to(root)),'sha256':sha(indexfile),'file_count':len(index)},
        'archives':archives,'total_files':len(index),'total_uncompressed_bytes':sum(r['size_bytes'] for r in index),
        'total_compressed_bytes':sum(r['compressed_bytes'] for r in archives),'part_limit_bytes_exclusive':48*1024**2,
        'packager_sha256':sha(Path(__file__)),'restore_command':'python results/restore_results.py --manifest results/stage4/s2r/archive_manifest.json',
        'historical_results_modified':False}
    (output/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'archived_files':len(index),'parts':len(archives),'bytes':manifest['total_compressed_bytes']}),flush=True)


if __name__=='__main__':main()
