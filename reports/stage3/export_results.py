"""Archive complete D-series results losslessly; E/R archives are untouched."""
from pathlib import Path
import argparse,gzip,hashlib,json,tarfile
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from ihr.io import write_json,sha256_file

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-hash',required=True);parser.add_argument('--expected-runs',type=int);args=parser.parse_args()
 registry=json.loads((ROOT/'reports/stage3/results_manifest.json').read_text())['experiments']
 if not registry or (args.expected_runs is not None and len(registry)!=args.expected_runs):raise ValueError('Unexpected closed bounded D0/D1 run count')
 out=ROOT/'results/stage3';(out/'archives').mkdir(parents=True,exist_ok=True)
 entries=[];archives=[]
 for run in sorted(registry,key=lambda r:r['run_id']):
  if run['source_sha256']!=args.source_hash or run['status'] not in {'completed','failed'}:raise ValueError('Unexpected source or incomplete run')
  directory=ROOT/run['run_id']; index=directory/'artifact_index.json'
  if json.loads((directory/'run_manifest.json').read_text())!=run:raise ValueError('Registry differs from closed disk manifest')
  if sha256_file(index)!=run['artifact_index_sha256']:raise ValueError('Run index differs')
  indexed=json.loads(index.read_text())
  for name,digest in indexed.items():
   if sha256_file(directory/name)!=digest:raise ValueError('Raw file differs')
  files=sorted(p for p in directory.rglob('*') if p.is_file())
  if any(p.is_symlink() for p in directory.rglob('*')):raise ValueError('Symlink in original outputs')
  if set(str(p.relative_to(directory)) for p in files)!=set(indexed)|{'artifact_index.json','run_manifest.json'}:raise ValueError('Run file coverage differs')
  name=run['run_id'].replace('/','__')+'.tar.gz';dest=out/'archives'/name
  raw_bytes=0
  with dest.open('wb') as stream,gzip.GzipFile(fileobj=stream,mode='wb',mtime=0,filename='') as zipped,tarfile.open(fileobj=zipped,mode='w|') as tar:
   for p in files:
    relative=p.relative_to(ROOT).as_posix();size=p.stat().st_size;raw_bytes+=size
    info=tarfile.TarInfo(relative);info.size=size;info.mode=0o644;info.mtime=0
    with p.open('rb') as data:tar.addfile(info,data)
    entries.append(dict(path=relative,size_bytes=size,sha256=sha256_file(p),archive=name))
  if dest.stat().st_size>=95_000_000:raise ValueError('Archive requires splitting before publication')
  archives.append(dict(path=dest.relative_to(ROOT).as_posix(),root=run['run_id'],run_id=run['run_id'],status=run['status'],source_sha256=args.source_hash,file_count=len(files),uncompressed_bytes=raw_bytes,compressed_bytes=dest.stat().st_size,sha256=sha256_file(dest)))
  print(json.dumps(archives[-1]),flush=True)
 index_path=out/'file_index.jsonl.gz'
 with index_path.open('wb') as stream,gzip.GzipFile(fileobj=stream,mode='wb',mtime=0,filename='') as zipped:
  for row in entries:zipped.write((json.dumps(row,sort_keys=True)+'\n').encode())
 manifest=dict(schema_version=1,purpose='Lossless bounded stage3 results, separate from prior E/R',archive_format='tar.gz regular project-relative files; normalized metadata',file_index=dict(path=index_path.relative_to(ROOT).as_posix(),sha256=sha256_file(index_path),file_count=len(entries)),archives=archives,total_files=len(entries),total_uncompressed_bytes=sum(r['uncompressed_bytes'] for r in archives),total_compressed_bytes=sum(r['compressed_bytes'] for r in archives),study_source_sha256=args.source_hash)
 write_json(out/'archive_manifest.json',manifest)
 (out/'README.md').write_text('# Stage3 raw results\n\nClosed bounded D0/D1 runs; warnings/failures are retained. Run count and actual scope are in the manifest.\n\n```bash\npython results/restore_results.py --manifest results/stage3/archive_manifest.json --verify-only\npython results/restore_results.py --manifest results/stage3/archive_manifest.json\n```\n\nPrior E/R archives are separate and unchanged.\n')
 print(json.dumps({k:manifest[k] for k in ('total_files','total_uncompressed_bytes','total_compressed_bytes')}))

if __name__=='__main__':main()
