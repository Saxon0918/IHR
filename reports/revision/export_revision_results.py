"""Lossless per-run Git archives, only after all declared revision runs finish."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def main():
    registry = json.loads((ROOT / 'reports/revision/results_manifest.json').read_text())
    runs = registry['experiments']
    if len(runs) != 7 or any(r['status'] not in {'completed', 'completed_with_warnings'} for r in runs):
        raise SystemExit('All six initial configurations and the separately declared R1 MCEM overlay must be complete before final export')
    if len({r['source_sha256'] for r in runs}) != 1:
        raise SystemExit('Do not mix different source versions into one revision evidence package')
    output = ROOT / 'results/revision'; (output / 'archives').mkdir(parents=True, exist_ok=True)
    archives, index = [], []
    for run in sorted(runs, key=lambda r: r['run_id']):
        directory = ROOT / run['relative_path']
        snapshot = json.loads((directory / 'artifact_index.json').read_text())
        if sha(directory / 'artifact_index.json') != run['artifact_index_sha256']:
            raise ValueError('Run index checksum changed')
        for rel, digest in snapshot.items():
            if sha(directory / rel) != digest: raise ValueError(f'Run artifact changed: {rel}')
        name = '__'.join(directory.relative_to(ROOT).parts) + '.tar.gz'
        archive = output / 'archives' / name
        files = sorted(p for p in directory.rglob('*') if p.is_file())
        size = 0
        with archive.open('wb') as stream:
            with gzip.GzipFile(filename='', mode='wb', fileobj=stream, compresslevel=6, mtime=0) as zipped:
                with tarfile.open(fileobj=zipped, mode='w|', format=tarfile.PAX_FORMAT) as tar:
                    for file in files:
                        if file.is_symlink(): raise ValueError('Refuse archive symlink')
                        rel = str(file.relative_to(ROOT)); info = tar.gettarinfo(str(file), arcname=rel)
                        info.uid = info.gid = 0; info.uname = info.gname = ''; info.mtime = 0; info.pax_headers = {}
                        with file.open('rb') as data: tar.addfile(info, data)
                        index.append({'path': rel, 'size_bytes': info.size, 'sha256': sha(file), 'archive': name})
                        size += info.size
        if archive.stat().st_size >= 95 * 1024**2:
            raise ValueError('Archive requires splitting before Git publication')
        archives.append({'path': str(archive.relative_to(ROOT)), 'root': str(directory.relative_to(ROOT)),
                         'run_id': run['run_id'], 'status': run['status'], 'source_sha256': run['source_sha256'],
                         'file_count': len(files), 'uncompressed_bytes': size,
                         'compressed_bytes': archive.stat().st_size, 'sha256': sha(archive)})
        print(name, len(files), archive.stat().st_size, flush=True)
    file_index = output / 'file_index.jsonl.gz'
    with file_index.open('wb') as stream:
        with gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as zipped:
            for row in sorted(index, key=lambda r: r['path']): zipped.write((json.dumps(row, sort_keys=True) + '\n').encode())
    manifest = {'schema_version': 1, 'purpose': 'Lossless original revision outputs; previous E-series archives unchanged',
                'archive_format': 'tar.gz regular project-relative files; normalized metadata',
                'file_index': {'path': str(file_index.relative_to(ROOT)), 'sha256': sha(file_index), 'file_count': len(index)},
                'archives': archives, 'total_files': len(index),
                'total_uncompressed_bytes': sum(r['uncompressed_bytes'] for r in archives),
                'total_archive_bytes': sum(r['compressed_bytes'] for r in archives)}
    (output / 'archive_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ['total_files', 'total_uncompressed_bytes', 'total_archive_bytes']}))


if __name__ == '__main__': main()
