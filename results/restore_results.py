"""Verify or restore lossless research results using only the Python standard library."""
from pathlib import Path, PurePosixPath
import argparse, gzip, hashlib, json, shutil, tarfile


def file_sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def safe_path(root, name):
    rel=PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        raise ValueError(f'Unsafe archive path: {name}')
    path=root.joinpath(*rel.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes destination: {name}')
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true',help='Read and hash every archived file without restoring it')
    parser.add_argument('--manifest',type=Path,default=Path('results/archive_manifest.json'),help='Project-relative archive manifest (use results/revision/archive_manifest.json for revision runs)')
    parser.add_argument('--destination',type=Path,help='Restore under this project root; default is the repository root')
    args=parser.parse_args()
    repository=Path(__file__).resolve().parents[1]
    root=(args.destination or repository).resolve()
    manifest=json.loads(safe_path(repository,args.manifest.as_posix()).read_text())
    index=safe_path(repository,manifest['file_index']['path'])
    if file_sha(index)!=manifest['file_index']['sha256']:raise ValueError('File index checksum mismatch')
    with gzip.open(index,'rt') as stream:entries=[json.loads(line) for line in stream]
    expected={row['path']:row for row in entries}
    if len(entries)!=len(expected) or len(entries)!=manifest['total_files']:raise ValueError('Duplicate or missing index entries')
    archives=[]
    for record in manifest['archives']:
        path=safe_path(repository,record['path'])
        if path.stat().st_size!=record['compressed_bytes'] or file_sha(path)!=record['sha256']:
            raise ValueError(f'Archive checksum mismatch: {path.name}')
        archives.append((path,record))
    if not args.verify_only:
        for row in entries:
            path=safe_path(root,row['path'])
            if path.exists() and (not path.is_file() or file_sha(path)!=row['sha256']):
                raise ValueError(f'Existing file differs; no overwrite performed: {path}')
    checked=set();restored=0
    for archive,record in archives:
        with tarfile.open(archive,'r:gz') as tar:
            for member in tar:
                row=expected.get(member.name)
                if not member.isfile() or row is None or row['archive']!=archive.name or member.name in checked:
                    raise ValueError(f'Unexpected archive member: {member.name}')
                destination=safe_path(root,member.name)
                if member.size!=row['size_bytes']:raise ValueError(f'Size mismatch: {member.name}')
                stream=tar.extractfile(member);digest=hashlib.sha256()
                output=None;temporary=None
                if not args.verify_only and not destination.exists():
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    temporary=destination.with_name(destination.name+'.ihr-restore-tmp')
                    output=temporary.open('xb')
                try:
                    with stream:
                        for block in iter(lambda:stream.read(1024*1024),b''):
                            digest.update(block)
                            if output:output.write(block)
                    if output:output.close();output=None
                    if digest.hexdigest()!=row['sha256']:raise ValueError(f'Content checksum mismatch: {member.name}')
                    if temporary:temporary.replace(destination);restored+=1
                finally:
                    if output:output.close()
                    if temporary and temporary.exists():temporary.unlink()
                checked.add(member.name)
        print(f'Verified {archive.name}: {record["file_count"]} files',flush=True)
    if checked!=set(expected):raise ValueError('Archived file coverage mismatch')
    print(json.dumps({'status':'passed','verified_files':len(checked),'restored_files':restored,'verify_only':args.verify_only}))


if __name__=='__main__':main()
