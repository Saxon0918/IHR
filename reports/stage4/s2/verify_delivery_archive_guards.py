"""Local synthetic evidence checks; no study, repository Git mutation or target install."""
import contextlib
import copy
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'reports/stage4/s2/delivery_helper_fixture_checks.json'


def read_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


arch = read_module('fixture_archive_s2', ROOT/'reports/stage4/s2/archive_s2.py')
install = read_module('fixture_install_s2', ROOT/'reports/stage4/s2/install_s2.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2)+'\n')


def write_index(path, rows):
    with gzip.open(path, 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True)+'\n')


def build_fixture(parent, name):
    root = parent/name
    root.mkdir()
    (root/'results').mkdir()
    shutil.copyfile(ROOT/'results/restore_results.py', root/'results/restore_results.py')
    runs = []
    for i, status in enumerate(('failed', 'partial', 'completed')):
        rid = f'stage4_s2_runs/s2a_validation/cfg{i}/source{i}'
        directory = root/rid
        directory.mkdir(parents=True)
        dump(directory/'config.json', {'scope': 'S2-only', 'fixture': i})
        (directory/'raw.txt').write_text(f'original-{i}\n')
        index = {p.name: sha(p) for p in directory.iterdir()}
        dump(directory/'artifact_index.json', index)
        row = {'run_id': rid, 'experiment': 's2a_validation', 'status': status,
            'scope': 'S2-only', 'S2e_executed': False, 'S3_through_S6_executed': False,
            'source_sha256': str(i)*64, 'config_hash': 'b'*64,
            'artifact_index_sha256': sha(directory/'artifact_index.json')}
        dump(directory/'run_manifest.json', row)
        runs.append(row)
    registry = root/'reports/stage4/s2/results_manifest.json'
    dump(registry, {'schema_version': 1, 'experiments': runs})
    base = root/'results/stage4/s2'
    (base/'archives').mkdir(parents=True)
    part = base/'archives/fixture.tar.gz'
    raw_files = sorted((root/'stage4_s2_runs').rglob('*'))
    raw_files = [p for p in raw_files if p.is_file()]
    with tarfile.open(part, 'w:gz') as stream:
        for path in raw_files:
            stream.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    entries = [{'path': p.relative_to(root).as_posix(), 'archive': part.name,
        'size_bytes': p.stat().st_size, 'sha256': sha(p)} for p in raw_files]
    index_path = base/'file_index.jsonl.gz'
    write_index(index_path, entries)
    record = {'path': part.relative_to(root).as_posix(), 'compressed_bytes': part.stat().st_size,
        'sha256': sha(part), 'file_count': len(entries), 'tar_stream_bytes': len(gzip.decompress(part.read_bytes()))}
    manifest = {'registry_sha256': sha(registry), 'closed_runs': runs,
        'file_index': {'path': index_path.relative_to(root).as_posix(), 'sha256': sha(index_path)},
        'archives': [record], 'total_files': len(entries)}
    dump(base/'archive_manifest.json', manifest)
    return root


def load_manifest(root):
    path = root/'results/stage4/s2/archive_manifest.json'
    return path, json.loads(path.read_text())


def refresh_part(root, manifest):
    part = root/manifest['archives'][0]['path']
    record = manifest['archives'][0]
    record.update(compressed_bytes=part.stat().st_size, sha256=sha(part))


def raw_snapshot(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in (root/'stage4_s2_runs').rglob('*') if p.is_file()}


checks = []


def check(name, action, expected_error=None, message_contains=None):
    try:
        value = action()
        if expected_error:
            raise AssertionError('Expected rejection did not occur')
        checks.append({'check': name, 'status': 'passed', 'result': value})
    except Exception as exc:
        if expected_error and isinstance(exc, expected_error) and (message_contains is None or message_contains in str(exc)):
            checks.append({'check': name, 'status': 'passed', 'rejection_type': type(exc).__name__, 'rejection': str(exc)})
        else:
            checks.append({'check': name, 'status': 'failed', 'type': type(exc).__name__, 'error': str(exc)})


with tempfile.TemporaryDirectory(prefix='ihr-s2-helper-fixtures-', dir='/private/tmp') as temp:
    temp = Path(temp)
    good = build_fixture(temp, 'good')
    before = raw_snapshot(good)
    check('existing_archive_preflight_reads_valid_members_and_retains_failed_partial',
        lambda: arch.archive(good, preflight=True))
    check('preflight_preserves_every_raw_file_byte', lambda: (
        {'raw_files': len(before), 'unchanged': True} if raw_snapshot(good)==before else (_ for _ in ()).throw(AssertionError('Raw writes observed'))))
    check('installer_reads_and_hashes_valid_gzip_tar_members', lambda: {
        'files': len(install.verify_archive(good, 'results/stage4/s2/archive_manifest.json')[1])})

    missing = build_fixture(temp, 'missing_part')
    mp, mm = load_manifest(missing)
    (missing/mm['archives'][0]['path']).unlink()
    check('existing_archive_preflight_rejects_missing_part', lambda: arch.archive(missing, preflight=True), FileNotFoundError)

    corrupt = build_fixture(temp, 'corrupt_part')
    cp, cm = load_manifest(corrupt)
    part = corrupt/cm['archives'][0]['path']
    part.write_bytes(part.read_bytes()+b'corruption')
    check('existing_archive_preflight_rejects_part_tamper', lambda: arch.archive(corrupt, preflight=True), ValueError, 'checksum/size')

    mismatch = build_fixture(temp, 'false_tar_length')
    fp, fm = load_manifest(mismatch)
    fm['archives'][0]['tar_stream_bytes'] += 512
    dump(fp, fm)
    check('installer_rejects_false_recorded_tar_length', lambda: install.verify_archive(mismatch, 'results/stage4/s2/archive_manifest.json'), ValueError, 'Actual tar stream size differs')
    check('archive_preflight_rejects_false_recorded_tar_length', lambda: arch.archive(mismatch, preflight=True), ValueError, 'Actual tar stream size differs')

    declared = build_fixture(temp, 'declared_over_limit')
    dp, dm = load_manifest(declared)
    dm['archives'][0]['tar_stream_bytes'] = install.LIMIT
    dump(dp, dm)
    check('installer_rejects_exclusive_48MiB_declaration', lambda: install.verify_archive(declared, 'results/stage4/s2/archive_manifest.json'), ValueError, '<48MiB')
    check('archive_preflight_rejects_exclusive_48MiB_declaration', lambda: arch.archive(declared, preflight=True), ValueError, '<48MiB')

    actual = build_fixture(temp, 'actual_over_limit')
    ap, am = load_manifest(actual)
    part = actual/am['archives'][0]['path']
    tar = gzip.decompress(part.read_bytes())
    with gzip.open(part, 'wb') as stream:
        stream.write(tar)
        remaining = install.LIMIT-len(tar)
        while remaining:
            block = b'\0'*min(1024*1024, remaining)
            stream.write(block)
            remaining -= len(block)
    refresh_part(actual, am)
    # Keep the plausible short saved length: compressed hash and member hashes
    # alone cannot identify the extra decompressed tar padding.
    dump(ap, am)
    check('installer_independently_rejects_actual_48MiB_stream_with_false_small_record', lambda: install.verify_archive(actual, 'results/stage4/s2/archive_manifest.json'), ValueError, 'Actual S2 tar stream')
    check('archive_preflight_independently_rejects_actual_48MiB_stream', lambda: arch.archive(actual, preflight=True), ValueError, 'Actual S2 tar stream')

    inner = build_fixture(temp, 'inner_content_tamper')
    ip, im = load_manifest(inner)
    part = inner/im['archives'][0]['path']
    members = []
    with tarfile.open(part, 'r:gz') as stream:
        for member in stream:
            content = stream.extractfile(member).read()
            if member.name.endswith('raw.txt') and not members:
                content = b'X'+content[1:]
            members.append((member, content))
    # Target a known file explicitly, preserving size and all index bytes.
    target = next(i for i,(member,_) in enumerate(members) if member.name.endswith('raw.txt'))
    members[target] = (members[target][0], b'X'+members[target][1][1:])
    with tarfile.open(part, 'w:gz') as stream:
        for member, content in members:
            stream.addfile(member, io.BytesIO(content))
    refresh_part(inner, im)
    im['archives'][0]['tar_stream_bytes'] = len(gzip.decompress(part.read_bytes()))
    dump(ip, im)
    check('installer_rejects_member_tamper_after_outer_hash_is_updated', lambda: install.verify_archive(inner, 'results/stage4/s2/archive_manifest.json'), ValueError, 'Archived original checksum')
    check('existing_preflight_checks_member_content_not_only_part_hash', lambda: arch.archive(inner, preflight=True), install.subprocess.CalledProcessError)

    escape = build_fixture(temp, 'escape_member')
    ep, em = load_manifest(escape)
    part = escape/em['archives'][0]['path']
    payload = b'no extraction permitted\n'
    info = tarfile.TarInfo('../escape.txt')
    info.size = len(payload)
    with tarfile.open(part, 'w:gz') as stream:
        stream.addfile(info, io.BytesIO(payload))
    index_path = escape/em['file_index']['path']
    write_index(index_path, [{'path': info.name, 'archive': part.name, 'size_bytes': info.size,
        'sha256': hashlib.sha256(payload).hexdigest()}])
    em['file_index']['sha256'] = sha(index_path)
    em['total_files'] = em['archives'][0]['file_count'] = 1
    em['archives'][0]['tar_stream_bytes'] = len(gzip.decompress(part.read_bytes()))
    refresh_part(escape, em)
    dump(ep, em)
    check('installer_rejects_indexed_parent_escape_member', lambda: install.verify_archive(escape, 'results/stage4/s2/archive_manifest.json'), ValueError, 'Unsafe delivery path')
    check('no_parent_escape_file_was_created', lambda: {'exists': False} if not (temp/'escape.txt').exists() else (_ for _ in ()).throw(AssertionError('Escaped file created')))

    state = {'source': temp/'source', 'target': temp/'target', 'source_commit': 'a'*40}
    git_calls = []
    def changed_branch(root, *args):
        git_calls.append((str(root), args))
        if args==('branch', '--show-current'):
            return 'other' if root==state['target'] else 'main'
        raise AssertionError('Branch rejection should occur before HEAD or subprocess work')
    with mock.patch.object(install, 'git', changed_branch), mock.patch.object(install.subprocess, 'run') as subprocess_mock:
        check('apply_rejects_target_branch_change_before_fetch_with_no_mutation', lambda: install.apply_installation({}, state), ValueError, 'still be on main')
        check('branch_rejection_calls_no_subprocess', lambda: {'subprocess_calls': 0} if not subprocess_mock.called else (_ for _ in ()).throw(AssertionError('Subprocess attempted')))

    branch_calls = {state['source']: 0, state['target']: 0}
    def changed_during_fetch(root, *args):
        if args==('branch', '--show-current'):
            branch_calls[root] += 1
            return 'other' if root==state['target'] and branch_calls[root]>=2 else 'main'
        if args==('rev-parse', 'HEAD'):
            return state['source_commit'] if root==state['source'] else install.BASE
        if args==('status', '--porcelain'): return ''
        if args==('rev-parse', 'FETCH_HEAD'): return state['source_commit']
        raise AssertionError('Unexpected git query')
    with mock.patch.object(install, 'git', changed_during_fetch), mock.patch.object(install.subprocess, 'run') as subprocess_mock:
        check('apply_rejects_target_branch_change_during_fetch_before_merge', lambda: install.apply_installation({}, state), ValueError, 'before ff-only merge')
        calls = subprocess_mock.call_args_list
        check('only_mocked_local_fetch_precedes_second_branch_rejection', lambda: {'mocked_subprocesses': 1, 'merge_attempted': False}
            if len(calls)==1 and 'fetch' in calls[0].args[0] else (_ for _ in ()).throw(AssertionError('Unexpected mocked mutation sequence')))

result = {'schema': 'IHR-S2-delivery-helper-fixture-checks-v1',
    'status': 'passed' if all(c['status']=='passed' for c in checks) else 'failed',
    'checks': checks, 'passed': sum(c['status']=='passed' for c in checks),
    'failed': sum(c['status']!='passed' for c in checks),
    'reviewed_helpers': {n: sha(ROOT/n) for n in ('reports/stage4/s2/archive_s2.py','reports/stage4/s2/install_s2.py')},
    'fixture_script_sha256': sha(__file__), 'real_study_archive_executed': False,
    'real_restore_executed': False, 'real_installation_executed': False,
    'real_target_writes': False, 'simulations_or_fits': 0,
    'temporary_fixtures_removed': True,
    'scope': 'Synthetic existing-archive preflight, stream/member tamper/path/size rejection and mocked branch guards only'}
dump(OUT, result)
print(json.dumps(result, indent=2))
if result['failed']: raise SystemExit(1)
