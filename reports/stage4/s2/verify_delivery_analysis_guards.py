"""Independent synthetic checks of final-analysis provenance/completeness guards.

All input fixtures live in a temporary directory. This script performs no study
fitting, simulation, real archive, restore, Git mutation or target installation.
Only its immutable JSON result and latest-result pointer are written to reports.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'reports/stage4/s2'
FROZEN = '6' * 64
OLD = '0' * 64


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')


def read(path):
    return json.loads(path.read_text())


def load_helper():
    spec = importlib.util.spec_from_file_location('independent_install_analysis_guards', REPORT / 'install_s2.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(parent, name):
    root = parent / name
    report = root / 'reports/stage4/s2'
    report.mkdir(parents=True)
    runs = []
    declarations = [('s2a_validation', OLD, 'failed'), ('s2a_validation', FROZEN, 'completed'),
                    ('s2b_geometry', FROZEN, 'completed'), ('s2c_oracle', FROZEN, 'completed')]
    for i, (phase, source, status) in enumerate(declarations):
        rid = f'stage4_s2_runs/{phase}/fixture{i}/{source[:12]}'
        directory = root / rid
        directory.mkdir(parents=True)
        dump(directory / 'summary.json', {'fixture': True, 'status': status, 'phase': phase})
        dump(directory / 'artifact_index.json', {'summary.json': sha(directory / 'summary.json')})
        row = {'experiment': phase, 'source_sha256': source, 'status': status, 'run_id': rid,
               'created_at': f'2026-12-03T00:00:0{i}+00:00',
               'artifact_index_sha256': sha(directory / 'artifact_index.json')}
        dump(directory / 'run_manifest.json', row)
        runs.append(row)
    dump(report / 'results_manifest.json', {'schema_version': 1, 'experiments': runs})
    dump(report / 'source_freeze.json', {'source_sha256': FROZEN})
    inputs = {'reports/stage4/s2/results_manifest.json': sha(report / 'results_manifest.json')}
    for row in runs:
        for name in ('run_manifest.json', 'artifact_index.json', 'summary.json'):
            relative = row['run_id'] + '/' + name
            inputs[relative] = sha(root / relative)
    selected = {r['experiment']: r['run_id'] for r in runs if r['source_sha256'] == FROZEN}
    analysis = report / 'analysis/final_fixture'
    analysis.mkdir(parents=True)
    figures = [{'id': 'F1_fixture'}, {'id': 'F2_fixture'}]
    for figure in figures:
        for suffix in ('.png', '.pdf', '.csv', '.caption.md', '.alt.txt'):
            (analysis / (figure['id'] + suffix)).write_bytes((figure['id'] + suffix + '\nsynthetic guard fixture\n').encode())
    dump(analysis / 'analysis_manifest.json', {'analysis_status': 'reviewed_final',
        'selected_source_sha256': FROZEN, 'selected_runs': selected, 'input_sha256': inputs,
        'figures': figures, 'manual_visual_review': {'status': 'reviewed'}})
    dump(analysis / 'figure_manifest.json', {'source_sha256': FROZEN, 'input_sha256': inputs,
        'figures': figures, 'manual_visual_review': {'status': 'reviewed'}})
    dump(analysis / 'output_manifest.json', {'status': 'reviewed_final', 'source_sha256': FROZEN,
        'selected_runs': selected, 'closed_registry_sha256': inputs['reports/stage4/s2/results_manifest.json'], 'files': {}})
    dump(analysis / 'visual_review.json', {'status': 'reviewed', 'source_sha256': FROZEN,
        'reviewed_figure_ids': [row['id'] for row in figures], 'figures_reviewed': len(figures)})
    state = {'root': root, 'report': report, 'analysis': analysis, 'runs': runs, 'review': {}}
    refresh(state)
    return state


def refresh(state):
    """Rebind outer hashes after semantic mutations, so tests target the guard."""
    analysis = state['analysis']
    output = read(analysis / 'output_manifest.json')
    output['files'] = {p.relative_to(analysis).as_posix(): {'sha256': sha(p), 'bytes': p.stat().st_size}
                       for p in sorted(analysis.rglob('*')) if p.is_file()
                       and p.name not in ('output_manifest.json', 'visual_review.json')}
    dump(analysis / 'output_manifest.json', output)
    visual = read(analysis / 'visual_review.json')
    visual['output_manifest_sha256'] = sha(analysis / 'output_manifest.json')
    dump(analysis / 'visual_review.json', visual)
    relative = (analysis / 'output_manifest.json').relative_to(state['root']).as_posix()
    state['review']['analysis_output_manifest_sha256'] = {relative: sha(analysis / 'output_manifest.json')}


def mutate_doc(state, name, mutate, *, rebind=True):
    path = state['analysis'] / name
    document = read(path)
    mutate(document)
    dump(path, document)
    if rebind:
        refresh(state)


def call(helper, state):
    return helper.verify_analysis(state['root'], state['runs'], state['review'])


def main():
    helper = load_helper()
    checks = []
    with tempfile.TemporaryDirectory(prefix='ihr-s2-analysis-guards-', dir='/private/tmp') as temporary:
        temporary = Path(temporary)

        def run(name, change=None, *, reject=True):
            state = fixture(temporary, f'case{len(checks):02d}')
            if change:
                change(state)
            try:
                result = call(helper, state)
            except Exception as exc:
                checks.append({'check': name, 'status': 'passed' if reject else 'failed',
                    'expected': 'reject' if reject else 'accept', 'actual': 'rejected',
                    'exception': type(exc).__name__, 'reason': str(exc)})
            else:
                checks.append({'check': name, 'status': 'failed' if reject else 'passed',
                    'expected': 'reject' if reject else 'accept', 'actual': 'accepted', 'result': result})

        run('complete_ABC_and_old_failed_A_with_all_inputs_and_all_figures', reject=False)
        run('missing_output_source', lambda s: mutate_doc(s, 'output_manifest.json', lambda d: d.pop('source_sha256')))
        run('wrong_output_source', lambda s: mutate_doc(s, 'output_manifest.json', lambda d: d.update(source_sha256=OLD)))
        run('missing_current_C_selection', lambda s: mutate_doc(s, 'output_manifest.json', lambda d: d['selected_runs'].pop('s2c_oracle')))
        run('stale_closed_registry_binding', lambda s: mutate_doc(s, 'output_manifest.json', lambda d: d.update(closed_registry_sha256='f'*64)))
        run('draft_output_manifest', lambda s: mutate_doc(s, 'output_manifest.json', lambda d: d.update(status='draft_preview')))
        run('draft_analysis_manifest', lambda s: mutate_doc(s, 'analysis_manifest.json', lambda d: d.update(analysis_status='unreviewed_analysis')))
        run('missing_analysis_source', lambda s: mutate_doc(s, 'analysis_manifest.json', lambda d: d.pop('selected_source_sha256')))
        run('missing_figure_source', lambda s: mutate_doc(s, 'figure_manifest.json', lambda d: d.pop('source_sha256')))
        run('missing_figure_manifest_input_inventory', lambda s: mutate_doc(s, 'figure_manifest.json', lambda d: d.pop('input_sha256')))
        run('stale_figure_manifest_input_hash', lambda s: mutate_doc(s, 'figure_manifest.json', lambda d: d['input_sha256'].update({'reports/stage4/s2/results_manifest.json': 'a'*64})))
        run('missing_registry_input', lambda s: mutate_doc(s, 'analysis_manifest.json', lambda d: d['input_sha256'].pop('reports/stage4/s2/results_manifest.json')))
        run('missing_current_C_index_input', lambda s: mutate_doc(s, 'analysis_manifest.json', lambda d: d['input_sha256'].pop(s['runs'][-1]['run_id']+'/artifact_index.json')))
        run('missing_historical_failed_A_manifest_input', lambda s: mutate_doc(s, 'analysis_manifest.json', lambda d: d['input_sha256'].pop(s['runs'][0]['run_id']+'/run_manifest.json')))
        run('stale_declared_data_input_hash', lambda s: mutate_doc(s, 'analysis_manifest.json', lambda d: d['input_sha256'].update({s['runs'][-1]['run_id']+'/summary.json': 'a'*64})))
        run('analysis_visual_status_pending', lambda s: mutate_doc(s, 'analysis_manifest.json', lambda d: d.update(manual_visual_review={'status': 'pending'})))
        run('figure_visual_status_pending', lambda s: mutate_doc(s, 'figure_manifest.json', lambda d: d.update(manual_visual_review={'status': 'pending'})))
        run('mismatched_figure_ids', lambda s: mutate_doc(s, 'figure_manifest.json', lambda d: d['figures'][1].update(id='F_unknown')))
        run('duplicate_figure_ids', lambda s: mutate_doc(s, 'analysis_manifest.json', lambda d: d['figures'][1].update(id=d['figures'][0]['id'])))
        run('missing_visual_review_ids', lambda s: mutate_doc(s, 'visual_review.json', lambda d: d.pop('reviewed_figure_ids')))
        run('partial_visual_review_ids', lambda s: mutate_doc(s, 'visual_review.json', lambda d: d.update(reviewed_figure_ids=['F1_fixture'])))
        run('duplicate_visual_review_ids', lambda s: mutate_doc(s, 'visual_review.json', lambda d: d.update(reviewed_figure_ids=['F1_fixture', 'F1_fixture'])))
        run('wrong_visual_review_count', lambda s: mutate_doc(s, 'visual_review.json', lambda d: d.update(figures_reviewed=1)))
        run('missing_visual_manifest_binding', lambda s: mutate_doc(s, 'visual_review.json', lambda d: d.pop('output_manifest_sha256'), rebind=False))
        run('stale_visual_manifest_binding', lambda s: mutate_doc(s, 'visual_review.json', lambda d: d.update(output_manifest_sha256='d'*64), rebind=False))
        run('missing_delivery_manifest_mapping', lambda s: s['review'].pop('analysis_output_manifest_sha256'))
        run('wrong_delivery_manifest_binding', lambda s: s['review']['analysis_output_manifest_sha256'].update({next(iter(s['review']['analysis_output_manifest_sha256'])): 'e'*64}))
        run('unindexed_output_file', lambda s: (s['analysis']/'unindexed.txt').write_text('unlisted output'))
        run('changed_output_bytes', lambda s: (s['analysis']/'F1_fixture.png').write_text('changed after output freeze'))
        def missing_alt(s):
            (s['analysis']/'F1_fixture.alt.txt').unlink()
            refresh(s)
        run('indexed_inventory_but_missing_required_alt', missing_alt)
        def input_escape(s):
            outside = s['root'].parent/'input_outside.txt'
            outside.write_text('outside input')
            mutate_doc(s, 'analysis_manifest.json', lambda d: d['input_sha256'].update({'../input_outside.txt': sha(outside)}))
        run('parent_escape_input_even_with_correct_hash', input_escape)
        def output_escape(s):
            out = read(s['analysis']/'output_manifest.json')
            out['files']['../outside.png'] = {'sha256': '0'*64, 'bytes': 0}
            dump(s['analysis']/'output_manifest.json', out)
            visual = read(s['analysis']/'visual_review.json')
            visual['output_manifest_sha256'] = sha(s['analysis']/'output_manifest.json')
            dump(s['analysis']/'visual_review.json', visual)
            relative = (s['analysis']/'output_manifest.json').relative_to(s['root']).as_posix()
            s['review']['analysis_output_manifest_sha256'][relative] = sha(s['analysis']/'output_manifest.json')
        run('parent_escape_output_inventory', output_escape)
        def symlink_output(s):
            outside = s['root'].parent/'outside.png'
            outside.write_text('outside image')
            (s['analysis']/'F1_fixture.png').unlink()
            (s['analysis']/'F1_fixture.png').symlink_to(outside)
            refresh(s)
        run('symlink_output_escaping_analysis_root', symlink_output)
        def symlink_root(s):
            outside = s['root'].parent/'external_analysis_directory'
            shutil.copytree(s['analysis'], outside)
            shutil.rmtree(s['analysis'])
            s['analysis'].symlink_to(outside, target_is_directory=True)
        run('entire_analysis_directory_symlink_escaping_source', symlink_root)
        def orphan_figure(s):
            (s['analysis']/'F_unreviewed.png').write_text('indexed image with no declared/reviewed figure ID')
            refresh(s)
        run('indexed_image_omitted_from_figure_ids_and_visual_review', orphan_figure)
        def duplicate_inventory(s):
            output = read(s['analysis']/'output_manifest.json')
            records = [{'path': name, **value} for name, value in output['files'].items()]
            output['files'] = records + [copy.deepcopy(records[0])]
            dump(s['analysis']/'output_manifest.json', output)
            visual = read(s['analysis']/'visual_review.json')
            visual['output_manifest_sha256'] = sha(s['analysis']/'output_manifest.json')
            dump(s['analysis']/'visual_review.json', visual)
            relative = (s['analysis']/'output_manifest.json').relative_to(s['root']).as_posix()
            s['review']['analysis_output_manifest_sha256'][relative] = sha(s['analysis']/'output_manifest.json')
        run('duplicate_output_inventory_rows', duplicate_inventory)
        def second_final(s):
            shutil.copytree(s['analysis'], s['analysis'].parent/'second_final')
        run('multiple_final_output_manifests', second_final)
    function_sha = hashlib.sha256(inspect.getsource(helper.verify_analysis).encode()).hexdigest()
    result = {'schema': 'IHR-S2-delivery-analysis-guard-checks-v1',
        'status': 'passed' if all(r['status']=='passed' for r in checks) else 'failed',
        'passed': sum(r['status']=='passed' for r in checks), 'failed': sum(r['status']!='passed' for r in checks),
        'checks': checks, 'helper_sha256': sha(REPORT/'install_s2.py'), 'verify_analysis_function_sha256': function_sha,
        'script_sha256': sha(__file__), 'real_study_files_modified': False, 'real_target_writes': False,
        'archive_restore_install_executed': False, 'fits_or_simulations': 0, 'temporary_fixtures_removed': True,
        'scope': 'Independent synthetic provenance/hash/inventory/visual-review and path-rejection guard checks; no visual-quality assessment'}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    attempt = REPORT/'delivery_analysis_guard_attempts'/f'{stamp}_{function_sha[:12]}.json'
    attempt.parent.mkdir(parents=True, exist_ok=True)
    with attempt.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write('\n')
    dump(REPORT/'delivery_analysis_guard_checks.json', {'attempt': attempt.relative_to(ROOT).as_posix(),
        'attempt_sha256': sha(attempt), 'status': result['status'], 'passed': result['passed'], 'failed': result['failed'],
        'verify_analysis_function_sha256': function_sha})
    print(json.dumps({'attempt': str(attempt), 'status': result['status'], 'passed': result['passed'],
        'failed': result['failed'], 'failed_checks': [r for r in checks if r['status']!='passed']}, indent=2))
    if result['failed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
