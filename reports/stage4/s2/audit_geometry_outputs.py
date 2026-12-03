"""Read-only independent S2b output audit; never import the study controller.

Run with the closed run directory and --output in reports. An in-progress
snapshot can inspect complete point archives without changing any run evidence.
Only NumPy and the Python standard library are used; no population fit runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path

import numpy as np


SCALES=np.array([7.,70.,5.,1000.,1.,1.,5.,5.,5.])
SETS={'RE3':[0,1,2],'EXT3-C10':[0,4,7],'EXT5-C10':[0,4,5,2,7]}
PARAMETER_TOLERANCE=np.array([1e-4,1e-4,1e-5])


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def read_json(path):
    if str(path).endswith('.gz'):
        with gzip.open(path,'rt') as stream:return json.load(stream)
    return json.loads(Path(path).read_text())


def csv_rows(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def recompute_inversion(record,name):
    ix=SETS[name];population=record.get('population');theta=np.asarray(record.get('theta'),float)
    if population is None or theta.shape!=(3,):
        return {'accessible':False,'separated_numerical_root':False,'candidate_count':0,'equivalent_count':0}
    observed=np.asarray(population['values_Q128'],float)[ix];candidates=[];equivalent=[];invalid=0
    for raw in record.get('fits',{}).get(name,{}).get('candidates',[]):
        try:
            t=np.asarray(raw.get('theta'),float);g=np.asarray(raw.get('values'),float)
            valid=t.shape==(3,) and g.shape==observed.shape and np.isfinite(t).all() and np.isfinite(g).all()
        except (TypeError,ValueError):valid=False
        if not valid:invalid+=1;continue
        residual=float(np.max(np.abs(g-observed)/SCALES[ix]));error=t-theta
        eq=raw.get('Q')==128 and residual<=1e-5
        row={'theta':t.tolist(),'Q':raw.get('Q'),'scaled_residual_inf':residual,
            'parameter_error':error.tolist(),'accessible':bool(eq and np.all(np.abs(error)<=PARAMETER_TOLERANCE))}
        candidates.append(row)
        if eq:equivalent.append(row)
    separated=any(abs(r['theta'][2]-theta[2])>=.25 for r in equivalent)
    separated=separated or any(abs(a['theta'][2]-b['theta'][2])>=.25 for a,b in combinations(equivalent,2))
    return {'accessible':any(r['accessible'] for r in candidates),'separated_numerical_root':separated,
        'candidate_count':len(candidates),'invalid_candidate_count':invalid,'equivalent_count':len(equivalent),
        'candidates':candidates,'Q64_Q128_population_ok':bool(np.max(np.abs(np.asarray(population['values_Q64'])-
            np.asarray(population['values_Q128']))/SCALES)<=1e-5)}


def audit(run):
    run=Path(run).resolve();root=run.parents[3];issues=[]
    def check(condition,message):
        if not condition:issues.append(message)
    plan=read_json(run/'geometry_plan.json');points=plan['points'];identity=plan['identity']
    expected_grid=set(product((100,300),(2.,5.,9.),(0.,.5,1.,1.5,2.,2.5),(0.,.03,.1,.25,.5,1.,2.,4.)))
    actual_grid={(p['n'],p['a'],p['tau'],p['b']) for p in points if p['kind']=='grid'}
    check(actual_grid==expected_grid,'Grid is not the predeclared 288 tensor points')
    check(len(points)==312 and len({p['point_id'] for p in points})==312,'Planned point denominator differs from 312')
    check(Counter(p['kind'] for p in points)=={'grid':288,'off_grid':8,'box_corner':16},'Point role counts differ')
    check(sum(p['G1'] for p in points)*3==888,'Planned inversion denominator differs from 888')
    check(sum(p['G2'] for p in points)==24,'Planned profile denominator differs from 24')
    indexed={p['point_id']:p for p in points};grid_hash={}
    for n in (100,300):
        payload=read_json(run/f'public_start_grid_n{n}.json.gz')
        check(payload['payload_sha256']==digest(payload['payload']),f'Public start grid {n} payload changed')
        check(all(payload['identity'].get(k)==v for k,v in identity.items()),f'Public start grid {n} source/config changed')
        grid_hash[n]=digest(payload['payload']['rows'])
    records={};raw_inversion_checks=0;anchors=[];separated_points=[];inaccessible=Counter()
    for path in sorted((run/'points').glob('*.json.gz')):
        archived=read_json(path);record=archived['payload'];point=record['point'];pid=point['point_id']
        check(pid in indexed and indexed.get(pid)==point,f'Unexpected or changed point {pid}')
        check(digest({k:v for k,v in point.items() if k!='point_id'})[:20]==pid,f'Point ID changed {pid}')
        check(archived['payload_sha256']==digest(record),f'Point payload checksum changed {pid}')
        input_hash=digest({'point':point,'public_start_grid_hash':grid_hash[point['n']],
            'orders':[64,128],'methods':list(SETS),'gate_rule':plan['gate_rule']})
        check(archived['identity']=={**identity,'input_hash':input_hash},f'Point source/config/input changed {pid}')
        check(not record.get('global_certified',False),f'Point falsely claims global certification {pid}')
        check(record.get('new_random_graphs',0)==0,f'Geometry point claims random graph generation {pid}')
        check(pid not in records,f'Duplicate point archive {pid}');records[pid]=record
        for name in record.get('fits',{}):
            recomputed=recompute_inversion(record,name);saved=record.get('inversions',{}).get(name,{})
            check(recomputed['accessible']==bool(saved.get('true_root_accessible')),f'Accessibility differs {pid} {name}')
            check(recomputed['separated_numerical_root']==bool(saved.get('has_separated_numerical_root')),f'Root separation differs {pid} {name}')
            if not recomputed['accessible']:inaccessible[name]+=1
            if recomputed['separated_numerical_root']:
                separated_points.append({'point_id':pid,'n':point['n'],'a':point.get('a'),'tau':point['tau'],
                    'b':point['b'],'kind':point['kind'],'method':name,'equivalent_count':recomputed['equivalent_count'],
                    'is_strong_anchor':point['kind']=='grid' and point.get('a')==5 and point['tau']==1.5 and point['b'] in (0.,1.)})
            raw_inversion_checks+=1
        if point['kind']=='grid' and point.get('a')==5 and point['tau']==1.5 and point['b'] in (0.,1.):
            anchors.append({'point_id':pid,'n':point['n'],'b':point['b'],'point_status':record['status'],
                'methods':{name:recompute_inversion(record,name) for name in ('EXT3-C10','EXT5-C10')}})
    anchors.sort(key=lambda r:(r['n'],r['b']));gate={}
    for name in ('EXT3-C10','EXT5-C10'):
        supported=len(anchors)==4 and all(a['methods'][name]['accessible'] and not a['methods'][name]['separated_numerical_root']
            and a['methods'][name]['Q64_Q128_population_ok'] for a in anchors)
        gate[name]='supported' if supported else 'needs_review'
    result={'schema':'IHR-S2-B-independent-output-audit-v1','run_directory':str(run),**identity,
        'closed_run':(run/'run_manifest.json').exists(),'point_plan_counts':dict(Counter(p['kind'] for p in points)),
        'planned_points':312,'archived_point_count':len(records),'pending_points':312-len(records),
        'point_status_counts':dict(Counter(r['status'] for r in records.values())),
        'inversion_status_counts':dict(Counter(f.get('status') for r in records.values() for f in r.get('fits',{}).values())),
        'raw_candidate_inversions_recomputed':raw_inversion_checks,'strong_anchors':anchors,
        'inaccessible_true_root_counts_on_archived_inversions':dict(inaccessible),
        'separated_equivalent_candidate_points':separated_points,
        'recomputed_Gate_B_per_candidate':gate,'recomputed_Gate_B':'supported' if all(v=='supported' for v in gate.values()) else 'needs_review',
        'only_finite_search_claims':True,'new_simulations_or_fits':0}
    if result['closed_run']:
        manifest=read_json(run/'run_manifest.json');index=read_json(run/'artifact_index.json')
        check(file_hash(run/'artifact_index.json')==manifest['artifact_index_sha256'],'Closed artifact index hash changed')
        for rel,h in index.items():check(file_hash(run/rel)==h,f'Closed artifact changed {rel}')
        summary=read_json(run/'geometry_summary.json')
        check(summary['source_sha256']==identity['source_sha256'] and summary['config_hash']==identity['config_hash'],'Closed summary source/config changed')
        check(summary['gate_B']==result['recomputed_Gate_B'],'Saved Gate B differs from raw candidates')
        for name,value in gate.items():check(summary['per_candidate'][name]['status']==value,f'Saved candidate Gate B differs {name}')
        check(summary['defined']['point_checkpoints']==len(records),'Defined point count differs')
        check(summary['failed_point_tasks']==sum(r['status']=='failed' for r in records.values()),'Failed point count differs')
        inversion=csv_rows(run/'population_inversion.csv')
        check(len(inversion)==888,'Inversion table omits planned failures/not-run rows')
        check(summary['not_run_inversions']==sum(r['status'].startswith('not_run') for r in inversion),'Not-run inversion count differs')
        check(summary['legal_inversion_outputs']==sum(r['legal_output']=='True' for r in inversion),'Legal inversion count differs')
        profiles=read_json(run/'profile_branches.json.gz')
        check(profiles['planned']==24 and len(profiles['rows'])==24,'Profile table omits planned denominator')
        background_counts=Counter((r.get('profile') or {}).get('fixed_background',{}).get('status','not_run') for r in profiles['rows'])
        collisions=csv_rows(run/'near_collisions.csv');expected=[]
        for n in (100,300):
            selected=sorted([r for r in records.values() if r['point']['kind']=='grid' and r['point']['n']==n
                and r.get('in_public_box') and r.get('population') is not None],key=lambda r:r['point']['point_id'])
            for name,ix in SETS.items():
                for separation in (.1,.25,.5):
                    pairs=[]
                    for first,second in combinations(selected,2):
                        if abs(first['theta'][2]-second['theta'][2])<separation:continue
                        dist=lambda Q:float(np.linalg.norm((np.asarray(first['population'][f'values_Q{Q}'])[ix]-
                            np.asarray(second['population'][f'values_Q{Q}'])[ix])/SCALES[ix]))
                        pairs.append((dist(64),first['point']['point_id'],second['point']['point_id'],dist(128)))
                    pairs.sort(key=lambda p:p[:3])
                    for rank,p in enumerate(pairs[:3],1):expected.append((n,name,separation,rank,p,len(pairs)))
                    if not pairs:expected.append((n,name,separation,None,None,0))
        check(len(collisions)==len(expected),'Near-collision row denominator differs')
        for saved,wanted in zip(collisions,expected):
            n,name,separation,rank,p,count=wanted
            if not count:
                check((int(saved['n']),saved['moment_set'],float(saved['required_b_separation']))==(n,name,separation)
                    and saved['status']=='not_run_no_eligible_completed_grid_pairs','Missing-grid near-collision row differs')
                continue
            check((int(saved['n']),saved['moment_set'],float(saved['required_b_separation']),int(saved['rank_Q64']),saved['first_point_id'],saved['second_point_id'])==
                (n,name,separation,rank,p[1],p[2]),'Near-collision ordering or point IDs differ')
            check(int(saved['eligible_grid_pairs'])==count,'Near-collision eligible-pair count differs')
            check(math.isclose(float(saved['distance_Q64']),p[0],rel_tol=1e-12,abs_tol=1e-15) and
                math.isclose(float(saved['distance_Q128']),p[3],rel_tol=1e-12,abs_tol=1e-15),'Near-collision Q64/Q128 distance differs')
        history=csv_rows(run/'historical_feasibility.csv')
        expected_history=set(product((100,300),(0.,.5,1.5),(0.,1.),range(20)))
        actual_history={(int(r['n']),float(r['tau']),float(r['b_evaluation_label']),int(r['replicate'])) for r in history}
        check(len(history)==240 and actual_history==expected_history,'Historical first20 x12 denominator differs')
        check(all(r['refitted']=='False' and r['new_independent_graph']=='False' for r in history),'Historical graphs falsely labeled new/refitted')
        history_by_scene={(r['scenario_id'],int(r['replicate'])):r for r in history}
        for source in summary['historical']['sources']:
            series=(root/source['relative_series']).resolve();check(series.is_relative_to(root),'Historical source escapes project root')
            check(file_hash(series/'matrix.npz')==source['matrix_sha256'],'Historical source matrix checksum differs')
            with np.load(series/'matrix.npz',allow_pickle=False) as data:
                for rep,x in enumerate(data['X'][:20]):
                    saved=history_by_scene[(source['scenario_id'],rep)]
                    check(np.array_equal([float(saved['mu']),float(saved['A10']),float(saved['A30'])],x[[0,4,5]]),'Historical matrix prefix or moments differ')
                    if 'graph_hashes' in data:check(saved['graph_hash']==str(data['graph_hashes'][rep]),'Historical graph hash/prefix differs')
        result.update(closed_manifest_sha256=file_hash(run/'run_manifest.json'),closed_summary_sha256=file_hash(run/'geometry_summary.json'),
            closed_artifacts_checked=len(index),historical_rows=len(history),historical_necessary_violation_count=sum(r['necessary_violation']=='True' for r in history),
            historical_status_counts=dict(Counter(r['necessary_status'] for r in history)),near_collision_rows=len(collisions),
            fixed_background_profile_status_counts=dict(background_counts),planned_inversion_rows=len(inversion),
            not_run_inversions=sum(r['status'].startswith('not_run') for r in inversion),failed_point_tasks=summary['failed_point_tasks'])
    result['issues']=issues;result['audit_status']='passed' if not issues and result['closed_run'] else 'snapshot_consistent' if not issues else 'issues_found'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_directory',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=audit(args.run_directory)
    if args.output:
        output=args.output.resolve();run=args.run_directory.resolve()
        if output.is_relative_to(run) or output.exists():raise ValueError('Audit output must be a new report outside runtime evidence')
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='strong_anchors'},ensure_ascii=False,allow_nan=False))
