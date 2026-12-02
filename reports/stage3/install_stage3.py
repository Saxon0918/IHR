"""Read-only preflight by default; --apply delivers a reviewed main fast-forward."""
import argparse,gzip,hashlib,json,os,subprocess,sys,time
from pathlib import Path,PurePosixPath
import xml.etree.ElementTree as ET
BASE='e02107ed9d5af8f72d40303b4b6388143abb66fe'
STUDY='081d63499bde0f951482325ef85315f8bde9172394eca719133a2fb67b5cdd6c'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def git(root,*args):return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
def safe(root,name):
 rel=PurePosixPath(name)
 if rel.is_absolute() or '..' in rel.parts or not rel.parts:raise ValueError('Unsafe relative path')
 p=root
 for part in rel.parts:
  p=p/part
  if p.is_symlink():raise ValueError(f'Symbolic link refused: {p}')
 if not p.resolve().is_relative_to(root.resolve()):raise ValueError('Path escapes root')
 return p

def version(root,env):
 return json.loads(subprocess.check_output([sys.executable,'-c','import json;from pathlib import Path;from ihr.stage3_experiments import stage3_version;print(json.dumps(stage3_version(Path.cwd())))'],cwd=root,env=env,text=True))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--source-commit',required=True);p.add_argument('--target',type=Path,default=Path('/Users/saxon.zhu/PycharmProjects/IHR'));p.add_argument('--apply',action='store_true');a=p.parse_args()
 source,target=a.source.resolve(),a.target.resolve()
 if source==target:raise ValueError('Distinct source and target required')
 for root in (source,target):
  if git(root,'branch','--show-current')!='main' or git(root,'status','--porcelain'):raise ValueError('Both main worktrees must be clean')
 if git(source,'rev-parse','HEAD')!=a.source_commit or git(target,'rev-parse','HEAD')!=BASE:raise ValueError('Reviewed HEAD changed')
 subprocess.run(['git','-C',str(source),'merge-base','--is-ancestor',BASE,a.source_commit],check=True)
 env={**os.environ,'PYTHONPATH':str(source/'src'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
 v=version(source,env);test=json.loads((source/'reports/stage3/source_tests.json').read_text())
 if v['source_sha256']!=STUDY or test['source_sha256']!=STUDY or test['status']!='passed':raise ValueError('Passing frozen-source validation required')
 if any(test['counts'][k] for k in ('failures','errors','skipped')):raise ValueError('Incomplete source tests')
 for field,name in [('pytest_log_sha256','pytest.log'),('junit_sha256','tests.xml')]:
  if sha(source/'reports/stage3'/name)!=test[field]:raise ValueError('Test evidence changed')
 baseline_path=source/'reports/stage3/target_baseline.json';baseline=json.loads(baseline_path.read_text())
 if len(baseline)!=943 or sha(baseline_path)!='7c05ac2b5bde738f19a6e2d6ea2a58fcdfa7c40f3ba4f142599342a1ea52e0c8':raise ValueError('Audited baseline snapshot changed')
 allowed_existing={'.gitignore','pyproject.toml','src/ihr/__init__.py','src/ihr/cli.py','README.md','research_log.md','proof_log.md','literature_novelty.md','reports/development_report.md'}
 changed=set(git(source,'diff','--name-only',BASE,a.source_commit).splitlines())
 if (changed & set(baseline))-allowed_existing:raise ValueError('Unexpected historical tracked-file modification')
 for name,digest in baseline.items():
  q=safe(target,name)
  if not q.is_file() or sha(q)!=digest:raise ValueError(f'Baseline changed: {name}')
 added=subprocess.check_output(['git','-C',str(source),'diff','--name-only','--diff-filter=A','-z',BASE,a.source_commit]).decode().split('\0')
 for name in filter(None,added):
  q=safe(target,name)
  if q.exists() and (not q.is_file() or sha(q)!=sha(safe(source,name))):raise ValueError(f'New path conflicts: {name}')
 runs=json.loads((source/'reports/stage3/results_manifest.json').read_text())['experiments']
 if len(runs)!=7 or any(r['source_sha256']!=STUDY or r['status']!='completed' for r in runs):raise ValueError('Expected seven completed bounded runs')
 archive=json.loads((source/'results/stage3/archive_manifest.json').read_text());index=source/archive['file_index']['path']
 if archive.get('study_source_sha256')!=STUDY or len(archive['archives'])!=len(runs):raise ValueError('Archive study source/count differs')
 if {r['run_id'] for r in archive['archives']}!={r['run_id'] for r in runs}:raise ValueError('Archive run coverage differs from registry')
 subprocess.run([sys.executable,'results/restore_results.py','--manifest','results/stage3/archive_manifest.json','--verify-only'],cwd=source,env=env,check=True)
 if sha(index)!=archive['file_index']['sha256']:raise ValueError('Raw result index changed')
 with gzip.open(index,'rt') as f:entries=[json.loads(line) for line in f]
 if len(entries)!=archive['total_files'] or len({r['path'] for r in entries})!=len(entries):raise ValueError('Raw result count mismatch')
 for row in entries:
  if not row['path'].startswith('stage3_runs/'):raise ValueError('Non-stage3 raw path')
  q=safe(source,row['path']);dest=safe(target,row['path'])
  if not q.is_file() or q.stat().st_size!=row['size_bytes'] or sha(q)!=row['sha256']:raise ValueError('Source raw file differs')
  if dest.exists() and (not dest.is_file() or sha(dest)!=row['sha256']):raise ValueError('Target raw file conflicts')
 preserved={n:h for n,h in baseline.items() if n not in allowed_existing}
 preserved.update({n:baseline[n] for n in ('reports/oracle_gate.json','results_manifest.json','reports/continuation_report.md')})
 plan=dict(status='preflight_passed',source=str(source),target=str(target),source_commit=a.source_commit,target_base=BASE,study_source_sha256=STUDY,baseline_files_verified=len(baseline),baseline_sha256=sha(baseline_path),raw_files_preflight_verified=len(entries),source_tests=test['counts'],complete_runs=len(runs),record_units=sum(r['records'] for r in runs),apply=a.apply)
 print(json.dumps(plan),flush=True)
 if not a.apply:return
 started=time.perf_counter();subprocess.run(['git','-C',str(target),'fetch','--no-tags',str(source),'main'],check=True)
 if git(target,'rev-parse','FETCH_HEAD')!=a.source_commit:raise ValueError('Fetched source differs')
 subprocess.run(['git','-C',str(target),'merge','--ff-only','--quiet','FETCH_HEAD'],check=True)
 report=target/'reports/stage3';env['PYTHONPATH']=str(target/'src')
 def checked(cmd,log):
  with (report/log).open('w') as f:r=subprocess.run(cmd,cwd=target,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=300)
  if r.returncode:raise RuntimeError(f'Target check failed: {log}')
 checked([sys.executable,'results/restore_results.py','--manifest','results/stage3/archive_manifest.json'],'installation_restore.log')
 for row in entries:
  if sha(safe(target,row['path']))!=row['sha256']:raise ValueError('Delivered raw file differs')
 installed=version(target,env)
 if installed['source_sha256']!=STUDY:raise ValueError('Installed source differs')
 installed_package_version=subprocess.check_output([sys.executable,'-c','import ihr;print(ihr.__version__)'],cwd=target,env=env,text=True).strip()
 if git(target,'rev-parse','HEAD')!=a.source_commit or installed_package_version!='0.4.0':raise ValueError('Installed HEAD/package version differs')
 checked([sys.executable,'-m','pytest','-q','--junitxml',str(report/'installation_tests.xml')],'installation_pytest.log')
 x=ET.parse(report/'installation_tests.xml');counts={k:sum(int(s.get(k,0)) for s in x.iter('testsuite')) for k in ('tests','failures','errors','skipped')}
 if counts!=test['counts']:raise ValueError('Installed test counts differ')
 checked([sys.executable,'-m','ihr','stage3','--help'],'installation_stage3_cli.log')
 checked([sys.executable,'-m','ihr','reconstruct','data/example_graph.json','--config','configs/reconstruct.yaml','--output','reports/stage3/installation_cli_smoke','--seed','0'],'installation_reconstruction_cli.log')
 for name,digest in preserved.items():
  if sha(target/name)!=digest:raise ValueError(f'Original E/R evidence changed: {name}')
 if version(target,env)['source_sha256']!=STUDY:raise ValueError('Source changed during target verification')
 if git(target,'rev-parse','HEAD')!=a.source_commit:raise ValueError('Target HEAD changed during installation')
 result={**plan,'status':'passed','target_tests':counts,'raw_files_verified':len(entries),'old_evidence_files_unchanged':len(preserved),'installed_git_head':a.source_commit,'installed_package_version':installed_package_version,'wall_seconds':time.perf_counter()-started,'logs':{n:sha(report/n) for n in ['installation_restore.log','installation_pytest.log','installation_tests.xml','installation_stage3_cli.log','installation_reconstruction_cli.log']}}
 (report/'installation_manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['status','target_tests','raw_files_verified','wall_seconds']}))

if __name__=='__main__':main()
