"""Run the complete frozen source suite without overwriting E/R test evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ihr.stage3_experiments import stage3_version
from ihr.io import sha256_file,write_json
from ihr.provenance import environment

report=ROOT/'reports/stage3'; report.mkdir(parents=True,exist_ok=True)
version=stage3_version(ROOT)
old={str(p.relative_to(ROOT)):sha256_file(p) for p in (ROOT/'reports/revision').glob('*.json')}
started=time.perf_counter()
with (report/'pytest.log').open('w') as stream:
 result=subprocess.run([sys.executable,'-m','pytest','-q','--junitxml',str(report/'tests.xml')],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
current=stage3_version(ROOT)
assert current['source_sha256']==version['source_sha256'],'Source changed during tests'
assert all(sha256_file(ROOT/p)==h for p,h in old.items()),'Historical evidence changed'
x=ET.parse(report/'tests.xml')
counts={key:sum(int(s.get(key,0)) for s in x.iter('testsuite')) for key in ('tests','failures','errors','skipped')}
write_json(report/'source_tests.json',{**version,'status':'passed' if result.returncode==0 and counts['skipped']==0 else 'failed','exit_code':result.returncode,'counts':counts,'wall_seconds':time.perf_counter()-started,'environment':environment(),'source_unchanged_during_tests':True,'old_revision_json_unchanged':True,'pytest_log_sha256':sha256_file(report/'pytest.log'),'junit_sha256':sha256_file(report/'tests.xml')})
print(json.dumps({'exit_code':result.returncode,'source_sha256':version['source_sha256'],'counts':counts}))
raise SystemExit(result.returncode)
