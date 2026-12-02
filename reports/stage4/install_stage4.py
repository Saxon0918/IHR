"""Read-only preflight; --apply fast-forwards the reviewed main and verifies it."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

BASE="b660f8b49f977c41803c9dbd652ab5fda9b0b490"
ALLOWED={".gitignore","README.md","pyproject.toml","src/ihr/__init__.py","src/ihr/cli.py"}


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1048576),b""):h.update(block)
    return h.hexdigest()


def safe(root,name):
    p=root/name
    if Path(name).is_absolute() or ".." in Path(name).parts or not p.resolve().is_relative_to(root):raise ValueError("Unsafe path")
    for parent in [p,*p.parents]:
        if parent==root.parent:break
        if parent.is_symlink():raise ValueError("Symlink refused")
    return p


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--source",type=Path,required=True);parser.add_argument("--source-commit",required=True)
    parser.add_argument("--target",type=Path,default=Path("/Users/saxon.zhu/PycharmProjects/IHR"));parser.add_argument("--apply",action="store_true");args=parser.parse_args()
    source,target=args.source.resolve(),args.target.resolve()
    if source==target:raise ValueError("Distinct checkouts required")
    for root in (source,target):
        if git(root,"branch","--show-current")!="main" or git(root,"status","--porcelain"):raise ValueError("Both main checkouts must be clean")
    if git(source,"rev-parse","HEAD")!=args.source_commit or git(target,"rev-parse","HEAD")!=BASE:raise ValueError("Reviewed HEAD changed")
    subprocess.run(["git","-C",str(source),"merge-base","--is-ancestor",BASE,args.source_commit],check=True)
    old=set(git(target,"ls-files").splitlines());changed=set(git(source,"diff","--name-only",BASE,args.source_commit).splitlines())
    if (changed&old)-ALLOWED:raise ValueError("Historical tracked evidence modification refused")
    preserved={name:sha(safe(target,name)) for name in old-ALLOWED}
    test=json.loads((source/"reports/stage4/source_tests.json").read_text());freeze=json.loads((source/"reports/stage4/source_freeze.json").read_text())
    if test["status"]!="passed" or test["source_sha256"]!=freeze["source_sha256"] or any(test["counts"][k] for k in ("failures","errors","skipped")):raise ValueError("Complete regression required")
    for key,name in (("pytest_log_sha256","pytest.log"),("junit_sha256","tests.xml")):
        if sha(source/"reports/stage4"/name)!=test[key]:raise ValueError("Source test evidence changed")
    for name,digest in freeze["source_files"].items():
        if sha(safe(source,name))!=digest:raise ValueError("Frozen source changed")
    for name in changed-old:
        path=safe(target,name)
        if path.exists() and sha(path)!=sha(source/name):raise ValueError("New file path conflict")
    registry=json.loads((source/"reports/stage4/results_manifest.json").read_text())
    if len(registry["experiments"])!=2 or any(r["status"]!="completed" or r["source_sha256"]!=freeze["source_sha256"] for r in registry["experiments"]):raise ValueError("Two passing frozen S0 runs required")
    gate=json.loads((source/"reports/stage4/gate_decision.json").read_text())
    if gate["S0_status"]!="passed" or gate["S1_executed"]:raise ValueError("S0-only delivery gate required")
    env={**os.environ,"PYTHONPATH":str(source/"src"),"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","MPLBACKEND":"Agg","MPLCONFIGDIR":str(source/".mpl")}
    subprocess.run([sys.executable,"results/restore_results.py","--manifest","results/stage4/archive_manifest.json","--verify-only"],cwd=source,env=env,check=True)
    archive=json.loads((source/"results/stage4/archive_manifest.json").read_text())
    with gzip.open(source/archive["file_index"]["path"],"rt") as stream:
        entries=[json.loads(line) for line in stream]
    for row in entries:
        path=safe(target,row["path"])
        if path.exists() and (not path.is_file() or sha(path)!=row["sha256"]):raise ValueError("Target raw result conflicts with reviewed archive")
    plan={"status":"preflight_passed","source_commit":args.source_commit,"target_base":BASE,"source_sha256":freeze["source_sha256"],"preserved_files":len(preserved),"apply":args.apply}
    print(json.dumps(plan),flush=True)
    if not args.apply:return
    subprocess.run(["git","-C",str(target),"fetch","--no-tags",str(source),"main"],check=True)
    if git(target,"rev-parse","FETCH_HEAD")!=args.source_commit:raise ValueError("Fetched source differs")
    subprocess.run(["git","-C",str(target),"merge","--ff-only","--quiet","FETCH_HEAD"],check=True)
    env.update(PYTHONPATH=str(target/"src"),MPLCONFIGDIR=str(target/".mpl"));report=target/"reports/stage4"
    def checked(command,name):
        with (report/name).open("w") as stream:r=subprocess.run(command,cwd=target,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=600)
        if r.returncode:raise RuntimeError(f"Target check failed: {name}")
    checked([sys.executable,"results/restore_results.py","--manifest","results/stage4/archive_manifest.json"],"installation_restore.log")
    checked([sys.executable,"-m","pytest","-q","--junitxml",str(report/"installation_tests.xml")],"installation_pytest.log")
    counts={k:sum(int(s.get(k,0)) for s in ET.parse(report/"installation_tests.xml").iter("testsuite")) for k in ("tests","failures","errors","skipped")}
    if counts!=test["counts"]:raise ValueError("Target regression differs")
    checked([sys.executable,"-m","ihr","stage4","--help"],"installation_cli.log")
    checked([sys.executable,"-c","from pathlib import Path;import json;from ihr.stage4_experiments import stage4_version,verify_run;r=Path.cwd();m=json.loads((r/'reports/stage4/results_manifest.json').read_text());[verify_run(r/x['run_id']) for x in m['experiments']];print(stage4_version(r)['source_sha256'])"],"installation_raw_verify.log")
    if (report/"installation_raw_verify.log").read_text().strip().splitlines()[-1]!=freeze["source_sha256"]:raise ValueError("Installed source differs")
    for name,digest in preserved.items():
        if sha(target/name)!=digest:raise ValueError(f"Historical evidence changed: {name}")
    out={**plan,"status":"passed","target_tests":counts,"old_tracked_files_unchanged":len(preserved),"target_head":git(target,"rev-parse","HEAD"),
        "logs":{p.name:sha(p) for p in report.glob("installation_*") if p.is_file() and p.name!="installation_manifest.json"}}
    (report/"installation_manifest.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out),flush=True)


if __name__=="__main__":main()
