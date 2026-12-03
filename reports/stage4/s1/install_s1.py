"""Guarded reviewed main delivery; preflight is read-only without --apply."""
from pathlib import Path
import argparse,gzip,hashlib,json,os,subprocess,sys
import xml.etree.ElementTree as ET
BASE="153f57c4f598a8fd2764d5a821a38b858adc1ec8"
ALLOWED={".gitignore","README.md","pyproject.toml","src/ihr/__init__.py","src/ihr/cli.py","src/ihr/stage4_weighted_triangles.py","tests/test_stage4_weighted_triangles.py"}


def git(root,*args):return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def safe(root,name):
    p=root/name
    if Path(name).is_absolute() or ".." in Path(name).parts or not p.resolve().is_relative_to(root):raise ValueError("Unsafe delivery path")
    for parent in [p,*p.parents]:
        if parent==root.parent:break
        if parent.is_symlink():raise ValueError("Symlink refused")
    return p


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--source",required=True,type=Path);p.add_argument("--source-commit",required=True)
    p.add_argument("--target",type=Path,default=Path("/Users/saxon.zhu/PycharmProjects/IHR"));p.add_argument("--apply",action="store_true");a=p.parse_args()
    src,dst=a.source.resolve(),a.target.resolve()
    for r in (src,dst):
        if git(r,"branch","--show-current")!="main" or git(r,"status","--porcelain"):raise ValueError("Both main checkouts must be clean")
    if src==dst or git(src,"rev-parse","HEAD")!=a.source_commit or git(dst,"rev-parse","HEAD")!=BASE:raise ValueError("Reviewed heads changed")
    subprocess.run(["git","-C",str(src),"merge-base","--is-ancestor",BASE,a.source_commit],check=True)
    old=set(git(dst,"ls-files").splitlines());changed=set(git(src,"diff","--name-only",BASE,a.source_commit).splitlines())
    if (old&changed)-ALLOWED:raise ValueError("Unexpected historical evidence modification")
    preserved={n:sha(safe(dst,n)) for n in old-ALLOWED}
    report=src/"reports/stage4/s1";f=json.loads((report/"source_freeze.json").read_text());t=json.loads((report/"source_tests.json").read_text())
    if t["status"]!="passed" or t["source_sha256"]!=f["source_sha256"] or any(t["counts"][k] for k in ("failures","errors","skipped")):raise ValueError("Full frozen regression required")
    for n,h in f["source_files"].items():
        if sha(safe(src,n))!=h:raise ValueError("Frozen source changed")
    for key,n in (("pytest_log_sha256","pytest.log"),("junit_sha256","tests.xml")):
        if sha(report/n)!=t[key]:raise ValueError("Test evidence changed")
    gate=json.loads((report/"gate_decision.json").read_text())
    if gate["gate_A"]!="passed" or gate["S2_executed"]:raise ValueError("S1-only delivery gate required")
    study=json.loads((report/"study_source_freeze.json").read_text())
    registry=json.loads((report/"results_manifest.json").read_text())
    expected={"s1a_validation","s1b_covariance","s1c_holdout","s1d_boundary","s1e_error_sources"}
    if len(registry["experiments"])!=5 or {x["experiment"] for x in registry["experiments"]}!=expected or any(x["status"]!="completed" or x["source_sha256"]!=study["source_sha256"] for x in registry["experiments"]):raise ValueError("Five closed frozen study phases required")
    if not json.loads((report/"release_compatibility.json").read_text())["numerical_modules_unchanged"]:raise ValueError("Release numerical compatibility not verified")
    analyses=list((report/"analysis").glob("*/output_manifest.json"))
    if len(analyses)!=1:raise ValueError("One reviewed final analysis required")
    analysis=analyses[0].parent;outputs=json.loads(analyses[0].read_text())["files"]
    for name,row in outputs.items():
        q=safe(analysis,name)
        if sha(q)!=row["sha256"] or q.stat().st_size!=row["bytes"]:raise ValueError("Analysis output changed")
    visual=json.loads((analysis/"visual_review.json").read_text())
    if visual["status"]!="reviewed" or visual["figures_reviewed"]!=64:raise ValueError("Final figure review required")
    schur=json.loads((report/"schur_mechanism_audit.json").read_text())
    if sha(report/"export_schur_mechanism.py")!=schur["script_sha256"]:raise ValueError("Schur analysis script changed")
    for name,h in {**schur["input_sha256"],**schur["output_sha256"]}.items():
        if sha(safe(src,name))!=h:raise ValueError("Schur evidence changed")
    for n in changed-old:
        q=safe(dst,n)
        if q.exists() and (not q.is_file() or sha(q)!=sha(src/n)):raise ValueError("New path conflicts")
    env={**os.environ,"PYTHONPATH":str(src/"src"),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","MPLBACKEND":"Agg","MPLCONFIGDIR":str(src/".mpl")}
    subprocess.run([sys.executable,"results/restore_results.py","--manifest","results/stage4/s1/archive_manifest.json","--verify-only"],cwd=src,env=env,check=True)
    ar=json.loads((src/"results/stage4/s1/archive_manifest.json").read_text())
    with gzip.open(src/ar["file_index"]["path"],"rt") as stream:entries=[json.loads(line) for line in stream]
    for row in entries:
        q=safe(dst,row["path"])
        if q.exists() and (not q.is_file() or sha(q)!=row["sha256"]):raise ValueError("Target raw result conflict")
    plan={"status":"preflight_passed","source_commit":a.source_commit,"base":BASE,"source_sha256":f["source_sha256"],"preserved_files":len(preserved),"raw_files":len(entries),"analysis_files":len(outputs),"reviewed_figures":64,"apply":a.apply};print(json.dumps(plan),flush=True)
    if not a.apply:return
    subprocess.run(["git","-C",str(dst),"fetch","--no-tags",str(src),"main"],check=True)
    if git(dst,"rev-parse","FETCH_HEAD")!=a.source_commit:raise ValueError("Fetched commit changed")
    subprocess.run(["git","-C",str(dst),"merge","--ff-only","--quiet","FETCH_HEAD"],check=True)
    report=dst/"reports/stage4/s1";env.update(PYTHONPATH=str(dst/"src"),MPLCONFIGDIR=str(dst/".mpl"))
    def checked(command,name):
        with (report/name).open("w") as f2:r=subprocess.run(command,cwd=dst,env=env,stdout=f2,stderr=subprocess.STDOUT,timeout=1800)
        if r.returncode:raise RuntimeError(f"Target check failed: {name}")
    checked([sys.executable,"results/restore_results.py","--manifest","results/stage4/s1/archive_manifest.json"],"installation_restore.log")
    checked([sys.executable,"-m","pytest","-q","--junitxml",str(report/"installation_tests.xml")],"installation_pytest.log")
    counts={k:sum(int(s.get(k,0)) for s in ET.parse(report/"installation_tests.xml").iter("testsuite")) for k in ("tests","failures","errors","skipped")}
    if counts!=t["counts"]:raise ValueError("Installed regression differs")
    checked([sys.executable,"-m","ihr","stage4-s1","--help"],"installation_cli.log")
    checked([sys.executable,"-c","from pathlib import Path;import json;from ihr.stage4_s1_experiments import s1_version;from ihr.stage4_experiments import verify_run;r=Path.cwd();reg=json.loads((r/'reports/stage4/s1/results_manifest.json').read_text());[verify_run(r/x['run_id']) for x in reg['experiments']];print(s1_version(r)['source_sha256'])"],"installation_raw_verify.log")
    if (report/"installation_raw_verify.log").read_text().strip().splitlines()[-1]!=f["source_sha256"]:raise ValueError("Installed source differs")
    for n,h in preserved.items():
        if sha(dst/n)!=h:raise ValueError(f"Historical evidence changed: {n}")
    result={**plan,"status":"passed","target_tests":counts,"historical_files_unchanged":len(preserved),"target_head":git(dst,"rev-parse","HEAD"),
        "logs":{p.name:sha(p) for p in report.glob("installation_*") if p.is_file() and p.name!="installation_manifest.json"}}
    (report/"installation_manifest.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)


if __name__=="__main__":main()
