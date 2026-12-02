"""Complete regression before immutable S1 mathematical/independent studies."""
from pathlib import Path
import os,subprocess,sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from ihr.io import write_json,sha256_file
from ihr.stage4_s1_experiments import s1_version
from ihr.provenance import environment


def main():
    r=ROOT/"reports/stage4/s1";r.mkdir(parents=True,exist_ok=True);v=s1_version(ROOT)
    tracked=set(subprocess.check_output(["git","ls-files"],cwd=ROOT,text=True).splitlines())
    changed=set(subprocess.check_output(["git","diff","HEAD","--name-only"],cwd=ROOT,text=True).splitlines())
    if set(v["source_files"])-tracked or changed&set(v["source_files"]):raise ValueError("Commit all source/config/tests/contracts first")
    env={**os.environ,"PYTHONPATH":str(ROOT/"src"),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","MPLBACKEND":"Agg","MPLCONFIGDIR":str(ROOT/".mpl")}
    with (r/"pytest.log").open("w") as f:
        out=subprocess.run([sys.executable,"-m","pytest","-q","--junitxml",str(r/"tests.xml")],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    counts={k:sum(int(x.get(k,0)) for x in ET.parse(r/"tests.xml").iter("testsuite")) for k in ("tests","failures","errors","skipped")}
    passed=out.returncode==0 and not any(counts[k] for k in ("failures","errors","skipped")) and s1_version(ROOT)["source_sha256"]==v["source_sha256"]
    test={"status":"passed" if passed else "failed","source_sha256":v["source_sha256"],"tested_code_commit":v["code_commit"],"counts":counts,
        "pytest_log_sha256":sha256_file(r/"pytest.log"),"junit_sha256":sha256_file(r/"tests.xml"),"environment":environment()}
    write_json(r/"source_tests.json",test)
    if passed:write_json(r/"source_freeze.json",{**v,"scope":"S1-only","source_tests_sha256":sha256_file(r/"source_tests.json"),"baseline_commit":"153f57c4f598a8fd2764d5a821a38b858adc1ec8"})
    print(test,flush=True);return 0 if passed else 1


if __name__=="__main__":raise SystemExit(main())
