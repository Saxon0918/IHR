"""Run complete regression and freeze the exact S0 source/config manifest."""
from pathlib import Path
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from ihr.stage4_experiments import stage4_version
from ihr.io import write_json,sha256_file
from ihr.provenance import environment


def main():
    report=ROOT/"reports/stage4";report.mkdir(parents=True,exist_ok=True)
    version=stage4_version(ROOT)
    tracked=set(subprocess.check_output(["git","ls-files"],cwd=ROOT,text=True).splitlines())
    changed=set(subprocess.check_output(["git","diff","HEAD","--name-only"],cwd=ROOT,text=True).splitlines())
    if set(version["source_files"])-tracked or changed&set(version["source_files"]):
        raise ValueError("Commit the complete source/config/tests/contracts before freezing regression")
    env={**os.environ,"PYTHONPATH":str(ROOT/"src"),"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","MPLBACKEND":"Agg","MPLCONFIGDIR":str(ROOT/".mpl")}
    log=report/"pytest.log";junit=report/"tests.xml"
    with log.open("w") as stream:
        result=subprocess.run([sys.executable,"-m","pytest","-q","--junitxml",str(junit)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    counts={k:sum(int(s.get(k,0)) for s in ET.parse(junit).iter("testsuite")) for k in ("tests","failures","errors","skipped")}
    unchanged=stage4_version(ROOT)["source_sha256"]==version["source_sha256"]
    passed=result.returncode==0 and unchanged and not any(counts[k] for k in ("failures","errors","skipped"))
    evidence={"status":"passed" if passed else "failed","source_sha256":version["source_sha256"],"tested_code_commit":version["code_commit"],
        "counts":counts,"source_unchanged_during_tests":unchanged,"pytest_log_sha256":sha256_file(log),"junit_sha256":sha256_file(junit),"environment":environment()}
    write_json(report/"source_tests.json",evidence)
    if passed:
        write_json(report/"source_freeze.json",{**version,"status":"frozen_after_complete_regression","scope":"S0-only",
            "source_tests_sha256":sha256_file(report/"source_tests.json"),"baseline_commit":"b660f8b49f977c41803c9dbd652ab5fda9b0b490"})
    print(evidence,flush=True)
    return 0 if passed else 1


if __name__=="__main__":raise SystemExit(main())
