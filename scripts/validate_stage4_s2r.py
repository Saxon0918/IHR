"""Run full regression and old 321-check mathematics with source receipts."""
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from threadpoolctl import threadpool_limits
from ihr.stage4_s2r_experiments import s2r_version
from ihr.stage4_s2_validation import run_validation
from ihr.io import write_json,sha256_file

if __name__=="__main__":
    root=Path(__file__).resolve().parents[1];report=root/"reports/stage4/s2r"
    version=s2r_version(root)
    write_json(report/"r1_regression_source_snapshot.json",version)
    with (report/"r1_full_pytest.log").open("w") as stream:
        result=subprocess.run([sys.executable,"-m","pytest","-q",f"--junitxml={report/'r1_full_tests.xml'}"],
                              cwd=root,stdout=stream,stderr=subprocess.STDOUT)
    if s2r_version(root)["source_sha256"]!=version["source_sha256"]:
        raise RuntimeError("Source changed during complete regression; evidence preserved")
    tree=ET.parse(report/"r1_full_tests.xml")
    suites=list(tree.getroot().iter("testsuite"))
    counts={key:sum(int(s.get(key,0)) for s in suites) for key in ("tests","failures","errors","skipped")}
    evidence={"status":"passed" if result.returncode==0 and not any(counts[k] for k in ("failures","errors","skipped")) else "failed_or_incomplete",
        "source_sha256":version["source_sha256"],"counts":counts,"returncode":result.returncode,
        "pytest_log_sha256":sha256_file(report/"r1_full_pytest.log"),"junit_sha256":sha256_file(report/"r1_full_tests.xml")}
    write_json(report/"r1_source_tests.json",evidence)
    with threadpool_limits(limits=1):
        mathematics=run_validation()
    if s2r_version(root)["source_sha256"]!=version["source_sha256"]:
        raise RuntimeError("Source changed during mathematical harness; evidence preserved")
    mathematics["S2r_source_sha256"]=version["source_sha256"]
    write_json(report/"r1_legacy_mathematical_checks.json",mathematics)
    print(evidence,mathematics["status"],flush=True)
    if evidence["status"]!="passed" or mathematics["status"]!="passed":raise SystemExit(1)
