"""Full passing regression and source freeze before any S2 research execution."""
from pathlib import Path
from datetime import datetime, timezone
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from ihr.io import write_json, sha256_file, content_hash
from ihr.provenance import environment
from ihr.stage4_s2_experiments import s2_version, BASELINE


def main():
    report = ROOT/"reports/stage4/s2"; report.mkdir(parents=True, exist_ok=True)
    version = s2_version(ROOT)
    tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())
    changed = set(subprocess.check_output(["git", "diff", "HEAD", "--name-only"], cwd=ROOT, text=True).splitlines())
    if set(version["source_files"])-tracked or changed & set(version["source_files"]):
        raise ValueError("Commit all source/config/tests/contracts before frozen full regression")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempt = report/"regression_attempts"/version["source_sha256"][:12]/stamp
    attempt.mkdir(parents=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT/"src"), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(ROOT/".mpl")}
    with (attempt/"pytest.log").open("w") as stream:
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "--junitxml", str(attempt/"tests.xml")],
                             cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    counts = {k: sum(int(s.get(k, 0)) for s in ET.parse(attempt/"tests.xml").iter("testsuite"))
              for k in ("tests", "failures", "errors", "skipped")}
    passed = out.returncode == 0 and not any(counts[k] for k in ("failures", "errors", "skipped")) and s2_version(ROOT)["source_sha256"] == version["source_sha256"]
    tests = {"status": "passed" if passed else "failed", "source_sha256": version["source_sha256"],
        "tested_code_commit": version["code_commit"], "counts": counts, "pytest_log_sha256": sha256_file(attempt/"pytest.log"),
        "junit_sha256": sha256_file(attempt/"tests.xml"), "environment": environment(),
        "immutable_attempt": str(attempt.relative_to(ROOT))}
    write_json(attempt/"source_tests.json", tests); write_json(attempt/"source_version.json", version)
    for name in ("pytest.log", "tests.xml", "source_tests.json"): shutil.copyfile(attempt/name, report/name)
    if passed:
        write_json(report/"source_freeze.json", {**version, "baseline_commit": BASELINE, "scope": "S2-only",
            "source_tests_sha256": sha256_file(report/"source_tests.json"),
            "allowed_config_hashes": {name: content_hash(yaml.safe_load((ROOT/name).read_text()))
                for name in version["source_files"] if name.startswith("configs/stage4/s2") and name.endswith(".yaml")}})
    print(tests, flush=True)
    return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
