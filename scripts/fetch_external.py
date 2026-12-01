"""Fetch the pinned KL-MDL author source for local reproducibility.

No system package installation. Run the printed optional dependency command in
your chosen environment. The original source is never silently patched.
"""
from pathlib import Path
import hashlib
import json
import urllib.request

COMMIT = "aac49822bfbec010b793133d271633065606625e"
FILES = ["README.md", "requirements.txt", "run_demo.py", "klmdl.py", "utils/__init__.py",
         "utils/bitsets.py", "utils/metric.py", "utils/synthetic_blocks_Bernoulli.py"]
root = Path(__file__).resolve().parents[1]
records = []
for relative in FILES:
    url = f"https://raw.githubusercontent.com/zangyingbang/KLMDL-Hypergraph-Inference/{COMMIT}/{relative}"
    request = urllib.request.Request(url, headers={"User-Agent": "IHR-reproducibility/0.1"})
    data = urllib.request.urlopen(request, timeout=30).read()
    destination = root / "external/klmdl" / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    records.append({"path": relative, "url": url, "sha256": hashlib.sha256(data).hexdigest()})
(root / "external/source_manifest.json").write_text(json.dumps({"commit": COMMIT, "files": records,
    "license_status": "no license declared in retrieved repository metadata; local research cache"}, indent=2))
print("Pinned author source retrieved. Optional isolated dependencies:")
print("python -m pip install --no-deps --target external/klmdl_deps clustering-mi==0.1.6 scikit-learn==1.3.2")
print("graph-tool is optional and requires a separate supported compiled environment.")
