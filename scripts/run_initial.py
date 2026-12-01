"""Run only the protocol's initial gates, never the full research grid."""
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/matplotlib"))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
from ihr.experiments import run_e0, run_experiment, assess_oracle_gate

run_e0(root)
e1 = run_experiment(root / "configs/e1_smoke.yaml", root)
oracle = run_experiment(root / "configs/e3_oracle_smoke.yaml", root)
gate = assess_oracle_gate(oracle, root)
print("E1:", e1)
print("Oracle:", oracle)
print("Oracle gate:", gate["status"])
if gate["status"] == "passed_smoke":
    print("Estimated:", run_experiment(root / "configs/e3_estimated_smoke.yaml", root))
else:
    print("Unknown-background research run withheld pending Oracle/identifiability diagnosis.")
