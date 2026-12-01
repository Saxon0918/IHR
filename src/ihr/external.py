"""Auditable external baseline adapters; optional dependencies stay optional."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .io import dumps, write_json

KLMDL_COMMIT = "aac49822bfbec010b793133d271633065606625e"


class ExternalUnavailable(RuntimeError):
    pass


def availability(root: Path):
    return {
        "young_2021": {"status": "available" if importlib.util.find_spec("graph_tool") else "unavailable",
                       "reason": "Requires compiled graph-tool with inference.CliqueState; not a pip-only dependency.",
                       "source": "https://graph-tool.skewed.de/static/doc/autosummary/graph_tool.inference.CliqueState.html",
                       "implementation_kind": "author_implementation"},
        "klmdl_2026": {"status": "source_present" if (root / "external/klmdl/klmdl.py").exists() else "unavailable",
                       "source": "https://github.com/zangyingbang/KLMDL-Hypergraph-Inference",
                       "commit": KLMDL_COMMIT, "implementation_kind": "author_implementation",
                       "license": "No license declared in retrieved repository metadata; local research cache only."}}


def klmdl(graph, root: Path, seed=0, max_order=3, time_limit=120, max_iterations=1000):
    source = root / "external/klmdl"
    if not (source / "klmdl.py").exists():
        raise ExternalUnavailable("KL-MDL author source missing; run scripts/fetch_external.py")
    code = """
import json,sys,time
from klmdl import Runner
p=json.load(open(sys.argv[1]))
started=time.perf_counter()
r=Runner(N=p['n'],edges=p['edges'],truth_bits=None,random_seed=p['seed'])
iterations=r.run(max_iterations=p['iterations'],verbose=False)
try:
    import resource
    usage=resource.getrusage(resource.RUSAGE_SELF)
    peak=int(usage.ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    cpu=float(usage.ru_utime+usage.ru_stime)
except ImportError:
    peak=None; cpu=None
json.dump({'edges':r.get_hyperedges(min_size=2),'iterations':iterations,
           'objective':r.L_total(),'author_wall_seconds':time.perf_counter()-started,
           'child_cpu_seconds':cpu,'child_peak_rss_bytes':peak},open(sys.argv[2],'w'))
"""
    with tempfile.TemporaryDirectory(prefix="ihr-klmdl-") as tmp:
        inp, out = Path(tmp) / "input.json", Path(tmp) / "output.json"
        write_json(inp, {"n": graph.n, "edges": sorted(graph.edges), "seed": int(seed), "iterations": max_iterations})
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(source), str(root / "external/klmdl_deps")])
        env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        try:
            proc = subprocess.run([sys.executable, "-c", code, str(inp), str(out)], cwd=source,
                                  env=env, capture_output=True, text=True, timeout=time_limit)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"KL-MDL exceeded {time_limit}s") from exc
        if proc.returncode:
            raise ExternalUnavailable(f"KL-MDL author code failed: {proc.stderr[-3000:]}")
        raw = json.loads(out.read_text())
    original = {tuple(sorted(e)) for e in raw["edges"]}
    kept = {e for e in original if len(e) <= max_order}
    return kept, {"implementation_kind": "adapted_output_cap", "source_commit": KLMDL_COMMIT,
                  "constructor": "Runner defaults; truth_bits=None", "max_iterations": max_iterations,
                  "original_hyperedge_count": len(original), "dropped_above_L": len(original - kept),
                  "adaptation": "Drop output edges above public L; do not split; binary edges are author fallback owners.",
                  "author_run": raw, "stderr": proc.stderr[-2000:]}


def young(graph, seed=0, max_order=3, burn_in=500, samples=1000):
    try:
        import graph_tool.all as gt
    except ImportError as exc:
        raise ExternalUnavailable("graph-tool unavailable; verified API is graph_tool.inference.CliqueState") from exc
    gt.seed_rng(int(seed))
    g = gt.Graph(directed=False)
    g.add_vertex(graph.n)
    g.add_edge_list(sorted(graph.edges))
    state = gt.CliqueState(g)
    state.mcmc_sweep(niter=burn_in)
    best, best_entropy, duplicates = None, float("inf"), 0
    for _ in range(samples):
        state.mcmc_sweep(niter=1)
        entropy = float(state.entropy())
        if entropy < best_entropy:
            best_entropy = entropy
            best, duplicates = set(), 0
            for v in state.f.vertices():
                if not state.is_fac[v] and state.x[v] > 0:
                    edge = tuple(sorted(map(int, state.c[v])))
                    duplicates += max(0, int(state.x[v]) - 1)
                    best.add(edge)
    best = best or set()
    kept = {e for e in best if 2 <= len(e) <= max_order}
    return kept, {"implementation_kind": "adapted_output_cap", "graph_tool_version": gt.__version__,
                  "inference_kind": "best_posterior_sample_not_certified_map", "entropy": best_entropy,
                  "multiplicity_removed": duplicates, "dropped_above_L": len(best - kept),
                  "burn_in": burn_in, "samples": samples}
