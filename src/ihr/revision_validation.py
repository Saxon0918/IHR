"""Independent, budgeted full-H references and explicit R0 coverage reports.

The reference distribution multiplies independent Bernoulli latent masses;
it does not call IHR inference, the triad likelihood, or their score functions.
Those implementations are checked *against* that distribution.  Mathematical
unit checks are not performance experiments or a confirmation dataset.
"""
from __future__ import annotations

from itertools import combinations, product
import importlib
import inspect
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.special import expit

from .data import Graph
from .inference import posterior, full_log_score
from .io import content_hash, write_json


def _probabilities(spec, edges):
    values = [spec.get(e, spec.get(len(e))) if isinstance(spec, dict) else spec for e in edges]
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("A probability is missing or invalid") from exc
    if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError("Probabilities must be finite and lie in [0,1]")
    return array


def enumerate_latent_distribution(n, rho, pi, max_states=2**20):
    """Enumerate every simple mixed dyad/triad H independently, for n<=5.

    State bit order is all lexicographic dyads followed by lexicographic
    triads; the first edge is the least significant bit.  Includes masses
    exactly zero at legal parameter boundaries.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 0 <= n <= 5:
        raise ValueError("Full-H reference requires an integer n in [0,5]")
    pairs, triads = tuple(combinations(range(n), 2)), tuple(combinations(range(n), 3))
    dimension = len(pairs) + len(triads)
    count = 2 ** dimension
    if count > max_states:
        raise MemoryError(f"Full-H states {count} exceed declared budget {max_states}")
    r, p = _probabilities(rho, pairs), _probabilities(pi, triads)
    bits = ((np.arange(count, dtype=np.uint32)[:, None] >> np.arange(dimension, dtype=np.uint32)) & 1).astype(np.int8)
    d, z = bits[:, :len(pairs)], bits[:, len(pairs):]
    incidence = np.asarray([[set(a).issubset(e) for e in triads] for a in pairs], dtype=np.int8).reshape(len(pairs), len(triads))
    w = d + z @ incidence.T
    g = w > 0
    mass = np.prod(np.where(d, r, 1 - r), axis=1) * np.prod(np.where(z, p, 1 - p), axis=1)
    graph_codes = g.astype(np.uint32) @ (np.uint32(1) << np.arange(len(pairs), dtype=np.uint32))
    z_codes = z.astype(np.uint32) @ (np.uint32(1) << np.arange(len(triads), dtype=np.uint32))
    states = ((np.arange(2**len(triads), dtype=np.uint32)[:, None] >> np.arange(len(triads), dtype=np.uint32)) & 1).astype(np.int8)
    return {"n": int(n), "pairs": pairs, "triads": triads, "d": d, "z": z, "g": g, "w": w,
            "mass": mass, "graph_codes": graph_codes, "z_codes": z_codes, "states": states,
            "cover": (states @ incidence.T) > 0, "incidence": incidence, "rho": r, "pi": p}


def reference_posterior(reference, graph):
    """Conditional law obtained only by summing full-H Bernoulli masses."""
    if graph.n != reference["n"]:
        raise ValueError("Reference and graph node universes differ")
    code = sum(1 << i for i, a in enumerate(reference["pairs"]) if a in graph.edges)
    mask = reference["graph_codes"] == code
    mass = reference["mass"][mask]
    evidence = float(mass.sum())
    if evidence == 0:
        raise ValueError("Conditioning observation has zero probability")
    conditional = np.bincount(reference["z_codes"][mask], weights=mass,
                              minlength=len(reference["states"])) / evidence
    return {"evidence": evidence, "state_probabilities": conditional,
            "higher_probabilities": conditional @ reference["states"],
            "dyad_probabilities": mass @ reference["d"][mask] / evidence,
            "coverage_probabilities": conditional @ reference["cover"]}


def brute_expected_f1(states, probabilities, empty_empty=1.):
    """Exhaust all prediction sets, with deterministic smaller-index tie order."""
    states = np.asarray(states, dtype=float); weights = np.asarray(probabilities, dtype=float)
    if states.ndim != 2 or weights.shape != (len(states),) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Valid joint states and normalized finite probabilities required")
    m = states.shape[1]
    if m > 16:
        raise MemoryError("F1 prediction-set reference is limited to 16 candidates")
    totals = states.sum(axis=1); best = -1.; chosen = ()
    for k in range(m + 1):
        for selected in combinations(range(m), k):
            value = float(weights[totals == 0].sum() * empty_empty) if k == 0 else float(weights @ (2 * states[:, selected].sum(axis=1) / (k + totals)))
            if value > best + 1e-14:
                best, chosen = value, selected
    return {"expected_f1": best, "selected_indices": chosen}


def _new_check(description):
    return {"status": "not_run", "description": description, "comparisons": 0,
            "maximum_absolute_error": None, "maximum_positive_violation": None, "notes": []}


def _error(check, value, *, violation=False):
    values = np.asarray(value, dtype=float)
    if not np.isfinite(values).all():
        raise FloatingPointError("A validation comparison was NaN or infinite")
    key = "maximum_positive_violation" if violation else "maximum_absolute_error"
    error = max(0., float(values.max(initial=0))) if violation else float(np.abs(values).max(initial=0))
    check[key] = max(check[key] or 0., error)
    check["comparisons"] += max(1, values.size)
    check["status"] = "pass"


def _optional_module(name):
    try:
        return importlib.import_module("ihr." + name)
    except ModuleNotFoundError as exc:
        if exc.name != "ihr." + name:
            raise
        return None


def _full_case(reference, checks, config, modules):
    n, pairs, triads = reference["n"], reference["pairs"], reference["triads"]
    rho = dict(zip(pairs, reference["rho"])); pi = dict(zip(triads, reference["pi"]))
    _error(checks["R0-01"], reference["mass"].sum() - 1)
    for j, e in enumerate(triads):
        ids = [i for i, a in enumerate(pairs) if set(a).issubset(e)]
        r = np.array([1 - (1 - rho[pairs[a]]) * np.prod([1 - pi[t] for t in triads if t != e and set(pairs[a]).issubset(t)]) for a in ids])
        expected = []
        for x in product((0, 1), repeat=3):
            value = pi[e] * int(all(x)) + (1 - pi[e]) * np.prod(np.where(x, r, 1 - r))
            observed = reference["mass"][np.all(reference["g"][:, ids] == x, axis=1)].sum()
            _error(checks["R0-01"], value - observed); expected.append(observed)
        if modules["composite"]:
            actual = modules["composite"].triad_pattern_probabilities(n, e, rho, pi)
            _error(checks["R0-01"], actual - expected)
    q = np.array([reference["mass"][~reference["g"][:, i]].sum() for i in range(len(pairs))])
    for a, b in combinations(range(len(pairs)), 2):
        union = set(pairs[a]) | set(pairs[b])
        analytical = q[a] * q[b]
        if len(union) == 3:
            shared = pi[tuple(sorted(union))]
            if shared == 1:
                continue
            analytical /= 1 - shared
        observed = reference["mass"][(~reference["g"][:, a]) & (~reference["g"][:, b])].sum()
        _error(checks["R0-02"], analytical - observed)
    all_codes = np.unique(reference["graph_codes"][reference["mass"] > 0])
    cap = int(config.get("max_observed_graphs", 64 if n <= 4 else 4))
    if len(all_codes) > cap:
        selected = np.unique(np.linspace(0, len(all_codes) - 1, cap).astype(int))
        all_codes = all_codes[selected]
        checks["R0-06"]["notes"].append(f"n={n}: deterministic {len(all_codes)}-observation subset under budget")
    shared_pi = bool(np.all(reference["pi"] == reference["pi"][0])) if len(triads) else False
    interior = bool(np.all((reference["rho"] > 0) & (reference["rho"] < 1)) and np.all((reference["pi"] > 0) & (reference["pi"] < 1)))
    perturbed = None
    if interior:
        r2 = expit(np.log(reference["rho"] / (1 - reference["rho"])) + .35 * np.arange(1, len(pairs) + 1) / len(pairs))
        p2 = expit(np.log(reference["pi"] / (1 - reference["pi"])) - .2)
        perturbed = enumerate_latent_distribution(n, dict(zip(pairs, r2)), dict(zip(triads, p2)), config.get("max_latent_states", 2**20))
    for code in all_codes:
        graph = Graph(n, [a for j, a in enumerate(pairs) if int(code) & (1 << j)])
        direct = reference_posterior(reference, graph)
        native = posterior(graph, rho, pi, 3, {"exact_limit": 20, "time_limit": 20}, np.random.default_rng(0))
        _error(checks["R0-06"], math.exp(native.log_evidence) - direct["evidence"])
        _error(checks["R0-06"], [native.dyad_prob[a] - direct["dyad_probabilities"][j] for j, a in enumerate(pairs)])
        _error(checks["R0-06"], [native.higher_prob.get(e, 0) - direct["higher_probabilities"][j] for j, e in enumerate(triads)])
        positive_states = np.flatnonzero(direct["state_probabilities"] > 0)
        for index in positive_states:
            selected = {e for j, e in enumerate(triads) if reference["states"][index, j]}
            mass = math.exp(full_log_score(graph, selected, rho, pi, 3))
            _error(checks["R0-06"], mass - direct["state_probabilities"][index] * direct["evidence"])
        if shared_pi and modules["composite"]:
            comp = modules["composite"]; p = float(reference["pi"][0])
            slow, fast = comp.triad_composite_loglik_direct(graph, rho, p), comp.triad_composite_loglik_fast(graph, rho, p)
            _error(checks["R0-03"], fast - slow)
            if interior and int(code) in all_codes[:int(config.get("gradient_graphs_per_case", 2))]:
                logits = np.log(reference["rho"] / (1 - reference["rho"])); kappa = math.comb(n - 1, 2) * p
                value, gr, gp = comp.triad_composite_value_gradient(graph, logits, kappa)
                x = np.r_[logits, kappa]; dif = []; h = float(config.get("gradient_step", 1e-5))
                for j in range(len(x)):
                    step = np.zeros(len(x)); step[j] = h
                    vp = comp.triad_composite_value_gradient(graph, (x + step)[:-1], (x + step)[-1])[0]
                    vm = comp.triad_composite_value_gradient(graph, (x - step)[:-1], (x - step)[-1])[0]
                    dif.append((vp - vm) / (2 * h))
                _error(checks["R0-04"], np.r_[gr, gp] - dif)
                _error(checks["R0-03"], value - slow)
        if interior:
            bound = reference["pi"] / (reference["pi"] + (1 - reference["pi"]) * np.array([np.prod([rho[a] for a in combinations(e, 2)]) for e in triads]))
            _error(checks["R0-10"], direct["higher_probabilities"] - bound, violation=True)
            other = reference_posterior(perturbed, graph)
            feasible = np.all(~reference["cover"] | np.array([a in graph.edges for a in pairs]), axis=1)
            delta = -(reference["cover"] @ np.log(perturbed["rho"] / reference["rho"])) + reference["states"] @ (np.log(perturbed["pi"] / (1 - perturbed["pi"])) - np.log(reference["pi"] / (1 - reference["pi"])))
            p1, p2 = direct["state_probabilities"], other["state_probabilities"]
            from scipy.special import logsumexp
            reweighted = np.zeros_like(p1)
            weights = np.log(p1[feasible]) + delta[feasible]
            reweighted[feasible] = np.exp(weights - logsumexp(weights))
            _error(checks["R0-08"], reweighted - p2)
            tv = float(np.abs(p2 - p1).sum() / 2)
            _error(checks["R0-09"], tv - math.tanh(np.ptp(delta[feasible]) / 4), violation=True)
            # Conditional flip odds and sigmoid bound, with identical other Z.
            for s in np.flatnonzero(feasible):
                for j, e in enumerate(triads):
                    t = int(s) ^ (1 << j)
                    if reference["states"][s, j] or not feasible[t]: continue
                    old = math.log(p1[t] / p1[s]); new = math.log(p2[t] / p2[s])
                    _error(checks["R0-08"], (new - old) - (delta[t] - delta[s]))
                    _error(checks["R0-08"], abs(expit(new) - expit(old)) - abs(delta[t] - delta[s]) / 4, violation=True)
            sensitivity = modules["sensitivity"]
            if sensitivity:
                result = sensitivity.posterior_sensitivity_bound(triads_for_graph(graph), rho, dict(zip(pairs, perturbed["rho"])), pi, dict(zip(triads, perturbed["pi"])))
                _error(checks["R0-09"], tv - result["tv_bound"], violation=True)
        if modules["decision"] and len(triads) <= int(config.get("f1_reference_max_candidates", 10)):
            result = modules["decision"].expected_f1_decision(triads, joint_states=reference["states"], probabilities=direct["state_probabilities"])
            brute = brute_expected_f1(reference["states"], direct["state_probabilities"])
            _error(checks["R0-11"], result.expected_f1 - brute["expected_f1"])


def triads_for_graph(graph):
    return tuple(e for e in combinations(range(graph.n), 3) if all(a in graph.edges for a in combinations(e, 2)))


def run_revision_validation(root, config=None):
    """Execute only the declared mathematical checks and write an R0 audit.

    Full R0-07 study coverage and historical regressions are never inferred
    from these small checks. Set ``run_historical_tests`` explicitly to run
    the latter, or attach their separately recorded evidence downstream.
    """
    config = dict(config or {}); root = Path(root); started = time.perf_counter()
    descriptions = ["full-H generation and triad distributions", "joint void and disjoint edge probabilities",
        "direct and fast triad objectives", "triad gradient finite differences", "population moment inversions",
        "native evidence/full score/higher and dyad posteriors", "matched exact EM and MCEM trajectories",
        "conditional odds, sigmoid and full posterior reweighting", "TV and candidate-component stability bounds",
        "fixed-parameter posterior attainable upper bound", "expected-F1 versus all prediction sets",
        "legal boundaries and invalid input rejection", "graph-only estimator truth replacement isolation", "historical test regressions"]
    checks = {f"R0-{i:02d}": _new_check(d) for i, d in enumerate(descriptions, 1)}
    modules = {"composite": _optional_module("composite_likelihood"), "moments": _optional_module("moment_estimation"),
               "sensitivity": _optional_module("parameter_sensitivity"), "decision": _optional_module("posterior_decision")}
    n_values = config.get("n_values", [3, 4]); coverage = []
    for n in n_values:
        pairs, triads = tuple(combinations(range(n), 2)), tuple(combinations(range(n), 3))
        cases = [(np.repeat(.15, len(pairs)), np.repeat(.2, len(triads))),
                 (np.linspace(.05, .77, len(pairs)), np.linspace(.1, .4, len(triads))),
                 (np.linspace(.05, .77, len(pairs)), np.repeat(.07, len(triads))),
                 (np.repeat(.15, len(pairs)), np.zeros(len(triads)))]
        if n == 5:
            count = int(config.get("full_n5_cases", 1))
            if not 0 <= count <= len(cases):
                raise ValueError("full_n5_cases must be between 0 and 4")
            cases = cases[:count]
        for case, (r, p) in enumerate(cases):
            try:
                ref = enumerate_latent_distribution(n, dict(zip(pairs, r)), dict(zip(triads, p)), int(config.get("max_latent_states", 2**20)))
                _full_case(ref, checks, config, modules)
                coverage.append({"n": n, "case": case, "states": len(ref["mass"]), "status": "completed"})
            except MemoryError as exc:
                coverage.append({"n": n, "case": case, "status": "resource_skipped", "reason": str(exc)})
            except Exception as exc:
                coverage.append({"n": n, "case": case, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
    if modules["moments"]:
        try:
            for n in (3, 4, 10):
                r, p = .15, .2
                m = 1 - (1 - r) * (1 - p) ** (n - 2)
                w = m * m + (1 - m) ** 2 * p / (1 - p)
                t = p + (m - p) ** 3 / (1 - p) ** 2
                for method in ("wedge", "triangle"):
                    if method == "wedge" and n < 4: continue
                    result = modules["moments"].invert_population_moments(n, m, w=w, d=m*m, t=t, method=method)
                    _error(checks["R0-05"], [result["rho"] - r, result["pi"] - p])
                upper = 1 - (1 - m) ** (1 / (n - 2))
                grid = np.linspace(0., upper, 101)
                triangle_moments = grid + (m - grid) ** 3 / (1 - grid) ** 2
                _error(checks["R0-05"], -np.diff(triangle_moments), violation=True)
            sampled = modules["moments"].estimate_moments(Graph(4, ((0, 1), (1, 2), (2, 3))), "triangle")
            if "lower_clipped" not in sampled.diagnostics or "raw_moments" not in sampled.diagnostics:
                raise AssertionError("Sample moment boundary diagnostics are missing")
            checks["R0-05"]["sample_boundary_diagnostics"] = sampled.diagnostics
        except Exception as exc:
            checks["R0-05"].update(status="fail", error=f"{type(exc).__name__}: {exc}")
    try:
        for n, edges, r, p in [(3, (), 0., 0.), (3, tuple(combinations(range(3), 2)), 1., 0.),
                                (3, tuple(combinations(range(3), 2)), 0., 1.)]:
            graph = Graph(n, edges); ref = enumerate_latent_distribution(n, r, p)
            native = posterior(graph, r, {3: p}, 3, {"exact_limit": 20})
            direct = reference_posterior(ref, graph)
            _error(checks["R0-12"], math.exp(native.log_evidence) - direct["evidence"])
        for bad in (-.1, 1.1, np.nan, np.inf):
            try: enumerate_latent_distribution(3, bad, .2)
            except ValueError: _error(checks["R0-12"], 0.)
            else: raise AssertionError("Invalid probability accepted")
    except Exception as exc:
        checks["R0-12"].update(status="fail", error=f"{type(exc).__name__}: {exc}")
    try:
        # A full-H n6 enumeration would exceed budget; this *separate* native
        # two-component check verifies the cancellation and E3 local bound.
        first, second = (0, 1, 2), (3, 4, 5)
        graph = Graph(6, tuple(combinations(first, 2)) + tuple(combinations(second, 2)))
        r1 = {a: .1 for a in combinations(range(6), 2)}
        r2 = {a: (.23 if set(a).issubset(second) else .1) for a in r1}
        p1, p2 = {3: .05, first: .025, second: .06}, {3: .05, first: .025, second: .12}
        one = posterior(graph, r1, p1, 3, {"exact_limit": 20})
        two = posterior(graph, r2, p2, 3, {"exact_limit": 20})
        _error(checks["R0-09"], one.higher_prob[first] - two.higher_prob[first])
        if modules["sensitivity"]:
            local = modules["sensitivity"].posterior_sensitivity_bound((first, second), r1, r2, p1, p2)
            for component in local["components"]:
                for edge in component["candidates"]:
                    _error(checks["R0-09"], abs(one.higher_prob[edge] - two.higher_prob[edge]) - component["tv_bound"], violation=True)
        checks["R0-09"]["notes"].append("Additional n6 disconnected-triangle component cancellation; not full-H n6 enumeration")
    except Exception as exc:
        checks["R0-09"].update(status="fail", error=f"{type(exc).__name__}: {exc}")
    # This is an actual small matched diagnostic, not the protocol's 20/50
    # n=8/10/15 EM matrix, which must have a separate experiment manifest.
    if config.get("run_em_check", True):
        from .revision_em import exact_em_compare, fit_exact_em
        try:
            graph = Graph(4, ((0, 1), (0, 2), (1, 2), (2, 3)))
            cfg = {"model": "uniform", "component_limit": 10, "outer_iterations": 3, "run_profile": False,
                   "mcem_inference": {"chains": 2, "burn_in": 10, "samples": 20, "gibbs_backend": "python"}}
            comparison = exact_em_compare(graph, cfg, np.random.default_rng(123))
            if comparison["status"] != "completed" or not comparison["same_initialization"]: raise AssertionError("Matched comparison failed")
            changes = np.diff(comparison["exact_observed_evidence_trace"])
            _error(checks["R0-07"], -changes, violation=True)
            checks["R0-07"].update(status="partial", notes=["One n4 trajectory only; n8/10/15 development/confirmation matrix not run by this validator"], comparison=comparison)
            first = fit_exact_em(graph, {**cfg, "learn_pi": False, "fixed_pi": .05}, np.random.default_rng(9), initial={"alpha": -2., "pi": .05})
            # Evaluation labels differ, but neither API call can receive them.
            alternative_truths = [((0, 1, 2), (2, 3)), tuple(graph.edges)]
            second = fit_exact_em(graph, {**cfg, "learn_pi": False, "fixed_pi": .05}, np.random.default_rng(9), initial={"alpha": -2., "pi": .05})
            if "truth" in inspect.signature(fit_exact_em).parameters or first.pi != second.pi or first.rho != second.rho: raise AssertionError("Ordinary estimator depends on evaluation labels")
            _error(checks["R0-13"], 0.)
            checks["R0-13"]["status"] = "partial"
            checks["R0-13"]["notes"] = ["PE11 graph-only API replacement check; other method adapters require their own isolation tests"]
            checks["R0-13"]["truth_hashes"] = [content_hash(x) for x in alternative_truths]
        except Exception as exc:
            checks["R0-07"].update(status="fail", error=f"{type(exc).__name__}: {exc}")
    if config.get("run_historical_tests", False):
        paths = sorted(str(p.relative_to(root)) for p in (root / "tests").glob("test_*.py") if not p.name.startswith("test_revision"))
        if not paths:
            checks["R0-14"].update(status="not_run", notes=["No historical test files found in the provided root"])
        else:
            try:
                result = subprocess.run([sys.executable, "-m", "pytest", "-q", *paths], cwd=root, capture_output=True, text=True,
                                        timeout=float(config.get("historical_test_timeout", 180)))
                checks["R0-14"].update(status="pass" if result.returncode == 0 else "fail", exit_code=result.returncode,
                                        command=[sys.executable, "-m", "pytest", "-q", *paths], stdout=result.stdout, stderr=result.stderr)
            except subprocess.TimeoutExpired:
                checks["R0-14"].update(status="fail", error="historical_test_timeout")
    else:
        checks["R0-14"]["notes"] = ["Historical tests were not launched; separate regression evidence is required"]
    tolerance = float(config.get("atol", 1e-10)); gradient_tolerance = float(config.get("gradient_atol", 1e-6))
    for name, item in checks.items():
        allowed = gradient_tolerance if name == "R0-04" else tolerance
        item["absolute_tolerance"] = allowed
        if any(item[k] is not None and item[k] > allowed for k in ("maximum_absolute_error", "maximum_positive_violation")):
            item["status"] = "fail"
    failures = any(x["status"] == "fail" for x in checks.values()) or any(x["status"] == "failed" for x in coverage)
    report = {"status": "failed" if failures else "partial" if any(x["status"] != "pass" for x in checks.values()) else "passed",
        "gate_a_passed": False, "gate_note": "Coverage is explicit; full EM study and complete ordinary-method isolation require separate evidence",
        "scope": "mathematical validation only; not performance or independent confirmation", "checks": checks,
        "full_h_coverage": coverage, "optional_modules": {k: v is not None for k, v in modules.items()},
        "config": config, "wall_seconds": time.perf_counter() - started}
    output = root / config.get("output_dir", "reports/revision")
    write_json(output / "r0_report.json", report)
    lines = ["# R0 数学与实现核查", "", f"状态：{report['status']}。不据此自动通过 Gate A。", "",
             "|检查|覆盖状态|比较数|最大绝对误差|最大正向违反|", "|---|---|---:|---:|---:|"]
    lines += [f"|{k}|{v['status']}|{v['comparisons']}|{v['maximum_absolute_error']}|{v['maximum_positive_violation']}|" for k, v in checks.items()]
    lines += ["", "完整轨迹、参数设定、例外及未运行项见 r0_report.json。partial/not_run 不是通过；未生成任何性能占位数值。", ""]
    (output / "r0_report.md").write_text("\n".join(lines))
    return report
