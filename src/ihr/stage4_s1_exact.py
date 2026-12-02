"""Small independent U/D/Z references for S1a mathematical validation.

References below construct graph states and marked sets literally. They do not
call production covariance, score, insertion, A/C, or observer formulas.
run_exact_validation compares those references with the implementations only
after the reference quantities have been computed.
"""
from __future__ import annotations

from itertools import combinations, product
import math
import time

import numpy as np
from scipy.special import expit

from .data import Graph, all_pairs


SCALES = np.array([7., 70., 5., 1000., 1., 1., 5., 5., 5.])


def reference_observed_statistics(graph):
    """Nine S0 statistics using explicit marked-subset averaging (n3/4 only)."""
    n = graph.n
    if n not in (3, 4):
        raise ValueError("literal independent reference supports n=3/4")
    neighbors = [set() for _ in range(n)]
    for i, j in graph.edges:
        neighbors[i].add(j); neighbors[j].add(i)
    degrees = [len(row) for row in neighbors]
    triangles = [e for e in combinations(range(n), 3) if all(a in graph.edges for a in combinations(e, 2))]
    values = [sum(degrees)/n, sum(d*(d-1) for d in degrees)/n,
              3*len(triangles)/n, sum(d*(d-1)*(d-2) for d in degrees)/n]
    for fraction in (.1, .3):
        m = int(fraction*(n-1)+.5)
        success = 0
        for i in range(n):
            for marked in combinations([j for j in range(n) if j != i], m):
                success += all(j not in neighbors[i] for j in marked)
        values.append(success/(n*math.comb(n-1, m)))
    for fraction in (.05, .1, .2):
        m = int(fraction*(n-3)+.5)
        success = 0
        for e in triangles:
            for marked in combinations([i for i in range(n) if i not in e], m):
                success += all(j not in neighbors[i] for i in e for j in marked)
        values.append(3*success/(n*math.comb(n-3, m)))
    return np.asarray(values, float)


def _tables(n):
    pairs, triples = all_pairs(n), tuple(combinations(range(n), 3))
    dbits = np.asarray(list(product((0, 1), repeat=len(pairs))), bool)
    # Rows must be indexed by ordinary-edge bit code.
    dbits = ((np.arange(1 << len(pairs))[:, None] >> np.arange(len(pairs))) & 1).astype(bool)
    zbits = ((np.arange(1 << len(triples))[:, None] >> np.arange(len(triples))) & 1).astype(bool)
    masks = np.asarray([sum(1 << pairs.index(a) for a in combinations(e, 2)) for e in triples], int)
    projection = np.zeros(len(zbits), int)
    for j, mask in enumerate(masks):
        projection |= zbits[:, j]*mask
    codes = projection[:, None] | np.arange(len(dbits))[None, :]
    graphs = tuple(Graph(n, [a for i, a in enumerate(pairs) if code & (1 << i)]) for code in range(len(dbits)))
    X = np.asarray([reference_observed_statistics(g) for g in graphs])
    return pairs, triples, dbits, zbits, masks, codes, graphs, X


def _fixed_null(dp, masks, K):
    # Right derivative from literal forced-clique probability mappings.
    derivative = np.zeros(len(dp))
    for mask in masks:
        derivative += np.bincount(np.arange(len(dp)) | mask, weights=dp, minlength=len(dp))-dp
    derivative /= K
    score = np.divide(derivative, dp, out=np.zeros_like(dp), where=dp > 0)
    supported = not bool(np.any((dp == 0) & (derivative != 0)))
    return derivative, score, float(dp@(score*score)), supported


def exact_discrete_distribution(n, alpha, effect_values, effect_probs, pi, *,
                                max_states=1_000_000, time_limit=60.):
    """Complete n3/4 joint G,N3 distribution and independent moment derivatives."""
    if n not in (3, 4):
        raise ValueError("S1a independent full reference requires n3/4")
    values, probabilities = np.asarray(effect_values, float), np.asarray(effect_probs, float)
    if (values.ndim != 1 or len(values) == 0 or probabilities.shape != values.shape or
        not np.isfinite(values).all() or not np.isfinite(probabilities).all() or
        np.any(probabilities < 0) or not math.isclose(float(probabilities.sum()), 1., rel_tol=0, abs_tol=1e-12)):
        raise ValueError("invalid finite iid effect distribution")
    if math.isnan(alpha) or not math.isfinite(pi) or not 0 <= pi <= 1:
        raise ValueError("invalid alpha/pi")
    states = len(values)**n * 2**(math.comb(n, 2)+math.comb(n, 3))
    if states > max_states:
        raise ValueError("complete U/D/Z reference exceeds state budget")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite positive")
    started = time.perf_counter()
    pairs, triples, db, zb, masks, codes, graphs, X = _tables(n)
    M, K = len(triples), math.comb(n-1, 2)
    count = zb.sum(1)
    zfactors = np.where(zb, pi, 1-pi)
    pz = zfactors.prod(1)
    dz = np.zeros(len(zb))
    # Probability polynomial derivative, without score division at endpoints.
    for j in range(M):
        dz += np.where(zb[:, j], 1., -1.) * np.delete(zfactors, j, axis=1).prod(1)/K
    joint_gn, derivative_gn, conditional_gk = (np.zeros((len(db), M+1)) for _ in range(3))
    null_graph, null_derivative = np.zeros(len(db)), np.zeros(len(db))
    null_ug_variance, null_support, null_checks = 0., True, []
    insertion = np.zeros(9)
    for assignment in product(range(len(values)), repeat=n):
        if time.perf_counter()-started > time_limit:
            raise TimeoutError("S1a complete U/D/Z reference time budget")
        u = values[list(assignment)]
        pu = float(np.prod(probabilities[list(assignment)]))
        if pu == 0:
            continue
        eta = np.array([alpha+u[i]+u[j] for i, j in pairs])
        rho, missing = expit(eta), expit(-eta)
        dp = np.where(db, rho, missing).prod(1)
        dnull, snull, vnull, support = _fixed_null(dp, masks, K)
        null_graph += pu*dp; null_derivative += pu*dnull
        null_ug_variance += pu*vnull; null_support &= support
        null_checks.append({"rho": dict(zip(pairs, map(float, rho))), "probabilities": dp,
                            "scores": snull, "variance": vnull, "full_support": bool(np.all((rho > 0)&(rho < 1)))})
        for z, k in enumerate(count):
            gp = np.bincount(codes[z], weights=pu*dp, minlength=len(db))
            joint_gn[:, k] += pz[z]*gp
            derivative_gn[:, k] += dz[z]*gp
            conditional_gk[:, k] += gp/math.comb(M, int(k))
        joint = pu*pz[:, None]*dp[None, :]
        for j, mask in enumerate(masks):
            projection = np.zeros(len(zb), int)
            for h, other in enumerate(masks):
                if h != j:
                    projection |= zb[:, h]*other
            minus = projection[:, None] | np.arange(len(db))[None, :]
            insertion += np.einsum("zd,zdx->x", joint, X[minus | mask]-X[minus])/K
    pg, dpg, pk = joint_gn.sum(1), derivative_gn.sum(1), joint_gn.sum(0)
    mean = pg@X; centered = X-mean
    covariance = np.einsum("g,gi,gj->ij", pg, centered, centered)
    raw_second = np.einsum("g,gi,gj->ij", pg, X, X)
    jb = dpg@X
    cross_xn = np.einsum("gk,gi,k->i", joint_gn, X, np.arange(M+1))
    means, covariances = [], []
    for k in range(M+1):
        mu = conditional_gk[:, k]@X
        means.append(mu)
        covariances.append(np.einsum("g,gi,gj->ij", conditional_gk[:, k], X-mu, X-mu))
    null_mean = null_graph@X
    null_jb = null_derivative@X
    null_cov = np.einsum("g,gi,gj->ij", null_graph, X-null_mean, X-null_mean)
    null_second_deriv = np.einsum("g,gi,gj->ij", null_derivative, X, X)
    null_cov_deriv = null_second_deriv-np.outer(null_jb, null_mean)-np.outer(null_mean, null_jb)
    null_marginal_score = np.divide(null_derivative, null_graph, out=np.zeros_like(null_graph), where=null_graph > 0)
    result = {"n": n, "alpha": alpha, "pi": pi, "b": pi*K,
        "joint_states": states, "graphs": graphs, "statistics": X,
        "graph_count_probabilities": joint_gn, "graph_count_derivative": derivative_gn,
        "graph_probabilities": pg, "count_probabilities": pk,
        "mass": float(pg.sum()), "mean": mean, "covariance": covariance,
        "raw_second_moment": raw_second, "cross_X_N3": cross_xn,
        "mean_N3": float(pk@np.arange(M+1)), "second_N3": float(pk@(np.arange(M+1)**2)),
        "jb_probability_derivative": jb, "jb_forced_insertion": insertion,
        "conditional_means": np.asarray(means), "conditional_covariances": np.asarray(covariances),
        "conditional_graph_probabilities": conditional_gk,
        "null_mean": null_mean, "null_covariance": null_cov, "null_jb": null_jb,
        "null_covariance_right_derivative": null_cov_deriv,
        "null_marginal_score": null_marginal_score,
        "null_graph_information": float(null_graph@(null_marginal_score**2)) if null_support else None,
        "null_UG_information": null_ug_variance if null_support else None,
        "null_absolute_continuity": null_support, "conditional_null_checks": null_checks,
        "wall_seconds": time.perf_counter()-started}
    if 0 < pi < 1:
        scores = (np.arange(M+1)/pi-(M-np.arange(M+1))/(1-pi))/K
        observed_score = np.divide(dpg, pg, out=np.zeros_like(pg), where=pg > 0)
        conditional_score = np.divide(joint_gn@scores, pg, out=np.zeros_like(pg), where=pg > 0)
        ic = float(pk@(scores*scores)); io = float(pg@(observed_score**2))
        missing_info = float(np.einsum("gk,gk->", joint_gn, (scores[None, :]-observed_score[:, None])**2))
        B = 3*np.arange(M+1)/n
        residual = centered[:, None, :]-jb[None, None, :]*(B-pi*K)[None, :, None]
        residual_cov = np.einsum("gk,gki,gkj->ij", joint_gn, residual, residual)
        covariance_x_score = np.einsum("gk,gi,k->i", joint_gn, centered, scores)
        covariance_x_b = np.einsum("gk,gi,k->i", joint_gn, centered, B-pi*K)
        vc = float(pk@((B-pi*K)**2))
        scaled = covariance/SCALES[:, None]/SCALES[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(scaled)
        keep = eigenvalues > 1e-12*max(eigenvalues.max(), 1e-300)
        projection = eigenvectors[:, keep].T@(jb/SCALES)
        moment_known = float(np.sum(projection**2/eigenvalues[keep]))
        result["interior"] = {"complete_score_by_count": scores,
            "complete_score_mean": float(pk@scores), "complete_information": ic,
            "observed_information": io, "missing_information": missing_info,
            "observed_score_by_graph": observed_score, "covariance_X_score": covariance_x_score,
            "conditional_complete_score_by_graph": conditional_score,
            "covariance_X_Bstar": covariance_x_b, "complete_variance": vc,
            "residual_covariance": residual_cov, "known_moment_information": moment_known,
            "moment_projection_rank": int(keep.sum()),
            "moment_projection_is_explicit_exact_span_reference": True}
    return result


def _micro_correction_validation(tolerance):
    """Expectation over every two-sample dataset from two two-point strata."""
    from .stage4_s1_strata import stratified_covariance, covariance_right_derivative
    points = [np.array([[-1., 2.], [2., -1.]]), np.array([[0., -2.], [3., 2.]])]
    laws = [np.array([.25, .75]), np.array([.6, .4])]
    p = np.array([.3, .7])
    means = np.array([law@x for law, x in zip(laws, points)])
    cov = np.array([np.einsum("r,ri,rj->ij", law, x-m, x-m) for law, x, m in zip(laws, points, means)])
    # Reference covariance from the four-point mixture law, not covariance formula.
    global_mean = sum(p[k]*laws[k][j]*points[k][j] for k, j in product(range(2), repeat=2))
    truth = sum(p[k]*laws[k][j]*np.outer(points[k][j]-global_mean, points[k][j]-global_mean)
                for k, j in product(range(2), repeat=2))
    right = 2*(cov[1]-cov[0]+np.outer(means[1]-means[0], means[1]-means[0]))
    expectations = {name: np.zeros((2, 2)) for name in ("plugin", "corrected", "right_plugin", "right_corrected")}
    min_psd = 0.
    for ids in product((0, 1), repeat=4):
        mass = math.prod(laws[i//2][bit] for i, bit in enumerate(ids))
        datasets = [points[0][list(ids[:2])], points[1][list(ids[2:])]]
        mu = np.array([(x[0]+x[1])/2 for x in datasets])
        sample_cov = np.array([np.outer(x[0]-x[1], x[0]-x[1])/2 for x in datasets])
        answer = stratified_covariance(p, mu, sample_cov, [2, 2])
        derivative = covariance_right_derivative(6, *mu, *sample_cov, 2, 2)
        for key in ("plugin", "corrected"):
            expectations[key] += mass*answer[key]
            expectations["right_"+key] += mass*derivative[key]
        min_psd = min(min_psd, float(np.linalg.eigvalsh(answer["corrected"]).min()))
    errors = {"unbiased_covariance": float(np.max(abs(expectations["corrected"]-truth))),
              "plugin_positive_bias": float(np.max(abs(expectations["plugin"]-truth-np.einsum("k,kij->ij", p*(1-p)/2, cov)))),
              "unbiased_right_derivative": float(np.max(abs(expectations["right_corrected"]-right))),
              "right_plugin_positive_bias": float(np.max(abs(expectations["right_plugin"]-right-cov.sum(0))))}
    return {"check": "complete_micro_stratum_sample_expectation", "datasets": 16,
            "errors": errors, "minimum_corrected_eigenvalue": min_psd,
            "passed": max(errors.values()) <= tolerance and min_psd >= -tolerance}


def run_exact_validation(config=None):
    """Bounded S1a identities; no new performance samples or fitted models."""
    from .stage4_s1_scores import (complete_b_information, complete_b_variance, complete_b_score,
        null_score_given_rho, conditional_null_score_variance, null_score_upper_log)
    from .stage4_s1_strata import stratified_covariance, covariance_right_derivative
    from .stage4_s1_simulation import observed_statistics
    settings = dict(config or {})
    tolerance = float(settings.get("formula_absolute_tolerance", settings.get("atol", 1e-10)))
    checks = []
    for n, values, weights, pi in ((3, [-.6, .9], [.7, .3], .18),
                                  (4, [-.6, .9], [.7, .3], .12),
                                  (3, [0.], [1.], .25), (4, [0.], [1.], .2)):
        ref = exact_discrete_distribution(n, -1.8, values, weights, pi,
            max_states=settings.get("exact_max_states", 1_000_000), time_limit=settings.get("time_limit", 60.))
        inner = ref["interior"]; b = ref["b"]; jb = ref["jb_probability_derivative"]
        scaled_error = lambda a: float(np.max(np.abs(a)/SCALES))
        errors = {"mass": abs(ref["mass"]-1),
            "observer": max(scaled_error(observed_statistics(g)-x) for g, x in zip(ref["graphs"], ref["statistics"])),
            "complete_information": abs(inner["complete_information"]-complete_b_information(n, b)),
            "complete_variance": abs(inner["complete_variance"]-complete_b_variance(n, b)),
            "complete_score": max(abs(complete_b_score(n, b, k)-s) for k, s in enumerate(inner["complete_score_by_count"])),
            "score_response": scaled_error(inner["covariance_X_score"]-jb),
            "Bstar_response": scaled_error(inner["covariance_X_Bstar"]-inner["complete_variance"]*jb),
            "forced_insertion": scaled_error(jb-ref["jb_forced_insertion"]),
            "missing_information": abs(inner["complete_information"]-inner["observed_information"]-inner["missing_information"]),
            "fisher_conditional_score": float(np.max(abs(inner["observed_score_by_graph"]-inner["conditional_complete_score_by_graph"]))),
            "CF_decomposition": float(np.max(np.abs(ref["covariance"]-inner["residual_covariance"]-inner["complete_variance"]*np.outer(jb, jb))/SCALES[:, None]/SCALES[None, :]))}
        strata = stratified_covariance(ref["count_probabilities"], ref["conditional_means"], ref["conditional_covariances"], [100]*len(ref["count_probabilities"]))
        errors["stratified_population"] = float(np.max(np.abs(strata["plugin"]-ref["covariance"])/SCALES[:, None]/SCALES[None, :]))
        right = covariance_right_derivative(n, ref["conditional_means"][0], ref["conditional_means"][1], ref["conditional_covariances"][0], ref["conditional_covariances"][1])
        errors["null_jb"] = scaled_error(right["jb"]-ref["null_jb"])
        errors["null_covariance_derivative"] = float(np.max(np.abs(right["plugin"]-ref["null_covariance_right_derivative"])/SCALES[:, None]/SCALES[None, :]))
        null_error = 0.
        for row in ref["conditional_null_checks"]:
            if row["full_support"]:
                null_error = max(null_error, abs(conditional_null_score_variance(n, row["rho"])-row["variance"]))
                null_error = max(null_error, max(abs(null_score_given_rho(g, row["rho"])-s) for g, s in zip(ref["graphs"], row["scores"])))
        errors["fixed_null_score_variance"] = null_error
        chain = inner["known_moment_information"] <= inner["observed_information"]+tolerance <= inner["complete_information"]+2*tolerance
        checks.append({"n": n, "effects": values, "effect_probabilities": weights, "pi": pi,
            "joint_states": ref["joint_states"], "errors": errors,
            "information_chain": {key: inner[key] for key in ("known_moment_information", "observed_information", "complete_information", "missing_information", "moment_projection_rank")},
            "null_information": {"graph": ref["null_graph_information"], "observed_U_G": ref["null_UG_information"]},
            "passed": max(errors.values()) <= tolerance and chain and ref["null_graph_information"] <= ref["null_UG_information"]+tolerance})
    # Independent Gaussian integration of the literal null probability derivative.
    from numpy.polynomial.hermite import hermgauss
    z, w = hermgauss(16); z, w = z*math.sqrt(2), w/math.sqrt(math.pi)
    n, alpha, tau = 3, -1.1, .35
    pairs, _, db, _, masks, _, _, _ = _tables(n)
    integrated = 0.
    for assignment in product(range(len(z)), repeat=n):
        u = tau*z[list(assignment)]
        eta = np.asarray([alpha+u[i]+u[j] for i, j in pairs])
        dp = np.where(db, expit(eta), expit(-eta)).prod(1)
        integrated += float(np.prod(w[list(assignment)]))*_fixed_null(dp, masks, 1)[2]
    gaussian_error = abs(integrated/math.exp(null_score_upper_log(n, alpha, tau))-1)
    checks.append({"check": "independent_gaussian_null_score_upper", "n": n, "Q": 16,
        "relative_error": gaussian_error, "passed": gaussian_error <= tolerance})
    checks.append(_micro_correction_validation(tolerance))
    return {"status": "passed" if all(row["passed"] for row in checks) else "failed",
            "checks": checks, "new_performance_graphs": 0,
            "reference": "literal_U_D_Z_and_probability_polynomial_derivatives"}
