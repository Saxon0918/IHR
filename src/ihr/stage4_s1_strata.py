"""Independent fixed-N3 strata, exact binomial mixing, and boundary derivatives.

Fixed-k distributions may be reused over b. A pooled upper-tail stratum is
b-specific. No true N3 is accepted by a graph-only estimator here: all APIs
are explicit SIM-CAL/Oracle diagnostics.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom

from .stage4_bounded_moments import _integer


def _parameters(n, b):
    n = _integer(n, "n", 3)
    if isinstance(b, (bool, np.bool_)):
        raise ValueError("b must be a finite real intensity")
    b = float(b)
    if not math.isfinite(b) or not 0 <= b <= math.comb(n-1, 2):
        raise ValueError("b must lie in [0,K_n]")
    return n, b, math.comb(n, 3), b/math.comb(n-1, 2)


def common_kmax(n, b_values, tail_tolerance=1e-6):
    values = list(b_values)
    if not values:
        raise ValueError("b_values must not be empty")
    parameters = [_parameters(n, b) for b in values]
    tolerance = float(tail_tolerance)
    if not math.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("tail_tolerance must be in (0,1)")
    M, p = parameters[0][2], max(item[3] for item in parameters)
    lo, hi = 0, M
    while lo < hi:
        middle = (lo+hi)//2
        if float(binom.logsf(middle, M, p)) <= math.log(tolerance):
            hi = middle
        else:
            lo = middle+1
    return {"k_max": lo, "tail_tolerance": tolerance,
            "b_values": [item[1] for item in parameters],
            "tail_probabilities": [float(binom.sf(lo, M, item[3])) for item in parameters],
            "tail_log_probabilities": [float(binom.logsf(lo, M, item[3])) for item in parameters]}


def binomial_stratum_weights(n, b, k_max):
    n, b, M, p = _parameters(n, b)
    k_max = _integer(k_max, "k_max", 0, M)
    counts = np.arange(k_max+1)
    fixed = binom.pmf(counts, M, p)
    logtail = float(binom.logsf(k_max, M, p))
    tail = float(binom.sf(k_max, M, p))
    zero = p == 0 or k_max == M
    if p == 1:
        zero = k_max >= M
    return {"counts": counts, "fixed_weights": fixed, "tail_weight": tail,
            "tail_log_weight": logtail, "weights_with_tail": np.r_[fixed, tail],
            "sum_error": float(fixed.sum()+tail-1), "complete_mixture": True,
            "tail_status": "zero_weight_not_applicable" if zero else "underflow_warning" if tail == 0 else "positive_b_specific_tail",
            "tail_distribution_depends_on_b": True, "renormalized_truncation": False}


def sample_tail_count(n, b, k_max, rng):
    """Sample K | K>k_max using a log-survival inversion, never 1-tiny_p."""
    _, _, M, p = _parameters(n, b)
    k_max = _integer(k_max, "k_max", 0, M)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("an explicit numpy.random.Generator is required")
    logtail = float(binom.logsf(k_max, M, p))
    if not math.isfinite(logtail):
        if p == 0 or k_max == M:
            raise ValueError("zero-weight tail has no conditional distribution")
        raise FloatingPointError("binomial logsf underflow; tail must not be silently dropped")
    # random() is in [0,1); its complement is in (0,1]. This never invents
    # an extreme subnormal quantile when the generator returns exactly zero.
    u = 1.-float(rng.random())
    log_target = logtail + math.log(u)
    lo, hi = k_max+1, M
    while lo < hi:
        middle = (lo+hi)//2
        if float(binom.logsf(middle, M, p)) <= log_target:
            hi = middle
        else:
            lo = middle+1
    return lo


def _arrays(weights, means, covariances, sample_sizes):
    w, mu, cov, sizes = (np.asarray(value, float) for value in (weights, means, covariances, sample_sizes))
    if (w.ndim != 1 or len(w) == 0 or mu.ndim != 2 or mu.shape[1] == 0 or mu.shape[0] != len(w) or
        cov.shape != (len(w), mu.shape[1], mu.shape[1]) or sizes.shape != w.shape or
        not all(np.isfinite(x).all() for x in (w, mu, cov, sizes)) or
        np.any(w < 0) or not math.isclose(float(w.sum()), 1., rel_tol=0, abs_tol=1e-12) or
        np.any(sizes < 2) or np.any(sizes != np.floor(sizes))):
        raise ValueError("complete normalized strata need finite aligned arrays, p>=0 and integer R>=2")
    if not np.allclose(cov, cov.transpose(0, 2, 1), atol=1e-12, rtol=1e-12):
        raise ValueError("stratum covariances must be symmetric")
    for matrix in cov:
        if np.linalg.eigvalsh(matrix).min() < -1e-10*max(np.linalg.norm(matrix, 2), 1e-300):
            raise ValueError("sample covariance must be PSD; material negatives are not sampling noise")
    return w, mu, cov, sizes


def stratified_covariance(weights, means, covariances, sample_sizes):
    """Plug-in and exactly unbiased independent-stratum covariance estimates.

    The correction is still PSD mathematically: within-stratum coefficients
    are p_k*[1-(1-p_k)/R_k]>=0. Singularity and roundoff are reported as-is.
    Zero-weight groups should be omitted (no fake sample size/mean required).
    """
    p, mu, cov, sizes = _arrays(weights, means, covariances, sample_sizes)
    average = p@mu
    centered = mu-average
    within = np.einsum("k,kij->ij", p, cov)
    between = np.einsum("k,ki,kj->ij", p, centered, centered)
    correction = np.einsum("k,kij->ij", p*(1-p)/sizes, cov)
    plugin, corrected = within+between, within+between-correction
    mean_cov = np.einsum("k,kij->ij", p*p/sizes, cov)
    return {"mean": average, "plugin": plugin, "corrected": corrected,
            "within": within, "between_plugin": between, "mean_noise_correction": correction,
            "mean_covariance": mean_cov, "mean_sem": np.sqrt(np.maximum(0, np.diag(mean_cov))),
            "corrected_min_eigenvalue": float(np.linalg.eigvalsh(corrected).min()),
            "independent_strata_required": True, "corrected_is_mathematically_psd": True,
            "status": "ok", "covariance_element_sem": None,
            "sem_note": "matrix-element uncertainty needs fourth moments or independent-stratum bootstrap"}


def covariance_right_derivative(n, mean0, mean1, cov0, cov1,
                                sample_size0=None, sample_size1=None):
    """Null covariance derivative and finite-independent-mean noise correction."""
    n = _integer(n, "n", 3)
    m0, m1, v0, v1 = map(lambda x: np.asarray(x, float), (mean0, mean1, cov0, cov1))
    if (m0.ndim != 1 or len(m0) == 0 or m1.shape != m0.shape or v0.shape != (len(m0), len(m0))
        or v1.shape != v0.shape or not all(np.isfinite(x).all() for x in (m0, m1, v0, v1))):
        raise ValueError("boundary means/covariances must be finite aligned vectors/matrices")
    for matrix in (v0, v1):
        if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=1e-12):
            raise ValueError("layer covariance must be symmetric")
        if np.linalg.eigvalsh(matrix).min() < -1e-10*max(np.linalg.norm(matrix, 2), 1e-300):
            raise ValueError("layer covariance must be PSD")
    delta, c = m1-m0, n/3
    plugin = c*(v1-v0+np.outer(delta, delta))
    exact = sample_size0 is None and sample_size1 is None
    if exact:
        noise = np.zeros_like(v0)
    else:
        if sample_size0 is None or sample_size1 is None:
            raise ValueError("both independent layer sample sizes are required")
        r0 = _integer(sample_size0, "sample_size0", 2)
        r1 = _integer(sample_size1, "sample_size1", 2)
        noise = v0/r0+v1/r1
    jb_cov = c*c*noise
    return {"jb": c*delta, "plugin": plugin, "corrected": plugin-c*noise,
            "mean_noise_correction": c*noise, "jb_covariance": jb_cov,
            "jb_sem": np.sqrt(np.maximum(0, np.diag(jb_cov))) if not exact else None,
            "input_moments_exact": exact, "independent_strata_required": True,
            "derivative_is_not_required_to_be_psd": True, "covariance_derivative_sem": None,
            "sem_note": "derivative-matrix SEM needs stratified samples/fourth moments"}


def bootstrap_covariance_right_derivative(n, samples0, samples1, rng, n_bootstrap=1000):
    """Per-layer resampling SEM; independent layers, never pooled iid bootstrap."""
    x0, x1 = np.asarray(samples0, float), np.asarray(samples1, float)
    if x0.ndim != 2 or x1.ndim != 2 or x0.shape[1] != x1.shape[1] or min(len(x0), len(x1)) < 2:
        raise ValueError("independent layer sample matrices need R>=2 and aligned columns")
    if not np.isfinite(x0).all() or not np.isfinite(x1).all():
        raise ValueError("samples must be finite")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("an explicit numpy.random.Generator is required")
    count = _integer(n_bootstrap, "n_bootstrap", 2)
    draws = []
    for _ in range(count):
        z0, z1 = (x[rng.integers(len(x), size=len(x))] for x in (x0, x1))
        result = covariance_right_derivative(n, z0.mean(0), z1.mean(0),
            np.atleast_2d(np.cov(z0, rowvar=False, ddof=1)), np.atleast_2d(np.cov(z1, rowvar=False, ddof=1)), len(z0), len(z1))
        draws.append(result["corrected"])
    return {"sem": np.std(draws, axis=0, ddof=1), "n_bootstrap": count,
            "resampling_unit": "whole_graph_within_each_independent_stratum",
            "conditional_on_stratum_sampling_design": True}
