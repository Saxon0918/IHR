"""Bounded absent-neighborhood statistics and exact finite-model expectations.

Gaussian expectations use numerical quadrature. Analytic derivatives refer to
that fixed quadrature rule and have columns alpha, tau, b. No truth is accepted
by observed-graph APIs.
"""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np
from scipy.special import logsumexp

from .data import Graph
from .pooled_moments import gaussian_quadrature


def _integer(value, name, minimum=0, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside its legal domain")
    return value


def _ms(values, maximum):
    try:
        return tuple(_integer(v, "m", 0, maximum) for v in values)
    except TypeError as exc:
        raise ValueError("ms must be a sequence of legal integers") from exc


def _parameters(n, alpha, tau, b):
    n = _integer(n, "n", 3)
    alpha, tau, b = float(alpha), float(tau), float(b)
    if math.isnan(alpha) or not math.isfinite(tau) or tau < 0:
        raise ValueError("alpha must not be NaN and tau must be finite nonnegative")
    K = math.comb(n-1, 2)
    if not math.isfinite(b) or not 0 <= b <= K:
        raise ValueError("b must lie in [0,binom(n-1,2)]")
    return n, alpha, tau, b, K


def _distribution(effects, weights):
    effects, weights = np.asarray(effects, float), np.asarray(weights, float)
    if (effects.ndim != 1 or weights.shape != effects.shape or not len(weights)
        or not np.isfinite(effects).all() or not np.isfinite(weights).all()
        or np.any(weights < 0) or not math.isclose(float(weights.sum()), 1., rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Invalid iid discrete effect distribution")
    keep = weights > 0
    return effects[keep], weights[keep]/weights[keep].sum()


def _normal_rule(alpha, tau, order):
    # Validate even if the exact uniform/endpoint reduction uses one node.
    z, w = gaussian_quadrature(order)
    if tau == 0 or not math.isfinite(alpha):
        return np.zeros(1), np.ones(1), np.zeros(1)
    effects = tau*z
    if not np.isfinite(effects).all():
        raise ValueError("Random-effect quadrature overflow")
    keep = w > 0
    return effects[keep], w[keep]/w[keep].sum(), z[keep]


def _pair_background(alpha, effects, effect_derivative=None):
    eta = alpha + effects[:, None] + effects[None, :]
    lp = -np.logaddexp(0., -eta)
    ld = -np.logaddexp(0., eta)
    p, missing = np.exp(lp), np.exp(ld)
    derivatives = None
    if effect_derivative is not None:
        da = -p*missing
        derivatives = (da, da*(effect_derivative[:, None]+effect_derivative[None, :]))
    return missing, ld, derivatives


def _q_power(pi, exponent):
    if exponent == 0 or pi == 0: return 1.
    if pi == 1: return 0.
    return math.exp(exponent*math.log1p(-pi))


def _q_power_db(pi, exponent, K):
    return 0. if exponent == 0 else -exponent*_q_power(pi, exponent-1)/K


def _combination_ratio(N, L, m):
    """Choose(N-L,m)/choose(N,m), avoiding large binomial subtraction."""
    if m == 0 or L == 0: return 1.
    if N-L < m: return 0.
    # The equivalent product over L can be much shorter than the product over m.
    length, removed = (m, L) if m <= L else (L, m)
    return math.exp(math.fsum(math.log1p(-removed/(N-r)) for r in range(length)))


def _numerical_metadata(rows):
    underflow=list(dict.fromkeys(r["m"] for r in rows if r["underflow"]))
    zero=list(dict.fromkeys(r["m"] for r in rows if r["exact_zero_support"]))
    return {"status":"underflow_warning" if underflow else "ok", "underflow_ms":underflow,
            "zero_support_ms":zero,"numerical_diagnostics":rows,
            "zero_support_is_distinguished_from_float_underflow":True}


def observed_absence_moment(graph, m):
    if not isinstance(graph, Graph): raise TypeError("Expected a Graph, not latent truth")
    if graph.n < 1: raise ValueError("An absent-neighborhood average requires n>=1")
    m = _integer(m, "m", 0, graph.n-1)
    if m == 0: return 1.
    degree = [0]*graph.n
    for i,j in graph.edges: degree[i]+=1;degree[j]+=1
    return math.fsum(_combination_ratio(graph.n-1,d,m) for d in degree)/graph.n


def observed_absence_moments(graph, ms):
    if not isinstance(graph, Graph): raise TypeError("Expected a Graph, not latent truth")
    if graph.n < 1: raise ValueError("An absent-neighborhood average requires n>=1")
    ms = _ms(ms, graph.n-1)
    degree = [0]*graph.n
    for i,j in graph.edges: degree[i]+=1;degree[j]+=1
    counts = {d:degree.count(d) for d in set(degree)}
    values = [math.fsum(count*_combination_ratio(graph.n-1,d,m) for d,count in counts.items())/graph.n for m in ms]
    return {"ms":list(ms), "values":np.asarray(values), "statistic":"A_m", "truth_used":False}


def _absence_kernel(n, alpha, effects, weights, b, ms, effect_derivative=None):
    K = math.comb(n-1,2);pi=b/K
    missing, logmissing, derivatives = _pair_background(alpha,effects,effect_derivative)
    log_hmiss = np.minimum(0., logsumexp(logmissing+np.log(weights)[None,:],axis=1))
    if alpha == -math.inf: log_hmiss[:] = 0.
    dh = np.column_stack([d@weights for d in derivatives]) if derivatives is not None else None
    values=[];jac=[];numerical=[]
    for m in ms:
        B = m*(n-2)-math.comb(m,2)
        if m == 0:
            values.append(1.);jac.append([0.,0.,0.])
            numerical.append({"m":m,"factor_underflow":False,"missing_integral_underflow":False,
                "product_underflow":False,"underflow":False,"exact_zero_support":False})
            continue
        hp = np.exp(m*log_hmiss)
        expected = float(weights@hp);factor = _q_power(pi,B)
        values.append(factor*expected)
        factor_underflow=bool(0<pi<1 and factor==0)
        integral_underflow=bool(math.isfinite(alpha) and expected==0)
        product_underflow=bool(factor>0 and expected>0 and values[-1]==0)
        numerical.append({"m":m,"factor_underflow":factor_underflow,
            "missing_integral_underflow":integral_underflow,"product_underflow":product_underflow,
            "underflow":factor_underflow or integral_underflow or product_underflow,
            "exact_zero_support":bool(alpha==math.inf or (pi==1 and B>0))})
        if dh is not None:
            previous_power = np.ones_like(log_hmiss) if m == 1 else np.exp((m-1)*log_hmiss)
            bg = factor*m*(weights@(previous_power[:,None]*dh))
            jac.append([bg[0],bg[1],_q_power_db(pi,B,K)*expected])
    return {"ms":list(ms),"values":np.asarray(values),
            "jacobian":np.asarray(jac).reshape((-1,3)) if effect_derivative is not None else None,
            "gradient_coordinates":["alpha","tau","b"] if effect_derivative is not None else None,
            "statistic":"A_m","exact_finite_model_moment":True,**_numerical_metadata(numerical)}


def population_absence_moments(n, alpha, tau, b, ms, quadrature_order=64, *, return_jacobian=True):
    n,alpha,tau,b,_ = _parameters(n,alpha,tau,b)
    ms = _ms(ms,n-1)
    effects,weights,dz = _normal_rule(alpha,tau,quadrature_order)
    result = _absence_kernel(n,alpha,effects,weights,b,ms,dz if return_jacobian else None)
    result.update(quadrature_order=quadrature_order,effective_quadrature_nodes=len(weights))
    return result


def population_absence_moment(n, alpha, tau, b, m, quadrature_order=64):
    return float(population_absence_moments(n,alpha,tau,b,[m],quadrature_order,return_jacobian=False)["values"][0])


def population_absence_moment_jacobian(n, alpha, tau, b, m, quadrature_order=64):
    result=population_absence_moments(n,alpha,tau,b,[m],quadrature_order,return_jacobian=True)
    return float(result["values"][0]),result["jacobian"][0]


def population_absence_moments_discrete(n, alpha, effects, weights, b, ms):
    n,alpha,_,b,_ = _parameters(n,alpha,0.,b)
    effects,weights = _distribution(effects,weights)
    return _absence_kernel(n,alpha,effects,weights,b,_ms(ms,n-1))
