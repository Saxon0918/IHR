"""Selected finite-model population moments in the S2 (c,v,b) coordinates.

Only supplied numerical parameters enter these deterministic integrations.
No graph, latent state, scenario label or target truth is accepted. All caches
use exact floating-point keys and the requested quadrature order. Values and
Jacobians share component evaluations; returned arrays cannot mutate caches.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
from numbers import Integral

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from .pooled_moments import (gaussian_quadrature,population_moments_jacobian,
    _distribution_moments)
from .stage4_bounded_moments import population_absence_moments,_q_power
from .stage4_weighted_triangles import population_weighted_triangle_moments


MOMENT_NAMES=("mu","f2","t_star","f3","A10","A30","C05","C10","C20")
MOMENT_SETS={"RE3":(0,1,2),"RE4":(0,1,2,3),"EXT3-C10":(0,4,7),
    "EXT5-C10":(0,4,5,2,7),"ALL9":tuple(range(9))}
SCALES=np.array([7.,70.,5.,1000.,1.,1.,5.,5.,5.])
SCALES.setflags(write=False)
COORDINATES=("c","v","b")


def _n(n):
    if isinstance(n,(bool,np.bool_)) or not isinstance(n,Integral) or n<3:
        raise ValueError("n must be an integer >=3")
    return int(n)


def _Q(Q):
    if isinstance(Q,(bool,np.bool_)) or not isinstance(Q,Integral) or not 2<=Q<=512:
        raise ValueError("Q must be an integer in [2,512]")
    return int(Q)


def _cv(c,v,*,endpoints=False):
    if isinstance(c,(bool,np.bool_)) or isinstance(v,(bool,np.bool_)):
        raise ValueError("c and v must be numerical coordinates")
    c,v=float(c),float(v)
    if math.isnan(c) or (not endpoints and not math.isfinite(c)) or not math.isfinite(v) or v<0:
        raise ValueError("Finite c and finite nonnegative v required")
    return c,v


def _theta(n,theta):
    if isinstance(theta,(dict,str,bytes)):
        raise ValueError("theta_c_v_b must be a length-three numerical sequence")
    try:
        a=np.asarray(theta,float)
        if any(isinstance(x,(bool,np.bool_)) for x in theta):raise ValueError("Boolean parameter coordinate")
    except (TypeError,ValueError) as exc:raise ValueError("Invalid (c,v,b) coordinates") from exc
    if a.shape!=(3,) or not np.isfinite(a).all():raise ValueError("Finite length-three (c,v,b) required")
    c,v=_cv(a[0],a[1]);b=float(a[2])
    if not 0<=b<=math.comb(n-1,2):raise ValueError("b is outside [0,K_n]")
    return c,v,b


def moment_marks(n):
    """The original public half-up marks, including duplicate/zero small-n m."""
    n=_n(n);half=lambda p,N:min(N,max(0,int(math.floor(p*N+.5))))
    am=[half(p,n-1) for p in (.1,.3)];cm=[half(p,n-3) for p in (.05,.1,.2)]
    return {"A10":am[0],"A30":am[1],"C05":cm[0],"C10":cm[1],"C20":cm[2],
        "absence":am,"triangles":cm,"rounding":"half-up","absence_denominator":n-1,"triangle_denominator":n-3}


@lru_cache(maxsize=4096)
def _background(n,c,v,Q):
    alpha=c-math.log(n-1)
    if v==0 or not math.isfinite(alpha):
        lp=float(-np.logaddexp(0.,-alpha));ld=float(-np.logaddexp(0.,alpha))
        p,missing=math.exp(lp),math.exp(ld);d=math.exp(lp+ld)
        return lp,ld,d,d*(1-2*p)
    # A one-dimensional convolution needs a denser rule than the independently
    # integrated pair-node rule at the same nominal Q. Its O(Q) cost is tiny
    # compared with the C_m O(Q^4) integral, which keeps the requested Q.
    effective_Q=min(512,2*Q)
    z,w=gaussian_quadrature(effective_Q);keep=w>0;z=z[keep];w=w[keep];w=w/w.sum()
    eta=alpha+math.sqrt(2.)*math.sqrt(v)*z
    lp=-np.logaddexp(0.,-eta);ld=-np.logaddexp(0.,eta);logw=np.log(w)
    p=np.exp(lp);d=np.exp(lp+ld)
    mean_c=float(w@d)
    # Chain derivative of the specified finite GH rule. Near zero, the heat
    # form avoids division of an odd quadrature cancellation by sqrt(v).
    mean_v=float(w@(d*(1-2*p))) if v<1e-8 else float(w@(d*z))/(math.sqrt(2.)*math.sqrt(v))
    return min(0.,float(logsumexp(lp+logw))),min(0.,float(logsumexp(ld+logw))),mean_c,mean_v


def background_mean(n,c,v,Q=128):
    """Population ordinary-dyad mean degree a, using a 1-D N(0,2v) convolution.

    This is the background degree before triple projection. The scalar Gaussian
    rule uses min(512,2*Q) nodes. Infinite c denotes the exact zero/full-background
    closure; public finite-box checks are external.
    """
    n=_n(n);Q=_Q(Q);c,v=_cv(c,v,endpoints=True)
    return (n-1)*math.exp(_background(n,c,v,Q)[0])


@lru_cache(maxsize=2048)
def _alpha(n,a,v,Q):
    if a==0:return -math.inf
    if a==n-1:return math.inf
    lower_half=a<=(n-1)/2
    target=math.log(a if lower_half else n-1-a)-math.log(n-1)
    def residual(alpha):
        stats=_background(n,float(alpha+math.log(n-1)),v,Q)
        return stats[0 if lower_half else 1]-target
    bound=max(40.,12*math.sqrt(v));lo,hi=-bound,bound
    while residual(lo)*residual(hi)>0:
        lo*=2;hi*=2
        if not math.isfinite(lo) or not math.isfinite(hi):raise ArithmeticError("Background alpha root cannot be bracketed")
    return float(brentq(residual,lo,hi,xtol=1e-12,rtol=4*np.finfo(float).eps))


def alpha_for_background_a(n,a,v,Q=128):
    """Return alpha for a public numerical bank degree a; no target-graph a used."""
    n=_n(n);Q=_Q(Q);_,v=_cv(0.,v)
    if isinstance(a,(bool,np.bool_)):raise ValueError("a must be a numerical degree")
    a=float(a)
    if not math.isfinite(a) or not 0<=a<=n-1:raise ValueError("a must lie in [0,n-1]")
    return _alpha(n,a,v,Q)


def _uniform_heat(n,alpha,b,am,cm):
    """Exact right heat derivative: half the node-effect Laplacian at U=0.

    A missing-edge product has edge terms -p(1-2p) and p^2 for every
    pair sharing a node. For C_m the missing graph is K_(3,m); central
    triangle derivatives and its 6m shared endpoint cross terms are added.
    """
    K=math.comb(n-1,2);pi=b/K;q=1-pi
    lp=float(-np.logaddexp(0.,-alpha));ld=float(-np.logaddexp(0.,alpha))
    p=math.exp(lp);d=math.exp(lp+ld);e=d*(1-2*p)
    logq=-math.inf if pi==1 else math.log1p(-pi)
    def spoke(exponent):
        t=_q_power(pi,exponent)
        R=-math.expm1(ld+(0. if exponent==0 else exponent*logq))
        return R,t
    result=np.zeros(9)
    result[0]=(n-1)*_q_power(pi,n-2)*e
    r,t=spoke(n-3)
    result[1]=(n-1)*(n-2)*q*(2*r*t*e+(t*d)**2)
    result[2]=3*K*q*(r*r*t*e+r*(t*d)**2)
    if n>=4:
        r,t=spoke(n-4)
        result[3]=(n-1)*(n-2)*(n-3)*(q**3*(3*r*r*t*e+3*r*(t*d)**2)+3*pi*q*q*t*e)
    for j,m in enumerate(am):
        B=m*(n-2)-math.comb(m,2)
        A=_q_power(pi,B)*math.exp(m*ld)
        result[4+j]=A*(-m*p*(1-2*p)+math.comb(m,2)*p*p)
    for j,m in enumerate(cm):
        F=3*m*(n-3)-3*math.comb(m,2);r,t=spoke(n-3-m)
        shared=3*math.comb(m,2)+3*m
        L=-3*m*p*(1-2*p)+shared*p*p
        T=pi+q*r**3
        result[6+j]=K*_q_power(pi,F)*math.exp(3*m*ld)*(T*L+
            q*(3*t*e*r*r+3*(t*d)**2*r-6*m*t*p*p*math.exp(ld)*r*r))
    return result


@lru_cache(maxsize=2048)
def _old(n,c,v,b,Q):
    alpha=c-math.log(n-1)
    if v==0:
        values,J,_=_distribution_moments(n,alpha,np.zeros(1),np.ones(1),b,np.zeros(1))
        J[:,1]=_uniform_heat(n,alpha,b,(),())[:4]
    else:
        values,J=population_moments_jacobian(n,alpha,math.sqrt(v),b,Q)
        J[:,1]/=2*math.sqrt(v)
    return values,J


@lru_cache(maxsize=2048)
def _absence(n,c,v,b,ms,Q):
    alpha=c-math.log(n-1)
    out=population_absence_moments(n,alpha,math.sqrt(v),b,ms,Q,return_jacobian=True)
    J=out["jacobian"]
    if v==0:J[:,1]=_uniform_heat(n,alpha,b,ms,())[4:4+len(ms)]
    else:J[:,1]/=2*math.sqrt(v)
    return out["values"],J,out["status"],out["numerical_diagnostics"]


@lru_cache(maxsize=2048)
def _triangles(n,c,v,b,ms,Q):
    alpha=c-math.log(n-1)
    out=population_weighted_triangle_moments(n,alpha,math.sqrt(v),b,ms,Q,return_jacobian=True)
    J=out["jacobian"]["total"]
    if v==0:J[:,1]=_uniform_heat(n,alpha,b,(),ms)[6:6+len(ms)]
    else:J[:,1]/=2*math.sqrt(v)
    return out["total"],J,out["status"],out["numerical_diagnostics"]


@lru_cache(maxsize=4096)
def _population(n,c,v,b,name,Q):
    indices=MOMENT_SETS[name];marks=moment_marks(n);alpha=c-math.log(n-1)
    values=np.empty(len(indices));J=np.empty((len(indices),3));lookup={};diagnostics=[];statuses=[]
    if any(i in (1,2,3) for i in indices):
        old,oldJ=_old(n,c,v,b,Q)
        lookup.update({i:(old[i],oldJ[i]) for i in range(4)})
    lp,ld,pc,pv=_background(n,c,v,Q);K=math.comb(n-1,2);pi=b/K
    logq=-math.inf if pi==1 else math.log1p(-pi)
    mu=(n-1)*(-math.expm1(ld+(n-2)*logq))
    jm=np.array([(n-1)*_q_power(pi,n-2)*pc,(n-1)*_q_power(pi,n-2)*pv,
        (n-1)*(n-2)*math.exp(ld)*_q_power(pi,n-3)/K])
    lookup[0]=(mu,jm)
    ai=[i for i in indices if i in (4,5)]
    if ai:
        ms=tuple(marks["absence"][i-4] for i in ai)
        a,aJ,status,detail=_absence(n,c,v,b,ms,Q);statuses.append(status)
        diagnostics.append({"statistic":"A_m","ms":ms,"diagnostics":detail})
        lookup.update({i:(a[j],aJ[j]) for j,i in enumerate(ai)})
    ci=[i for i in indices if i>=6]
    if ci:
        ms=tuple(marks["triangles"][i-6] for i in ci)
        cc,cJ,status,detail=_triangles(n,c,v,b,ms,Q);statuses.append(status)
        diagnostics.append({"statistic":"C_m","ms":ms,"diagnostics":detail})
        lookup.update({i:(cc[j],cJ[j]) for j,i in enumerate(ci)})
    for j,i in enumerate(indices):values[j],J[j]=lookup[i]
    background_underflow=math.exp(lp)==0 or math.exp(ld)==0
    status="ok" if all(s=="ok" for s in statuses) and not background_underflow else "underflow_warning"
    if not np.isfinite(values).all() or not np.isfinite(J).all():status="nonfinite_warning"
    return {"values":values,"jacobian":J,"scales":SCALES[list(indices)].copy(),"indices":list(indices),
        "coordinates":list(COORDINATES),"status":status,"n":n,"theta":np.array([c,v,b]),"Q":Q,
        "moment_set":name,"moment_names":[MOMENT_NAMES[i] for i in indices],"marks":marks,
        "variance_derivative":"exact right Gaussian heat derivative at v=0" if v==0 else "analytic tau derivative / (2 sqrt(v))",
        "mean_quadrature":"one-dimensional Gaussian convolution at min(512,2*Q); other selected moments retain requested Q",
        "background_requested_Q":Q,"background_effective_Q":min(512,2*Q),
        "background_rule_used":v>0,"background_actual_nodes":min(512,2*Q) if v>0 else 1,
        "A_C_requested_Q":Q,
        "background_a":(n-1)*math.exp(lp),"alpha":alpha,"numerical_diagnostics":diagnostics,
        "background_probability_underflow":background_underflow,
        "log_background_pair_probability":lp,"log_background_pair_missing_probability":ld,
        "is_graph_only_population_function":True,"truth_read":False,"cache_float_quantization":False}


def population_selected_moments(n,theta_c_v_b,moment_set,Q=64,jacobian=True):
    """Return only the selected moments/J in c=alpha+log(n-1),v=tau^2,b.

    Cached values and derivatives are evaluated together, including when a
    caller initially asks only for values; a subsequent Jacobian call reuses
    the same integration. EXT3/EXT5 also share their heavy C10 component cache.
    """
    n=_n(n);Q=_Q(Q);c,v,b=_theta(n,theta_c_v_b)
    if not isinstance(jacobian,(bool,np.bool_)):raise ValueError("jacobian must be boolean")
    if not isinstance(moment_set,str):raise ValueError("moment_set must name a supported S2 set")
    name={"EXT3":"EXT3-C10","EXT5":"EXT5-C10"}.get(moment_set,moment_set)
    if name not in MOMENT_SETS:raise ValueError("Unsupported S2 moment set")
    result=deepcopy(_population(n,c,v,b,name,Q))
    if not jacobian:result["jacobian"]=None
    return result


def population_cache_info():
    return {name:cache.cache_info()._asdict() for name,cache in
        (("population",_population),("old",_old),("absence",_absence),("triangles",_triangles),("background",_background),("alpha",_alpha))}


def clear_population_cache():
    for cache in (_population,_old,_absence,_triangles,_background,_alpha):cache.cache_clear()
