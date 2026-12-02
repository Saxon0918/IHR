"""Revision-only edge/triad composite likelihood estimators (PE00/06/07/08).

The shared-pi fast expression includes *all* three-node patterns.  Its
nonnegative multiplicity form below is algebraically C3, regrouped so legal
rho/pi boundaries do not produce ``-inf + inf``.  None of these objectives is
the complete graph evidence or a structure posterior.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
import math
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .background import _LogisticModel
from .data import Graph, all_pairs, pairs_of, probability, probability_for, validate_pi, validate_rho
from .revision_types import ParameterEstimate


PATTERNS=tuple(product((0,1),repeat=3))


class CompositeResourceLimit(RuntimeError):
    """A declared setup budget was exceeded; no substitute estimate is returned."""


class _Deadline(RuntimeError):
    pass


def _log(p): return -math.inf if p==0 else math.log(p)
def _log1m(p): return -math.inf if p==1 else math.log1p(-p)
def _weighted(count,value): return 0.0 if count==0 else count*value


def _log1mexp(logq):
    """log(1-exp(logq)) for logq<=0, including exact endpoints."""
    value=np.asarray(logq,dtype=float)
    with np.errstate(divide="ignore",invalid="ignore",under="ignore"):
        result=np.where(value < -math.log(2),np.log1p(-np.exp(value)),np.log(-np.expm1(value)))
    return float(result) if value.ndim==0 else result


def _sum_weighted(counts,logs):
    counts=np.asarray(counts)
    active=counts>0
    return float(np.dot(counts[active],np.asarray(logs)[active])) if np.any(active) else 0.0


def _check_graph(graph,minimum=3):
    if not isinstance(graph,Graph): raise TypeError("A validated Graph is required")
    if graph.n<minimum: raise ValueError(f"This estimator requires n>={minimum}")


def _external_logs(n,edge,rho,pi):
    logs=[]
    for pair in pairs_of(edge):
        value=_log1m(probability_for(rho,pair))
        for third in range(n):
            if third in pair: continue
            other=tuple(sorted((*pair,third)))
            if other!=edge: value+=_log1m(probability_for(pi,other))
        logs.append(value)
    return np.asarray(logs)


def triad_pattern_probabilities(n,edge,rho,pi):
    """C1's eight probabilities; pattern/pair orders are lexicographic.

    rho and pi may be scalars or tuple/size-keyed mappings.  Heterogeneous pi is
    supported here, but is intentionally not accepted by the shared-pi fast API.
    """
    if n<3: raise ValueError("Triad probabilities require n>=3")
    edge=tuple(edge)
    if len(edge)!=3 or tuple(sorted(set(edge)))!=edge or edge[0]<0 or edge[-1]>=n:
        raise ValueError("edge must be a canonical in-range triple")
    validate_rho(n,rho);validate_pi(n,pi)
    p=probability_for(pi,edge);logq=_external_logs(n,edge,rho,pi);logr=_log1mexp(logq)
    result=[]
    for bits in PATTERNS:
        base=_log1m(p)+sum(logr[j] if bit else logq[j] for j,bit in enumerate(bits))
        value=float(np.logaddexp(_log(p),base)) if all(bits) else base
        result.append(math.exp(value))
    return np.asarray(result,dtype=float)


def triad_composite_loglik_direct(graph,rho,pi):
    """Raw C1 sum over every node triple, including all nontriangle patterns."""
    _check_graph(graph);validate_rho(graph.n,rho);validate_pi(graph.n,pi)
    shared=not isinstance(pi,dict)
    logs={}
    if shared:
        p=probability(pi)
        for pair in all_pairs(graph.n):
            q=_log1m(probability_for(rho,pair))+_weighted(graph.n-3,_log1m(p))
            logs[pair]=(float(_log1mexp(q)),q)
    total=0.0
    for edge in combinations(range(graph.n),3):
        p=probability_for(pi,edge);pairs=pairs_of(edge)
        if shared:
            base=_log1m(p)+sum(logs[a][0 if a in graph.edges else 1] for a in pairs)
        else:
            q=_external_logs(graph.n,edge,rho,pi);r=_log1mexp(q)
            base=_log1m(p)+sum(r[j] if a in graph.edges else q[j] for j,a in enumerate(pairs))
        total+=float(np.logaddexp(_log(p),base)) if all(a in graph.edges for a in pairs) else base
    return float(total)


@dataclass
class _Summary:
    n:int
    total_pairs:int
    total_triads:int
    observed_pairs:int
    triangle_count:int
    pairs:tuple=()
    observed:np.ndarray|None=None
    triangle_pairs:np.ndarray|None=None
    present_multiplicity:np.ndarray|None=None
    absent_multiplicity:np.ndarray|None=None
    setup_seconds:float=0.0
    triangles_enumerated:bool=True


def _summary(graph,uniform=False,deadline=math.inf,max_pairs=2_000_000,max_triangles=1_000_000,need_triangles=True):
    _check_graph(graph);start=time.perf_counter();n=graph.n;npairs=math.comb(n,2)
    if not uniform and npairs>max_pairs: raise CompositeResourceLimit("Full all-pair composite setup exceeds max_pairs")
    triples=[];count=0
    if uniform and need_triangles and len(graph.edges)==npairs:count=math.comb(n,3)
    elif need_triangles:
        forward=[set() for _ in range(n)]
        for i,j in graph.edges:forward[i].add(j)
        for i in range(n):
            if time.perf_counter()>=deadline:raise CompositeResourceLimit("Composite candidate setup exceeded time_limit")
            for j in sorted(forward[i]):
                common=forward[i]&forward[j]
                count+=len(common)
                if not uniform:
                    if count>max_triangles:raise CompositeResourceLimit("Complete triangle list exceeds max_triangles; no truncated objective is used")
                    triples.extend((i,j,k) for k in sorted(common))
    s=_Summary(n,npairs,math.comb(n,3),len(graph.edges),count)
    s.triangles_enumerated=need_triangles
    if not uniform:
        s.pairs=all_pairs(n);ids={pair:i for i,pair in enumerate(s.pairs)}
        s.observed=np.asarray([a in graph.edges for a in s.pairs],dtype=bool)
        s.triangle_pairs=np.asarray([[ids[a] for a in pairs_of(e)] for e in triples],dtype=np.int64).reshape((-1,3))
        incidence=np.bincount(s.triangle_pairs.ravel(),minlength=npairs)
        s.present_multiplicity=(n-2)*s.observed.astype(np.int64)-incidence
        s.absent_multiplicity=(n-2)*(~s.observed).astype(np.int64)
        if np.any(s.present_multiplicity<0):raise ArithmeticError("Invalid triangle incidence multiplicity")
    s.setup_seconds=time.perf_counter()-start
    return s


def _logs_from_rho(rho,pairs):
    values=np.asarray([probability_for(rho,a) for a in pairs])
    with np.errstate(divide="ignore"):
        return np.log(values),np.log1p(-values)


def _raw_triad(s,logrho,log1mrho,pi,gradient=False):
    """Raw LT and optionally derivatives wrt pair logits and shared pi."""
    pi=probability(pi)
    if pi==1:
        if gradient:raise ValueError("The pi=1 gradient is undefined; use an explicit saturated model")
        return 0.0 if s.observed_pairs==s.total_pairs else -math.inf
    a=s.n-3;lp=_log(pi);l1p=_log1m(pi)
    logq=np.asarray(log1mrho)+a*l1p;logr=_log1mexp(logq)
    uniform=np.ndim(logq)==0
    if uniform:
        sums=3*logr;logden=float(np.logaddexp(lp,l1p+sums))
        present=(s.n-2)*s.observed_pairs-3*s.triangle_count
        absent=(s.n-2)*(s.total_pairs-s.observed_pairs)
        value=_weighted(s.total_triads-s.triangle_count,l1p)+_weighted(present,float(logr))+_weighted(absent,float(logq))+_weighted(s.triangle_count,logden)
    else:
        sums=np.asarray(logr)[s.triangle_pairs].sum(axis=1)
        logden=np.logaddexp(lp,l1p+sums)
        value=_weighted(s.total_triads-s.triangle_count,l1p)+_sum_weighted(s.present_multiplicity,logr)+_sum_weighted(s.absent_multiplicity,logq)+float(logden.sum())
    if not gradient:return float(value)
    # For finite logits, q*rho/r <=1. Computing its logarithm avoids overflow
    # and avoids subtracting expit(eta) from one at large positive eta.
    rho=np.exp(logrho)
    ratio_eta=np.exp(logq+logrho-logr)
    ratio_pi=a*np.exp(logq-logr)/(1-pi) if a else np.zeros_like(logq)
    background_component=np.exp(l1p+sums-logden)
    inverse_event_term=np.exp(_log1mexp(sums)-logden)
    if uniform:
        grad_eta=present*ratio_eta-absent*rho+s.triangle_count*3*background_component*ratio_eta
        grad_pi=-(s.total_triads-s.triangle_count)/(1-pi)+present*ratio_pi-absent*a/(1-pi)+s.triangle_count*(inverse_event_term+3*background_component*ratio_pi)
    else:
        mass=np.bincount(s.triangle_pairs.ravel(),weights=np.repeat(background_component,3),minlength=s.total_pairs)
        grad_eta=(s.present_multiplicity+mass)*ratio_eta-s.absent_multiplicity*rho
        grad_pi=-(s.total_triads-s.triangle_count)/(1-pi)+float(np.dot(s.present_multiplicity,ratio_pi))-float(s.absent_multiplicity.sum())*a/(1-pi)+float(np.sum(inverse_event_term+background_component*ratio_pi[s.triangle_pairs].sum(axis=1)))
    return float(value),grad_eta,float(grad_pi)


def _raw_edge(s,logrho,log1mrho,pi,gradient=False):
    pi=probability(pi)
    if pi==1:
        if gradient:raise ValueError("The pi=1 gradient is undefined")
        return 0.0 if s.observed_pairs==s.total_pairs else -math.inf
    a=s.n-2;logq=np.asarray(log1mrho)+a*_log1m(pi);logm=_log1mexp(logq)
    uniform=np.ndim(logq)==0
    if uniform:value=_weighted(s.observed_pairs,float(logm))+_weighted(s.total_pairs-s.observed_pairs,float(logq))
    else:value=float(np.asarray(logm)[s.observed].sum()+np.asarray(logq)[~s.observed].sum())
    if not gradient:return float(value)
    rho=np.exp(logrho);ratio_eta=np.exp(logq+logrho-logm);ratio_pi=a*np.exp(logq-logm)/(1-pi)
    if uniform:
        grad_eta=s.observed_pairs*ratio_eta-(s.total_pairs-s.observed_pairs)*rho
        grad_pi=s.observed_pairs*ratio_pi-(s.total_pairs-s.observed_pairs)*a/(1-pi)
    else:
        grad_eta=np.where(s.observed,ratio_eta,-rho)
        grad_pi=float(ratio_pi[s.observed].sum())-int((~s.observed).sum())*a/(1-pi)
    return float(value),grad_eta,float(grad_pi)


def triad_composite_loglik_fast(graph,rho,pi):
    """C3's exact O(n^2+C) expression; scalar rho uses count aggregation."""
    _check_graph(graph)
    if isinstance(pi,dict):raise ValueError("Fast C3 requires shared scalar pi")
    uniform=not isinstance(rho,dict)
    if uniform:probability(rho)
    else:validate_rho(graph.n,rho)
    pi=probability(pi)
    s=_summary(graph,uniform=uniform)
    if uniform:lr,lq=_log(probability(rho)),_log1m(probability(rho))
    else:lr,lq=_logs_from_rho(rho,s.pairs)
    return _raw_triad(s,lr,lq,pi)


def triad_composite_value_gradient(graph,pair_logits,kappa3):
    """Return raw LT, dLT/d(pair logits), and dLT/dkappa3 (no penalty)."""
    _check_graph(graph);eta=np.asarray(pair_logits,dtype=float);uniform=eta.ndim==0
    if not np.isfinite(eta).all():raise ValueError("Gradient API requires finite logits")
    s=_summary(graph,uniform=uniform)
    if not uniform and eta.shape!=(s.total_pairs,):raise ValueError("pair_logits must follow all_pairs(n)")
    exposure=math.comb(graph.n-1,2);pi=float(kappa3)/exposure
    value,gradient,gpi=_raw_triad(s,-np.logaddexp(0.,-eta),-np.logaddexp(0.,eta),pi,True)
    return value,float(gradient) if uniform else gradient,gpi/exposure


def edge_composite_value_gradient(graph,pair_logits,kappa3):
    """Return raw LE, dLE/d(pair logits), and dLE/dkappa3 (no penalty)."""
    _check_graph(graph);eta=np.asarray(pair_logits,dtype=float);uniform=eta.ndim==0
    if not np.isfinite(eta).all():raise ValueError("Gradient API requires finite logits")
    s=_summary(graph,uniform=uniform,need_triangles=False)
    if not uniform and eta.shape!=(s.total_pairs,):raise ValueError("pair_logits must follow all_pairs(n)")
    exposure=math.comb(graph.n-1,2);pi=float(kappa3)/exposure
    value,gradient,gpi=_raw_edge(s,-np.logaddexp(0.,-eta),-np.logaddexp(0.,eta),pi,True)
    return value,float(gradient) if uniform else gradient,gpi/exposure


def _configuration(public_config):
    c=dict(public_config or {})
    forbidden={"truth","oracle_parameters","rho_true","pi_true","true_communities","true_dyads","true_hyperedges"}
    if forbidden&set(c):raise ValueError("Truth/oracle values are forbidden in public estimator configuration")
    model=c.get("model","uniform")
    if model not in ("uniform","degree"):raise ValueError("Revision composite models are uniform or degree")
    for key,default in (("lambda_u",1.),("time_limit",120.),("max_kappa3",20.)):
        value=float(c.get(key,default))
        if not math.isfinite(value) or value<0 or (key!="lambda_u" and value==0):raise ValueError(f"Invalid {key}")
        c[key]=value
    c["model"]=model;c["max_iterations"]=int(c.get("max_iterations",200))
    if c["max_iterations"]<1:raise ValueError("max_iterations must be positive")
    return c


def _boundary_estimate(graph,method_id,model,rho,pi,regime,start,reason,identifiable=True,objective=0.):
    background=float(rho) if model=="uniform" else {a:float(rho) for a in all_pairs(graph.n)}
    return ParameterEstimate(graph.n,method_id,background,pi,regime,
        parameters={"model":model,"alpha":None,"u":[0.]*graph.n if model=="degree" else [],"rho_boundary":float(rho)},
        diagnostics={"status":"boundary" if identifiable else "not_identifiable","converged":True,"convergence_reason":reason,"wall_seconds":time.perf_counter()-start,"objective_value":objective,"objective_type":"analytical_probability_boundary","objective_scale":"declared composite objective","boundary":True,"pi_zero":pi==0,"identifiable":identifiable,"information_regime":regime,"initializations":[],"initializations_not_run_reason":"analytical boundary calculation"})


class _Problem:
    def __init__(self,graph,config,omega,known_pi=None):
        self.graph=graph;self.c=config;self.omega=omega;self.known_pi=known_pi;self.uniform=config["model"]=="uniform"
        self.start=time.perf_counter();self.deadline=self.start+config["time_limit"]
        self.s=_summary(graph,self.uniform,self.deadline,int(config.get("max_pairs",2_000_000)),int(config.get("max_triangles",1_000_000)),need_triangles=omega>0)
        self.exposure=math.comb(graph.n-1,2)
        self.engine=None if self.uniform else _LogisticModel(graph,"degree",{"lambda_u":config["lambda_u"],"parameter_bound":config.get("parameter_bound",20.)})
        self.dimension=1 if self.uniform else self.engine.dimension

    def logits(self,theta):return float(theta[0]) if self.uniform else self.engine.logits(theta)
    def penalty(self,theta):return 0. if self.uniform else self.engine.penalty(theta)

    def value_gradient(self,x,learn):
        theta=x[:self.dimension];kappa=float(x[-1]) if learn else float(self.known_pi)*self.exposure;pi=kappa/self.exposure
        eta=self.logits(theta);lr=-np.logaddexp(0.,-np.asarray(eta));lq=-np.logaddexp(0.,np.asarray(eta))
        if self.omega:
            lt,gt,gkt=_raw_triad(self.s,lr,lq,pi,True);lt/=self.graph.n-2;gt=gt/(self.graph.n-2);gkt/=self.graph.n-2
        else:lt=0.;gt=np.zeros_like(eta);gkt=0.
        if self.omega<1:
            le,ge,gke=_raw_edge(self.s,lr,lq,pi,True)
        else:le=0.;ge=np.zeros_like(eta);gke=0.
        value=(1-self.omega)*le+self.omega*lt-self.penalty(theta)
        pair_gradient=(1-self.omega)*ge+self.omega*gt
        if self.uniform:gradient=np.asarray([pair_gradient],dtype=float)
        else:
            _,u,_=self.engine.unpack(theta)
            gu=np.bincount(self.engine.ii,weights=pair_gradient,minlength=self.graph.n)+np.bincount(self.engine.jj,weights=pair_gradient,minlength=self.graph.n)-self.c["lambda_u"]*u
            gu-=gu.mean();gradient=np.r_[pair_gradient.sum(),gu]
        if learn:gradient=np.r_[gradient,((1-self.omega)*gke+self.omega*gkt)/self.exposure]
        return float(value),gradient

    def theta_start(self,kappa,kind="zero"):
        m=self.s.observed_pairs/self.s.total_pairs;pi=kappa/self.exposure
        logsurvival=(self.graph.n-2)*_log1m(pi)
        raw=1-(1-m)/math.exp(logsurvival) if logsurvival>-700 else -math.inf
        base=float(np.clip(raw,1e-6,1-1e-6));theta=np.zeros(self.dimension);theta[0]=math.log(base)-math.log1p(-base)
        if not self.uniform and kind=="degree_shrink":
            degrees=np.zeros(self.graph.n)
            for i,j in self.graph.edges:degrees[i]+=1;degrees[j]+=1
            u=np.log(degrees+.5);u-=u.mean();theta[1:]=float(self.c.get("degree_initialization_shrinkage",.5))*u
        return theta,{"raw_corrected_rho":raw,"finite_start_rho":base,"initializer_clipped":not 0<raw<1}

    def optimize(self,theta,kappa,learn,kind,seed,deadline):
        x0=np.r_[theta,kappa] if learn else theta.copy();limit=float(self.c.get("parameter_bound",20.))
        bounds=[(-30.,30.)]+[(-limit,limit)]*(self.dimension-1)
        if learn:bounds.append((0.,self.c["effective_max_kappa3"]))
        x0=np.asarray([np.clip(v,*bound) for v,bound in zip(x0,bounds)])
        trace=[];last={"x":x0.copy()};started=time.perf_counter()
        def objective(x):
            if time.perf_counter()>=deadline:raise _Deadline()
            value,gradient=self.value_gradient(x,learn)
            if not math.isfinite(value) or not np.isfinite(gradient).all():raise FloatingPointError("Nonfinite composite objective/gradient")
            last.update(x=x.copy(),value=value,gradient=gradient.copy())
            return -value,-gradient
        def callback(x):
            if time.perf_counter()>=deadline:raise _Deadline()
            value,gradient=self.value_gradient(x,learn)
            alpha=float(x[0]);u=x[1:self.dimension] if not self.uniform else np.zeros(0)
            trace.append({"iteration":len(trace)+1,"objective_value":value,"alpha":alpha,"u_norm":float(np.linalg.norm(u-u.mean())) if len(u) else 0.,"kappa3":float(x[-1]) if learn else kappa,"gradient_norm":float(np.linalg.norm(gradient))})
        initial_value,initial_gradient=self.value_gradient(x0,learn);last.update(value=initial_value,gradient=initial_gradient)
        try:
            fitted=minimize(objective,x0,method="L-BFGS-B",jac=True,bounds=bounds,callback=callback,options={"maxiter":self.c["max_iterations"],"ftol":float(self.c.get("ftol",1e-11)),"gtol":float(self.c.get("gtol",1e-6))})
            x=np.asarray(fitted.x);value,gradient=self.value_gradient(x,learn)
            success=bool(fitted.success);status="ok" if success else "fit_warning";reason=str(fitted.message)
        except _Deadline:
            x=last["x"];value=last["value"];gradient=last["gradient"];success=False;status="time_limit";reason="predeclared initialization wall budget"
        except (FloatingPointError,ValueError) as exc:
            x=last["x"];value=last["value"];gradient=last["gradient"];success=False;status="numeric_error";reason=f"{type(exc).__name__}: {exc}"
        record={"kind":kind,"seed":seed,"randomness_used":False,"initial_theta":theta.tolist(),"actual_bounded_initial_theta":x0[:self.dimension].tolist(),"initial_kappa3":float(kappa),"initial_pi":float(kappa/self.exposure),"learn_kappa3":learn,"objective_value":float(value),"initial_objective_value":float(initial_value),"gradient_norm":float(np.linalg.norm(gradient)),"converged":success,"status":status,"convergence_reason":reason,"iterations":len(trace),"trajectory":trace,"wall_seconds":time.perf_counter()-started,"final_theta":x[:self.dimension].tolist(),"final_kappa3":float(x[-1]) if learn else float(kappa)}
        return x[:self.dimension],float(x[-1]) if learn else float(kappa),float(value),record


def _result(problem,best,records,method,regime,extra=None):
    theta,kappa,value,selected=best;pi=kappa/problem.exposure
    eta=problem.logits(theta)
    if problem.uniform:rho=float(expit(theta[0]));alpha=float(theta[0]);u=[]
    else:
        rho=problem.engine.probabilities(theta);alpha,uu,_=problem.engine.unpack(theta);u=uu.tolist()
    upper=problem.c["effective_max_kappa3"]
    diagnostics={"status":selected["status"],"converged":selected["converged"],"convergence_reason":selected["convergence_reason"],"wall_seconds":time.perf_counter()-problem.start,"objective_type":"edge_marginal_composite" if problem.omega==0 else "triad_composite" if problem.omega==1 else "weighted_edge_triad_composite","objective_scale":"(1-omega)*LE + omega*LT/(n-2) - lambda_u*sum(u^2)/2","objective_value":value,"lambda_u":problem.c["lambda_u"],"omega":problem.omega,"information_regime":regime,"boundary_flags":{"pi_zero":pi==0,"kappa_upper":abs(kappa-upper)<=1e-7*max(1.,upper),"logit_box_active":bool(np.any(np.abs(theta)>29.999))},"initializations":records,"selected_initialization":selected["kind"],"initializations_planned":len(records),"initializations_attempted":sum('objective_value' in r for r in records),"initializations_converged":sum(r.get('converged',False) for r in records),"setup_seconds":problem.s.setup_seconds,"observed_pair_count":problem.s.observed_pairs,"all_pair_count":problem.s.total_pairs,"triangle_count":problem.s.triangle_count if problem.s.triangles_enumerated else None,"triangles_enumerated":problem.s.triangles_enumerated,"all_triad_count":problem.s.total_triads,"uniform_count_aggregation":problem.uniform,"gradient_norm":selected["gradient_norm"],"parameter_bounds":{"intercept":[-30,30],"raw_u":[-float(problem.c.get('parameter_bound',20.)),float(problem.c.get('parameter_bound',20.))],"kappa3":[0,upper]},"composite_factors_are_independent":False,"hessian_is_sampling_covariance":False,"global_optimum_certified":False,"finite_parameter_domain":True}
    if extra:diagnostics.update(extra)
    if problem.known_pi is not None:
        diagnostics["parameter_bounds"]["kappa3"]=[kappa,kappa]
        diagnostics["boundary_flags"]["kappa_upper"]=False
    diagnostics["boundary_flags"]["u_box_active"]=bool(not problem.uniform and np.any(np.abs(theta[1:])>=float(problem.c.get('parameter_bound',20.))-1e-8))
    return ParameterEstimate(problem.graph.n,method,rho,pi,regime,parameters={"model":problem.c["model"],"alpha":alpha,"u":u,"theta":theta.tolist(),"kappa3":kappa,"pi":pi},diagnostics=diagnostics)


def fit_naive_logistic(graph,public_config=None,rng=None):
    """PE00: fit observed G as Bernoulli data; does not estimate pi."""
    _check_graph(graph,2);c=_configuration(public_config);rng=np.random.default_rng() if rng is None else rng;start=time.perf_counter()
    method="PE00-U" if c["model"]=="uniform" else "PE00-D";density=len(graph.edges)/math.comb(graph.n,2)
    if c["model"]=="uniform" or density in (0.,1.):
        result=_boundary_estimate(graph,method,c["model"],density,None,"graph_only",start,"closed-form observed-edge Bernoulli MLE",objective=_weighted(len(graph.edges),_log(density))+_weighted(math.comb(graph.n,2)-len(graph.edges),_log1m(density)))
        result.diagnostics.update(boundary=density in (0.,1.),objective_type="naive_observed_edge_logistic",objective_scale="sum pair Bernoulli log likelihood - lambda_u*sum(u^2)/2",estimation_target="observed marginal m; not corrected latent rho")
        result.diagnostics.update(status="boundary" if density in (0.,1.) else "ok",lambda_u=c["lambda_u"])
        if 0<density<1:result.parameters.update(alpha=math.log(density)-math.log1p(-density),theta=[math.log(density)-math.log1p(-density)])
        return result
    problem=_Problem(graph,c,0.,known_pi=0.);c["effective_max_kappa3"]=min(c["max_kappa3"],problem.exposure*(1-1e-12))
    theta,details=problem.theta_start(0.,"degree_shrink")
    with threadpool_limits(limits=1):best=problem.optimize(theta,0.,False,"naive_degree",int(rng.integers(2**63-1)),problem.deadline)
    best[3].update(details);result=_result(problem,best,[best[3]],method,"graph_only")
    result.pi=None;result.parameters["pi"]=None;result.parameters["kappa3"]=None
    result.diagnostics["estimation_target"]="observed marginal m; not corrected latent rho"
    return result


def fit_edge_composite(graph,known_pi,public_config=None,rng=None):
    """PE06-U/D: known-pi corrected edge composite likelihood (semi-Oracle)."""
    _check_graph(graph);c=_configuration(public_config);pi=probability(known_pi);rng=np.random.default_rng() if rng is None else rng;start=time.perf_counter()
    method="PE06-U" if c["model"]=="uniform" else "PE06-D";n=graph.n;npairs=math.comb(n,2);m=len(graph.edges)/npairs
    if pi==1:
        if m!=1:raise ValueError("Known pi=1 is incompatible with a noncomplete observed graph")
        return _boundary_estimate(graph,method,c["model"],0.,pi,"oracle_pi",start,"saturated known-pi model does not identify background",False)
    if c["model"]=="uniform":
        logq=(n-2)*_log1m(pi);survival=math.exp(logq)
        raw=1. if m==1. else (1-(1-m)/survival if survival else -math.inf);rho=max(0.,min(1.,raw))
        model_logq=_log1m(rho)+logq
        objective=_weighted(len(graph.edges),float(_log1mexp(model_logq)))+_weighted(npairs-len(graph.edges),model_logq)
        result=_boundary_estimate(graph,method,"uniform",rho,pi,"oracle_pi",start,"closed-form constrained corrected marginal MLE",objective=objective)
        result.diagnostics.update(objective_type="edge_marginal_composite",objective_scale="sum of all-pair edge log probabilities",raw_corrected_rho=raw,boundary=rho in (0.,1.),known_pi_argument=True,observed_pair_count=len(graph.edges),all_pair_count=npairs,uniform_count_aggregation=True,status="boundary" if rho in (0.,1.) else "ok",lambda_u=c["lambda_u"])
        if 0<rho<1:result.parameters.update(alpha=math.log(rho)-math.log1p(-rho),theta=[math.log(rho)-math.log1p(-rho)])
        return result
    if m in (0.,1.):return _boundary_estimate(graph,method,"degree",m,pi,"oracle_pi",start,"analytical degree-model probability boundary",objective=_weighted(npairs-len(graph.edges),(n-2)*_log1m(pi)))
    problem=_Problem(graph,c,0.,known_pi=pi);c["effective_max_kappa3"]=min(c["max_kappa3"],problem.exposure*(1-1e-12));records=[];results=[]
    with threadpool_limits(limits=1):
        for index,kind in enumerate(("zero","degree_shrink")):
            if time.perf_counter()>=problem.deadline:break
            theta,details=problem.theta_start(pi*problem.exposure,kind)
            remaining=problem.deadline-time.perf_counter();end=min(problem.deadline,time.perf_counter()+remaining/(2-index))
            result=problem.optimize(theta,pi*problem.exposure,False,kind,int(rng.integers(2**63-1)),end);result[3].update(details)
            results.append(result);records.append(result[3])
    if not results:raise CompositeResourceLimit("No corrected-edge initialization completed within budget")
    return _result(problem,max(results,key=lambda x:x[2]),records,method,"oracle_pi",{"known_pi_argument":True})


def fit_triad_composite(graph,public_config=None,rng=None,initial=None):
    """PE07/08: graph-only shared-strength composite fitting, including pi=0."""
    _check_graph(graph);c=_configuration(public_config);omega=float(c.get("omega",1.))
    if not 0<=omega<=1:raise ValueError("omega must be in [0,1]")
    rng=np.random.default_rng() if rng is None else rng;start=time.perf_counter();suffix="U" if c["model"]=="uniform" else "D";method=("PE07-" if omega==1 else "PE08-")+suffix
    if not graph.edges or len(graph.edges)==math.comb(graph.n,2):
        complete=bool(graph.edges)
        result=_boundary_estimate(graph,method,c["model"],float(complete),0.,"graph_only",start,"saturated graph admits multiple boundary parameter explanations" if complete else "empty graph has exact zero-strength boundary maximum",not complete)
        result.diagnostics.update(lambda_u=c["lambda_u"],omega=omega,finite_parameter_domain=False,objective_scale="(1-omega)*LE + omega*LT/(n-2) - lambda_u*sum(u^2)/2")
        return result
    problem=_Problem(graph,c,omega);upper=min(c["max_kappa3"],problem.exposure*(1-1e-12));c["effective_max_kappa3"]=upper
    strengths=c.get("initial_strengths")
    if strengths is None:strengths=[min(.1,.1*upper),min(1.,.5*upper),min(3.,.9*upper)]
    strengths=[float(x) for x in strengths]
    if any(not math.isfinite(x) or not 0<x<=upper for x in strengths) or len(set(strengths))<3:
        raise ValueError("initial_strengths must contain at least three distinct legal positive kappa3 values")
    starts=[];kinds=("zero",) if problem.uniform else ("zero","degree_shrink")
    for strength in strengths:
        for kind in kinds:
            theta,details=problem.theta_start(strength,kind);starts.append((theta,strength,f"positive_kappa_{strength:g}_{kind}",details))
    moment_diagnostic=None
    if initial is None and c.get("use_moment_initial",True):
        from .moment_estimation import estimate_moments
        initial=estimate_moments(graph,method="triangle",public_config={"kappa3_max":upper})
        moment_diagnostic={"method_id":initial.method_id,"status":initial.diagnostics.get("status"),"kappa3":initial.kappa3,"used_as":"uniform initializer only; no heterogeneity consistency claim"}
    if initial is not None:
        if isinstance(initial,ParameterEstimate):
            if initial.n!=graph.n:raise ValueError("Initial estimate node count mismatch")
            if initial.information_regime not in ("graph_only","public_fixed"):raise ValueError("Oracle estimate cannot initialize a graph-only estimator")
            strength=initial.kappa3;theta=initial.parameters.get("theta")
            if theta is None and initial.parameters.get("alpha") is not None:
                theta=[initial.parameters['alpha']]+(list(initial.parameters.get('u',[])) if not problem.uniform else [])
            if theta is None and initial.pi is not None:
                if not isinstance(initial.rho,dict):
                    p=float(np.clip(initial.rho,1e-6,1-1e-6));theta=np.r_[math.log(p)-math.log1p(-p),np.zeros(problem.dimension-1)]
                else:raise ValueError("A matrix-valued initialization must provide its finite theta or alpha/u parameterization")
        elif isinstance(initial,dict):strength=initial.get("kappa3");theta=initial.get("theta")
        else:raise TypeError("initial must be a ParameterEstimate or public parameter dictionary")
        if strength is not None and 0<=strength<=upper:
            if theta is None:theta,_=problem.theta_start(strength,"zero")
            theta=np.asarray(theta,dtype=float)
            if theta.shape==(1,) and not problem.uniform:theta=np.r_[theta,np.zeros(problem.graph.n)]
            if theta.shape!=(problem.dimension,) or not np.isfinite(theta).all():raise ValueError("Initial theta shape/values mismatch")
            starts.append((theta,float(strength),"provided_or_MOM",{}))
    # The independent zero model has a fixed kappa3 and a convex logistic
    # objective. It is never emulated by a small positive numerical floor.
    theta,details=problem.theta_start(0.,"degree_shrink" if not problem.uniform else "zero")
    plans=[(theta,0.,"independent_zero_model",details,False)]+[(*v,True) for v in starts]
    records=[];results=[]
    with threadpool_limits(limits=1):
        for index,(theta,strength,kind,details,learn) in enumerate(plans):
            if time.perf_counter()>=problem.deadline:
                records.append({"kind":kind,"status":"not_run_time_limit","initial_kappa3":strength,"initial_theta":theta.tolist(),"seed":None,"converged":False});continue
            remaining=problem.deadline-time.perf_counter();end=min(problem.deadline,time.perf_counter()+remaining/(len(plans)-index))
            known=problem.known_pi
            if not learn:problem.known_pi=0.
            result=problem.optimize(theta,strength,learn,kind,int(rng.integers(2**63-1)),end)
            problem.known_pi=known;result[3].update(details);results.append(result);records.append(result[3])
    if not results:raise CompositeResourceLimit("No triad initialization completed within budget")
    extra={"requested_max_kappa3":c["max_kappa3"],"effective_max_kappa3":upper,"positive_strengths":strengths,"independent_zero_model_compared":True,"moment_initialization":moment_diagnostic,"initialization_selection":"maximum found declared composite objective, including independent zero model","identification_warning":"unknown pi is not identified by edge marginals alone" if omega==0 else None}
    return _result(problem,max(results,key=lambda x:x[2]),records,method,"graph_only",extra)
