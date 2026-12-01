"""Regularized empirical-Bayes background fitting using graph input only.

This module implements fixed estimated partitions and an exact/Monte Carlo
EM loop.  Plug-in uncertainty is not called full Bayesian uncertainty.  Exact
evidence checks include all graph pairs and the full high-order prior universe.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .data import all_pairs, pairs_of
from .candidates import enumerate_candidates
from .inference import posterior, full_log_score, InferenceTimeout


@dataclass
class FitResult:
    rho: dict
    pi: dict
    posterior: object
    diagnostics: dict


def _partition(graph, config):
    """Public fixed labels or deterministic graph-only modularity initialization."""
    supplied = config.get("partition")
    if supplied is not None:
        if len(supplied) != graph.n:
            raise ValueError("Public partition length differs from n")
        unique = {label:i for i,label in enumerate(sorted(set(supplied)))}
        return np.asarray([unique[x] for x in supplied], dtype=int), "public_partition_fixed"
    if not graph.edges or graph.n < 2:
        return np.zeros(graph.n, dtype=int), "empty_graph_single_block"
    import networkx as nx
    g = nx.Graph(); g.add_nodes_from(range(graph.n)); g.add_edges_from(graph.edges)
    communities = list(nx.algorithms.community.greedy_modularity_communities(g, resolution=float(config.get("resolution", 1.0))))
    communities.sort(key=lambda c:(-len(c),min(c)))
    cap = max(1,int(config.get("max_blocks",8)))
    chosen = communities[:cap]
    labels = np.zeros(graph.n,dtype=int)
    sizes = [len(c) for c in chosen]
    for j,c in enumerate(chosen):
        for i in c: labels[i]=j
    for c in communities[cap:]:
        target=int(np.argmin(sizes))
        for i in c: labels[i]=target
        sizes[target]+=len(c)
    return labels, "estimated_partition_fixed_greedy_modularity" + ("_capped" if len(communities)>cap else "")


class _LogisticModel:
    def __init__(self, graph, model, config):
        if model not in ("uniform","degree","block","degree_block"):
            raise ValueError(f"Unknown background model {model}")
        self.graph=graph; self.model=model; self.n=graph.n
        self.pairs=all_pairs(graph.n)
        self.ii=np.asarray([a[0] for a in self.pairs],dtype=int)
        self.jj=np.asarray([a[1] for a in self.pairs],dtype=int)
        self.degree=model in ("degree","degree_block")
        self.block=model in ("block","degree_block")
        if self.block:
            self.labels,self.partition_kind=_partition(graph,config)
        else:
            self.labels=np.zeros(graph.n,dtype=int); self.partition_kind="not_applicable"
        self.groups=int(self.labels.max())+1 if self.n else 1
        self.group_sizes=np.bincount(self.labels,minlength=self.groups).astype(float)
        self.blocks=[(a,b) for a in range(self.groups) for b in range(a,self.groups) if (a,b)!=(0,0)] if self.block else []
        ids={b:i for i,b in enumerate(self.blocks)}
        self.block_ids=np.asarray([ids.get(tuple(sorted((int(self.labels[i]),int(self.labels[j])))),-1) for i,j in self.pairs],dtype=int)
        self.lambda_u=float(config.get("lambda_u",1.0)); self.lambda_k=float(config.get("lambda_k",1.0))
        if min(self.lambda_u,self.lambda_k)<0: raise ValueError("Regularization must be nonnegative")
        self.dimension=1+(self.n if self.degree else 0)+len(self.blocks)
        self.block_multiplicity=np.asarray([1.0 if a==b else 2.0 for a,b in self.blocks])
        self.maxiter=int(config.get("mstep_maxiter",200))
        self.parameter_bound=float(config.get("parameter_bound",20.0))

    def unpack(self,x):
        alpha=float(x[0]); offset=1
        if self.degree:
            u=np.asarray(x[offset:offset+self.n],dtype=float).copy(); offset+=self.n
            means=np.bincount(self.labels,weights=u,minlength=self.groups)/np.maximum(1,self.group_sizes)
            u-=means[self.labels]
        else: u=np.zeros(self.n)
        k=np.asarray(x[offset:],dtype=float) if self.block else np.zeros(0)
        return alpha,u,k

    def logits(self,x):
        alpha,u,k=self.unpack(x)
        values=np.full(len(self.pairs),alpha)
        if self.degree: values+=u[self.ii]+u[self.jj]
        if self.block and len(k):
            active=self.block_ids>=0
            values[active]+=k[self.block_ids[active]]
        return values

    def penalty(self,x):
        _,u,k=self.unpack(x)
        return float(.5*self.lambda_u*(u@u)+.5*self.lambda_k*np.sum(self.block_multiplicity*k*k))

    def objective_gradient(self,x,d):
        logits=self.logits(x); rho=expit(logits); residual=d-rho
        value=float(np.dot(d,logits)-np.logaddexp(0,logits).sum()-self.penalty(x))
        gradient=np.zeros(self.dimension); gradient[0]=residual.sum(); offset=1
        _,u,k=self.unpack(x)
        if self.degree:
            gu=np.bincount(self.ii,weights=residual,minlength=self.n)+np.bincount(self.jj,weights=residual,minlength=self.n)-self.lambda_u*u
            group_mean=np.bincount(self.labels,weights=gu,minlength=self.groups)/np.maximum(1,self.group_sizes)
            gu-=group_mean[self.labels]
            gradient[offset:offset+self.n]=gu; offset+=self.n
        if self.block and len(k):
            active=self.block_ids>=0
            gradient[offset:]=np.bincount(self.block_ids[active],weights=residual[active],minlength=len(k))-self.lambda_k*self.block_multiplicity*k
        return -value,-gradient

    def fit(self,d,x0=None):
        d=np.asarray(d,dtype=float)
        if d.shape!=(len(self.pairs),) or not np.isfinite(d).all() or np.any((d<0)|(d>1)):
            raise ValueError("Expected dyad indicators must lie in [0,1]")
        if x0 is None:
            x0=np.zeros(self.dimension)
            density=float(d.mean()) if len(d) else .5
            density=float(np.clip(density,1e-8,1-1e-8))
            x0[0]=math.log(density)-math.log1p(-density)
        bounds=[(-30.,30.)]+[(-self.parameter_bound,self.parameter_bound)]*(self.dimension-1)
        fitted=minimize(self.objective_gradient,x0,args=(d,),method="L-BFGS-B",jac=True,bounds=bounds,options={"maxiter":self.maxiter,"ftol":1e-11,"gtol":1e-7})
        x=np.asarray(fitted.x)
        return x,{"success":bool(fitted.success),"status":int(fitted.status),"message":str(fitted.message),"iterations":int(fitted.nit),"q":float(-fitted.fun),"gradient_norm":float(np.linalg.norm(fitted.jac)),"all_pairs":len(self.pairs),"bounds":{"intercept":[-30,30],"raw_effects":[-self.parameter_bound,self.parameter_bound]}}

    def probabilities(self,x):
        return dict(zip(self.pairs,map(float,expit(self.logits(x)))))


def fit_logistic_background(graph, expected_dyads, model="degree", config=None, initial=None):
    """One all-pair concave M-step, useful for independent gradient tests."""
    engine=_LogisticModel(graph,model,dict(config or {}))
    d=[expected_dyads[a] for a in engine.pairs] if isinstance(expected_dyads,dict) else expected_dyads
    x,diagnostics=engine.fit(d,initial)
    alpha,u,k=engine.unpack(x)
    diagnostics.update({"alpha":alpha,"u":u.tolist(),"block_coefficients":{str(a):float(b) for a,b in zip(engine.blocks,k)},"partition":engine.labels.tolist(),"partition_kind":engine.partition_kind,"penalty":engine.penalty(x)})
    return engine.probabilities(x),x,diagnostics


def _public_prior(n,max_order,config):
    supplied=config.get("pi")
    degrees=config.get("prior_expected_degree",1.0)
    probabilities={}
    shapes={}
    scale=float(config.get("prior_strength_scale",1.0))
    if scale<=0: raise ValueError("prior_strength_scale must be positive")
    for k in range(3,min(n,max_order)+1):
        opportunities=math.comb(n-1,k-1)
        degree=float(degrees.get(k,degrees.get(str(k),1.0))) if isinstance(degrees,dict) else float(degrees)
        if not math.isfinite(degree) or degree <= 0:
            raise ValueError("Public expected high-order degree must be positive and finite")
        p0=degree/opportunities
        if not 0<p0<1:
            # Very small n may not admit default degree=1 as an interior prior.
            # The bounded prior is explicit in diagnostics, not silently a truth fit.
            p0=float(np.clip(p0,float(config.get("pi_epsilon",1e-8)),1-float(config.get("pi_epsilon",1e-8))))
        strength=scale*opportunities
        shapes[k]=(p0*strength,(1-p0)*strength)
        value=(supplied.get(k,supplied.get(str(k),p0)) if isinstance(supplied,dict) else supplied) if supplied is not None else p0
        value=float(value)
        if not 0<value<1: raise ValueError("Fitting uses an interior public high-order prior")
        probabilities[k]=value
    return probabilities,shapes


def _pi_prior(pi,shapes):
    return sum((a-1)*math.log(pi[k])+(b-1)*math.log1p(-pi[k]) for k,(a,b) in shapes.items())


def _update_pi(n,max_order,tau,shapes,epsilon):
    updated={}; diagnostics={}
    for k in range(3,min(n,max_order)+1):
        a,b=shapes[k]; count=sum(p for e,p in tau.items() if len(e)==k)
        universe=math.comb(n,k)
        aa=count+a-1; bb=universe-count+b-1
        if aa>0 and bb>0:
            p=float(np.clip(aa/(aa+bb),epsilon,1-epsilon)); kind="bounded_MAP_interior"
        else:
            candidates=(epsilon,1-epsilon)
            p=max(candidates,key=lambda v:aa*math.log(v)+bb*math.log1p(-v)); kind="bounded_MAP_boundary"
        updated[k]=p; diagnostics[str(k)]={"posterior_expected_count":float(count),"full_universe_count":universe,"a":a,"b":b,"update":kind}
    return updated,diagnostics


def _initial_dyads(graph,kind,pi,max_order,rng,max_candidates):
    truth_free={a:float(a in graph.edges) for a in all_pairs(graph.n)}
    if kind=="no_high": return truth_free
    index=enumerate_candidates(graph,max_order=max_order,max_candidates=max_candidates)
    if kind=="greedy":
        selected=[]; covered=set()
        for e in sorted(index.candidates,key=lambda e:(-len(e),e)):
            pairs=set(pairs_of(e))
            if pairs-covered:
                selected.append(e); covered.update(pairs)
    elif kind=="prior":
        selected=[e for e in index.candidates if rng.random()<pi[len(e)]]
        covered={a for e in selected for a in pairs_of(e)}
    else: raise ValueError(f"Unknown truth-free initialization: {kind}")
    for a in covered: truth_free[a]=0.0
    return truth_free


def fit_background(graph,model="degree",max_order=3,config=None,rng=None):
    """Graph-only fixed-partition regularized MCEM with honest stopping status.

    All calls, including multi-start runs, obey a single wall-clock budget.
    Exact runs select by marginal evidence plus parameter priors. Mixed/Gibbs
    runs select by a declared best-state joint-density proxy, not fake evidence.
    """
    config=dict(config or {}); rng=np.random.default_rng() if rng is None else rng
    start=time.perf_counter(); deadline=start+float(config.get("time_limit",120.0))
    engine=_LogisticModel(graph,model,config)
    initial_pi,shapes=_public_prior(graph.n,max_order,config)
    learn=bool(config.get("learn_pi",False))
    outer=int(config.get("outer_iterations",20)); required=int(config.get("stable_iterations",3)); tolerance=float(config.get("tolerance",1e-3))
    if min(outer,required)<1: raise ValueError("Outer/stable iteration budgets must be positive")
    starts=config.get("initializations",["no_high","greedy","prior"])
    if isinstance(starts,str): starts=[starts]
    if not starts: raise ValueError("At least one initialization is required")
    inference=dict(config.get("inference",{}))
    inference.setdefault("exact_limit",18); inference.setdefault("chains",4); inference.setdefault("burn_in",100); inference.setdefault("samples",200)
    max_candidates=int(inference.get("max_candidates",100000))
    runs=[]; candidates=[]
    for initialization in starts:
        if time.perf_counter()>=deadline: break
        d0=_initial_dyads(graph,initialization,initial_pi,max_order,rng,max_candidates)
        theta,mstep=engine.fit([d0[a] for a in engine.pairs]); pi=dict(initial_pi)
        logs=[]; previous=None; stable=0; status="max_iterations"; last=None
        for iteration in range(outer+1):
            remaining=deadline-time.perf_counter()
            if remaining<=0: status="time_limit"; break
            local_config=dict(inference); local_config["time_limit"]=min(remaining,float(inference.get("time_limit",remaining)))
            rho=engine.probabilities(theta)
            try: post=posterior(graph,rho,pi,max_order,local_config,rng)
            except InferenceTimeout:
                status="time_limit"; break
            penalty=engine.penalty(theta)
            prior=_pi_prior(pi,shapes) if learn else 0.0
            evidence=post.log_evidence-penalty+prior if post.log_evidence is not None else None
            proxy=full_log_score(graph,{e for e in post.feasible_edges if len(e)>=3},rho,pi,max_order)-penalty+prior
            last=(dict(rho),dict(pi),post,theta.copy(),evidence,proxy)
            entry={"iteration":iteration,"log_evidence_plus_prior":evidence,"best_state_joint_proxy":float(proxy),"background_penalty":penalty,"pi":dict(pi),"inference_status":post.diagnostics["status"],"inference_kind":post.diagnostics["inference_kind"],"preceding_mstep":mstep}
            if previous is not None and evidence is not None and previous[1] is not None:
                entry["exact_evidence_change"]=float(evidence-previous[1])
                entry["exact_evidence_monotone"]=bool(evidence>=previous[1]-1e-8)
            if previous is not None:
                old_theta,old_evidence,old_pi=previous
                change=float(np.linalg.norm(theta-old_theta)/max(1.0,np.linalg.norm(old_theta)))
                pi_change=max((abs(pi[k]-old_pi[k])/max(1e-8,old_pi[k]) for k in pi),default=0.)
                entry["relative_parameter_change"]=max(change,pi_change)
                stable=stable+1 if max(change,pi_change)<tolerance else 0
            logs.append(entry)
            if post.diagnostics["status"] in ("time_limit","truncated"):
                status="inference_"+post.diagnostics["status"]; break
            if stable>=required:
                status="engineering_converged"; break
            if iteration==outer: break
            expected=np.asarray([post.dyad_prob[a] for a in engine.pairs])
            previous=(theta.copy(),evidence,dict(pi))
            qold=-engine.objective_gradient(theta,expected)[0]
            theta,mstep=engine.fit(expected,theta)
            mstep["q_change_same_estep"]=float(mstep["q"]-qold)
            if learn:
                pi,prior_diagnostics=_update_pi(graph.n,max_order,post.higher_prob,shapes,float(config.get("pi_epsilon",1e-8)))
                mstep["pi_update"]=prior_diagnostics
        record={"initialization":initialization,"status":status,"iterations":max(0,len(logs)-1),"trace":logs,"converged":status=="engineering_converged"}
        runs.append(record)
        if last is not None: candidates.append((last,record))
        if status=="time_limit": break
    if not candidates:
        raise InferenceTimeout("Background budget expired before a matched parameter/posterior result was available")
    all_exact=all(last[4] is not None for last,_ in candidates)
    selection="marginal_log_evidence_plus_parameter_prior" if all_exact else "best_state_joint_density_proxy_not_evidence"
    last,best_record=max(candidates,key=lambda item:item[0][4] if all_exact else item[0][5])
    rho,pi,post,theta,evidence,proxy=last
    alpha,u,k=engine.unpack(theta)
    diagnostics={"status":best_record["status"],"converged":best_record["converged"],"model":model,"inference":"regularized_empirical_Bayes_MCEM" if post.log_evidence is None else "regularized_empirical_Bayes_exact_EM","parameter_uncertainty_integrated":False,"learn_pi":learn,"pi_initial":initial_pi,"pi_prior_shapes":shapes,"pi_denominator":"full binomial(n,k) universe","initialization_selection":selection,"selected_initialization":best_record["initialization"],"initializations_requested":list(starts),"initializations_completed":len(candidates),"runs":runs,"partition":engine.labels.tolist(),"partition_kind":engine.partition_kind,"partition_updated":False,"alpha":alpha,"u":u.tolist(),"block_coefficients":{str(a):float(b) for a,b in zip(engine.blocks,k)},"all_pair_count":len(engine.pairs),"negative_pairs_included":True,"wall_seconds":time.perf_counter()-start,"log_evidence_plus_prior":evidence,"best_state_joint_proxy":float(proxy),"stopping_rule":{"relative_parameter_tolerance":tolerance,"consecutive_iterations":required,"is_convergence_proof":False},"mstep_constraints":"center u within each fixed community; K_(0,0)=0; bounded effects; ridge regularization"}
    diagnostics["mstep_failure_count"] = sum(not step["preceding_mstep"]["success"] for run in runs for step in run["trace"])
    diagnostics["small_n_prior_boundary_policy"] = "Public expected-degree prior means at 0/1 are regularized to [pi_epsilon,1-pi_epsilon]; actual pi_initial and Beta shapes are recorded"
    return FitResult(rho,pi,post,diagnostics)
