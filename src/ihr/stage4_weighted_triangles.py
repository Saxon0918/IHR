"""External-neighborhood weighted triangle statistics and finite moments.

The general Gaussian integral costs O(Q**4), never a Q**4 temporary array.
Multiple m share the H tensor slices and their derivatives. Weights are graph
statistics, not hyperedge posterior probabilities. Truth is evaluation-only.
"""
from __future__ import annotations

import math
import numpy as np

from .data import Graph, Hypergraph, project
from .stage4_bounded_moments import (_integer,_ms,_parameters,_distribution,
    _normal_rule,_pair_background,_q_power,_q_power_db,_combination_ratio)
from .stage4_bounded_moments import _numerical_metadata


def _triangle_external_sizes(graph):
    if not isinstance(graph,Graph): raise TypeError("Expected a Graph, not latent truth")
    if graph.n<3: raise ValueError("Weighted triangles require n>=3")
    masks=[0]*graph.n
    for i,j in graph.edges:masks[i]|=1<<j;masks[j]|=1<<i
    for i in range(graph.n):
        right=masks[i]&~((1<<(i+1))-1)
        while right:
            j=(right&-right).bit_length()-1;right&=right-1
            common=masks[i]&masks[j]&~((1<<(j+1))-1)
            while common:
                k=(common&-common).bit_length()-1;common&=common-1
                external=(masks[i]|masks[j]|masks[k])&~((1<<i)|(1<<j)|(1<<k))
                yield (i,j,k),external.bit_count()


def observed_weighted_triangle_moments(graph, ms, return_candidate_weights=False):
    if not isinstance(graph,Graph): raise TypeError("Expected a Graph, not latent truth")
    if graph.n<3: raise ValueError("Weighted triangles require n>=3")
    ms=_ms(ms,graph.n-3);N=graph.n-3
    cache={m:[_combination_ratio(N,L,m) for L in range(N+1)] for m in set(ms)}
    totals=np.zeros(len(ms));rows=[];count=0
    for edge,L in _triangle_external_sizes(graph):
        values=[cache[m][L] for m in ms]
        totals+=values;count+=1
        if return_candidate_weights:rows.append({"edge":edge,"external_neighbor_count":L,"weights":values})
    totals*=3/graph.n
    for j,m in enumerate(ms):
        if m==0:totals[j]=3*count/graph.n
    result={"ms":list(ms),"total":totals,"triangle_count":count,"N":N,
            "statistic":"C_m","weight_is_posterior":False,"truth_used":False}
    if return_candidate_weights:result["candidate_weights"]=rows
    return result


def observed_weighted_triangles(graph,m,return_candidate_weights=False):
    result=observed_weighted_triangle_moments(graph,[m],return_candidate_weights)
    if not return_candidate_weights:return float(result["total"][0])
    result.update(m=result.pop("ms")[0],total=float(result["total"][0]))
    for row in result["candidate_weights"]:row["weight"]=row.pop("weights")[0]
    return result


def _weighted_kernel(n,alpha,effects,weights,b,ms,effect_derivative=None):
    K=math.comb(n-1,2);N=n-3;pi=b/K
    D,_,dD=_pair_background(alpha,effects,effect_derivative)
    unique=tuple(dict.fromkeys(ms));positions={m:j for j,m in enumerate(unique)}
    size=len(unique);S0=np.zeros(size);S1=np.zeros(size)
    dS0=np.zeros((size,2));dS1=np.zeros((size,3))
    w2=weights[:,None]*weights[None,:]
    roots=np.sqrt(w2)
    matrices={}
    for m in unique:
        d=N-m
        # Missing probability is formed directly from its stable background D.
        survival=_q_power(pi,d)
        R=-np.expm1(np.log(D,where=D>0,out=np.full_like(D,-math.inf))+
                    (0. if d==0 else -math.inf if pi==1 else d*math.log1p(-pi)))
        dR=None
        if effect_derivative is not None:
            dR=[-dD[0]*survival,-dD[1]*survival,
                D*d*_q_power(pi,d-1)/K if d else np.zeros_like(D)]
        matrices[m]=(R,dR)
        if m==0:
            j=positions[m];S0[j]=1.
            A=R*roots;A2=A@A;S1[j]=float(np.sum(A2*A))
            if dR is not None:dS1[j]=[3*float(np.sum(A2*dm*roots)) for dm in dR]
    positive=[m for m in unique if m>0]
    if positive:
        for a,wa in enumerate(weights):
            weighted=D*(weights*D[a])[None,:]
            H=weighted@D.T
            if np.any(H>1+1e-12) or np.any(H<0):raise ArithmeticError("Invalid nonnegative H quadrature sum")
            # Repair only floating-point excursions of a probability sum.
            H=np.minimum(H,1.)
            dH=None
            if effect_derivative is not None:
                dH=[]
                for dm in dD:
                    T=(dm*(weights*D[a])[None,:])@D.T
                    dH.append(T+T.T+(D*(weights*dm[a])[None,:])@D.T)
            for m in positive:
                j=positions[m];R,dR=matrices[m]
                P=R[a,:,None]*R[a,None,:]*R
                Hp=H**m
                S0[j]+=wa*float(np.sum(w2*Hp))
                S1[j]+=wa*float(np.sum(w2*Hp*P))
                if dH is not None:
                    coeff=m*H**(m-1)
                    for t in range(3):
                        rp=dR[t]
                        dp=rp[a,:,None]*R[a,None,:]*R+R[a,:,None]*rp[a,None,:]*R+R[a,:,None]*R[a,None,:]*rp
                        dhp=coeff*dH[t] if t<2 else 0.
                        dS1[j,t]+=wa*float(np.sum(w2*(dhp*P+Hp*dp)))
                        if t<2:dS0[j,t]+=wa*float(np.sum(w2*dhp))
    true=np.zeros(size);false=np.zeros(size);retention=np.zeros(size)
    jt=np.zeros((size,3));jf=np.zeros((size,3));numerical={}
    for m,j in positions.items():
        F=3*m*N-3*math.comb(m,2)
        qF=_q_power(pi,F);qF1=_q_power(pi,F+1)
        retention[j]=qF*S0[j]
        true[j]=b*retention[j];false[j]=K*qF1*S1[j]
        positive_H=not (alpha==math.inf and m>0)
        positive_P=alpha!=-math.inf or (pi>0 and N-m>0)
        true_positive=bool(b>0 and not (pi==1 and F>0) and positive_H)
        false_positive=bool(pi<1 and positive_H and positive_P)
        true_factor_underflow=bool(0<pi<1 and F>0 and qF==0)
        false_factor_underflow=bool(0<pi<1 and qF1==0)
        H_underflow=bool(positive_H and S0[j]==0)
        false_integral_underflow=bool(positive_H and positive_P and S1[j]==0)
        coefficient_underflow=bool(qF>0 and positive_H and retention[j]==0)
        true_mass_underflow=bool(true_positive and true[j]==0)
        false_mass_underflow=bool(false_positive and false[j]==0)
        zero_support=bool((m>0 and (pi==1 or alpha==math.inf)) or (pi==0 and alpha==-math.inf))
        numerical[m]={"m":m,"true_factor_underflow":true_factor_underflow,
            "false_factor_underflow":false_factor_underflow,"missing_integral_underflow":H_underflow,
            "false_integral_underflow":false_integral_underflow,
            "true_coefficient_underflow":coefficient_underflow,
            "true_mass_underflow":true_mass_underflow,"false_mass_underflow":false_mass_underflow,
            "underflow":any((true_factor_underflow,false_factor_underflow,H_underflow,
                false_integral_underflow,coefficient_underflow,true_mass_underflow,false_mass_underflow)),
            "exact_zero_support":zero_support,"exact_zero_true_mass":not true_positive,
            "exact_zero_false_mass":not false_positive,
            "ratio_undefined_reason":None if true[j]>0 else "numerical_underflow" if true_positive
                else "zero_support_event" if zero_support else "no_true_mass_b_zero" if b==0 else "zero_true_mass"}
        if effect_derivative is not None:
            jt[j,:2]=b*qF*dS0[j]
            jt[j,2]=(qF+b*_q_power_db(pi,F,K))*S0[j]
            jf[j,:2]=K*qF1*dS1[j,:2]
            jf[j,2]=K*(_q_power_db(pi,F+1,K)*S1[j]+qF1*dS1[j,2])
    take=[positions[m] for m in ms]
    total=true+false
    result={"ms":list(ms),"total":total[take],"true":true[take],"false":false[take],
        "true_retention":retention[take] if b>0 else [None]*len(ms),
        "true_retention_coefficient":retention[take],
        "false_true_ratio":[float(false[j]/true[j]) if true[j]>0 else None for j in take],
        "exact_finite_model_moment":True,"statistic":"C_m","integration_time_order":"Q^4 for m>0; Q^3 for m=0",
        "integration_memory_order":"Q^2 streaming slices plus per-m R/dR matrices", "gradient_coordinates":["alpha","tau","b"] if effect_derivative is not None else None,
        **_numerical_metadata([numerical[m] for m in ms])}
    if effect_derivative is not None:
        result["jacobian"]={"total":(jt+jf)[take],"true":jt[take],"false":jf[take]}
    else:result["jacobian"]=None
    return result


def population_weighted_triangle_moments(n,alpha,tau,b,ms,quadrature_order=32,*,return_jacobian=False):
    n,alpha,tau,b,_=_parameters(n,alpha,tau,b);ms=_ms(ms,n-3)
    effects,weights,dz=_normal_rule(alpha,tau,quadrature_order)
    result=_weighted_kernel(n,alpha,effects,weights,b,ms,dz if return_jacobian else None)
    result.update(quadrature_order=quadrature_order,effective_quadrature_nodes=len(weights))
    return result


def population_weighted_triangle_moment(n,alpha,tau,b,m,quadrature_order=32,*,return_jacobian=False):
    result=population_weighted_triangle_moments(n,alpha,tau,b,[m],quadrature_order,return_jacobian=return_jacobian)
    for key in ("total","true","false","true_retention","true_retention_coefficient","false_true_ratio"):
        result[key]=result[key][0]
    result["m"]=result.pop("ms")[0]
    if result["jacobian"] is not None:result["jacobian"]={k:v[0] for k,v in result["jacobian"].items()}
    return result


def population_weighted_triangle_moment_jacobian(n,alpha,tau,b,m,quadrature_order=32):
    return population_weighted_triangle_moment(n,alpha,tau,b,m,quadrature_order,return_jacobian=True)


def population_weighted_triangle_moments_discrete(n,alpha,effects,weights,b,ms):
    n,alpha,_,b,_=_parameters(n,alpha,0.,b);effects,weights=_distribution(effects,weights)
    return _weighted_kernel(n,alpha,effects,weights,b,_ms(ms,n-3))


def evaluate_weighted_triangle_masses(graph,truth,ms):
    """Explicit evaluation-only decomposition using true triples; never a fitter."""
    if not isinstance(truth,Hypergraph):raise TypeError("Evaluation requires explicit Hypergraph truth")
    if not isinstance(graph,Graph):raise TypeError("Evaluation requires an observed Graph")
    if truth.n!=graph.n or any(len(e)>3 for e in truth.edges):raise ValueError("Evaluation requires matching 2/3-order truth")
    if project(truth)[0]!=graph:raise ValueError("Truth projection differs from the observed graph")
    observed=observed_weighted_triangle_moments(graph,ms,True)
    true_edges={e for e in truth.edges if len(e)==3};true=np.zeros(len(observed["ms"]));false=np.zeros(len(observed["ms"]))
    for row in observed["candidate_weights"]:
        if row["edge"] in true_edges:true+=row["weights"]
        else:false+=row["weights"]
    true=3*true/graph.n;false=3*false/graph.n;total=observed["total"]
    return {"ms":observed["ms"],"total":total,"true":true,"false":false,
        "true_triangle_count":len(true_edges),"triangle_count":observed["triangle_count"],
        "true_retention":true/(3*len(true_edges)/graph.n) if true_edges else [None]*len(true),
        "weighted_precision":[float(t/(t+f)) if t+f>0 else None for t,f in zip(true,false)],
        "information_regime":"evaluation_truth_only","weights_are_posterior_probabilities":False}


def evaluate_weighted_triangle_mass(graph,truth,m):
    result=evaluate_weighted_triangle_masses(graph,truth,[m])
    for key in ("total","true","false","true_retention","weighted_precision"):result[key]=result[key][0]
    result["m"]=result.pop("ms")[0]
    return result
