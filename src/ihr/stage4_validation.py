"""Independent streamed finite references for Stage4 S0; no fitted estimators.

The reference below constructs D/Z states and graph-marked subsets directly.
It does not use tested coverage, A/C formulas, or observed statistic functions.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations, product
import math
import time

import numpy as np
from scipy.special import expit

from .data import Graph, all_pairs


@lru_cache(maxsize=4)
def _finite_tables(n, array_budget_bytes=268435456):
    if n not in (3, 4, 5):
        raise ValueError("Complete reference supports n=3,4,5 only")
    pairs = all_pairs(n); triples = tuple(combinations(range(n), 3))
    nd, nz = 1 << len(pairs), 1 << len(triples)
    # Includes true-mass lookups, codes, probabilities and temporary contraction.
    estimate = nd*nz*(24*(n-2)+2+32) + nd*len(triples)*(n-2)*8
    if estimate > array_budget_bytes:
        raise ValueError("Independent reference array budget exceeded")
    dbits = ((np.arange(nd)[:, None] >> np.arange(len(pairs))) & 1).astype(bool)
    zbits = ((np.arange(nz)[:, None] >> np.arange(len(triples))) & 1).astype(bool)
    triple_masks = np.array([sum(1 << pairs.index(a) for a in combinations(e, 2)) for e in triples], dtype=np.uint16)
    projection = np.zeros(nz, dtype=np.uint16)
    for j, mask in enumerate(triple_masks):
        projection |= zbits[:, j].astype(np.uint16)*mask
    gcodes = projection[:, None] | np.arange(nd, dtype=np.uint16)[None, :]
    A = np.zeros((nd, n)); C = np.zeros((nd, n-2))
    candidate = np.zeros((nd, len(triples), n-2))
    for code, bits in enumerate(dbits):
        edge_set = {a for a, bit in zip(pairs, bits) if bit}
        for m in range(n):
            marked = 0; all_marked = n*math.comb(n-1, m)
            for i in range(n):
                for B in combinations([j for j in range(n) if j != i], m):
                    marked += all(tuple(sorted((i,j))) not in edge_set for j in B)
            A[code,m] = marked/all_marked
        for j,e in enumerate(triples):
            if not all(a in edge_set for a in combinations(e,2)):
                continue
            outside = sorted(set(range(n))-set(e))
            for m in range(n-2):
                # Literal averaging over marked sets, not the combination ratio.
                successful = sum(all(tuple(sorted((i,v))) not in edge_set for i in e for v in B)
                                 for B in combinations(outside,m))
                candidate[code,j,m] = successful/math.comb(n-3,m)
        C[code] = 3/n*candidate[code].sum(axis=0)
    true_lookup = np.zeros((nz, nd, n-2))
    for j in range(len(triples)):
        true_lookup += zbits[:,j,None,None]*candidate[gcodes,j,:]*(3/n)
    # Fixed local event e=012, B starts at 3. Its probability is proportional
    # to C_m, but computed here by individual graph events.
    local_events = np.zeros((nd,n-2),bool)
    for code,bits in enumerate(dbits):
        es={a for a,bit in zip(pairs,bits) if bit}
        for m in range(n-2):
            local_events[code,m] = all(a in es for a in combinations((0,1,2),2)) and all(
                tuple(sorted((i,v))) not in es for i in (0,1,2) for v in range(3,3+m))
    return {"pairs":pairs,"triples":triples,"dbits":dbits,"zbits":zbits,
        "gcodes":gcodes,"A":A,"C":C,"true_lookup":true_lookup,
        "local_events":local_events,"estimated_array_bytes":estimate}


def exact_discrete_reference(n, alpha, effects, effect_probabilities, pi, *,
                             max_states=33554432, array_budget_bytes=268435456):
    effects=np.asarray(effects,float); ew=np.asarray(effect_probabilities,float)
    if effects.ndim!=1 or effects.size==0 or ew.shape!=effects.shape or not np.isfinite(effects).all() or np.any(ew<0) or not np.isclose(ew.sum(),1,atol=1e-14,rtol=0):
        raise ValueError("Invalid finite effect distribution")
    if not math.isfinite(pi) or not 0<=pi<=1 or math.isnan(alpha):
        raise ValueError("Invalid alpha/pi")
    states=effects.size**n * (1 << (math.comb(n,2)+math.comb(n,3)))
    if states>max_states:
        raise ValueError("Independent reference state budget exceeded")
    t=_finite_tables(n,array_budget_bytes); db=t["dbits"]; zb=t["zbits"]
    zp=np.prod(np.where(zb,pi,1-pi),axis=1)
    G=np.zeros(len(db)); mass=0.; truth=np.zeros(n-2); local=np.zeros(n-2); local_true=np.zeros(n-2)
    for ix in product(range(len(effects)),repeat=n):
        U=effects[list(ix)]; up=float(np.prod(ew[list(ix)]))
        rho=expit(np.array([alpha+U[i]+U[j] for i,j in t["pairs"]]))
        dp=np.prod(np.where(db,rho,expit(-np.array([alpha+U[i]+U[j] for i,j in t["pairs"]]))),axis=1)
        joint=zp[:,None]*dp[None,:]*up
        gp=np.bincount(t["gcodes"].ravel(),weights=joint.ravel(),minlength=len(db))
        G+=gp; mass+=float(joint.sum())
        truth+=np.einsum("ij,ijk->k",joint,t["true_lookup"])
        local+=gp@t["local_events"]
        local_true+=np.einsum("ij,ijk->k",joint*zb[:,0,None],t["local_events"][t["gcodes"]])
    total=G@t["C"]
    return {"n":n,"joint_states":states,"mass":mass,"graph_probabilities":G,
        "absence":G@t["A"],"total":total,"true":truth,"false":total-truth,
        "local_event":local,"local_true":local_true,
        "local_posterior":[float(x/y) if y>0 else None for x,y in zip(local_true,local)],
        "estimated_array_bytes":t["estimated_array_bytes"]}


def exact_probability_checks(config):
    from .stage4_bounded_moments import population_absence_moments_discrete
    from .stage4_weighted_triangles import population_weighted_triangle_moments_discrete
    tol=config["formula_absolute_tolerance"]; checks=[]
    for n in (3,4,5):
        cases=[("nonuniform_positive",-2.1,[-.6,.9],[.7,.3],.12),
               ("zero_effect",-2.1,[0.],[1.],.12),
               ("null",-2.1,[-.6,.9],[.7,.3],0.),
               ("all_triples",-2.1,[-.6,.9],[.7,.3],1.),
               ("zero_background",-math.inf,[-.6,.9],[.7,.3],.12),
               ("saturated_background",math.inf,[-.6,.9],[.7,.3],.12)]
        if n==5:
            cases=[("protocol_33554432",-2.,[-.6,.6],[.5,.5],.09)]
        for name,alpha,u,w,pi in cases:
            started=time.perf_counter()
            ref=exact_discrete_reference(n,alpha,u,w,pi,max_states=config["exact_max_states"],array_budget_bytes=config["exact_array_budget_bytes"])
            b=pi*math.comb(n-1,2)
            A=population_absence_moments_discrete(n,alpha,u,w,b,list(range(n)))
            C=population_weighted_triangle_moments_discrete(n,alpha,u,w,b,list(range(n-2)))
            errors={"A":float(np.max(np.abs(np.array(A["values"])-ref["absence"]))) }
            errors.update({k:float(np.max(np.abs(np.array(C[k])-ref[k]))) for k in ("total","true","false")})
            ratioerrors=[]
            for m in range(n-2):
                if ref["local_event"][m]>0:
                    ratioerrors.append(abs(ref["local_posterior"][m]-C["true"][m]/C["total"][m]))
            errors["local_posterior"]=max(ratioerrors,default=0.)
            harris=True
            if 0<pi<1 and C["true"][0]>0:
                baseline=C["false"][0]/C["true"][0]
                harris=all(C["true"][m]<=0 or C["false"][m]/C["true"][m]<=baseline+tol for m in range(n-2))
            # Full graph distribution is deliberately stored only for small n.
            ref.pop("graph_probabilities")
            checks.append({"case":name,"n":n,"alpha":alpha,"background_endpoint":("zero" if alpha==-math.inf else "one" if alpha==math.inf else None),
                "effects":u,"effect_probabilities":w,"pi":pi,"reference":ref,"formula_A":A,"formula_C":C,
                "errors":errors,"harris_ratio_passed":harris,"wall_seconds":time.perf_counter()-started,
                "passed":max(errors.values())<=tol and abs(ref["mass"]-1)<=tol and harris})
    return {"status":"passed" if all(c["passed"] for c in checks) else "failed","checks":checks}


def motif_checks(config):
    from .stage4_motifs import triad_coverage_count, conditional_motif_probability
    tol=config["formula_absolute_tolerance"];checks=[]
    for n in (3,4,5):
        pairs=all_pairs(n); triples=tuple(combinations(range(n),3));max_error=0
        for bits in product((0,1),repeat=len(pairs)):
            F={a for a,bit in zip(pairs,bits) if bit}
            direct=sum(any(a in F for a in combinations(e,2)) for e in triples)
            max_error=max(max_error,abs(direct-triad_coverage_count(n,F)))
        checks.append({"check":"coverage_all_subsets","n":n,"subsets":2**len(pairs),"maximum_error":max_error,"passed":max_error==0})
    for n in (3,4):
        tab=_finite_tables(n);pairs=tab["pairs"]
        u=np.linspace(-.8,.9,n);rho={a:float(expit(-1.7+u[a[0]]+u[a[1]])) for a in pairs}
        dp=np.prod(np.where(tab["dbits"],list(rho.values()),1-np.array(list(rho.values()))),axis=1)
        for pi in (0.,.12,1.):
            zp=np.prod(np.where(tab["zbits"],pi,1-pi),axis=1)
            gp=np.bincount(tab["gcodes"].ravel(),weights=(zp[:,None]*dp).ravel(),minlength=len(dp))
            max_error=0.; bad=[];statuses={};max_roundoff=0.;max_range=0.
            for state in product((0,1,2),repeat=len(pairs)):
                pres={a for a,x in zip(pairs,state) if x==1};absent={a for a,x in zip(pairs,state) if x==2}
                event=np.ones(len(dp),bool)
                for j,x in enumerate(state):
                    if x: event &= (tab["dbits"][:,j] if x==1 else ~tab["dbits"][:,j])
                exact=float(gp[event].sum());ans=conditional_motif_probability(n,pres,absent,rho,pi)
                statuses[ans["status"]]=statuses.get(ans["status"],0)+1
                max_roundoff=max(max_roundoff,ans["absolute_roundoff_indicator"])
                max_range=max(max_range,ans["range_error"])
                error=abs(ans["probability"]-exact);max_error=max(max_error,error)
                if error>tol:bad.append({"state":state,"error":error})
            checks.append({"check":"all_present_absent_unspecified_motifs","n":n,"pi":pi,"patterns":3**len(pairs),
                "maximum_error":max_error,"failures":bad,"status_counts":statuses,
                "maximum_absolute_roundoff_indicator":max_roundoff,"maximum_range_excursion":max_range,"passed":not bad})
    return {"status":"passed" if all(c["passed"] for c in checks) else "failed","checks":checks}


def gaussian_checks(config):
    from .stage4_bounded_moments import population_absence_moments
    from .stage4_weighted_triangles import population_weighted_triangle_moments
    from .pooled_moments import gaussian_quadrature
    checks=[];normal=[]
    for Q in config["quadrature_orders"]:
        z,w=gaussian_quadrature(Q)
        error=float(max(abs(w.sum()-1),abs(w@z),abs(w@(z*z)-1)))
        normal.append({"Q":Q,"normalization_first_second_moment_max_error":error,"passed":error<=config["formula_absolute_tolerance"]})
    for n,alpha,tau,b in ((3,-2.1,0.,0.),(5,-2.,.7,.3),(30,-3.5,1.5,1.),(100,-4.8,1.5,0.)):
        am=sorted(set([0,1,int(.3*(n-1)+.5)]));cm=sorted(set([0,int(.1*(n-3)+.5),n-3 if n<=5 else int(.2*(n-3)+.5)]))
        rows=[]
        for Q in config["quadrature_orders"]:
            a=population_absence_moments(n,alpha,tau,b,am,Q,return_jacobian=True)
            c=population_weighted_triangle_moments(n,alpha,tau,b,cm,Q,return_jacobian=True)
            vals=np.r_[a["values"],c["total"]];jac=np.vstack([a["jacobian"],c["jacobian"]["total"]])
            rows.append({"Q":Q,"values":vals,"jacobian":jac})
        fine=rows[-1];coarse=rows[-2];scales=np.r_[np.ones(len(am)),np.full(len(cm),5.)]
        qerror=float(np.max(np.abs(fine["values"]-coarse["values"])/scales))
        x=np.array([alpha,tau,b]);numerical=np.zeros_like(fine["jacobian"])
        for j in range(3):
            h=1e-5;dx=np.zeros(3);dx[j]=h
            def value(xx):
                return np.r_[population_absence_moments(n,*xx,am,fine["Q"],return_jacobian=False)["values"],
                    population_weighted_triangle_moments(n,*xx,cm,fine["Q"],return_jacobian=False)["total"]]
            numerical[:,j]=((value(x+dx)-value(x-dx))/(2*h) if x[j]>h or j==0 else
                             (-3*value(x)+4*value(x+dx)-value(x+2*dx))/(2*h))
        gerror=float(np.max(np.abs(numerical-fine["jacobian"])/np.maximum(1,np.abs(fine["jacobian"]))))
        checks.append({"n":n,"alpha":alpha,"tau":tau,"b":b,"A_ms":am,"C_ms":cm,"orders":rows,
            "quadrature_comparison_orders":[coarse["Q"],fine["Q"]],"quadrature_scaled_error":qerror,
            "gradient_scaled_error":gerror,"finite_difference":numerical,
            "passed":qerror<=config["quadrature_scaled_tolerance"] and gerror<=config["gradient_scaled_tolerance"]})
    return {"status":"passed" if all(c["passed"] for c in checks+normal) else "failed","checks":checks,"normal_rule_checks":normal}


def kernel_checks(config):
    from .stage4_parallel_null import (exact_transition_matrix, exact_parallel_rejection_probability,
        parallel_conditional_test, triangle_count, clear_transition_cache)
    from .stage4_weighted_triangles import observed_weighted_triangles
    checks=[];selected=[];tol=config["formula_absolute_tolerance"]
    for n in range(3,config["kernel_max_n_all_pools"]+1):
        pools={};pairs=all_pairs(n)
        for bits in product((0,1),repeat=len(pairs)):
            g=Graph(n,[a for a,bit in zip(pairs,bits) if bit]);deg=[0]*n
            for i,j in g.edges:deg[i]+=1;deg[j]+=1
            pools.setdefault(tuple(deg),[]).append(g)
        largest=None;maxerr=0.;size_sum=0
        for deg,graphs in pools.items():
            kernel=exact_transition_matrix(graphs[0],pool=graphs)
            K=kernel.matrix;size_sum+=len(graphs)
            err=max(np.max(abs(K.sum(axis=1)-1)),np.max(abs(K-K.T)),np.max(abs(K.mean(axis=0)-1/len(graphs))))
            for L in config["kernel_lengths"]:
                P=np.linalg.matrix_power(K,L)
                err=max(err,np.max(abs(P-P.T)),np.max(abs(P.sum(axis=1)-1)))
            maxerr=max(maxerr,float(err))
            if len(set(map(triangle_count,graphs)))>1 and (largest is None or len(graphs)>len(largest.graphs)):
                largest=kernel
        checks.append({"check":"all_labelled_degree_pools","n":n,"simple_graphs":size_sum,"degree_pools":len(pools),
            "all_graphs_enumerated":size_sum==2**len(pairs),"maximum_error":maxerr,
            "passed":size_sum==2**len(pairs) and maxerr<=tol})
        if largest is not None:selected.append(largest)
        clear_transition_cache()
    n=6;pairs=all_pairs(n);pool=[]
    for bits in product((0,1),repeat=len(pairs)):
        if sum(bits)!=6:continue
        deg=[0]*n
        for (i,j),bit in zip(pairs,bits):
            if bit:deg[i]+=1;deg[j]+=1
        if deg==config["kernel_n6_degree"]:
            pool.append(Graph(n,[a for a,bit in zip(pairs,bits) if bit]))
    kernel=exact_transition_matrix(pool[0],pool=pool);selected.append(kernel)
    checks.append({"check":"complete_n6_degree_two_pool","graphs":len(pool),"triangle_counts":{str(t):sum(triangle_count(g)==t for g in pool) for t in set(map(triangle_count,pool))},
        "diagnostics":kernel.diagnostics,"passed":len(pool)==70 and max(kernel.diagnostics[k] for k in ("row_sum_error","symmetry_error","uniform_stationarity_error"))<=tol})
    ranks=[];power_comparisons=[]
    for kernel in selected:
        for name,stat in (("triangles",triangle_count),("C1",lambda g:observed_weighted_triangles(g,1))):
            for L,B,delta in product(config["kernel_lengths"],config["kernel_replicates"],config["kernel_significance"]):
                ans=exact_parallel_rejection_probability(kernel.graphs[0],stat,L,B,delta,kernel=kernel)
                ranks.append({"n":kernel.graphs[0].n,"degrees":kernel.degree_sequence,"statistic":name,"L":L,"B":B,"alpha":delta,**ans})
                if name=="triangles" and B==9 and delta==.25:
                    scores=np.array([triangle_count(g) for g in kernel.graphs],float)
                    tilt=np.exp(scores-scores.max());tilt/=tilt.sum()
                    exact_p=np.array([np.mean(scores>=s) for s in scores])
                    power_comparisons.append({"n":kernel.graphs[0].n,"degrees":kernel.degree_sequence,"L":L,"B":B,"alpha":delta,
                        "alternative":"fixed_finite_pool_P(G) proportional exp(T(G)); technical reference only",
                        "exact_enumeration_null_rejection":float(np.mean(exact_p<=delta)),
                        "exact_enumeration_tilt_power":float(tilt@(exact_p<=delta)),
                        "parallel_tilt_power":float(tilt@ans["conditional_rejection_probabilities"]),
                        "new_generated_performance_graphs":0})
    # Tiny complete pool independent brute force over center, observation and B endpoints.
    tiny=[Graph(4,es) for es in (((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)))]
    tk=exact_transition_matrix(tiny[0],pool=tiny);P=tk.matrix;S=np.array([int((0,1) in g.edges) for g in tk.graphs]);brute=0.
    for y,x,z1,z2 in product(range(3),repeat=4):
        p=(1+int(S[z1]>=S[x])+int(S[z2]>=S[x]))/3
        if p<=1/3:brute+=P[y,x]*P[y,z1]*P[y,z2]/3
    binomial=exact_parallel_rejection_probability(tiny[0],lambda g:int((0,1) in g.edges),1,2,1/3,kernel=tk)
    checks.append({"check":"brute_parallel_branch_configurations","configurations":81,"brute_rejection_probability":brute,
        "binomial":binomial,"passed":abs(brute-binomial["rejection_probability"])<=tol})
    run=parallel_conditional_test(pool[0],triangle_count,5,9,np.random.default_rng(config["seed"]))
    count=run["step_counts"]
    checks.append({"check":"seeded_runtime_proposal_accounting","record":run,"passed":run["total_proposals"]==50 and
        count["proposals"]==sum(v for k,v in count.items() if k!="proposals")})
    constant=exact_parallel_rejection_probability(pool[0],lambda g:1.,5,9,.5,kernel=kernel)
    constant_run=parallel_conditional_test(pool[0],lambda g:1.,5,9,np.random.default_rng(config["seed"]+1))
    checks.append({"check":"constant_statistic_ties","exact":constant,"runtime":constant_run,
        "passed":constant["status"]=="complete" and constant["rejection_probability"]==0 and constant_run["p_value"]==1 and constant_run["equal_ties"]==9})
    checks.append({"check":"exact_rank_level_all_designs","designs":len(ranks),
        "maximum_level_excess":max([r["rejection_probability"]-r["alpha"] for r in ranks],default=0),
        "passed":all(r["status"]=="complete" and max(r["power_audit"].values())<=tol and r["rejection_probability"]<=r["alpha"]+tol for r in ranks)})
    clear_transition_cache()
    return {"status":"passed" if all(c["passed"] for c in checks) else "failed","checks":checks,"exact_rank_designs":ranks,
        "finite_pool_power_comparisons":power_comparisons,
        "research_detection_power_study_performed":False}
