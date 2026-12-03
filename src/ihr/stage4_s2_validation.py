"""Source-frozen S2a mathematical validation, separate from the test suite.

References are literal latent-state/marked-set sums, independent finite
differences and general-purpose constrained least squares. No calibration bank
or new study graph is simulated. Only a complete default run can pass Gate A.
"""
from __future__ import annotations

from itertools import combinations, product
import math
import time
import traceback

import numpy as np
from scipy.integrate import quad
from scipy.optimize import root, lsq_linear
from scipy.special import expit

from .io import content_hash


REPRESENTATIVE_POINTS=tuple({"n":n,"a":a,"v":v,"b":b} for n in (100,300)
    for a,v,b in ((2.,0.,0.),(5.,.25,1.),(5.,2.25,1.),(9.,6.25,4.),(2.,6.25,2.),(9.,0.,0.)))
SCALES=np.array([7.,70.,5.,1000.,1.,1.,5.,5.,5.])


def _error(actual,reference,scales=1.,*,atol=1e-10,rtol=0.):
    a,r=np.asarray(actual,float),np.asarray(reference,float)
    if a.shape!=r.shape:raise ValueError("Validation reference shapes differ")
    scale=np.asarray(scales,float)
    if a.ndim==2 and scale.ndim==1:scale=scale[:,None]
    difference=abs(a-r);scaled=difference/scale
    mixed=scaled/(atol+rtol*abs(r)/scale)
    finite=bool(np.isfinite(a).all() and np.isfinite(r).all())
    return {"max_absolute_error":float(np.max(difference,initial=0.)),
        "max_scaled_absolute_error":float(np.max(scaled,initial=0.)),
        "max_mixed_error_ratio":float(np.max(mixed,initial=0.)),
        "atol_scaled":atol,"rtol":rtol,"finite":finite,
        "passed":bool(finite and np.all(mixed<=1.))}


def _section(records,errors,**metadata):
    passed=all(e["passed"] for e in errors)
    return {"status":"passed" if passed else "failed","records":records,
        "maxerrors":{key:max((e[key] for e in errors),default=0.) for key in
            ("max_absolute_error","max_scaled_absolute_error","max_mixed_error_ratio")},
        "comparisons":len(errors),"failed_comparisons":sum(not e["passed"] for e in errors),**metadata}


def _literal_marked_matrix(graphs,n,am,cm):
    """Explicit marked-subset averages, independent of production A/C kernels."""
    values=[]
    for graph in graphs:
        neighbors=[set() for _ in range(n)]
        for i,j in graph.edges:neighbors[i].add(j);neighbors[j].add(i)
        triangles=[e for e in combinations(range(n),3) if all(a in graph.edges for a in combinations(e,2))]
        row=[]
        for m in am:
            hits=sum(all(j not in neighbors[i] for j in marked) for i in range(n)
                for marked in combinations([j for j in range(n) if j!=i],m))
            row.append(hits/(n*math.comb(n-1,m)))
        for m in cm:
            hits=sum(all(j not in neighbors[i] for i in edge for j in marked)
                for edge in triangles for marked in combinations([j for j in range(n) if j not in edge],m))
            row.append(3*hits/(n*math.comb(n-3,m)))
        values.append(row)
    return np.asarray(values,float)


def _small_reference(n,alpha,effects,weights,b):
    from .stage4_s1_exact import exact_discrete_distribution
    ref=exact_discrete_distribution(n,alpha,effects,weights,b/math.comb(n-1,2),
        max_states=1_000_000,time_limit=20.)
    am=list(range(n));cm=list(range(n-2))
    marked=_literal_marked_matrix(ref["graphs"],n,am,cm)
    return ref,am,cm,ref["graph_probabilities"]@marked


def validate_small_latent(config):
    from .pooled_moments import population_moments_discrete
    from .stage4_bounded_moments import population_absence_moments_discrete
    from .stage4_weighted_triangles import population_weighted_triangle_moments_discrete
    from .stage4_s2_population import population_selected_moments
    from .stage4_s2_geometry import absence_feasibility_bounds,uniform_two_moment_inverse,two_absence_inequalities
    records=[];errors=[]
    for n in (3,4):
        K=math.comb(n-1,2)
        cases=[(-1.2,[0.],[1.],b) for b in (0.,.2*K,K)]
        cases += [(-1.2,[-.4,.4],[.5,.5],.2*K),(-40.,[0.],[1.],0.)]
        for alpha,effects,weights,b in cases:
            ref,am,cm,marked=_small_reference(n,alpha,effects,weights,b)
            A=population_absence_moments_discrete(n,alpha,effects,weights,b,am)["values"]
            C=population_weighted_triangle_moments_discrete(n,alpha,effects,weights,b,cm)["total"]
            old=population_moments_discrete(n,alpha,effects,weights,b)
            checks={"old_four":_error(old,ref["mean"][:4],SCALES[:4]),
                "literal_A_C":_error(np.r_[A,C],marked,np.r_[np.ones(len(am)),np.full(len(cm),5.)]),
                "mass":_error(np.array(ref["mass"]),np.array(1.))}
            feasibility=None
            # q=0 is outside the positive-q derivation. At alpha=-40 the
            # missing mean rounds to one; that case audits positive tiny C,
            # rather than taking meaningless log bounds of rounded inputs.
            if b<K and alpha!=-40:
                feasibility=absence_feasibility_bounds(n,float(ref["mean"][0]),
                    {m:float(marked[j]) for j,m in enumerate(am) if m>0})
                good=bool(feasibility["feasible_necessary"] and
                    (feasibility["b_upper"] is None or b<=feasibility["b_upper"]+1e-9))
                checks["necessary_feasibility"]=_error(np.array(float(good)),np.array(1.))
            if len(effects)==1:
                selected=population_selected_moments(n,[alpha+math.log(n-1),0.,b],"ALL9",Q=32)
                checks["selected_uniform_nine"]=_error(selected["values"],ref["mean"],SCALES)
                if alpha!=-40 and 0<=b<K:
                    inverse=uniform_two_moment_inverse(n,float(ref["mean"][0]),float(marked[2]),2)
                    checks["uniform_inverse"]=_error(np.asarray(inverse["theta"]),np.array([alpha+math.log(n-1),0.,b]),atol=1e-9)
                    if n==4:
                        two=two_absence_inequalities(n,2,3,float(marked[2]),float(marked[3]),b)
                        checks["uniform_two_A_equality"]=_error(np.array(two["lower_log_slack"]),np.array(0.))
                if alpha==-40:
                    cidx=6
                    positive=ref["mean"][cidx]>0 and selected["values"][cidx]>0
                    checks["positive_tiny_triangle_support"]=_error(np.array(float(positive)),np.array(1.))
                    checks["relative_tiny_triangle"]=_error(np.array(selected["values"][cidx]/ref["mean"][cidx]),np.array(1.),atol=1e-10)
            errors.extend(checks.values())
            records.append({"n":n,"alpha":alpha,"effect_values":effects,"effect_probabilities":weights,"b":b,
                "enumerated_latent_states":ref["joint_states"],"graph_probability_hash":content_hash(ref["graph_probabilities"]),
                "mean_nine_reference":ref["mean"],"am":am,"cm":cm,"literal_marked_reference":marked,
                "feasibility":feasibility,"checks":checks})
    return _section(records,errors,reference="literal complete U/D/Z enumeration then direct marked subsets; n=3/4",
        numerical_checks_do_not_replace_Jensen_proof=True,latent_state_cap=1_000_000,
        n5_status="not_run: even constant-U D/Z enumeration has 2^20 states, above the frozen one-million-state cap")


def validate_heat_right(config):
    from .stage4_s2_population import population_selected_moments,_uniform_heat
    records=[];errors=[]
    for n in (3,4):
        alpha=-1.1;K=math.comb(n-1,2)
        for b in (0.,.2*K):
            base,am,cm,marked0=_small_reference(n,alpha,[0.],[1.],b)
            derivative=[];derivative_marked=[];h=1e-3
            for step in (h,h/2):
                ref,_,_,marked=_small_reference(n,alpha,[-math.sqrt(step),math.sqrt(step)],[.5,.5],b)
                derivative.append((ref["mean"]-base["mean"])/step)
                derivative_marked.append((marked-marked0)/step)
            reference=2*derivative[1]-derivative[0]
            production=population_selected_moments(n,[alpha+math.log(n-1),0.,b],"ALL9",Q=32)
            check=_error(production["jacobian"][:,1],reference,SCALES,atol=1e-6,rtol=1e-6)
            checks={"nine_moment_heat":check};errors.append(check)
            if n==4:
                # Small default C10 marks are zero; explicit C1 tests the
                # nontrivial K_(3,m) Laplacian and its central cross terms.
                heat=_uniform_heat(n,alpha,b,(2,3),(1,))
                marked_reference=2*derivative_marked[1]-derivative_marked[0]
                target=np.r_[marked_reference[2:4],marked_reference[len(am)+1]]
                actual=np.r_[heat[4:6],heat[6]]
                checks["explicit_A2_A3_C1_heat"]=_error(actual,target,[1.,1.,5.],atol=1e-6,rtol=1e-6)
                errors.append(checks["explicit_A2_A3_C1_heat"])
            records.append({"n":n,"alpha":alpha,"b":b,"h_variance":h,"reference_v_derivative":reference,
                "production_v_derivative":production["jacobian"][:,1],"checks":checks})
    return _section(records,errors,reference="iid Rademacher perturbations have the same first heat derivative; h,h/2 Richardson cancels their O(h) error")


def validate_geometry_derivatives(config):
    from .stage4_s2_geometry import (eliminated_jacobian,true_weighted_triangle_response,
        solve_alpha_given_projected_mean)
    from .stage4_s2_population import population_selected_moments
    from .stage4_weighted_triangles import population_weighted_triangle_moment
    records=[];errors=[];theta=np.array([0.,.4,.3]);n=20
    g=lambda t:population_selected_moments(n,t,"EXT3-C10",Q=24)["values"]
    current=population_selected_moments(n,theta,"EXT3-C10",Q=24)
    reduced=eliminated_jacobian(current["jacobian"]);target=current["values"];h=2e-5;branches=[]
    for b in (theta[2]-h,theta[2]+h):
        fitted=root(lambda cv:g([*cv,b])[:2]-target[:2],theta[:2],tol=1e-10)
        if not fitted.success or np.max(abs(g([*fitted.x,b])[:2]-target[:2]))>1e-8:
            raise ArithmeticError("Independent implicit profile root failed")
        branches.append(g([*fitted.x,b])[2])
    finite_difference=(branches[1]-branches[0])/(2*h)
    checks={"profile_derivative":_error(np.array(reduced["profile_derivative"]),np.array(finite_difference),atol=1e-6,rtol=1e-6),
        "determinant_identity":_error(np.array(reduced["determinant"]),np.array(reduced["schur_determinant"]),atol=1e-10)}
    errors.extend(checks.values());records.append({"kind":"fixed_mu_A_profile","theta":theta,"n":n,
        "profile_derivative":reduced["profile_derivative"],"independent_fd":finite_difference,"checks":checks})
    for m in (0,1,2):
        initial=population_weighted_triangle_moment(n,-2.4,.6,0.,m,quadrature_order=12)
        H=initial["true_retention_coefficient"];peak=true_weighted_triangle_response(n,m,.3,H)["peak_b"]
        for b in ([.3,4.] if peak is None else [.3,peak,4.]):
            result=true_weighted_triangle_response(n,m,b,H)
            actual=population_weighted_triangle_moment(n,-2.4,.6,b,m,quadrature_order=12)["true"]
            step=1e-5
            derivative=(population_weighted_triangle_moment(n,-2.4,.6,b+step,m,quadrature_order=12)["true"]-
                population_weighted_triangle_moment(n,-2.4,.6,b-step,m,quadrature_order=12)["true"])/(2*step)
            checks={"true_mass":_error(np.array(result["true_mass"]),np.array(actual)),
                "derivative":_error(np.array(result["derivative"]),np.array(derivative),atol=1e-8,rtol=1e-6)}
            if peak is not None and b==peak:checks["peak_stationarity"]=_error(np.array(result["derivative"]),np.array(0.))
            errors.extend(checks.values());records.append({"kind":"true_C_mass_peak","n":n,"m":m,"b":b,"peak_b":peak,"checks":checks})
    # Endpoints/closure are statuses, not invented finite alpha roots.
    closure=solve_alpha_given_projected_mean(20,0.,.4,0.)
    saturated=solve_alpha_given_projected_mean(20,19.,.4,.3)
    checks={"zero_mean_not_finite":_error(np.array(float(not closure.get("finite_root",False))),np.array(1.)),
        "saturated_not_finite":_error(np.array(float(not saturated.get("finite_root",False))),np.array(1.))}
    errors.extend(checks.values());records.append({"kind":"mean_endpoints","closure":closure,"saturated":saturated,"checks":checks})
    return _section(records,errors,reference="independent implicit numeric roots, values-only central differences and old true-mass integral")


def validate_linear_algebra(config):
    from .stage4_s2_math import (fixed_weight_linear_map,gmm_optimality_identity,
        covariance_mismatch_diagnostic,exact_error_decomposition)
    rng=np.random.default_rng(830210);records=[];errors=[]
    for case in range(8):
        J=rng.normal(size=(5,3));B=rng.normal(size=(5,5));S=B@B.T+np.eye(5)
        B=rng.normal(size=(5,5));W=B@B.T+np.eye(5)
        actual=gmm_optimality_identity(J,W,S)
        A=np.linalg.solve(J.T@W@J,J.T@W);Astar=np.linalg.solve(J.T@np.linalg.solve(S,J),J.T@np.linalg.solve(S,np.eye(5)))
        difference=A@S@A.T-Astar@S@Astar.T;remainder=(A-Astar)@S@(A-Astar).T
        checks={"independent_A":_error(actual["A"],A,atol=1e-10),
            "optimality_identity":_error(difference,remainder,atol=1e-10),
            "production_identity":_error(np.array(actual["identity_max_error"]),np.array(0.),atol=1e-10)}
        L=np.linalg.cholesky(S);D=np.diag(np.linspace(.5,1.5,5) if case<4 else np.linspace(.1,3.,5));working=L@D@L.T
        mismatch=covariance_mismatch_diagnostic(J,working,S)
        checks["variance_ratio_bound"]=_error(np.array(float(1-1e-10<=mismatch["variance_ratio"]<=mismatch["general_bound"]+1e-10)),np.array(1.))
        checks["epsilon_no_truncation"]=_error(np.array(float(mismatch["epsilon_bound_available"]==(mismatch["epsilon"]<1))),np.array(1.))
        truth=np.array([.2,.5,.7]);hat=np.array([.4,.8,.9]);C=rng.normal(size=(5,3))
        g=lambda t:J@t+C@(t*t)
        Jtrue=J+2*C*truth[None,:];observed=g(hat)+rng.normal(size=5)
        decomposition=exact_error_decomposition(truth,hat,observed,g(truth),g(hat),Jtrue,W)
        checks["general_p_exact_delta"]=_error(decomposition["reconstructed_delta"],hat-truth,atol=1e-10)
        checks["general_p_six_squared_terms"]=_error(decomposition["reconstructed_squared_error"],(hat-truth)**2,atol=1e-10)
        weak=J.copy();weak[:,1]=weak[:,0]
        checks["rank_failure_not_inverted"]=_error(np.array(float(fixed_weight_linear_map(weak,W)["status"]=="rank_deficient")),np.array(1.))
        errors.extend(checks.values());records.append({"case":case,"mismatch":mismatch,"checks":checks})
    return _section(records,errors,reference="direct normal-equation solves and independent SPD quadratic identities; no graph data")


def validate_constraints(config):
    from .stage4_s2_math import solve_local_constrained_quadratic,box_kkt_diagnostic
    rng=np.random.default_rng(830211);records=[];errors=[]
    for case in range(8):
        J=rng.normal(size=(6,3));L=rng.normal(size=(6,6));W=L@L.T+np.eye(6);eps=rng.normal(size=6)
        lower=np.array([-.2,0.,-.1]);upper=np.array([.3,.6,.5])
        actual=solve_local_constrained_quadratic(J,W,eps,lower=lower,upper=upper)
        weight_root=np.linalg.cholesky(W).T
        independent=lsq_linear(weight_root@J,weight_root@eps,bounds=(lower,upper),tol=1e-13,lsmr_tol=1e-13,max_iter=1000)
        checks={"independent_box_solution":_error(actual["solution"],independent.x,atol=1e-7,rtol=1e-6),
            "box_KKT":_error(np.array(float(actual["kkt"]["status"]=="ok")),np.array(1.))}
        cone=solve_local_constrained_quadratic(J,W,J@np.array([.4,.2,-.7]),{"kind":"cone","active_lower":[2]})
        d0=np.array([.4,.2,-.7]);H=J.T@W@J;direction=np.linalg.solve(H,[0.,0.,1.]);closed=d0-direction*d0[2]/direction[2]
        checks["one_face_closed_form"]=_error(cone["solution"],closed,atol=1e-9)
        errors.extend(checks.values());records.append({"case":case,"production_box_solution":actual["solution"],
            "independent_box_solution":independent.x,"cone_solution":cone["solution"],"checks":checks})
    kkt=box_kkt_diagnostic([0.,1.,.5],[1.,-2.,0.],[0.,0.,0.],[1.,1.,1.])
    bad=box_kkt_diagnostic([0.,1.,.5],[-1.,2.,0.],[0.,0.,0.],[1.,1.,1.])
    checks={"boundary_signs":_error(np.array(float(kkt["status"]=="ok" and bad["status"]!="ok")),np.array(1.))}
    errors.extend(checks.values());records.append({"kind":"independent_KKT_signs","checks":checks})
    return _section(records,errors,reference="SciPy bounded least-squares/TRF rather than production face enumeration; one-face closed formula")


def validate_artificial_roots(config):
    from .stage4_s2_geometry import profile_ext3_exact_roots,background_missing_probability
    def callback(touch):
        def population(n,theta,moment_set,Q=64,jacobian=True):
            c,v,b=theta;K=math.comb(n-1,2);N=n-2;q=1-b/K
            missing=background_missing_probability(c-math.log(n-1),v,Q)
            mu=(n-1)*(1-missing["s"]*q**N)
            jmu=[-(n-1)*q**N*missing["s_alpha"],-(n-1)*q**N*missing["s_v"],(n-1)*N*missing["s"]*q**(N-1)/K]
            A=.55+.01*((v-1.2)**2 if touch else (v-.5)*(v-2.))
            av=.02*(v-1.2) if touch else .01*(2*v-2.5)
            C=2+.1*((b-.4)**2 if touch else (b-.3)*(b-.8))
            cb=.2*(b-.4) if touch else .1*(2*b-1.1)
            return {"values":np.array([mu,A,C]),"jacobian":np.array([jmu,[0.,av,0.],[0.,0.,cb]])}
        return population
    settings={"n":20,"parameter_bounds":{"lower":[-8.,0.,0.],"upper":[5.,3.,1.]},"Q":24,
        "time_limit":15.,"max_population_calls":5000,"profile_use_population_absence":True,
        "profile_b_grid":[0.,.5,1.],"profile_v_grid":[0.,.7,1.5,2.3,3.],"profile_2d_starts":1}
    records=[];errors=[]
    for touch in (False,True):
        out=profile_ext3_exact_roots([5.7,.55,2.],settings,population_callback=callback(touch))
        found=any(abs(r["v"]-1.2)<1e-4 and abs(r["b"]-.4)<1e-4 for r in out["roots"]) if touch else len(out["roots"])==4
        checks={"known_roots_discovered":_error(np.array(float(out["status"]=="roots_found" and found)),np.array(1.)),
            "not_global_certification":_error(np.array(float(not out["global_certified"] and not out["diagnostics"]["all_roots_found_claim"])),np.array(1.))}
        errors.extend(checks.values());records.append({"touching_root":touch,"status":out["status"],"roots":out["roots"],"checks":checks})
    impossible=profile_ext3_exact_roots([5.7,.2,2.],settings,population_callback=callback(False))
    exhausted=profile_ext3_exact_roots([5.7,.55,2.],settings,population_callback=callback(False),max_population_calls=2)
    checks={"impossible_not_exact_root":_error(np.array(float(impossible["status"]=="necessary_infeasible")),np.array(1.)),
        "budget_is_not_success":_error(np.array(float(exhausted["status"]=="budget_exhausted")),np.array(1.))}
    errors.extend(checks.values());records.append({"kind":"infeasible_and_budget","statuses":[impossible["status"],exhausted["status"]],"checks":checks})
    return _section(records,errors,reference="constructed two-v/two-b roots and even/touching roots; finite search never certifies all roots")


def _finite_difference_population(population,n,theta,Q):
    theta=np.array(theta,float);base=population(n,theta,"ALL9",Q=Q)["values"];columns=[]
    for j in range(3):
        h=1e-4*max(1.,abs(theta[j]));step=np.eye(3)[j]*h
        if j in (1,2) and theta[j]==0:
            col=(-3*base+4*population(n,theta+step,"ALL9",Q=Q)["values"]-
                population(n,theta+2*step,"ALL9",Q=Q)["values"])/(2*h)
        elif (j==1 and theta[j]>=6.25) or (j==2 and theta[j]>=4):
            col=(3*base-4*population(n,theta-step,"ALL9",Q=Q)["values"]+
                population(n,theta-2*step,"ALL9",Q=Q)["values"])/(2*h)
        else:col=(population(n,theta+step,"ALL9",Q=Q)["values"]-population(n,theta-step,"ALL9",Q=Q)["values"])/(2*h)
        columns.append(col)
    return np.column_stack(columns)


def _quad_background_reference(n,theta):
    """Independent adaptive integration of mu and its entire (c,v,b) row.

    For p=E sigma(alpha+sqrt(2v)Z), the true Gaussian heat derivative is
    p_v=E sigma''(alpha+sqrt(2v)Z), including the right derivative at v=0.
    Neither production GH nodes nor finite-GH chain derivatives enter here.
    QUADPACK's returned error bounds are numerical estimates, not proofs.
    """
    n=int(n);c,v,b=map(float,theta);K=math.comb(n-1,2)
    if n<3 or not np.isfinite([c,v,b]).all() or v<0 or not 0<=b<=K:
        raise ValueError("Independent Gaussian reference requires legal finite coordinates")
    alpha=c-math.log(n-1);normalizer=math.sqrt(2*math.pi);sigma=math.sqrt(2*v)
    functions={"pair_probability":lambda eta:expit(eta),
        "pair_missing_probability":lambda eta:expit(-eta),
        "pair_c_derivative":lambda eta:expit(eta)*expit(-eta),
        "pair_v_heat_derivative":lambda eta:expit(eta)*expit(-eta)*(1-2*expit(eta))}
    integrals={};precision={};evaluations={};messages={}
    for name,function in functions.items():
        output=quad(lambda z:function(alpha+sigma*z)*math.exp(-z*z/2)/normalizer,
            -math.inf,math.inf,epsabs=1e-13,epsrel=1e-13,limit=200,full_output=1)
        integrals[name]=float(output[0]);precision[name]=float(output[1]);evaluations[name]=int(output[2]["neval"])
        if len(output)>3:messages[name]=str(output[3])
    logq=math.log1p(-b/K) if b<K else -math.inf
    power=lambda exponent:1. if exponent==0 else math.exp(exponent*logq)
    qN=power(n-2);triple_projection=-math.expm1((n-2)*logq)
    p=integrals["pair_probability"];s=integrals["pair_missing_probability"]
    mu=(n-1)*(p+triple_projection*s)
    c_factor=(n-1)*qN;b_factor=(n-1)*(n-2)*power(n-3)/K
    row=np.array([c_factor*integrals["pair_c_derivative"],
        c_factor*integrals["pair_v_heat_derivative"],b_factor*s])
    errors=np.array([(n-1)*(precision["pair_probability"]+triple_projection*precision["pair_missing_probability"]),
        c_factor*precision["pair_c_derivative"],c_factor*precision["pair_v_heat_derivative"],
        b_factor*precision["pair_missing_probability"]])
    return {"mu":float(mu),"jacobian_mu_cvb":row,"integrals":integrals,
        "quad_integral_error_estimates":precision,"quad_error_estimates_mu_and_J":errors,
        "quad_evaluations":evaluations,"quad_messages":messages,"converged":not messages,
        "reference":"scipy.integrate.quad over the whole standard Gaussian line",
        "epsabs":1e-13,"epsrel":1e-13,"limit":200,"domain":["-infinity","infinity"],
        "variance_derivative":"Gaussian heat E sigma''; exact right derivative at v=0",
        "coordinates":["c","v","b"],"reported_error_bounds_are_estimates":True,
        "production_GH_nodes_or_derivatives_used":False}


def validate_population_numerics(config):
    from .stage4_s2_population import population_selected_moments,population_cache_info
    from .random_effects_generator import calibrate_population_intercept
    independent=config.get("independent_background_reference",True)
    if not isinstance(independent,bool):raise ValueError("Boolean independent_background_reference required")
    if not independent and config.get("technical_mode") is not True:
        raise ValueError("Only explicitly technical synthetic-population tests may disable the independent Gaussian reference")
    records=[];errors=[];points=config.get("population_points",REPRESENTATIVE_POINTS)
    for p in points:
        n=int(p["n"]);v=float(p["v"]);b=float(p["b"]);a=float(p["a"])
        alpha=calibrate_population_intercept(n,a,math.sqrt(v),256);theta=np.array([alpha+math.log(n-1),v,b])
        outputs={Q:population_selected_moments(n,theta,"ALL9",Q=Q) for Q in (32,64,128)}
        g32,g64,g128=(outputs[Q]["values"] for Q in (32,64,128));J64,J128=outputs[64]["jacobian"],outputs[128]["jacobian"]
        fd=_finite_difference_population(population_selected_moments,n,theta,64)
        checks={"Q64_Q128_scaled_moments":_error(g64,g128,SCALES,atol=1e-5),
            "Q64_Q128_scaled_J":_error(J64,J128,SCALES,atol=1e-5,rtol=1e-5),
            "Q64_analytic_J_vs_FD":_error(J64,fd,SCALES,atol=1e-6,rtol=1e-6)}
        independent_reference=None;independent_difference={}
        if independent:
            independent_reference=_quad_background_reference(n,theta)
            reference_mu=independent_reference["mu"];reference_J=independent_reference["jacobian_mu_cvb"]
            for Q in outputs:
                independent_difference[Q]={"mu_scaled":float((outputs[Q]["values"][0]-reference_mu)/SCALES[0]),
                    "J_mu_scaled":(outputs[Q]["jacobian"][0]-reference_J)/SCALES[0]}
                if Q in (64,128):
                    checks[f"Q{Q}_mu_vs_independent_quad"]=_error(np.array(outputs[Q]["values"][0]),np.array(reference_mu),SCALES[0],atol=1e-6,rtol=1e-6)
                    checks[f"Q{Q}_J_mu_vs_independent_quad"]=_error(outputs[Q]["jacobian"][0],reference_J,SCALES[0],atol=1e-6,rtol=1e-6)
            checks["independent_quad_converged"]=_error(np.array(float(independent_reference["converged"])),np.array(1.))
            checks["independent_quad_reported_precision"]=_error(independent_reference["quad_error_estimates_mu_and_J"],np.zeros(4),SCALES[0],atol=1e-10)
        # Fixed scale synthetic residuals: an objective comparison rather than
        # an artificial claim that raw moment differences imply fit accuracy.
        target=g128/SCALES+np.linspace(-.03,.03,9)
        r64=target-g64/SCALES;r128=target-g128/SCALES
        gradient64=-2*(J64/SCALES[:,None]).T@r64;gradient128=-2*(J128/SCALES[:,None]).T@r128
        objective_check=_error(np.array(r64@r64),np.array(r128@r128),atol=1e-5,rtol=1e-5)
        gradient_check=_error(gradient64,gradient128,atol=1e-5,rtol=1e-5)
        checks.update(Q64_Q128_fixed_objective=objective_check,Q64_Q128_fixed_objective_gradient=gradient_check)
        candidate_theta=[theta,theta+np.array([-.02,0.,0.]),theta+np.array([.02,0.,0.])]
        candidate_objectives={Q:[] for Q in outputs}
        for trial in candidate_theta:
            for Q in outputs:
                trial_value=population_selected_moments(n,trial,"ALL9",Q=Q)["values"]
                residual=target-trial_value/SCALES
                candidate_objectives[Q].append(float(residual@residual))
        best64=int(np.argmin(candidate_objectives[64]));best128=int(np.argmin(candidate_objectives[128]))
        ranking_loss=candidate_objectives[128][best64]-candidate_objectives[128][best128]
        checks["Q64_candidate_ranking_at_Q128"]=_error(np.array(ranking_loss),np.array(0.),atol=1e-8)
        errors.extend(checks.values())
        records.append({"public_point":dict(p),"theta":theta,"alpha_Q256_reference":alpha,
            "values_by_Q":{Q:outputs[Q]["values"] for Q in outputs},"jacobians_by_Q":{Q:outputs[Q]["jacobian"] for Q in outputs},
            "Q32_Q64_difference_scaled":(g32-g64)/SCALES,"Q64_Q128_difference_scaled":(g64-g128)/SCALES,
            "Q64_J_minus_FD_scaled":(J64-fd)/SCALES[:,None],"Q64_FD_jacobian":fd,
            "independent_background_quad":independent_reference,
            "independent_background_differences_by_Q":independent_difference,
            "independent_background_reference_status":"executed" if independent else "disabled_for_explicit_technical_synthetic_population",
            "fixed_objectives":{Q:float(np.sum((target-outputs[Q]["values"]/SCALES)**2)) for Q in outputs},
            "fixed_objective_gradients":{"Q64":gradient64,"Q128":gradient128},
            "candidate_theta":candidate_theta,"candidate_objectives_by_Q":candidate_objectives,
            "candidate_best_by_Q":{Q:int(np.argmin(values)) for Q,values in candidate_objectives.items()},
            "candidate_Q128_loss_from_Q64_choice":ranking_loss,
            "population_statuses":{Q:outputs[Q]["status"] for Q in outputs},"checks":checks})
    complete={int(p["n"]) for p in points}=={100,300}
    for n in (100,300):
        subset=[p for p in points if int(p["n"])==n]
        complete=complete and {float(p["a"]) for p in subset}=={2.,5.,9.} and {float(p["v"]) for p in subset}=={0.,.25,2.25,6.25} and {float(p["b"]) for p in subset}=={0.,1.,2.,4.}
        complete=complete and any(float(p["a"])==5. and float(p["v"])==2.25 and float(p["b"])==1. for p in subset)
    result=_section(records,errors,representative_levels_complete=complete,cache=population_cache_info(),
        reference="Q32/64/128 retained, Q64 values-only differences independent of analytic derivatives; no banking or simulations",
        independent_background_reference_enabled=independent,
        independent_background_reference_required_for_formal_Gate_A=True,
        independent_background_tolerance={"moment_scale":float(SCALES[0]),"atol_scaled":1e-6,"rtol":1e-6,
            "quad_error_estimate_atol_scaled":1e-10,"epsabs":1e-13,"epsrel":1e-13},
        every_fitted_candidate_still_requires_Q128_KKT_and_objective_audit=True,
        fixed_scale_success_does_not_validate_all_future_bank_weights=True)
    if not complete and result["status"]=="passed":result["status"]="incomplete"
    return result


SECTION_FUNCTIONS={"small_latent":validate_small_latent,"heat_right":validate_heat_right,
    "geometry_derivatives":validate_geometry_derivatives,"linear_algebra":validate_linear_algebra,
    "constraints":validate_constraints,"artificial_roots":validate_artificial_roots,
    "population_numerics":validate_population_numerics}


def run_validation(config=None):
    """Run a complete formal audit or an explicitly labeled technical subset."""
    config=dict(config or {});names=config.get("sections",list(SECTION_FUNCTIONS))
    if not names or len(set(names))!=len(names) or any(name not in SECTION_FUNCTIONS for name in names):raise ValueError("Distinct known validation sections required")
    started=time.perf_counter();sections={}
    for name in names:
        clock=time.perf_counter()
        try:sections[name]=SECTION_FUNCTIONS[name](config)
        except Exception as exc:
            sections[name]={"status":"failed","error":f"{type(exc).__name__}: {exc}",
                "traceback":traceback.format_exc(),"maxerrors":{},"records":[],"failed_comparisons":1}
        sections[name]["wall_seconds"]=time.perf_counter()-clock
    failed=any(v["status"]=="failed" for v in sections.values())
    required=set(names)==set(SECTION_FUNCTIONS) and all(v["status"]=="passed" for v in sections.values())
    technical=bool(config.get("technical_mode",False))
    status="failed" if failed else "technical_passed" if technical else "passed" if required else "incomplete"
    keys=("max_absolute_error","max_scaled_absolute_error","max_mixed_error_ratio")
    return {"status":status,"sections":sections,"required_sections_complete":required and not technical,
        "gate_A_mathematical_harness_passed":status=="passed", "full_pytest_evidence_required_separately":True,
        "maxerrors":{key:max((v["maxerrors"].get(key,0.) for v in sections.values()),default=0.) for key in keys},
        "planned_sections":list(SECTION_FUNCTIONS),"executed_sections":list(names),
        "failed_sections":[name for name,result in sections.items() if result["status"]=="failed"],
        "maxerrors_only_cover_defined_comparisons":True,
        "wall_seconds":time.perf_counter()-started,"new_simulated_bank_graphs":0,
        "new_independent_performance_graphs":0,"source_frozen_before_formal_run_required":True}
