"""Fixed-objective bounded numerical polishing for S2r.

Every decision uses the supplied numerical objective, residual and Jacobian.
No routine here accepts a generating parameter or a scenario label. A returned
KKT pass is a necessary first-order condition, never a global certificate.
"""
from __future__ import annotations

from itertools import product
import math
import numpy as np
from scipy.optimize import least_squares, lsq_linear

from .stage4_s2r_math import canonical_box_kkt


def _fixed_coordinates(value):
    if value is None:return {}
    fixed={}
    for key,item in dict(value).items():
        k=("c","v","b").index(key) if isinstance(key,str) else int(key)
        if k not in (0,1,2) or not np.isfinite(item):raise ValueError("invalid genuinely fixed coordinate")
        fixed[k]=float(item)
    return fixed


def solve_box_damped_ls(z, B, theta, lower, upper, *, scale=None, radius=.25,
                        damping=0., genuinely_fixed=None, rcond=1e-12):
    """Solve the augmented LS problem, including its box, by stable face SVD.

    At most 27 faces are enumerated. For rank-deficient undamped faces, the
    minimum-norm solution is not a feasibility certificate; scipy BVLS supplies
    an additional bounded candidate. No normal-equation inverse is formed.
    """
    z, B, x = np.asarray(z,float), np.asarray(B,float), np.asarray(theta,float)
    lo, hi = np.asarray(lower,float), np.asarray(upper,float)
    p = np.ones(len(x)) if scale is None else np.asarray(scale,float)
    if (z.ndim != 1 or B.shape != (len(z),len(x)) or lo.shape != x.shape or hi.shape != x.shape
        or p.shape != x.shape or not all(np.isfinite(a).all() for a in (z,B,x,lo,hi,p))
        or np.any(p <= 0) or np.any(x < lo) or np.any(x > hi) or not np.isfinite(radius)
        or radius <= 0 or not np.isfinite(damping) or damping < 0):
        raise ValueError("invalid finite bounded augmented-LS problem")
    fixed = _fixed_coordinates(genuinely_fixed)
    left = np.maximum((lo-x)/p,-radius)
    right = np.minimum((hi-x)/p,radius)
    for k,value in fixed.items():
        k = ("c","v","b").index(k) if isinstance(k,str) else int(k)
        if not np.isclose(x[k],value,rtol=0,atol=1e-12):
            raise ValueError("fixed coordinate inconsistent with point")
        left[k] = right[k] = 0.
    A = np.vstack((B*p, math.sqrt(damping)*np.eye(len(x))))
    y = np.r_[z,np.zeros(len(x))]
    full_sv = np.linalg.svd(B*p,compute_uv=False)
    candidates = []
    variable = np.flatnonzero(left != right)
    sv = np.linalg.svd(B[:,variable]*p[variable],compute_uv=False)
    rank = int(np.count_nonzero(sv > rcond*(sv[0] if len(sv) else 1.)))
    equal = np.flatnonzero(left == right)
    # Independent status enumeration avoids clipping an unconstrained solution.
    for states in product((-1,0,1),repeat=len(variable)):
        h = np.zeros(len(x)); h[equal] = left[equal]
        free = []
        for k,state in zip(variable,states):
            if state == 0: free.append(k)
            else: h[k] = left[k] if state < 0 else right[k]
        free = np.asarray(free,int)
        active = np.asarray([k for k in range(len(x)) if k not in free],int)
        if len(free):
            h[free] = np.linalg.lstsq(A[:,free], y-A[:,active]@h[active],rcond=rcond)[0]
        if np.any(h < left-1e-12) or np.any(h > right+1e-12): continue
        h = np.minimum(np.maximum(h,left),right)
        error = A@h-y
        gradient = 2*A.T@error
        mapping = h-np.clip(h-gradient,left,right)
        # Numerical KKT quality is recorded; enumeration objective remains the
        # reliable selection criterion for strongly scaled subproblems.
        candidates.append((float(error@error),h,float(np.max(np.abs(mapping),initial=0.))))
    if len(variable):
        rhs = y-A[:,equal]@left[equal]
        try:
            fit = lsq_linear(A[:,variable],rhs,bounds=(left[variable],right[variable]),
                             method="bvls",tol=1e-13,max_iter=100,lsq_solver="exact")
            h = np.zeros(len(x));h[equal] = left[equal];h[variable] = fit.x
            error = A@h-y;gradient = 2*A.T@error
            mapping = h-np.clip(h-gradient,left,right)
            if np.isfinite(h).all():
                candidates.append((float(error@error),h,float(np.max(np.abs(mapping),initial=0.))))
        except (ValueError,np.linalg.LinAlgError): pass
    if not candidates: raise ArithmeticError("no feasible augmented-LS candidate")
    value,h,kkt = min(candidates,key=lambda row:row[0])
    d = p*h
    bd = B@d
    pred = float(2*z@bd-bd@bd)
    baseline = float(z@z)
    round_tol = 128*np.finfo(float).eps*max(1.,baseline,value)
    return {"step":d,"scaled_step":h,"objective":value,"pred":pred,
            "damping":float(damping),"radius":float(radius),"rank":rank,
            "rank_deficient":rank < len(variable),"singular_values":sv,"full_singular_values":full_sv,
            "subproblem_kkt_inf":kkt,
            "subproblem_kkt_scaled":kkt/max(1.,float(np.linalg.norm(A,2))*float(np.linalg.norm(y))),
            "subproblem_kkt_passed":bool(kkt<=1e-9*max(1.,float(np.linalg.norm(A,2))*float(np.linalg.norm(y)))),
            "model_nonincrease":value <= baseline+round_tol,
            "touches_trust_boundary":bool(np.any(np.abs(h)>=radius*(1-1e-10))),
            "candidate_count":len(candidates),"global_certified":False}


def projected_backtracking(theta, candidate, evaluate, lower, upper, *, genuinely_fixed=None,
                           maximum_trials=6, sigma=1e-4, check=None):
    """Canonical Euclidean projected-gradient Armijo steps; finite budget."""
    fixed=_fixed_coordinates(genuinely_fixed)
    x = np.asarray(theta,float);g = np.asarray(candidate["gradient_full"],float)
    B = np.asarray(candidate["whitened_jacobian"],float)
    t = 1/max(1.,2*float(np.linalg.norm(B,2))**2)
    trace = []
    for trial in range(maximum_trials):
        if check is not None:check()
        y = np.clip(x-t*g,lower,upper)
        for k,v in fixed.items():y[k] = v
        d = y-x
        if not np.any(d):
            trace.append({"algorithm":"projected_armijo","trial":trial,"step":d,
                          "accepted":False,"stop_reason":"zero_projected_step"})
            return None,trace
        row = evaluate(y,"projected_armijo")
        q0,q1 = candidate["objective"],row["objective"]
        armijo = float(q0+sigma*g@d)
        accepted = bool(np.isfinite(q1) and q1 <= armijo and q1 < q0)
        trace.append({"algorithm":"projected_armijo","trial":trial,"theta":y.copy(),
                      "step":d,"step_scale":t,"objective_before":q0,"objective_after":q1,
                      "armijo_bound":armijo,"ared":q0-q1,"accepted":accepted})
        if accepted:return row,trace
        t *= .5
    return None,trace


def polish_fixed_q128(theta, evaluate, lower, upper, *, genuinely_fixed=None,
                       path="R-HYBRID", check=None, remaining_calls=None, max_nfev=75,
                       tolerance=1e-6, boundary_atol=1e-8):
    """TRF continuation and optional bounded GN, with canonical acceptance.

    evaluate(theta, source) returns a saved candidate with Q128 objective,
    gradient_full, whitened_residual and whitened_jacobian. Evaluation budget
    exceptions are propagated only after all available trace is attached to the
    returned record; an interrupted call must be recorded by the shared budget.
    """
    if path not in ("R-TRF","R-HYBRID","R-GN"):
        raise ValueError("unknown frozen numerical path")
    fixed = _fixed_coordinates(genuinely_fixed)
    free = np.asarray([j for j in range(3) if j not in fixed],int)
    x = np.asarray(theta,float).copy()
    trace,candidates,failures = [],[],[]
    current = None
    def kkt(row):return canonical_box_kkt(row["theta"],row["gradient_full"],lower,upper,
                genuinely_fixed=fixed,tolerance=tolerance,boundary_atol=boundary_atol)
    def data(point,source):
        if check is not None:check()
        row=evaluate(point,source)
        try:
            rx=np.asarray(row["theta"],float);rg=np.asarray(row["gradient_full"],float)
            rz=np.asarray(row["whitened_residual"],float);rj=np.asarray(row["whitened_jacobian"],float)
            rq=float(row["objective"])
            valid=(rx.shape==(3,) and rg.shape==(3,) and rz.ndim==1 and rj.shape==(len(rz),3)
                   and all(np.isfinite(a).all() for a in (rx,rg,rz,rj)) and np.isfinite(rq)
                   and np.all(rx>=lower) and np.all(rx<=upper) and row.get("Q",128)==128)
        except (KeyError,TypeError,ValueError) as exc:
            raise ArithmeticError("invalid fixed-Q128 objective callback record") from exc
        if not valid:raise ArithmeticError("nonfinite, infeasible or wrong-order fixed-Q128 callback")
        candidates.append(row)
        trace.append({"algorithm":"population_evaluation","theta":row["theta"].copy(),
            "source":source,"Q":row.get("Q",128),"weight_hash":row.get("weight_hash"),
            "calls":row.get("evaluation_count"),"wall_seconds":row.get("evaluation_wall_seconds"),
            "objective":row["objective"],"gradient_full":row["gradient_full"].copy(),
            "accepted":None,"scope":"evaluated_candidate"})
        return row
    class CanonicalReached(Exception):
        def __init__(self,row):self.row=row
    stop = "not_started"
    try:
        current = data(x,"polish_initial")
        if kkt(current)["status"] == "ok":stop="already_kkt"
        elif path != "R-GN" and len(free):
            anchor=x.copy();local=[current]
            def unpack(a):
                q=anchor.copy();q[free]=a;return q
            def fun(a):
                row=data(unpack(a),"Q128_TRF_iteration")
                if row["objective"] < local[0]["objective"]:local[0]=row
                trace.append({"algorithm":"TRF","theta":row["theta"].copy(),
                    "objective":row["objective"],"kkt":kkt(row)["projected_gradient_inf"],
                    "accepted":None,"scope":"callback_not_accepted_step"})
                if row["objective"] <= current["objective"] and kkt(row)["status"] == "ok":
                    raise CanonicalReached(row)
                return -row["whitened_residual"]
            def jac(a):return data(unpack(a),"Q128_TRF_jacobian")["whitened_jacobian"][:,free]
            cap=max(1,min(max_nfev,remaining_calls() if remaining_calls is not None else max_nfev))
            try:
                fit=least_squares(fun,x[free],jac=jac,bounds=(np.asarray(lower)[free],np.asarray(upper)[free]),
                    method="trf",ftol=None,xtol=None,gtol=1e-13,max_nfev=cap,x_scale=np.ones(len(free)))
                proposal=data(unpack(fit.x),"Q128_TRF_polish")
                proposal.update(optimizer_status=int(fit.status),optimizer_success=bool(fit.success),
                    optimizer_message=str(fit.message),nfev=int(fit.nfev))
                if proposal["objective"] <= current["objective"]:current=proposal
                if local[0]["objective"] < current["objective"]:current=local[0]
                stop="trf_kkt" if kkt(current)["status"] == "ok" else "trf_stopped_without_kkt"
            except CanonicalReached as reached:
                current=local[0] if local[0]["objective"] < reached.row["objective"] else reached.row
                reached.row.update(source="Q128_TRF_canonical_stop",optimizer_status="canonical_kkt_reached",
                    optimizer_success=True,optimizer_message="S2r canonical box KKT reached; TRF interrupted explicitly")
                stop=("trf_canonical_kkt" if kkt(current)["status"] == "ok" else
                      "trf_canonical_candidate_found_lower_objective_trial_retained")
            except (TimeoutError,ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                if local[0]["objective"] <= current["objective"]:current=local[0]
                failures.append({"algorithm":"TRF","type":type(exc).__name__,"reason":str(exc)})
                if isinstance(exc,TimeoutError):raise
                stop="trf_numerical_failure"
        if current is not None and path in ("R-HYBRID","R-GN") and kkt(current)["status"] != "ok":
            radius,damping,rejections=.25,0.,0
            for iteration in range(max_nfev):
                if check is not None:check()
                if kkt(current)["status"] == "ok":stop="gn_kkt";break
                x=current["theta"]
                z,B=current["whitened_residual"],current["whitened_jacobian"]
                sub=solve_box_damped_ls(z,B,x,lower,upper,radius=radius,damping=damping,genuinely_fixed=fixed)
                if sub["rank_deficient"] and damping == 0:
                    damping=1e-8*max(1.,float(np.linalg.norm(B,2))**2)
                    sub=solve_box_damped_ls(z,B,x,lower,upper,radius=radius,damping=damping,genuinely_fixed=fixed)
                pred=sub["pred"]
                floor=32*np.finfo(float).eps*max(1.,abs(current["objective"]))
                trial={"algorithm":"bounded_GN","iteration":iteration,"theta":x.copy(),
                       **sub,"objective_before":current["objective"],"numerical_floor":floor,
                       "Q":current.get("Q",128),"weight_hash":current.get("weight_hash"),
                       "calls":current.get("evaluation_count"),"wall_seconds":current.get("evaluation_wall_seconds"),
                       "accepted":False}
                if sub["model_nonincrease"] and sub["subproblem_kkt_passed"] and np.isfinite(pred) and pred > floor:
                    y=x+sub["step"]
                    # Mathematically feasible subproblem; clipping only removes
                    # sub-ulp addition excursions, never the unconstrained LS.
                    y=np.minimum(np.maximum(y,lower),upper)
                    proposal=data(y,"Q128_bounded_GN")
                    ared=current["objective"]-proposal["objective"];rho=ared/pred
                    accepted=bool(ared>=0 and np.isfinite(rho) and rho>=.1)
                    trial.update(theta_trial=y.copy(),objective_after=proposal["objective"],ared=ared,rho=rho,accepted=accepted)
                    if accepted:
                        current=proposal;rejections=0
                        if rho>.75 and sub["touches_trust_boundary"]:radius=min(2.,2*radius)
                        damping=damping/10 if damping else 0.
                    else:rejections+=1;radius*=.25
                else:
                    trial["stop_reason"]="numerical_floor" if pred<=floor else "subproblem_failure"
                    rejections+=1;radius*=.25
                trace.append(trial)
                if rejections>=2 or pred<=floor:
                    proposal,pgtrace=projected_backtracking(current["theta"],current,data,lower,upper,
                                            genuinely_fixed=fixed,check=check)
                    trace.extend(pgtrace)
                    if proposal is None:
                        stop="numerical_floor" if pred<=floor else "stagnation";break
                    current=proposal;rejections=0
                if radius<1e-8:stop="trust_radius_floor";break
            else:stop="iteration_limit"
    except TimeoutError as exc:
        stop="budget_exhausted"
        failures.append({"type":type(exc).__name__,"reason":str(exc)})
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
        stop="numerical_failure"
        failures.append({"type":type(exc).__name__,"reason":str(exc)})
    return {"candidate":current,"candidates":candidates,"trace":trace,"failures":failures,
            "stop_reason":stop,"kkt":None if current is None else kkt(current),
            "path":path,"global_certified":False}
