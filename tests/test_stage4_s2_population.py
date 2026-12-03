from itertools import combinations
import math

import numpy as np
import pytest
from scipy.special import expit
from scipy.integrate import quad
from threadpoolctl import threadpool_limits

import ihr.stage4_s2_population as population
from ihr.stage4_history import _population_vector,rounded_marks


@pytest.fixture(autouse=True)
def one_thread():
    with threadpool_limits(limits=1):yield


@pytest.mark.parametrize("v",[0.,.25,2.25])
@pytest.mark.parametrize("Q",[64,128])
def test_selected_values_match_s1_and_are_consistent_subsets(v,Q):
    n=100;c=1.;b=.4;alpha=c-math.log(n-1);am,cm=rounded_marks(n,{})
    old,J,_=_population_vector(n,alpha,math.sqrt(v),b,am,cm,Q)
    all9=population.population_selected_moments(n,[c,v,b],"ALL9",Q)
    assert all9["values"]==pytest.approx(old,rel=1e-8,abs=2e-7)
    if v>0:
        J[:,1]/=2*math.sqrt(v)
        assert all9["jacobian"]==pytest.approx(J,rel=2e-6,abs=2e-7)
    for name,ix in population.MOMENT_SETS.items():
        selected=population.population_selected_moments(n,[c,v,b],name,Q)
        assert selected["values"]==pytest.approx(all9["values"][list(ix)],rel=2e-14,abs=0.)
        assert selected["jacobian"]==pytest.approx(all9["jacobian"][list(ix)],rel=2e-14,abs=1e-14)
        assert selected["coordinates"]==["c","v","b"]
        assert selected["scales"]==pytest.approx(population.SCALES[list(ix)])


@pytest.mark.parametrize("v",[.02,.4,2.25])
def test_interior_jacobian_against_independent_parameter_differences(v):
    theta=np.array([.5,v,.3]);n=30
    result=population.population_selected_moments(n,theta,"ALL9",64)
    for j in range(3):
        h=2e-5;step=np.zeros(3);step[j]=h
        plus=population.population_selected_moments(n,theta+step,"ALL9",64,jacobian=False)["values"]
        minus=population.population_selected_moments(n,theta-step,"ALL9",64,jacobian=False)["values"]
        numerical=(plus-minus)/(2*h)
        assert result["jacobian"][:,j]/result["scales"]==pytest.approx(numerical/result["scales"],rel=2e-6,abs=2e-8)


def finite_conditional_event(n,alpha,b,index,m):
    """Literal conditional dyad events with forbidden triples counted as sets.

    Used only for node-effect second differences, not the production GH/heat
    expressions. All ordinary edges are conditionally independent here.
    """
    K=math.comb(n-1,2);q=1-b/K
    if index in (0,1,3):
        k={0:1,1:2,3:3}[index];leaves=list(range(1,k+1))
        def f(u):
            answer=0.
            for j in range(k+1):
                for missing in combinations(leaves,j):
                    edges={tuple(sorted((0,x))) for x in missing}
                    forbidden=sum(any(set(e)<=set(t) for e in edges) for t in combinations(range(n),3))
                    answer+=(-1)**j*q**forbidden*math.prod(expit(-alpha-u[0]-u[x]) for x in missing)
            return math.prod(range(n-k,n))*answer
        return f,k+1
    if index in (4,5):
        edges={(0,x) for x in range(1,m+1)}
        forbidden=sum(any(set(e)<=set(t) for e in edges) for t in combinations(range(n),3))
        return lambda u:q**forbidden*math.prod(expit(-alpha-u[0]-u[x]) for x in range(1,m+1)),m+1
    marked=list(range(3,3+m));absent={tuple(sorted((i,j))) for i in range(3) for j in marked}
    triples=list(combinations(range(n),3))
    forbidden={t for t in triples if any(set(a)<=set(t) for a in absent)}
    internal=list(combinations(range(3),2))
    allowed={a:sum(set(a)<=set(t) and t not in forbidden and t!=(0,1,2) for t in triples) for a in internal}
    def f(u):
        missing=math.prod(expit(-alpha-u[i]-u[j]) for i,j in absent)
        internal_probability=math.prod(1-expit(-alpha-u[i]-u[j])*q**allowed[(i,j)] for i,j in internal)
        return K*q**len(forbidden)*missing*((1-q)+q*internal_probability)
    return f,3+m


def node_laplacian(f,dimension,h):
    center=np.zeros(dimension);baseline=f(center);answer=0.
    for j in range(dimension):
        step=np.zeros(dimension);step[j]=h
        answer+=(f(step)+f(-step)-2*baseline)/(2*h*h)
    return answer


@pytest.mark.parametrize("b",[0.,.4])
def test_v_zero_heat_against_independent_conditional_node_laplacian_multiple_steps(b):
    n=13;alpha=-2.1;c=alpha+math.log(n-1)
    result=population.population_selected_moments(n,[c,0,b],"ALL9",64)
    marks=result["marks"];ms=[None,None,0,None,marks["A10"],marks["A30"],marks["C05"],marks["C10"],marks["C20"]]
    for index,m in enumerate(ms):
        f,dimension=finite_conditional_event(n,alpha,b,index,m)
        first,second,third=(node_laplacian(f,dimension,h) for h in (.02,.01,.005))
        coarse=(4*second-first)/3;fine=(4*third-second)/3
        scale=result["scales"][index]
        assert abs(coarse-fine)/scale<2e-7
        assert result["jacobian"][index,1]/scale==pytest.approx(fine/scale,rel=2e-6,abs=3e-8)


@pytest.mark.parametrize("b",[0.,.7])
def test_v_zero_heat_matches_gaussian_right_differences_and_near_zero_chain(b):
    n=30;theta=np.array([.3,0.,b]);zero=population.population_selected_moments(n,theta,"ALL9",64)
    estimates=[]
    for h in (2e-4,1e-4,5e-5):
        step=theta.copy();step[1]=h
        estimates.append((population.population_selected_moments(n,step,"ALL9",64)["values"]-zero["values"])/h)
    rich1=2*estimates[1]-estimates[0];rich2=2*estimates[2]-estimates[1]
    assert zero["jacobian"][:,1]/zero["scales"]==pytest.approx(rich2/zero["scales"],rel=3e-6,abs=2e-7)
    assert np.max(abs(rich1-rich2)/zero["scales"])<2e-7
    tiny=theta.copy();tiny[1]=1e-10
    near=population.population_selected_moments(n,tiny,"ALL9",64)
    assert near["jacobian"][:,1]/near["scales"]==pytest.approx(zero["jacobian"][:,1]/zero["scales"],rel=2e-5,abs=2e-7)


def test_sparse_zero_variance_gradients_keep_positive_signal():
    n=100;alpha=-40.;result=population.population_selected_moments(n,[alpha+math.log(n-1),0.,0.],"ALL9",64)
    for j in (2,6,7,8):
        assert result["values"][j]>0 and result["jacobian"][j,1]>0
        assert result["jacobian"][j,1]==pytest.approx(6*result["values"][j],rel=5e-14,abs=0.)
    assert result["jacobian"][2,2]==pytest.approx(1.,rel=1e-14)


@pytest.mark.parametrize("n",[3,4,13])
@pytest.mark.parametrize("v",[0.,.4])
def test_zero_and_saturated_triple_boundaries_stay_finite(n,v):
    for b in (0.,float(math.comb(n-1,2))):
        result=population.population_selected_moments(n,[0.,v,b],"ALL9",64)
        assert np.isfinite(result["values"]).all() and np.isfinite(result["jacobian"]).all()
        if b:
            assert result["jacobian"][:,1]==pytest.approx(np.zeros(9),abs=0.)


def test_finite_background_underflow_is_not_called_exact_zero():
    result=population.population_selected_moments(10,[-1000.,0.,0.],"RE3",64)
    assert result["status"]=="underflow_warning" and result["background_probability_underflow"]
    assert result["log_background_pair_probability"]<-1000
    assert result["values"][0]==0


def test_exact_key_caches_share_values_jacobian_and_c10_between_methods(monkeypatch):
    population.clear_population_cache();calls=[];original=population.population_weighted_triangle_moments
    def observed(*args,**kw):calls.append(args);return original(*args,**kw)
    monkeypatch.setattr(population,"population_weighted_triangle_moments",observed)
    theta=[.4,.3,.2]
    a=population.population_selected_moments(20,theta,"EXT3-C10",32,jacobian=False)
    assert a["jacobian"] is None
    b=population.population_selected_moments(20,theta,"EXT3-C10",32)
    population.population_selected_moments(20,theta,"EXT5-C10",32)
    assert len(calls)==1
    b["values"][:]=123;b["jacobian"][:]=456;b["marks"]["A10"]=999
    intact=population.population_selected_moments(20,theta,"EXT3-C10",32)
    assert np.all(intact["values"]!=123) and intact["marks"]["A10"]==2
    population.population_selected_moments(20,theta,"EXT3-C10",64)
    next_theta=theta.copy();next_theta[0]=np.nextafter(theta[0],math.inf)
    population.population_selected_moments(20,next_theta,"EXT3-C10",32)
    assert len(calls)==3


def test_background_one_dimensional_mean_and_log_scale_inverse():
    n=100
    for v in (0.,.25,2.25,6.25):
        for a in (2.,5.,9.,1e-200,n-1-1e-10):
            alpha=population.alpha_for_background_a(n,a,v,128)
            returned=population.background_mean(n,alpha+math.log(n-1),v,128)
            assert returned==pytest.approx(a,rel=2e-12,abs=1e-12 if a>1 else 0.)
    assert population.alpha_for_background_a(n,0,1.)==-math.inf
    assert population.alpha_for_background_a(n,n-1,1.)==math.inf
    assert population.background_mean(n,-math.inf,1.)==0
    assert population.background_mean(n,math.inf,1.)==n-1


@pytest.mark.parametrize("n",[100,300])
@pytest.mark.parametrize("Q",[64,128])
def test_dense_high_variance_background_matches_independent_adaptive_integral(n,Q):
    # Regression for the two archived failed-A stress points. Quad has neither
    # the GH nodes nor the production derivative rule; v uses the heat identity.
    v=6.25;b=4.;alpha=population.alpha_for_background_a(n,9.,v,Q=128)
    c=alpha+math.log(n-1);root2v=math.sqrt(2*v);normalizer=math.sqrt(2*math.pi)
    def integrand(z,kind):
        eta=alpha+root2v*z;p=expit(eta);missing=expit(-eta)
        value=p if kind==0 else p*missing if kind==1 else p*missing*(1-2*p)
        return math.exp(-z*z/2)/normalizer*value
    reference=[];errors=[]
    for kind in range(3):
        value,error=quad(lambda z:integrand(z,kind),-np.inf,np.inf,epsabs=2e-14,epsrel=2e-14,limit=300)
        reference.append(value);errors.append(error)
    assert max(errors)<=1e-13
    K=math.comb(n-1,2);logq=math.log1p(-b/K);survival=math.exp((n-2)*logq)
    expected=np.array([(n-1)*(-math.expm1((n-2)*logq)+survival*reference[0]),
        (n-1)*survival*reference[1],(n-1)*survival*reference[2]])
    result=population.population_selected_moments(n,[c,v,b],"RE3",Q)
    actual=np.array([result["values"][0],*result["jacobian"][0,:2]])
    tolerance=1e-6 if Q==64 else 2e-9
    assert actual/7==pytest.approx(expected/7,rel=0,abs=tolerance)
    assert result["background_requested_Q"]==Q
    assert result["background_effective_Q"]==2*Q
    assert result["Q"]==Q and result["A_C_requested_Q"]==Q
    assert population.background_mean(n,c,v,Q=128)==pytest.approx(9.,abs=2e-11)
    assert (n-1)*reference[0]==pytest.approx(9.,abs=2e-9)


def test_background_order_cap_and_requested_component_orders_are_explicit(monkeypatch):
    population.clear_population_cache();orders=[];original=population.population_weighted_triangle_moments
    def counted(*args,**kwargs):orders.append(args[5]);return original(*args,**kwargs)
    monkeypatch.setattr(population,"population_weighted_triangle_moments",counted)
    result=population.population_selected_moments(20,[.2,.4,.3],"EXT3-C10",Q=32)
    assert result["background_effective_Q"]==64 and orders==[32]
    cap=population.population_selected_moments(10,[0.,0.,0.],"RE3",Q=512)
    assert cap["background_requested_Q"]==512 and cap["background_effective_Q"]==512
    assert cap["background_actual_nodes"]==1 and not cap["background_rule_used"]


@pytest.mark.parametrize("bad",["n","v","b","theta","Q","set","boolean","nan","truth"])
def test_invalid_population_arguments_are_rejected(bad):
    n=10;theta=[0.,.5,.2];Q=64;name="EXT3-C10"
    if bad=="n":n=True
    if bad=="v":theta[1]=-.1
    if bad=="b":theta[2]=100
    if bad=="theta":theta=[0,.5]
    if bad=="Q":Q=64.5
    if bad=="set":name="C20"
    if bad=="boolean":theta[0]=True
    if bad=="nan":theta[0]=np.nan
    if bad=="truth":theta={"c":0.,"v":.5,"b":.2,"true_b":1.}
    with pytest.raises(ValueError):population.population_selected_moments(n,theta,name,Q)
