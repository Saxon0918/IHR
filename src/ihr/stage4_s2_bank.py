"""Public SIM-CAL nodes and immutable covariance lookup for S2.

No node is generated at import/lookup time. Missing corners request explicit
per-graph calibration; immutable banks never grow during evaluation. Calibration
simulation metadata is separate from the graph-only estimator's target truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from contextlib import contextmanager
import copy
import fcntl
import gzip
import itertools
import json
import math
from numbers import Integral, Real
from pathlib import Path
import re
import signal
import threading
import time
from types import MappingProxyType
import uuid

import numpy as np

from .data import Graph, Hypergraph, project
from .io import content_hash, jsonable, sha256_file
from .random_effects_generator import calibrate_population_intercept, _normal_pair_mean
from .stage4_s1_simulation import simulate_iid, observed_statistics, SCALES


DEFAULT_PUBLIC_CONFIG = {
    "parameter_bounds":{"lower":[-8.,0.,0.],"upper":[5.,6.25,4.]},
    "moment_scales":SCALES.tolist(),"parameter_scales":[1.,1.,1.],
    "quadrature_order":64,"quadrature_audit_order":128,"coarse_quadrature_order":32,
    "quadrature_scaled_tolerance":1e-5,"time_limit":30.,"max_nfev":300,
    "max_population_calls":300,"profile_max_nfev":35,"audit_polish_max_nfev":60,
    "max_starts":6,"xtol":1e-9,"ftol":1e-9,"gtol":1e-9,
    "initializations":[[1.5,.01,.1],[.5,1.,1.],[-1.,2.25,.1],[-2.,4.,2.]],
    "root_tolerance":1e-8,"root_dedup_tolerance":1e-5,"tie_tolerance":1e-10,
    "tie_center":[0.,1.,.5],"boundary_tolerance":1e-8,"kkt_tolerance":1e-6,
    "near_candidate_relative_tolerance":1e-6,"audit_gradient_tolerance":1e-5,
    "profile_b_grid":[0.,.1,.5,1.,2.,4.],"profile_v_grid":[0.,.25,1.,2.25,4.,6.25],
    "near_optimal_delta_num":1e-8,"near_optimal_delta_stat":None,
    "rcond":1e-10,"calibration_R":64,"ridge_relative":1e-8,
    "seed":20261203061,"master_seed":None,"bank_version":"S2-bank-v1",
    "allow_direct_calibration":True,"direct_calibration_R":64,
    "direct_max_graphs_per_target":64,"include_zero_background":False,
}
_FORBIDDEN = {"truth","truetheta","trueb","truen3","truealpha","truetau","truev",
    "truea","truean","trueu","truerho","truepi","scenario","u","rho","n3",
    "latent","latenttruth","targettruth","hyperedges","truehyperedges","oracle"}


def _reject_truth(value):
    if isinstance(value,Mapping):
        for key,item in value.items():
            name=re.sub(r"[^a-z0-9]","",str(key).lower())
            if name in _FORBIDDEN or name.startswith(("true","oracle","scenario","latent","targettruth")):
                raise ValueError(f"Target truth/Oracle metadata is forbidden in public settings: {key}")
            _reject_truth(item)
    elif isinstance(value,(list,tuple,np.ndarray)):
        for item in value:_reject_truth(item)
    elif isinstance(value,Real) and not isinstance(value,bool) and not math.isfinite(value):
        raise ValueError("Public numerical settings must be finite")
    elif not isinstance(value,(str,Real,bool,type(None),np.generic)):
        raise TypeError("Public settings must contain only declared JSON-like values")


def _positive(value,key,*,zero=False):
    if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value<0 or (not zero and value==0):
        raise ValueError(f"Invalid public {key}")


def validate_public_config(config=None):
    """Strict white list shared by the solver/estimators; no study labels."""
    if config is None:config={}
    if not isinstance(config,Mapping):raise TypeError("Public configuration must be a mapping")
    _reject_truth(config)
    unknown=set(config)-set(DEFAULT_PUBLIC_CONFIG)
    if unknown:raise ValueError(f"Unknown public configuration keys: {sorted(unknown)}")
    result=copy.deepcopy(DEFAULT_PUBLIC_CONFIG);result.update(copy.deepcopy(dict(config)))
    bounds=result["parameter_bounds"]
    if not isinstance(bounds,Mapping) or set(bounds)!={"lower","upper"}:
        raise ValueError("parameter_bounds has exactly lower and upper")
    lower,upper=np.asarray(bounds["lower"],float),np.asarray(bounds["upper"],float)
    if lower.shape!=(3,) or upper.shape!=(3,) or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower>=upper) or lower[1]!=0 or lower[2]!=0:
        raise ValueError("Public c,v,b bounds must include exact v=0 and b=0")
    result["parameter_bounds"]={"lower":lower.tolist(),"upper":upper.tolist()}
    if not np.array_equal(np.asarray(result["moment_scales"],float),SCALES):
        raise ValueError("S2 uses the fixed historical nine-moment scales")
    for key in ("parameter_scales","tie_center"):
        a=np.asarray(result[key],float)
        if a.shape!=(3,) or not np.isfinite(a).all() or (key=="parameter_scales" and np.any(a<=0)):
            raise ValueError(f"Invalid {key}")
        result[key]=a.tolist()
    for key in ("time_limit","quadrature_scaled_tolerance","xtol","ftol","gtol","root_tolerance",
            "root_dedup_tolerance","boundary_tolerance","kkt_tolerance","audit_gradient_tolerance"):
        _positive(result[key],key)
    for key in ("ridge_relative","tie_tolerance","near_candidate_relative_tolerance","near_optimal_delta_num"):
        _positive(result[key],key,zero=True)
    if result["near_optimal_delta_stat"] is not None:_positive(result["near_optimal_delta_stat"],"near_optimal_delta_stat",zero=True)
    _positive(result["rcond"],"rcond")
    if result["rcond"]>=1:raise ValueError("rcond must be below one")
    for key in ("quadrature_order","quadrature_audit_order","coarse_quadrature_order","max_nfev",
            "max_population_calls","profile_max_nfev","audit_polish_max_nfev","max_starts"):
        if isinstance(result[key],bool) or not isinstance(result[key],Integral) or result[key]<1:
            raise ValueError(f"Positive integer {key} required")
    for key in ("calibration_R","direct_calibration_R"):
        if isinstance(result[key],bool) or result[key] not in (32,64,128):raise ValueError(f"{key} must be 32,64,128")
    for key in ("seed","direct_max_graphs_per_target"):
        if isinstance(result[key],bool) or not isinstance(result[key],Integral) or result[key]<0:raise ValueError(f"Nonnegative integer {key} required")
    if result["master_seed"] is None:result["master_seed"]=int(result["seed"])
    elif isinstance(result["master_seed"],bool) or not isinstance(result["master_seed"],Integral) or result["master_seed"]<0:
        raise ValueError("Nonnegative integer master_seed required")
    elif "seed" in config and result["seed"]!=result["master_seed"]:
        raise ValueError("Public seed and master_seed disagree")
    else:result["seed"]=int(result["master_seed"])
    for key in ("allow_direct_calibration","include_zero_background"):
        if not isinstance(result[key],bool):raise ValueError(f"Boolean {key} required")
    if not isinstance(result["bank_version"],str) or not result["bank_version"].strip():raise ValueError("Nonempty public bank_version required")
    starts=np.asarray(result["initializations"],float)
    if starts.ndim!=2 or starts.shape[1]!=3 or not len(starts) or not np.isfinite(starts).all():raise ValueError("Finite public c,v,b initializations required")
    result["initializations"]=starts.tolist()
    for key in ("profile_b_grid","profile_v_grid"):
        a=np.asarray(result[key],float)
        if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or np.any(a<0) or np.any(np.diff(a)<=0):raise ValueError(f"Increasing nonnegative {key} required")
        result[key]=a.tolist()
    return result


def public_bounds(n,public_config=None):
    if isinstance(n,bool) or not isinstance(n,Integral) or n<3:raise ValueError("Integer n>=3 required")
    cfg=validate_public_config(public_config)
    lower=np.array(cfg["parameter_bounds"]["lower"],float);upper=np.array(cfg["parameter_bounds"]["upper"],float)
    upper[2]=min(upper[2],math.comb(int(n)-1,2))
    return lower,upper


@dataclass(frozen=True)
class PublicSimulationParameters:
    n:int
    c:float
    v:float
    b:float
    a:float

    def __post_init__(self):
        if isinstance(self.n,bool) or not isinstance(self.n,Integral) or self.n<3:raise ValueError("Integer public simulation n>=3 required")
        values=np.asarray([self.c,self.v,self.b,self.a],float)
        if not np.isfinite(values).all() or self.v<0 or not 0<=self.b<=math.comb(self.n-1,2) or not 0<self.a<self.n-1:
            raise ValueError("Illegal finite public simulation coordinates")
        actual=(self.n-1)*_normal_pair_mean(self.alpha,math.sqrt(self.v),256)
        if not math.isclose(actual,self.a,rel_tol=1e-8,abs_tol=1e-9):
            raise ValueError("Public simulation a disagrees with its c,v coordinates")

    @property
    def alpha(self):return float(self.c)-math.log(self.n-1)

    def to_dict(self):
        return {"n":int(self.n),"c":float(self.c),"v":float(self.v),"b":float(self.b),"a":float(self.a),"alpha":self.alpha}


def public_simulation_parameters(n,a,v,b,public_config=None):
    """a is a public bank coordinate, never an assumed target-graph constraint."""
    lower,upper=public_bounds(n,public_config)
    if not all(isinstance(x,Real) and not isinstance(x,bool) and math.isfinite(x) for x in (a,v,b)) or not 0<a<n-1 or v<0:
        raise ValueError("Illegal public a,v,b bank coordinate")
    alpha=calibrate_population_intercept(int(n),float(a),math.sqrt(v),256)
    cvb=np.array([alpha+math.log(n-1),v,b],float)
    if np.any(cvb<lower) or np.any(cvb>upper):raise ValueError("Public bank node lies outside the declared finite box")
    return PublicSimulationParameters(int(n),*map(float,cvb),float(a))


def _pilot_parameters(n,pilot,config):
    if isinstance(pilot,Mapping) or isinstance(pilot,PublicSimulationParameters):
        raise TypeError("Pilot must be only its graph-derived c,v,b vector, not a scenario/truth object")
    cvb=np.asarray(pilot,float);lower,upper=public_bounds(n,config)
    if cvb.shape!=(3,) or not np.isfinite(cvb).all() or np.any(cvb<lower) or np.any(cvb>upper):
        raise ValueError("Pilot must be a finite legal c,v,b vector")
    alpha=cvb[0]-math.log(n-1)
    a=(n-1)*_normal_pair_mean(alpha,math.sqrt(cvb[1]),256)
    return PublicSimulationParameters(int(n),*map(float,cvb),float(a))


def public_bank_axes(n):
    if isinstance(n,bool) or not isinstance(n,Integral) or n<3:raise ValueError("Integer n>=3 required")
    return {"a":(2.,5.,9.),"v":(0.,.25,2.25,6.25),"b":tuple(sorted({0.,3/n,15/n,.25,1.,4.}))}


def legal_bank_grid(n,public_config=None):
    axes=public_bank_axes(n);valid=[];invalid=[]
    for a,v,b in itertools.product(axes["a"],axes["v"],axes["b"]):
        try:valid.append(public_simulation_parameters(n,a,v,b,public_config))
        except ValueError as exc:invalid.append({"n":int(n),"a":a,"v":v,"b":b,"reason":str(exc)})
    return {"axes":axes,"nodes":tuple(valid),"invalid_nodes":tuple(invalid),"simulation_started":False}


def calibration_seed(parameters,master_seed,replicate,*,version="S2-bank-v1",graph_hash=None):
    if not isinstance(parameters,PublicSimulationParameters):raise TypeError("Typed public simulation parameters required")
    if isinstance(master_seed,bool) or not isinstance(master_seed,Integral) or master_seed<0 or isinstance(replicate,bool) or not isinstance(replicate,Integral) or replicate<0:
        raise ValueError("Nonnegative public master seed and replicate required")
    if graph_hash is not None and not re.fullmatch(r"[a-f0-9]{64}",graph_hash):raise ValueError("Canonical graph SHA256 required")
    role="S2-CAL-DIRECT" if graph_hash is not None else "S2-CAL-BANK"
    key={"role":role,"public_parameters":parameters.to_dict(),"version":version,"graph_hash":graph_hash}
    digest=content_hash(key)
    return int(np.random.SeedSequence([int(master_seed),int(digest[:16],16),int(digest[16:32],16),int(replicate)]).generate_state(1,dtype=np.uint64)[0])


@dataclass(frozen=True)
class CalibrationNode:
    parameters:PublicSimulationParameters
    X:tuple
    N3:tuple
    seeds:tuple
    graph_hashes:tuple
    truth_hashes:tuple
    records_json:tuple
    version:str="S2-bank-v1"
    seed_role:str="S2-CAL-BANK"
    master_seed:int=20261203061
    conditioning_graph_hash:str|None=None
    covariance:tuple=field(init=False)
    node_hash:str=field(init=False)

    def __post_init__(self):
        if not isinstance(self.parameters,PublicSimulationParameters):raise TypeError("CalibrationNode requires public SIM parameters, not target labels")
        if self.seed_role not in ("S2-CAL-BANK","S2-CAL-DIRECT") or not isinstance(self.version,str) or not self.version:
            raise ValueError("Explicit public calibration role/version required")
        X=np.asarray(self.X,float);R=len(X)
        if X.ndim!=2 or X.shape[1]!=9 or R<2 or not np.isfinite(X).all():raise ValueError("Finite R>=2 by nine calibration matrix required")
        counts=np.asarray(self.N3,float)
        if counts.shape!=(R,) or not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts!=np.floor(counts)) or np.any(counts>math.comb(self.parameters.n,3)):
            raise ValueError("Legal simulated N3 required for every calibration graph")
        if self.parameters.b==0 and np.any(counts!=0):raise ValueError("Public b=0 calibration must have N3=0")
        if self.parameters.b==math.comb(self.parameters.n-1,2) and np.any(counts!=math.comb(self.parameters.n,3)):
            raise ValueError("Public pi=1 calibration must contain every triple")
        if len(self.seeds)!=R or len(set(self.seeds))!=R or any(isinstance(s,bool) or not isinstance(s,Integral) or s<0 for s in self.seeds):raise ValueError("Distinct recorded simulation seeds required")
        expected_role="S2-CAL-DIRECT" if self.conditioning_graph_hash is not None else "S2-CAL-BANK"
        if self.seed_role!=expected_role or tuple(self.seeds)!=tuple(calibration_seed(self.parameters,self.master_seed,i,
                version=self.version,graph_hash=self.conditioning_graph_hash) for i in range(R)):
            raise ValueError("Calibration seeds do not match the declared public role/coordinates")
        if any(len(getattr(self,key))!=R for key in ("graph_hashes","truth_hashes","records_json")):
            raise ValueError("Every calibration row needs full G/H evidence and hashes")
        for h in (*self.graph_hashes,*self.truth_hashes):
            if not isinstance(h,str) or not re.fullmatch(r"[a-f0-9]{64}",h):raise ValueError("Invalid calibration G/H SHA256")
        records=[]
        for i,encoded in enumerate(self.records_json):
            record=json.loads(encoded)
            if record["graph_hash"]!=self.graph_hashes[i] or record["truth_hash"]!=self.truth_hashes[i] or record["N3"]!=int(counts[i]) or record["seed"]!=int(self.seeds[i]):
                raise ValueError("Calibration evidence differs from matrix metadata")
            if content_hash(record["graph"])!=self.graph_hashes[i] or content_hash(record["truth"])!=self.truth_hashes[i]:
                raise ValueError("Calibration G/H evidence checksum mismatch")
            if record["graph"]["n"]!=self.parameters.n or record["truth"]["n"]!=self.parameters.n:
                raise ValueError("Calibration G/H node counts differ")
            graph=Graph(self.parameters.n,record["graph"]["edges"])
            truth=Hypergraph(self.parameters.n,record["truth"]["hyperedges"])
            if project(truth)[0]!=graph or sum(len(e)==3 for e in truth.edges)!=int(counts[i]):
                raise ValueError("Calibration projection/count evidence differs from its latent graph")
            if not np.array_equal(np.asarray(record["observed_moments"],float),X[i]):raise ValueError("Calibration moment record mismatch")
            records.append(json.dumps(record,sort_keys=True,allow_nan=False))
        object.__setattr__(self,"X",tuple(tuple(map(float,row)) for row in X))
        object.__setattr__(self,"N3",tuple(map(int,counts)))
        for key in ("seeds","graph_hashes","truth_hashes"):object.__setattr__(self,key,tuple(getattr(self,key)))
        object.__setattr__(self,"records_json",tuple(records))
        S=np.cov(X,rowvar=False,ddof=1)
        object.__setattr__(self,"covariance",tuple(tuple(map(float,row)) for row in S))
        object.__setattr__(self,"node_hash",content_hash(self.to_dict(include_hash=False)))

    @property
    def R(self):return len(self.X)

    def to_dict(self,*,include_hash=True):
        result={"parameters":self.parameters.to_dict(),"X":self.X,"N3":self.N3,"seeds":self.seeds,
            "graph_hashes":self.graph_hashes,"truth_hashes":self.truth_hashes,"records_json":self.records_json,
            "version":self.version,"seed_role":self.seed_role,"master_seed":self.master_seed,
            "conditioning_graph_hash":self.conditioning_graph_hash,"covariance":self.covariance,"R":self.R,
            "covariance_units":"original nine-moment units","information_regime":"public SIM-CAL",
            "covariance_is_true_population":False,"sample_covariance_ddof":1}
        S=np.asarray(self.covariance)/SCALES[:,None]/SCALES[None,:]
        result["full_scaled_spectral"]=_spectrum(S,1e-10)
        if include_hash:result["node_hash"]=self.node_hash
        return result

    @classmethod
    def from_dict(cls,value):
        p=dict(value["parameters"]);p.pop("alpha",None)
        node=cls(PublicSimulationParameters(**p),value["X"],value["N3"],value["seeds"],
            value["graph_hashes"],value["truth_hashes"],value["records_json"],value["version"],value["seed_role"],
            value["master_seed"],value["conditioning_graph_hash"])
        if node.node_hash!=value.get("node_hash") or content_hash(node.to_dict())!=content_hash(value):
            raise ValueError("Saved calibration node checksum/statistics changed")
        return node


def _save_gzip(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f".{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as stream:
            stream.write(json.dumps(jsonable(value),sort_keys=True,allow_nan=False).encode())
        temp.replace(path)
    finally:
        if temp.exists():temp.unlink()


def _read_node(path):
    with gzip.open(path,"rt") as stream:return CalibrationNode.from_dict(json.load(stream))


@contextmanager
def _cache_lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)


def _calibration_record(parameters,seed):
    graph,truth,generation=simulate_iid(parameters.n,parameters.alpha,math.sqrt(parameters.v),parameters.b,seed)
    g={"n":graph.n,"edges":sorted(graph.edges)};h={"n":truth.n,"hyperedges":sorted(truth.edges)}
    return {"graph":g,"truth":h,"graph_hash":content_hash(g),"truth_hash":content_hash(h),
        "observed_moments":observed_statistics(graph).tolist(),"N3":generation["N3"],"seed":int(seed),
        "public_simulation_parameters":parameters.to_dict(),"generation":generation,
        "information_regime":"public SIM-CAL; not target graph truth"}


def build_calibration_node(parameters,public_config=None,*,output=None,graph_hash=None):
    """Explicit simulation entry point. Nothing invokes it by default."""
    if not isinstance(parameters,PublicSimulationParameters):raise TypeError("Typed public simulation coordinates required")
    cfg=validate_public_config(public_config);lower,upper=public_bounds(parameters.n,cfg)
    if np.any(np.array([parameters.c,parameters.v,parameters.b])<lower) or np.any(np.array([parameters.c,parameters.v,parameters.b])>upper):raise ValueError("Calibration outside public parameter box")
    R=cfg["calibration_R"] if graph_hash is None else cfg["direct_calibration_R"]
    if graph_hash is not None and R>cfg["direct_max_graphs_per_target"]:raise ValueError("Direct calibration exceeds the deterministic per-target graph cap")
    seeds=tuple(calibration_seed(parameters,cfg["master_seed"],i,version=cfg["bank_version"],graph_hash=graph_hash) for i in range(R))
    key=content_hash({"public_parameters":parameters.to_dict(),"seeds":seeds,"version":cfg["bank_version"]})
    def build():
        records=[_calibration_record(parameters,seed) for seed in seeds]
        return CalibrationNode(parameters,tuple(tuple(r["observed_moments"]) for r in records),
            tuple(r["N3"] for r in records),seeds,tuple(r["graph_hash"] for r in records),
            tuple(r["truth_hash"] for r in records),tuple(json.dumps(r,sort_keys=True,allow_nan=False) for r in records),
            cfg["bank_version"],"S2-CAL-BANK" if graph_hash is None else "S2-CAL-DIRECT",cfg["master_seed"],graph_hash)
    if output is None:return build()
    directory=Path(output)/key;path=directory/"calibration_node.json.gz"
    with _cache_lock(directory/"cache.lock"):
        if path.exists():
            node=_read_node(path)
            if node.parameters!=parameters or node.seeds!=seeds or node.version!=cfg["bank_version"]:raise ValueError("Calibration cache key conflict")
            return node
        node=build();_save_gzip(path,node.to_dict());return node


def _axes(value):
    if not isinstance(value,Mapping) or set(value)!={"a","v","b"}:raise ValueError("Bank axes have exactly a,v,b")
    result={}
    for key,seq in value.items():
        a=np.asarray(seq,float)
        if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or np.any(np.diff(a)<=0) or np.any(a<0) or (key=="a" and np.any(a==0)):
            raise ValueError("Bank axes must be finite strictly increasing public coordinates")
        result[key]=tuple(map(float,a))
    return MappingProxyType(result)


@dataclass(frozen=True)
class FrozenBank:
    nodes:tuple=()
    axes_by_n:Mapping=field(default_factory=dict)
    version:str="S2-bank-v1"
    bank_hash:str=field(init=False)
    _index:Mapping=field(init=False,repr=False)

    def __post_init__(self):
        nodes=tuple(self.nodes)
        if any(not isinstance(node,CalibrationNode) for node in nodes):raise TypeError("FrozenBank accepts typed public calibration nodes only")
        axes={}
        for n,v in self.axes_by_n.items():
            try:nn=int(n)
            except (TypeError,ValueError):raise ValueError("Bank axes require integer n>=3")
            if isinstance(n,bool) or str(nn)!=str(n) or nn<3:raise ValueError("Bank axes require integer n>=3")
            axes[nn]=_axes(v)
        for n in {node.parameters.n for node in nodes}:axes.setdefault(n,_axes(public_bank_axes(n)))
        index={}
        for node in nodes:
            p=node.parameters;key=(p.n,p.a,p.v,p.b)
            if node.version!=self.version:raise ValueError("Bank/node version mismatch")
            if node.seed_role!="S2-CAL-BANK" or node.conditioning_graph_hash is not None:
                raise ValueError("Per-graph direct nodes cannot enter a shared frozen bank")
            if key in index:raise ValueError("Duplicate/conflicting frozen bank coordinate")
            if any(x not in axes[p.n][name] for x,name in ((p.a,"a"),(p.v,"v"),(p.b,"b"))):raise ValueError("Node does not belong to the frozen public axes")
            index[key]=node
        nodes=tuple(sorted(nodes,key=lambda node:(node.parameters.n,node.parameters.a,node.parameters.v,node.parameters.b)))
        object.__setattr__(self,"nodes",nodes);object.__setattr__(self,"axes_by_n",MappingProxyType(axes));object.__setattr__(self,"_index",MappingProxyType(index))
        object.__setattr__(self,"bank_hash",content_hash({"version":self.version,"axes":{n:dict(v) for n,v in axes.items()},"node_hashes":[node.node_hash for node in nodes]}))

    def lookup(self,n,a,v,b,public_config=None):
        if isinstance(n,bool) or not isinstance(n,Integral) or n<3:raise ValueError("Lookup requires integer n>=3")
        lower,upper=public_bounds(n,public_config)
        base={"bank_hash":self.bank_hash,"bank_version":self.version,"n":n,
            "query":{"a":a,"v":v,"b":b},"bank_mutated":False,"nearest_clipping_used":False}
        if n not in self.axes_by_n:return {**base,"status":"needs_direct_calibration","reason":"no_same_n_bank","raw_covariance":None}
        brackets=[]
        for name,x in (("a",a),("v",v),("b",b)):
            axis=self.axes_by_n[n][name]
            if isinstance(x,bool) or not isinstance(x,Real) or not math.isfinite(x) or x<axis[0] or x>axis[-1]:
                return {**base,"status":"needs_direct_calibration","reason":"outside_bank_axes","raw_covariance":None}
            if x in axis:brackets.append([(float(x),1.)]);continue
            hi_index=int(np.searchsorted(axis,x));lo,hi=axis[hi_index-1],axis[hi_index]
            brackets.append([(lo,(hi-x)/(hi-lo)),(hi,(x-lo)/(hi-lo))])
        corners=[];S=np.zeros((9,9))
        for corner in itertools.product(*brackets):
            coordinates=tuple(x[0] for x in corner);weight=math.prod(x[1] for x in corner)
            if weight==0:continue
            node=self._index.get((n,*coordinates))
            if node is None:return {**base,"status":"needs_direct_calibration","reason":"missing_or_illegal_corner","missing_corner":coordinates,"raw_covariance":None}
            point=np.array([node.parameters.c,node.parameters.v,node.parameters.b])
            if np.any(point<lower) or np.any(point>upper):
                return {**base,"status":"needs_direct_calibration","reason":"illegal_corner_for_public_box",
                    "illegal_corner":coordinates,"raw_covariance":None}
            S+=weight*np.asarray(node.covariance)
            corners.append({"a":coordinates[0],"v":coordinates[1],"b":coordinates[2],"weight":weight,"R":node.R,"node_hash":node.node_hash})
        return {**base,"status":"ok","raw_covariance":S,"corners":corners,
            "weight_sum":sum(c["weight"] for c in corners),"all_weights_nonnegative":all(c["weight"]>=0 for c in corners),
            "interpolated_covariance_is_true_population":False,"information_regime":"public SIM-CAL bank lookup"}

    def save(self,directory):
        directory=Path(directory);path=directory/"bank_manifest.json.gz"
        with _cache_lock(directory/"bank.lock"):
            if path.exists():
                with gzip.open(path,"rt") as stream:old=json.load(stream)
                if old["bank_hash"]!=self.bank_hash:raise ValueError("Cannot overwrite a different frozen bank")
                # Verify a previously frozen bank before writing any artifact.
                restored=type(self).load(directory)
                if restored.bank_hash!=self.bank_hash:raise ValueError("Frozen bank changed")
                count=len(old["nodes"])
            else:
                entries=[]
                for node in self.nodes:
                    node_path=directory/"nodes"/f"{node.node_hash}.json.gz"
                    if node_path.exists() and _read_node(node_path).node_hash!=node.node_hash:raise ValueError("Frozen bank node changed")
                    if not node_path.exists():_save_gzip(node_path,node.to_dict())
                    entries.append({"path":str(node_path.relative_to(directory)),"sha256":sha256_file(node_path),"node_hash":node.node_hash})
                manifest={"version":self.version,"bank_hash":self.bank_hash,"axes_by_n":{n:dict(v) for n,v in self.axes_by_n.items()},"nodes":entries}
                _save_gzip(path,manifest);count=len(entries)
        return {"directory":str(directory),"bank_hash":self.bank_hash,"manifest_sha256":sha256_file(path),"nodes":count}

    @classmethod
    def load(cls,directory):
        directory=Path(directory)
        with gzip.open(directory/"bank_manifest.json.gz","rt") as stream:m=json.load(stream)
        nodes=[]
        for e in m["nodes"]:
            path=directory/e["path"]
            if sha256_file(path)!=e["sha256"]:raise ValueError("Frozen bank file changed")
            node=_read_node(path)
            if node.node_hash!=e["node_hash"]:raise ValueError("Frozen bank node changed")
            nodes.append(node)
        bank=cls(tuple(nodes),m["axes_by_n"],m["version"])
        if bank.bank_hash!=m["bank_hash"]:raise ValueError("Frozen bank manifest changed")
        return bank


def _spectrum(S,rcond):
    eigen=np.linalg.eigvalsh((S+S.T)/2);singular=np.linalg.svd(S,compute_uv=False)
    threshold=rcond*singular[0] if len(singular) else 0.;rank=int(sum(singular>threshold))
    return {"eigenvalues":eigen.tolist(),"rank":rank,"minimum_eigenvalue":float(eigen[0]),
        "condition_number":float(singular[0]/singular[-1]) if singular[-1]>0 else None,
        "numerically_positive_definite":bool(eigen[0]>0 and rank==len(S)),"rcond":rcond}


def prepare_working_covariance(raw_covariance,moment_indices,public_config=None):
    """RAW -> single declared weak ridge -> identity, with original S intact."""
    cfg=validate_public_config(public_config);S=np.asarray(raw_covariance,float);ix=list(moment_indices)
    if S.shape!=(9,9) or not np.isfinite(S).all() or not ix or len(set(ix))!=len(ix) or any(isinstance(i,bool) or not isinstance(i,Integral) or not 0<=i<9 for i in ix):
        raise ValueError("Full finite nine-moment covariance and distinct legal selected indices required")
    if not np.allclose(S,S.T,atol=1e-12,rtol=1e-10):raise ValueError("Asymmetric raw covariance cannot be used")
    scale=SCALES[ix];selected=S[np.ix_(ix,ix)];Ss=selected/scale[:,None]/scale[None,:]
    original=_spectrum(Ss,cfg["rcond"]);working=Ss.copy();method="RAW";epsilon=0.
    spectral_scale=max(float(np.max(np.abs(original["eigenvalues"]))),np.finfo(float).tiny)
    if original["minimum_eigenvalue"] < -1e-10*spectral_scale:
        raise ValueError("Raw covariance is materially indefinite; inspect calibration evidence")
    if not original["numerically_positive_definite"]:
        diagonal_mean=float(np.mean(np.diag(Ss)))
        epsilon=cfg["ridge_relative"]*diagonal_mean if diagonal_mean>0 else 0.
        candidate=Ss+epsilon*np.eye(len(ix));candidate_spectrum=_spectrum(candidate,cfg["rcond"])
        if epsilon>0 and candidate_spectrum["numerically_positive_definite"]:working=candidate;method="WEAK-RIDGE"
        else:working=np.eye(len(ix));method="IDENTITY";epsilon=0.
    L=np.linalg.cholesky(working);weight=np.linalg.solve(L.T,np.linalg.solve(L,np.eye(len(ix))))
    return {"status":"ok","raw_covariance":S.copy(),"moment_indices":ix,"selected_raw_covariance":selected,
        "covariance_scaled":Ss,"working_covariance_scaled":working,"weight_scaled":weight,
        "covariance_method":method,"ridge_epsilon_scaled":epsilon,"raw_spectral":original,
        "working_spectral":_spectrum(working,cfg["rcond"]),"working_covariance_is_true_population":False,
        "raw_matrix_clipped_or_projected":False,"raw_covariance_available":True,"regularization_applied":method!="RAW",
        "weight_fallback":method=="IDENTITY","covariance_units":"selected fixed S1 moment scales",
        "information_upper_bound_enforced_by_clipping":False}


def graph_only_hash(graph):
    if not isinstance(graph,Graph):raise TypeError("Graph-only hashing requires Graph")
    return content_hash({"n":graph.n,"edges":sorted(graph.edges)})


class _CalibrationDeadlineExceeded(RuntimeError):
    pass


@contextmanager
def _direct_timer(seconds):
    """Interrupt a main-thread record; otherwise check between complete graphs.

    An existing owner of SIGALRM keeps its timer. The reported mode makes the
    weaker cooperative guarantee explicit on unsupported/non-main contexts.
    """
    hard=(seconds is not None and threading.current_thread() is threading.main_thread()
        and hasattr(signal,"setitimer") and hasattr(signal,"ITIMER_REAL")
        and signal.getitimer(signal.ITIMER_REAL)==(0.,0.))
    mode="POSIX_interrupt" if hard else "per_graph_deadline" if seconds is not None else "unlimited"
    if not hard:
        yield mode;return
    previous=signal.getsignal(signal.SIGALRM)
    def expired(signum,frame):raise _CalibrationDeadlineExceeded("Direct calibration wall budget exhausted")
    signal.signal(signal.SIGALRM,expired)
    try:
        signal.setitimer(signal.ITIMER_REAL,float(seconds));yield mode
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.)
        signal.signal(signal.SIGALRM,previous)


_DIRECT_MEMORY_CACHE={}
_DIRECT_MEMORY_LOCK=threading.RLock()


def _direct_identity(p,cfg,graph_hash,seconds):
    seeds=[calibration_seed(p,cfg["master_seed"],i,version=cfg["bank_version"],graph_hash=graph_hash)
        for i in range(cfg["direct_calibration_R"])]
    identity={"schema":"S2-direct-outcome-v1","public_parameters":p.to_dict(),"seeds_planned":seeds,
        "version":cfg["bank_version"],"master_seed":cfg["master_seed"],
        "conditioning_graph_hash":graph_hash,"R_planned":len(seeds),"time_limit":seconds}
    return identity,content_hash(identity)


def _check_partial_record(record,p,seed):
    if record["seed"]!=seed or record["public_simulation_parameters"]!=p.to_dict():
        raise ValueError("Direct calibration record seed/parameters changed")
    g,h=record["graph"],record["truth"]
    if g["n"]!=p.n or h["n"]!=p.n or content_hash(g)!=record["graph_hash"] or content_hash(h)!=record["truth_hash"]:
        raise ValueError("Direct calibration partial G/H checksum changed")
    graph=Graph(p.n,g["edges"]);truth=Hypergraph(p.n,h["hyperedges"])
    if project(truth)[0]!=graph or sum(len(e)==3 for e in truth.edges)!=record["N3"]:
        raise ValueError("Direct calibration partial projection/count changed")
    x=np.asarray(record["observed_moments"],float)
    if x.shape!=(9,) or not np.isfinite(x).all():raise ValueError("Invalid direct calibration partial moments")


def _verify_direct_outcome(value):
    """Check both complete and interrupted calibration evidence without sampling."""
    value=copy.deepcopy(value);declared_hash=value.pop("outcome_hash",None)
    if content_hash(value)!=declared_hash:raise ValueError("Direct calibration outcome checksum changed")
    identity=value["identity"];p=dict(identity["public_parameters"]);p.pop("alpha",None)
    params=PublicSimulationParameters(**p)
    cfg={"master_seed":identity["master_seed"],"bank_version":identity["version"],
        "direct_calibration_R":identity["R_planned"]}
    expected,key=_direct_identity(params,cfg,identity["conditioning_graph_hash"],identity["time_limit"])
    if identity!=expected or value["cache_key"]!=key:raise ValueError("Direct calibration cache identity changed")
    budget=value["budget"];completed=value["completed_seeds"]
    if completed!=identity["seeds_planned"][:len(completed)] or budget["completed_R"]!=len(completed):
        raise ValueError("Direct calibration completed seed prefix changed")
    attempted=value["attempted_seeds"]
    if attempted!=identity["seeds_planned"][:len(attempted)] or not len(completed)<=len(attempted)<=min(len(completed)+1,identity["R_planned"]):
        raise ValueError("Direct calibration attempted seed prefix changed")
    if budget["time_limit"]!=identity["time_limit"] or budget["R_planned"]!=identity["R_planned"] or budget["status"]!=value["status"]:
        raise ValueError("Direct calibration budget evidence changed")
    if value["status"]=="complete":
        node=CalibrationNode.from_dict(value["node"])
        if node.parameters!=params or list(node.seeds)!=completed or len(completed)!=identity["R_planned"] or node.conditioning_graph_hash!=identity["conditioning_graph_hash"]:
            raise ValueError("Completed direct calibration identity changed")
        if budget["time_limit"] is not None and budget["wall_seconds"]>budget["time_limit"]:
            raise ValueError("Over-budget direct calibration cannot be admitted")
        if value["partial_records"]:raise ValueError("Complete calibration cannot claim partial evidence")
    elif value["status"] in ("resource_failure","calibration_failure"):
        if value["node"] is not None or len(value["partial_records"])!=len(completed):
            raise ValueError("Incomplete calibration cannot supply a covariance node")
        for record,seed in zip(value["partial_records"],completed):_check_partial_record(record,params,seed)
    else:raise ValueError("Unknown direct calibration outcome status")
    value["outcome_hash"]=declared_hash
    return value


def read_direct_calibration_outcome(path):
    """Read and validate complete/failed direct evidence for a closing audit."""
    path=Path(path)
    with gzip.open(path,"rt") as stream:value=_verify_direct_outcome(json.load(stream))
    if value["cache_key"]!=path.parent.name:raise ValueError("Direct calibration directory key changed")
    node_path=path.parent/"calibration_node.json.gz"
    if value["status"]=="complete":
        if not node_path.exists() or _read_node(node_path).node_hash!=value["node"]["node_hash"]:
            raise ValueError("Direct calibration node archive differs from its budget outcome")
    elif node_path.exists():raise ValueError("Failed direct calibration cannot have an admissible node archive")
    return value


def _direct_calibration(p,cfg,graph_hash,seconds,evidence_dir):
    identity,key=_direct_identity(p,cfg,graph_hash,seconds)
    def build():
        started=time.monotonic();deadline=started+seconds if seconds is not None else math.inf
        records=[];attempted=[];node=None;status="complete";error=None;mode="unlimited"
        try:
            with _direct_timer(seconds) as mode:
                for seed in identity["seeds_planned"]:
                    if time.monotonic()>=deadline:raise _CalibrationDeadlineExceeded("Direct calibration wall budget exhausted")
                    attempted.append(seed);records.append(_calibration_record(p,seed))
                    if time.monotonic()>=deadline:raise _CalibrationDeadlineExceeded("Direct calibration wall budget exhausted")
                node=CalibrationNode(p,[r["observed_moments"] for r in records],[r["N3"] for r in records],
                    identity["seeds_planned"],[r["graph_hash"] for r in records],[r["truth_hash"] for r in records],
                    [json.dumps(r,sort_keys=True,allow_nan=False) for r in records],cfg["bank_version"],
                    "S2-CAL-DIRECT",cfg["master_seed"],graph_hash)
                if time.monotonic()>=deadline:raise _CalibrationDeadlineExceeded("Direct calibration wall budget exhausted")
        except _CalibrationDeadlineExceeded as exc:
            status="resource_failure";node=None;error={"type":type(exc).__name__,"message":str(exc)}
        except Exception as exc:
            status="calibration_failure";node=None;error={"type":type(exc).__name__,"message":str(exc)}
        wall=time.monotonic()-started
        # A deadline may land between the final check and leaving the context.
        if seconds is not None and wall>seconds and status=="complete":
            status="resource_failure";node=None;error={"type":"_CalibrationDeadlineExceeded","message":"Direct calibration final wall budget exhausted"}
        value={"identity":identity,"cache_key":key,"status":status,
            "budget":{"status":status,"time_limit":seconds,"wall_seconds":wall,
                "R_planned":len(identity["seeds_planned"]),"completed_R":len(records),
                "deadline_mode":mode,"resource_failure":status=="resource_failure",
                "archive_io_in_generation_budget":False},"attempted_seeds":attempted,
            "completed_seeds":[r["seed"] for r in records],"failure":error,
            "node":node.to_dict() if node is not None else None,
            "partial_records":records if node is None else [],
            "incomplete_sample_covariance_used":False}
        value["outcome_hash"]=content_hash(value)
        return _verify_direct_outcome(value)
    if evidence_dir is None:
        with _DIRECT_MEMORY_LOCK:
            hit=key in _DIRECT_MEMORY_CACHE
            if not hit:_DIRECT_MEMORY_CACHE[key]=build()
            return copy.deepcopy(_DIRECT_MEMORY_CACHE[key]),None,hit
    directory=Path(evidence_dir)/key;path=directory/"calibration_outcome.json.gz"
    with _cache_lock(directory/"cache.lock"):
        if path.exists():return read_direct_calibration_outcome(path),path,True
        node_path=directory/"calibration_node.json.gz"
        if node_path.exists():raise ValueError("Direct calibration archive lacks its budget outcome; restore/review, do not retry")
        value=build()
        if value["node"] is not None:_save_gzip(node_path,value["node"])
        _save_gzip(path,value)
        return value,path,False


def lookup_pilot_covariance(pilot,n,bank,public_config=None,graph_hash=None,*,
        moment_indices=(0,4,5,2,7),allow_direct=False,evidence_dir=None,time_limit=None):
    """Public graph-derived pilot lookup; explicit per-G simulation if enabled.

    Every graph gets the same fixed direct-calibration allowance. No global
    first-come budget, scene labels, target counts, or target truth are read.
    """
    if time_limit is not None:_positive(time_limit,"direct calibration time_limit")
    seconds=float(time_limit) if time_limit is not None else None
    if not isinstance(bank,FrozenBank):raise TypeError("Immutable public FrozenBank required")
    cfg=validate_public_config(public_config);p=_pilot_parameters(n,pilot,cfg)
    if bank.version!=cfg["bank_version"]:raise ValueError("Frozen bank and public algorithm version differ")
    result=bank.lookup(n,p.a,p.v,p.b,cfg)
    result.update(pilot_cvb=[p.c,p.v,p.b],pilot_a=p.a,calibration_uses_target_truth=False)
    if result["status"]!="ok":
        if not allow_direct:return result
        R=cfg["direct_calibration_R"]
        if not cfg["allow_direct_calibration"] or R>cfg["direct_max_graphs_per_target"]:
            prepared=prepare_working_covariance(np.zeros((9,9)),moment_indices,cfg)
            prepared.update(raw_covariance=None,selected_raw_covariance=None,covariance_scaled=None,
                raw_spectral=None,raw_covariance_available=False)
            return {**result,**prepared,"lookup_status":"needs_direct_calibration",
                "calibration_source":"fixed_scale_budget_fallback","direct_graphs":0,
                "direct_graph_cap_per_target":cfg["direct_max_graphs_per_target"],
                "global_first_come_budget_used":False}
        if not isinstance(graph_hash,str) or not re.fullmatch(r"[a-f0-9]{64}",graph_hash):
            raise ValueError("Explicit graph-only SHA256 required for direct calibration")
        lookup_started=time.monotonic()
        outcome,outcome_path,hit=_direct_calibration(p,cfg,graph_hash,seconds,evidence_dir)
        result.update(calibration_status=outcome["status"],calibration_budget=outcome["budget"],
            calibration_cache_key=outcome["cache_key"],calibration_cache_hit=hit,
            calibration_current_lookup_wall_seconds=time.monotonic()-lookup_started,
            calibration_cache_scope="persistent_content_key" if evidence_dir is not None else "process_memory",
            direct_graphs=len(outcome["completed_seeds"]),direct_attempted_graphs=len(outcome["attempted_seeds"]),
            direct_planned_graphs=R,graph_hash=graph_hash,
            direct_graph_cap_per_target=cfg["direct_max_graphs_per_target"],global_first_come_budget_used=False)
        if outcome_path is None:result["calibration_outcome"]=outcome
        else:result.update(calibration_outcome_path=str(outcome_path),calibration_outcome_sha256=sha256_file(outcome_path))
        if outcome["status"]!="complete":
            prepared=prepare_working_covariance(np.zeros((9,9)),moment_indices,cfg)
            prepared.update(raw_covariance=None,selected_raw_covariance=None,covariance_scaled=None,
                raw_spectral=None,raw_covariance_available=False)
            return {**result,**prepared,"lookup_status":"direct_calibration_"+outcome["status"],
                "calibration_source":"fixed_scale_calibration_"+outcome["status"]+"_fallback",
                "calibration_failure":outcome["failure"],"incomplete_sample_covariance_used":False}
        node=CalibrationNode.from_dict(outcome["node"])
        result.update(raw_covariance=np.array(node.covariance),status="ok",calibration_source="per_graph_direct",
            direct_graphs=node.R,node_hash=node.node_hash,graph_hash=graph_hash,
            direct_graph_cap_per_target=cfg["direct_max_graphs_per_target"],global_first_come_budget_used=False)
        if evidence_dir is None:result["calibration_evidence"]=node.to_dict()
        else:
            path=outcome_path.parent/"calibration_node.json.gz"
            result.update(calibration_evidence_path=str(path),calibration_evidence_sha256=sha256_file(path))
    else:result.update(calibration_source="frozen_bank_interpolation",direct_graphs=0)
    return {**result,**prepare_working_covariance(result["raw_covariance"],moment_indices,cfg)}
