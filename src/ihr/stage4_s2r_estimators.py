"""Narrow graph-only S2r I-weight estimators; no FGMM/bank execution.

Only the observed graph's n and edge set are copied into the interface.
Extraneous latent attributes are never inspected, hashed or forwarded.
Fixed Oracle weights belong in the separate experimental controller.
"""
from __future__ import annotations

import time
import numpy as np
from .data import Graph
from .io import content_hash
from .stage4_s1_simulation import observed_statistics
from .stage4_s2_bank import graph_only_hash
from .stage4_s2_solver import public_start_grid, _START_GRID_CACHE, _grid_key
from .stage4_s2_population import MOMENT_SETS
from .stage4_s2r_solver import (validate_s2r_config, solve_s2r_fixed_weight,
                               solve_ext3_profile_s2r)


ESTIMATOR_VERSION="S2r-graph-only-I-v1"


def _input(graph,public_config,start_grid):
    started=time.monotonic()
    cfg=validate_s2r_config(public_config)
    if not isinstance(graph,Graph) or graph.n<3:
        raise TypeError("S2r graph-only estimation accepts an observed Graph with n>=3")
    observed=Graph(graph.n,graph.edges)
    observe_started=time.monotonic()
    values=np.asarray(observed_statistics(observed),float)
    observe_wall=time.monotonic()-observe_started
    grid_started=time.monotonic()
    cold=(start_grid is None and _grid_key(observed.n,cfg) not in _START_GRID_CACHE)
    grid=public_start_grid(observed.n,cfg) if start_grid is None else start_grid
    grid_wall=time.monotonic()-grid_started
    return observed,cfg,values,grid,started,{"observation_wall_seconds":observe_wall,
        "grid_build_wall_current":grid_wall,"grid_cache_hit":not cold if start_grid is None else None,
        "grid_build_population_calls":len(grid) if cold else 0,
        "grid_build_calls_measurement_scope":"complete_public_ALL9_requests_if_cold",
        "grid_scalar_root_calls":None,"grid_supplied_by_caller":start_grid is not None}


def _finish(graph,cfg,X,fit,started,measure,method,*,stages=None,fallback=None):
    wall=time.monotonic()-started
    numerical=bool(fit.get("joint_quality",False))
    pipeline_ok=wall<=cfg["time_limit"]
    stages={"native":fit} if stages is None else stages
    return {**fit,"method":method,"version":ESTIMATOR_VERSION,"n":graph.n,
        "graph_hash":graph_only_hash(graph),"public_config_hash":content_hash(cfg),
        "information_regime":"graph_only","truth_accessed":False,
        "randomness_uses_truth_hash":False,"random_restarts_used":False,
        "observed_all9":X.copy(),"fallback":fallback,"native_legal_output":bool(fit.get("legal_output")) and fallback is None,
        "pipeline_stages":stages,"numerical_joint_quality":numerical,
        "pipeline_joint_quality":bool(numerical and pipeline_ok),
        "pipeline_wall_seconds":wall,"pipeline_limit":cfg["time_limit"],
        "pipeline_wall_cap_exceeded_measured":not pipeline_ok,
        "pipeline_wall_overage_seconds":max(0.,wall-cfg["time_limit"]),
        "total_population_calls":sum((f.get("resources") or {}).get("population_calls",0) for f in stages.values()),
        "measurement_scope":"current_graph_pipeline_including_observation_and_current_grid_build_or_lookup",
        "resource_measurements":measure,"global_certified":False}


def fit_common_s2r(graph,public_config=None,rng=None,*,moment_set="RE3",start_grid=None,path="R-HYBRID"):
    """I-weight RE3, RE4 or EXT5, accepting only the observed graph."""
    if moment_set not in ("RE3","RE4","EXT5","EXT5-C10"):
        raise ValueError("Common S2r comparators are RE3, RE4, EXT5-C10")
    name="EXT5-C10" if moment_set=="EXT5" else moment_set
    G,cfg,X,grid,started,measure=_input(graph,public_config,start_grid)
    fit=solve_s2r_fixed_weight(G.n,X,name,public_config=cfg,start_grid=grid,path=path)
    return _finish(G,cfg,X,fit,started,measure,"COMMON-"+name+"-I")


def fit_ext3_s2r(graph,public_config=None,rng=None,*,start_grid=None,path="R-HYBRID"):
    """Exact-profile EXT3 followed by full EXT3 fit, retaining no-legal fallback."""
    G,cfg,X,grid,started,measure=_input(graph,public_config,start_grid)
    fit=solve_ext3_profile_s2r(G.n,X,cfg,start_grid=grid,path=path)
    stages={"native_profile":fit};fallback=None
    if not fit.get("legal_output"):
        remaining_seconds=cfg["time_limit"]-(time.monotonic()-started)
        remaining_calls=cfg["max_population_calls"]-(fit.get("resources") or {}).get("population_calls",0)
        if remaining_seconds>.05 and remaining_calls>=3:
            remaining={**cfg,"time_limit":remaining_seconds,"max_population_calls":remaining_calls,
                       "max_nfev":min(cfg["max_nfev"],remaining_calls)}
            common=solve_s2r_fixed_weight(G.n,X,"RE3",public_config=remaining,start_grid=grid,path=path)
            stages["common_RE3_fallback"]=common
            if common.get("legal_output"):
                fit=common;fallback="EXT3_to_common_RE3_no_native_legal_output"
    return _finish(G,cfg,X,fit,started,measure,"EXT3-PROFILE",stages=stages,fallback=fallback)
