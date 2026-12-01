# IHR implementation contract

Source: hypergraph_reconstruction_research_protocol.md v1.0 (2026-12-01).
All code uses hyperedge size k as order k, as in the protocol.

## Shared interfaces

`ihr.data`: `Graph(n, edges)` and `Hypergraph(n, edges)` dataclasses, validated canonical sorted tuple edges; `all_pairs(n)` returns lexicographic tuple pairs; `pairs_of(edge)`; `project(h) -> (Graph, dict[pair,int])`; `sample_uniform(n,p_by_size,rng)`; `sample_heterogeneous(n,rho,pi,rng)` where rho maps all pairs, pi maps sizes or tuples; `sample_controlled(n,m2,m3,kind,strength,rng)` for explicitly non-independent stress tests. Graph includes isolated nodes.

`ihr.candidates`: `enumerate_candidates(graph,max_order=3,max_candidates=100000)` returns CandidateIndex with `.candidates` tuple higher cliques, `.components` tuple tuples of candidate indices, `.truncated` bool, `.status` str, `.pair_to_candidates` dict pair -> tuple indices. A cap must be explicit, not called complete.

`ihr.theory`: `uniform_stats(n,p2,p3)` dict includes hidden2, false3, oracle_risk2, oracle_risk3_coord, expected_m2, expected_m3; `heterogeneous_stats(n,rho,pi)` same; `nested_bound(n,p_by_size,k)`; `phase_regions(delta2,delta3)`; exact ceiling computed by enumeration or graph repetitions, not by independent-pair approximation.

`ihr.baselines`: `reconstruct_baseline(graph,name,max_order=3)` returns set tuples; names pairwise, all_cliques, triangles_residual, maximal_cliques, r7_maximal (size exactly k). External adapters owned by root.

`ihr.inference`: `posterior(graph,rho,pi,max_order=3,config=None,rng=None)` accepts rho dict pair->float (all pairs) or scalar, pi dict size->float or tuple->float or scalar. Returns PosteriorResult with `.higher_prob`, `.dyad_prob`, `.cover_prob` dict tuple->float; `.marginal_edges`, `.feasible_edges`, `.joint_map_edges` sets tuples; `.diagnostics` dict; `.log_evidence` float or None. `config` dict keys exact_limit, chains, burn_in, samples, max_candidates, time_limit. `.feasible_edges` is high-order marginalized MAP plus conditional dyad modes, with approximate status where necessary. Keep decision objectives explicit. `score`, local delta and `milp_map` are public for tests. Noise support optional argument/config with sensitivity s and false_positive f; hard noiseless branch separate.

`ihr.background`: `fit_background(graph,model='degree',max_order=3,config=None,rng=None)` returns FitResult `.rho`, `.pi`, `.posterior`, `.diagnostics`; only graph and public configuration accepted. Models uniform/degree/block/degree_block. Fit conditional fixed estimated partitions first; regularized MCEM and all-pair fitting. Fixed public pi is default; learning pi uses full universe. Exact-evidence monotonicity must include all constants.

`ihr.evaluation`: `evaluate(predicted,truth,graph,scores=None,max_order=3,universe='full') -> dict`; scores tuple->float or PosteriorResult is handled by runner; `structural_stats(truth,graph,max_order=3)`; `aggregate(records,seed=0,bootstrap=2000)`; calibration/risk-coverage functions. All undefined metrics JSON null. Primary per_order keys strings '2','3'. Each contains tp,fp,fn,precision,recall,f1,jaccard,ap,brier,nll, exact, true_count; global contains exact,jaccard,projection_violation. All universes and default score explicit. Return numerators and denominators for strata.

Keep source files within assigned ownership. Root owns CLI, experiment runners, configs, provenance, IO, docs, external baselines. Independent tests may import the shared contracts above. Do not claim finite-sample experiments prove theorems or novelty.
