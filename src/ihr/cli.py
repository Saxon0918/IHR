"""Portable command-line entry point."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "1")

import numpy as np
import yaml

from .api import reconstruct
from .experiments import run_e0, run_experiment, assess_oracle_gate
from .external import availability
from .io import load_graph, save_graph, save_truth, save_scores, read_cornell, write_json
from .plotting import plot_experiment_csv, plot_phase_regions


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ihr", description="Identifiability-aware hypergraph reconstruction research")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("e0", help="Run deterministic/Monte Carlo correctness tests and appendix reproduction")
    run = sub.add_parser("run", help="Run a versioned E1--E6 YAML experiment with resume")
    run.add_argument("config", type=Path)
    run.add_argument("--no-resume", action="store_true")
    revision = sub.add_parser("revision", help="Run a gated, separately versioned Phase A/B revision configuration")
    revision.add_argument("config", type=Path)
    revision.add_argument("--no-resume", action="store_true")
    stage3 = sub.add_parser("stage3", help="Run a source-frozen D0/D1 diagnostic configuration")
    stage3.add_argument("config", type=Path)
    stage3.add_argument("--no-resume", action="store_true")
    stage4 = sub.add_parser("stage4", help="Run frozen Stage4 S0 mathematical or historical diagnostics only")
    stage4.add_argument("config", type=Path)
    s1 = sub.add_parser("stage4-s1", help="Run source-frozen S1 information validation only")
    s1.add_argument("config", type=Path)
    s2 = sub.add_parser("stage4-s2", help="Run gated, source-frozen S2 geometry and graph-only estimation research")
    s2.add_argument("config", type=Path)
    gate = sub.add_parser("oracle-gate", help="Assess predeclared E3 Oracle smoke screen")
    gate.add_argument("run_directory", type=Path)
    reconstruct_cmd = sub.add_parser("reconstruct", help="Reconstruct using graph and public configuration only")
    reconstruct_cmd.add_argument("graph", type=Path)
    reconstruct_cmd.add_argument("--config", type=Path, required=True)
    reconstruct_cmd.add_argument("--output", type=Path, required=True)
    reconstruct_cmd.add_argument("--seed", type=int, default=0)
    prepare = sub.add_parser("prepare-cornell", help="Filter original event records, then project")
    prepare.add_argument("--nverts", required=True, type=Path)
    prepare.add_argument("--simplices", required=True, type=Path)
    prepare.add_argument("--times", type=Path)
    prepare.add_argument("--max-order", type=int, default=3)
    prepare.add_argument("--time-start", type=float)
    prepare.add_argument("--time-end", type=float)
    prepare.add_argument("--node-subset", type=Path, help="JSON list of original labels; complete events only")
    prepare.add_argument("--output", type=Path, required=True)
    plot = sub.add_parser("plot", help="Render actual result CSV files and analytic design regions")
    plot.add_argument("run_directory", type=Path)
    plot.add_argument("--experiment", choices=["e1", "e3"], required=True)
    sub.add_parser("external-status", help="Show external author implementation availability")
    args = parser.parse_args(argv)
    if args.command == "e0":
        print(run_e0(args.root))
    elif args.command == "run":
        print(run_experiment(args.config, args.root, resume=not args.no_resume))
    elif args.command == "stage3":
        from .stage3_experiments import run_stage3
        print(run_stage3(args.config, args.root, resume=not args.no_resume))
    elif args.command == "stage4":
        from .stage4_experiments import run_stage4
        print(run_stage4(args.config, args.root))
    elif args.command == "stage4-s1":
        from .stage4_s1_experiments import run_s1
        print(run_s1(args.config, args.root))
    elif args.command == "stage4-s2":
        from .stage4_s2_experiments import run_s2
        print(run_s2(args.config, args.root))
    elif args.command == "revision":
        from .revision_experiments import run_revision
        print(run_revision(args.config, args.root, resume=not args.no_resume))
    elif args.command == "oracle-gate":
        print(json.dumps(assess_oracle_gate(args.run_directory, args.root), ensure_ascii=False, indent=2))
    elif args.command == "reconstruct":
        graph = load_graph(args.graph)
        config = yaml.safe_load(args.config.read_text())
        result = reconstruct(graph, config, np.random.default_rng(args.seed))
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "predicted_hyperedges.json", {"hyperedges": sorted(result.edges)})
        write_json(args.output / "diagnostics.json", result.diagnostics)
        for name, edges in result.decisions.items():
            write_json(args.output / f"predicted_{name}.json", {"hyperedges": sorted(edges)})
        if result.scores is not None:
            save_scores(args.output / "posterior_scores.jsonl", result.scores)
        print(args.output)
    elif args.command == "prepare-cornell":
        nodes = None if args.node_subset is None else json.loads(args.node_subset.read_text())
        truth, graph, report = read_cornell(args.nverts, args.simplices, args.times, max_order=args.max_order,
                                          time_start=args.time_start, time_end=args.time_end, node_subset=nodes)
        save_graph(args.output / "graph.json", graph, args.max_order)
        save_truth(args.output / "truth.json", truth, report)
        write_json(args.output / "preprocessing.json", report)
        print(args.output)
    elif args.command == "plot":
        plot_experiment_csv(args.run_directory / "theory.csv" if args.experiment == "e1" else args.run_directory / "metrics.csv",
                            args.run_directory / "figures", experiment=args.experiment)
    else:
        print(json.dumps(availability(args.root), indent=2))


if __name__ == "__main__":
    main()
