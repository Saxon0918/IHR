"""Stable input contracts. Truth is never read by a reconstruction entry point."""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from .data import Graph, Hypergraph, project


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return [jsonable(v) for v in sorted(value)]
    if isinstance(value, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def dumps(value: Any) -> str:
    return json.dumps(jsonable(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def content_hash(value: Any) -> str:
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def save_graph(path: str | Path, graph: Graph, max_order: int = 3) -> None:
    write_json(path, {"schema_version": 1, "n": graph.n, "edges": sorted(graph.edges),
                      "public_config": {"max_order": max_order}})


def load_graph(path: str | Path) -> Graph:
    obj = json.loads(Path(path).read_text())
    return Graph(obj["n"], obj["edges"])


def save_truth(path: str | Path, truth: Hypergraph, metadata: dict | None = None) -> None:
    write_json(path, {"schema_version": 1, "n": truth.n, "hyperedges": sorted(truth.edges),
                      "metadata": metadata or {}})


def load_truth(path: str | Path) -> Hypergraph:
    obj = json.loads(Path(path).read_text())
    return Hypergraph(obj["n"], obj["hyperedges"])


def save_scores(path: str | Path, scores: dict, *, universe: str = "full", default: float = 0.0) -> None:
    """Sparse JSONL is the portable Parquet alternative permitted by the protocol."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        stream.write(dumps({"schema_version": 1, "universe": universe, "default_score": default}) + "\n")
        for edge, probability in sorted(scores.items()):
            stream.write(dumps({"edge": edge, "probability": float(probability)}) + "\n")


def read_cornell(nverts_path, simplices_path, times_path=None, *, max_order=3,
                 time_start=None, time_end=None, node_subset=None):
    """Parse full records before filtering. No event truncation or simplicial closure.

    Node universe is fixed from the complete raw records, or an explicit node subset.
    Raw labels are mapped in sorted order. Times use [start,end); disjoint windows can
    be constructed by the caller. Identical events are deduplicated only at the end.
    """
    if isinstance(max_order, bool) or not isinstance(max_order, Integral) or max_order < 2:
        raise ValueError("max_order must be an integer >=2")
    counts = [int(x) for x in Path(nverts_path).read_text().split()]
    flat = [int(x) for x in Path(simplices_path).read_text().split()]
    if any(k < 0 for k in counts) or sum(counts) != len(flat):
        raise ValueError("nverts sum does not match simplices record count")
    times = None if times_path is None else [float(x) for x in Path(times_path).read_text().split()]
    if times is not None and (len(times) != len(counts) or not np.isfinite(times).all()):
        raise ValueError("times count must equal event count and values must be finite")
    if times is None and (time_start is not None or time_end is not None):
        raise ValueError("time-window filtering requires a times file")
    labels = sorted(set(flat) if node_subset is None else set(map(int, node_subset)))
    mapping = {v: i for i, v in enumerate(labels)}
    keep = set(labels)
    events, offset = [], 0
    reasons = {"time": 0, "outside_nodes": 0, "too_small": 0, "above_max_order": 0}
    duplicate_nodes = 0
    for index, count in enumerate(counts):
        raw = flat[offset:offset + count]
        offset += count
        event = set(raw)
        duplicate_nodes += len(raw) - len(event)
        t = None if times is None else times[index]
        if t is not None and ((time_start is not None and t < time_start) or
                              (time_end is not None and t >= time_end)):
            reasons["time"] += 1
            continue
        if not event <= keep:
            reasons["outside_nodes"] += 1
            continue
        if len(event) < 2:
            reasons["too_small"] += 1
            continue
        if len(event) > max_order:
            reasons["above_max_order"] += 1
            continue
        events.append(tuple(sorted(mapping[v] for v in event)))
    truth = Hypergraph(len(labels), events)
    graph, _ = project(truth)
    report = {"raw_event_count": len(counts), "raw_node_count": len(set(flat)),
              "retained_unique_events": len(truth.edges), "retained_nodes": len(labels),
              "duplicate_events_removed": len(events) - len(truth.edges),
              "duplicate_nodes_removed": duplicate_nodes, "filtered": reasons,
              "isolated_nodes": truth.n - len({v for e in truth.edges for v in e}),
              "time_window": [time_start, time_end], "node_labels": labels,
              "protocol": "complete_events_only_filter_then_project",
              "raw_sha256": {"nverts": sha256_file(nverts_path), "simplices": sha256_file(simplices_path),
                             "times": None if times_path is None else sha256_file(times_path)}}
    return truth, graph, report
