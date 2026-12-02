"""Shared-parameter estimates do not pretend to estimate every pair probability."""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SharedEstimate:
    n: int
    alpha: float | None
    tau: float | None
    kappa3: float | None
    expected_dyad_degree: float | None
    method_id: str
    information_regime: str = "graph_only"
    diagnostics: dict[str, Any] = field(default_factory=dict)
