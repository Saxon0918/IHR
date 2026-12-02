"""Separate revision contracts; historical result schemas remain unchanged."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParameterEstimate:
    n: int
    method_id: str
    rho: float | dict[tuple[int, int], float]
    pi: float | None
    information_regime: str = "graph_only"
    parameters: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def kappa3(self):
        return None if self.pi is None else self.pi * (self.n - 1) * (self.n - 2) / 2

