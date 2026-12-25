"""Per-tactic parameter selection via multi-armed bandits (UCB1).

Provides a pluggable ``ParamSelector`` Protocol so the MAB implementation can
later be swapped for an LLM-guided selector without restructuring callers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from random import Random
from typing import Any, Protocol, runtime_checkable

from z3alpha.mcts.sampling import random_argmax

Prefix = str | tuple[Any, ...]

DEFAULT_PARAM_C_UCB = 0.2


@dataclass(frozen=True)
class ParamSelectionConfig:
    enabled: bool = True
    c_ucb: float = DEFAULT_PARAM_C_UCB


@runtime_checkable
class ParamSelector(Protocol):
    """Interface for tactic-parameter selectors."""

    def select(
        self,
        logic: str,
        partial_strategy: Prefix,
        tactic_name: str,
        param_grid: dict[str, dict[str, Any]],
        sim_id: int | None = None,
    ) -> dict[str, Any]:
        """Return {param_name: chosen_value} for one tactic application.

        The prefix is either the rendered strategy or the tree action path.
        """
        ...

    def backup_episode(self, reward: float) -> None:
        """Update arm statistics for all selections made in the current simulation."""
        ...


class MabParamSelector:
    """UCB1 multi-armed bandit for tactic parameter selection.

    One instance lives for the full ``sim_num`` of a run, accumulating
    statistics across all simulations. Arm state is keyed by
    ``(partial_strategy, tactic_name)`` so identical partial strategies at
    different tree positions share statistics. ``_pending`` accumulates
    selections from both the tree-traversal and rollout phases within one
    simulation before a single ``backup_episode`` call clears it.
    """

    def __init__(self, c_ucb: float, is_mean: bool, *, rng: Random | None = None) -> None:
        self.rng = rng if rng is not None else Random(0)
        self.c_ucb = c_ucb
        self.is_mean = is_mean
        # key -> total selections (used as N in UCB1 ln(N)/n)
        self._visits: dict[tuple[Prefix, str], int] = {}
        # key -> {param_name -> {value -> [n, q]}}
        self._mabs: dict[tuple[Prefix, str], dict[str, dict[Any, list[int | float]]]] = {}
        # selections not yet backed up (cleared by backup_episode)
        self._pending: list[tuple[tuple[Prefix, str], dict[str, Any]]] = []

    def _score(self, q, n, total_n):
        return float("inf") if n == 0 else q + self.c_ucb * math.sqrt(math.log(total_n) / n)

    def select(
        self,
        logic: str,
        partial_strategy: Prefix,
        tactic_name: str,
        param_grid: dict[str, dict[str, Any]],
        sim_id: int | None = None,
    ) -> dict[str, Any]:
        key: tuple[Prefix, str] = (partial_strategy, tactic_name)
        mabs = self._mabs.setdefault(key, {})
        chosen: dict[str, Any] = {}
        for pname, spec in sorted(param_grid.items()):
            arms = mabs.setdefault(pname, {v: [0, 0.0] for v in spec["values"]})
            total_n = sum(n for n, _ in arms.values())
            scores = ((val, self._score(q, n, total_n)) for val, (n, q) in arms.items())
            chosen[pname] = random_argmax(scores, self.rng)
        self._pending.append((key, chosen))
        return chosen

    def backup_episode(self, reward: float) -> None:
        for key, chosen in self._pending:
            self._visits[key] = self._visits.get(key, 0) + 1
            mabs = self._mabs[key]
            for pname, val in chosen.items():
                n, q = mabs[pname][val]
                if n == 0:
                    q = reward
                elif self.is_mean:
                    q = (q * n + reward) / (n + 1)
                else:
                    q = max(q, reward)
                mabs[pname][val] = [n + 1, q]
        self._pending.clear()


class UctParamSelector(MabParamSelector):
    """IJCAI 2024 parameter bandits, with seeded tie-breaking."""

    def _score(self, q, n, total_n):
        return q + self.c_ucb * math.sqrt(math.log(total_n + 1) / (n + 0.001))
