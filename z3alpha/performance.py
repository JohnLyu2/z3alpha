"""Ordered, read-only training measurements. Rows are strategies, columns benchmarks."""

from dataclasses import dataclass

import numpy as np

from z3alpha.strategy import LinearStrategy


@dataclass(frozen=True, eq=False)
class PerformanceMatrix:
    strategies: tuple[LinearStrategy, ...]
    benchmarks: tuple[str, ...]
    timeout: int
    solved: np.ndarray
    runtimes: np.ndarray
    outcomes: np.ndarray

    def __post_init__(self):
        shape = (len(self.strategies), len(self.benchmarks))
        if not all(shape) or len(set(self.strategies)) != shape[0]:
            raise ValueError("Expected distinct strategies and nonempty measurements")
        for array in (self.solved, self.runtimes, self.outcomes):
            if array.shape != shape:
                raise ValueError("Measurement shape does not match strategy and benchmark order")
            array.setflags(write=False)

    @classmethod
    def from_results(cls, results, benchmarks, timeout):
        rows = [list(zip(*row)) for row in results.values()]
        solved, times, outcomes = zip(*rows)
        return cls(tuple(results), tuple(benchmarks), timeout, np.asarray(solved, dtype=bool),
                   np.asarray(times, dtype=float), np.asarray(outcomes, dtype=object))

    def penalized_times(self, penalty: int):
        return np.where(self.solved, self.runtimes, penalty * self.timeout)

    def subset(self, strategies):
        strategies = tuple(strategies)
        indices = {s: i for i, s in enumerate(self.strategies)}
        rows = [indices[s] for s in strategies]
        return PerformanceMatrix(strategies, self.benchmarks, self.timeout,
                                 self.solved[rows], self.runtimes[rows], self.outcomes[rows])
