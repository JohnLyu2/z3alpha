"""Greedy training-only portfolio construction, independent of discovery."""

from dataclasses import dataclass
from math import fsum

from z3alpha.config.synthesis import PortfolioConfig
from z3alpha.strategy import LinearStrategy
from z3alpha.strategy_library import StrategyLibrary
from z3alpha.performance import PerformanceMatrix


@dataclass(frozen=True)
class Portfolio:
    library: StrategyLibrary
    strategies: list[LinearStrategy]
    gains: list[float]
    matrix: PerformanceMatrix

    @property
    def shortlist(self):
        return [(s, self.library.results[s]) for s in self.strategies]


def select_portfolio(library: StrategyLibrary, config: PortfolioConfig) -> Portfolio:
    """Minimize per-instance loss. Ties retain discovery order."""
    solved = config.objective == "solved"
    size = len(library.benchmarks)
    best = [1 if solved else 10 * library.timeout] * size
    matrix = library.performance_matrix()
    losses = ~matrix.solved if solved else matrix.penalized_times(10)
    remaining = dict(zip(matrix.strategies, losses.tolist()))
    strategies, gains = [], []
    while remaining and (config.max_size is None or len(strategies) < config.max_size):
        def improvement(strategy):
            delta = fsum(max(0, b - c) for b, c in zip(best, remaining[strategy]))
            return delta if solved else delta / size

        winner = max(remaining, key=improvement)
        gain = improvement(winner)
        if gain <= 0 or (strategies and gain < config.min_improvement):
            break
        best = list(map(min, best, remaining.pop(winner)))
        strategies.append(winner)
        gains.append(gain)
    if not strategies:
        raise ValueError("No strategy improved on solving zero training instances")
    return Portfolio(library, strategies, gains, matrix.subset(strategies))
