"""Simulate a completed branched strategy on cached standalone measurements."""

import numpy as np

from z3alpha.strategy.ast import TacticNode
from z3alpha.evaluation.performance import PerformanceMatrix
from z3alpha.stage2.grammar import BranchedStrategyTree, OrElseNode, PredicateNode


class CachedEvaluator:
    def __init__(self, matrix: PerformanceMatrix, probes: dict[str, np.ndarray]):
        self.matrix = matrix
        self.probes = probes
        self.rows = {strategy.tactics: i for i, strategy in enumerate(matrix.strategies)}

    def evaluate(self, tree: BranchedStrategyTree):
        """Return (solved, elapsed) in benchmark order using the original schedule model.

        Both branches inherit the prefix. Each attempt charges its full linear
        measurement, and the fallback inherits the enclosing attempt limit.
        """
        if not tree.is_terminal() or tree.timeout != self.matrix.timeout:
            raise ValueError("Expected a completed tree with the measurement timeout")
        size = len(self.matrix.benchmarks)
        solved = np.zeros(size, dtype=bool)
        elapsed = np.zeros(size)
        remaining = np.full(size, tree.timeout, dtype=float)

        def visit(node, prefix, limit, active):
            if isinstance(node, PredicateNode):
                left = self.probes[node.name] > node.value
                visit(node.children[0], prefix, limit, active & left)
                visit(node.children[1], prefix, limit, active & ~left)
            elif isinstance(node, OrElseNode):
                visit(node.children[0], prefix, node.timeout, active)
                visit(node.children[1], prefix, limit, active & ~solved & (elapsed < tree.timeout))
            elif isinstance(node, TacticNode):
                path = prefix + (node.tactic,)
                if node.children:
                    visit(node.children[0], path, limit, active)
                    return
                row = self.rows[path]
                times = self.matrix.runtimes[row]
                solved[:] |= active & self.matrix.solved[row] & (times <= limit) & (times <= remaining)
                # Preserve the original per-attempt cutoff before the global limit.
                charge = np.where(times > limit, limit, np.minimum(times, remaining))
                np.add(elapsed, charge, out=elapsed, where=active)
                np.subtract(remaining, charge, out=remaining, where=active)
            else:
                raise TypeError(f"Unexpected strategy node {type(node).__name__}")

        visit(tree.root.children[0], (), tree.timeout, np.ones(size, dtype=bool))
        return list(zip(solved.tolist(), elapsed.tolist()))
