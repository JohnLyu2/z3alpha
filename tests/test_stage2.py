"""Regression cases for cached schedules, grammar controls and probe thresholds."""

import numpy as np
import pytest

from z3alpha.config import Stage2Config
from z3alpha.evaluation.performance import PerformanceMatrix
from z3alpha.stage2.evaluator import CachedEvaluator
from z3alpha.stage2.probes import extract_probes
from z3alpha.stage2.grammar import BranchedStrategyTree, Prefix, Stage2Action, Stage2Context
from z3alpha.strategy import LinearStrategy, Tactic

A, B = Tactic("smt"), Tactic("sat")


def build(strategies, config, stats, actions):
    context = Stage2Context(Prefix.build(strategies), config, stats)
    tree = BranchedStrategyTree("QF_BV", 10, context=context)
    for action in actions:
        if isinstance(action, Tactic):
            action = Stage2Action("tactic", action)
        tree.apply_rule(action, None)
    return tree


def test_probe_and_timeout_masks_and_boundary():
    a, b = LinearStrategy((A,)), LinearStrategy((B,))
    rows = {
        a: [(True, 2., "sat"), (False, .5, "unknown"), (True, 3., "sat"), (False, 10., "timeout")],
        b: [(False, 10., "timeout"), (True, 1., "sat"), (True, 9., "sat"), (True, .2, "sat")],
    }
    matrix = PerformanceMatrix.from_results(rows, "abcd", 10)
    tree = build(rows, Stage2Config(simulations=1), {"size": {50: 1}}, [
        Stage2Action("if_rule"), "size", 50, Stage2Action("timeout", 2), A, B, B,
    ])
    evaluator = CachedEvaluator(matrix, {"size": np.array([2, 2, 2, 1])})
    assert evaluator.evaluate(tree) == [(True, 2.), (True, 1.5), (False, 10.), (True, .2)]


def test_nested_schedule_charges_shared_prefix_as_standalone_attempts():
    prep = Tactic("simplify")
    a, b = (LinearStrategy((prep, solver)) for solver in (A, B))
    rows = {a: [(True, 3., "sat")], b: [(False, .5, "error")]}
    tree = build(rows, Stage2Config(simulations=1), {}, [
        prep, Stage2Action("timeout", 8), Stage2Action("timeout", 2), A, B, A,
    ])
    evaluator = CachedEvaluator(PerformanceMatrix.from_results(rows, ["a"], 10), {})
    assert evaluator.evaluate(tree) == [(True, 5.5)]


def test_grammar_configuration_limits_actions_and_skips_probes():
    config = Stage2Config(simulations=1, max_if_depth=0, timeouts=[1, 5, 15])
    assert extract_probes(["missing"], config) == ({}, {})
    tree = build([LinearStrategy((A,)), LinearStrategy((B,))], config, {}, [])
    assert tree.legal_actions() == [
        Stage2Action("tactic", A), Stage2Action("tactic", B),
        Stage2Action("timeout", 1), Stage2Action("timeout", 5),
    ]


@pytest.mark.parametrize("invalid", [
    {"timeouts": [0]}, {"percentiles": [100]}, {"max_if_depth": -1},
    {"probes": ["missing"]}, {"probes": []}, {"timeouts": [1, 1]},
])
def test_invalid_grammar(invalid):
    with pytest.raises(ValueError):
        Stage2Config(simulations=1, **invalid)


def test_estimate_tracks_the_strategy_chosen_by_reward(tmp_path, monkeypatch):
    from z3alpha.stage2.search import Stage2MCTSRun
    from z3alpha.strategy.portfolio import Portfolio

    # Eleven fast solves and one timeout beat twelve slow solves under PAR-10.
    strategies = [LinearStrategy((t,)) for t in (A, B)]
    rows = {s: [(True, 1., "sat")] * 12 for s in strategies}
    matrix = PerformanceMatrix.from_results(rows, list(map(str, range(12))), 10)
    search = Stage2MCTSRun(Stage2Config(simulations=2, max_if_depth=0),
                           Portfolio("QF_BV", matrix, ()), "par10", tmp_path)
    results = iter([[(True, .1)] * 11 + [(False, 10.)], [(True, 9.9)] * 12])
    monkeypatch.setattr(search.evaluator, "evaluate", lambda tree: next(results))
    search.start()
    assert search.best_solved == 11
