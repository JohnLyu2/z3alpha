import pytest

from z3alpha.config import Stage2Config
from z3alpha.strategy import LinearStrategy, Tactic
from z3alpha.stage2.strategy_tree import BranchedStrategyTree, Prefix, Stage2Action, Stage2Context


def test_identity_and_structured_round_trip():
    grid = {"x": {"default": "true"}}
    a = Tactic.configured("custom", {"z": 3, "x": True, "b": False}, grid)
    b = Tactic.configured("custom", {"b": "false", "z": "3"}, grid)
    assert len({a, b}) == 1
    strategy = LinearStrategy((a, Tactic("qffd")))
    assert str(strategy) == "(then (using-params custom :b false :z 3) qffd)"
    assert LinearStrategy.from_json(strategy.to_json()) == strategy
    with pytest.raises(ValueError):
        Tactic("smt", (("x", "1"), ("x", "2")))


def test_branches_use_the_selected_prefix_and_custom_terminals():
    prep = Tactic("custom")
    a, b = Tactic("qffd"), Tactic("other")
    strategies = [LinearStrategy((prep, t)) for t in (a, b)]
    root = Prefix.build(strategies)
    context = Stage2Context(root, Stage2Config(simulations=1), {})
    tree = BranchedStrategyTree("QF_BV", 10, context=context)
    for action in [Stage2Action("tactic", prep), Stage2Action("timeout", 2),
                   Stage2Action("tactic", a), Stage2Action("tactic", b)]:
        assert action in tree.legal_actions()
        tree.apply_rule(action, None)
    assert tree.is_terminal()
    assert str(tree) == "(then custom (or-else (try-for qffd 2000) other))"
    with pytest.raises(ValueError, match="prefix"):
        Prefix.build([*strategies, LinearStrategy((prep,))])
