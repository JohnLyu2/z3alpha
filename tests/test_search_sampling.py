"""Seeded search must not depend on JSON order or process-global randomness."""
import json
import random
from unittest.mock import patch

from z3alpha.stage1.search import LinearStrategySearchRun
from z3alpha.stage1.param_selection import ParamSelectionConfig
from z3alpha.config import MctsConfig
from z3alpha.mcts.sampling import random_argmax
from z3alpha.tactics.logic_config import load_logic_config


def test_random_argmax_only_draws_for_exact_ties():
    rng = random.Random(17)
    initial = rng.getstate()
    assert random_argmax([("a", 1), ("b", 1.000001)], rng) == "b"
    assert rng.getstate() == initial
    scores = [("a", float("inf")), ("b", float("inf")), ("c", 1)]
    draws = [random_argmax(scores, rng) for _ in range(20)]
    assert set(draws) == {"a", "b"}
    rng.setstate(initial)
    assert draws == [random_argmax(reversed(scores), rng) for _ in range(20)]


def test_search_replays_reordered_json(tmp_path):
    def trajectory(seed, reverse):
        tactics = {"simplify": {}, "solve-eqs": {}, "smt": {"solver": True}, "sat": {"solver": True}}
        grid = {"random_seed": {"default": 0, "values": [0, 1, 2]},
                "auto_config": {"default": "true", "values": ["true", "false"]}}
        if reverse:
            tactics = dict(reversed(tactics.items()))
            grid = dict(reversed(grid.items()))
            for spec in grid.values():
                spec["values"].reverse()
        tactics["smt"]["params"] = grid
        (tmp_path / "QF_BV.json").write_text(json.dumps(tactics))
        menu = load_logic_config("QF_BV", str(tmp_path))
        cfg = MctsConfig(50, 1, .5, seed, param_selector=ParamSelectionConfig())
        with patch("z3alpha.stage1.environment.SolverEvaluator") as evaluator:
            evaluator.return_value.evaluate.return_value = [(True, .01, "sat")]
            search = LinearStrategySearchRun(cfg, ["fixture"], "QF_BV", "z3", "par10",
                                             tmp_path, logic_config=menu)
            trace = []
            for i in range(cfg.sim_num):
                search.num_sim = i
                search._one_simulation()
                trace.append(str(search.env))
        return trace

    state = random.getstate()
    first = trajectory(42, False)
    assert random.getstate() == state
    assert first == trajectory(42, True)
    assert first != trajectory(43, False)
    assert any("using-params" in s for s in first)
    assert any("then" in s for s in first)
