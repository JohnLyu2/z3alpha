"""Paper-era tree policy on the current linear search engine."""
import math
from unittest.mock import patch

import pytest

from z3alpha.config import MctsConfig
from z3alpha.stage1.search import LinearStrategySearchRun
from z3alpha.stage1.param_selection import ParamSelectionConfig, UctParamSelector


def test_uct_zero_seed_and_traversal_only_tuning(tmp_path):
    config = MctsConfig(4, 10, .5, 0)
    menu = {"solver_tactics": ["smt", "qfbv"], "preprocess_tactics": [],
            "params": {"smt": {"random_seed": {"values": [42, 0], "default": 0}}}}
    with patch("z3alpha.stage1.environment.SolverEvaluator") as evaluator:
        evaluator.return_value.evaluate.return_value = [(True, .1, "sat")]
        search = LinearStrategySearchRun(config, ["test"], "QF_BV", "z3", "par10",
                                        tmp_path, logic_config=menu)
        search.num_sim = 0
        with patch.object(search.rng, "choice", return_value="smt"):
            search._one_simulation()
        assert list(map(str, search.res_database)) == ["smt"]
        assert search.root.value_est > 0
        assert all(c.value_est == c.visit_count == 0 for c in search.root.children.values())
        assert not search._param_selector._mabs
        search.root.children["smt"].prior = 0
        search._one_simulation()
        assert "(using-params smt :random_seed 42)" in map(str, search.res_database)
        with patch.object(search, "_trace_log_selection_candidates") as trace:
            search._one_simulation()
        rows = trace.call_args.args[1]
        assert next(row for row in rows if row[0] == "qfbv")[4] == pytest.approx(.5 * math.sqrt(math.log(2) / .001))
        assert search.root.children["qfbv"].visit_count == 1


def test_uct_param_statistics_follow_tree_path():
    selector = UctParamSelector(.2, is_mean=False)
    grid = {"x": {"values": [2, 1], "default": 1}}
    assert selector._score(0, 0, 0) == 0
    assert selector._score(0, 0, 1) == pytest.approx(.2 * math.sqrt(math.log(2) / .001))
    for prefix in [("simplify",), ()]:
        tried = set()
        for _ in range(2):
            tried.add(selector.select("QF_BV", prefix, "smt", grid)["x"])
            selector.backup_episode(.9)
        assert tried == {1, 2}


def test_puct_retains_rollout_parameter_selection_and_value_seeding(tmp_path):
    config = MctsConfig(1, 10, .5, 0, search_mode="layered-puct", param_selector=ParamSelectionConfig())
    menu = {"solver_tactics": ["smt"], "preprocess_tactics": [],
            "params": {"smt": {"random_seed": {"values": [42], "default": 0}}}}
    with patch("z3alpha.stage1.environment.SolverEvaluator") as evaluator:
        evaluator.return_value.evaluate.return_value = [(True, .1, "sat")]
        search = LinearStrategySearchRun(config, ["test"], "QF_BV", "z3", "par10", tmp_path,
                                        logic_config=menu)
        search.num_sim = 0
        search._one_simulation()
    assert list(map(str, search.res_database)) == ["(using-params smt :random_seed 42)"]
    assert search.root.children["smt"].value_est == search.root.value_est > 0
