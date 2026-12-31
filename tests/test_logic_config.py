"""Tests for z3alpha.tactics.logic_config: JSON parsing and a full
logic-config -> strategy-tree -> z3 execution pipeline.
"""
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from z3alpha.evaluation.solver import SolverRunner
from z3alpha.stage1.grammar import LinearStrategyTree
from z3alpha.tactics.logic_config import load_logic_config

_Z3_PATH = shutil.which("z3")
# trivially unsat over integers (x*x is never both >= 0 and < 0); kept tiny
# so the solver returns almost instantly regardless of which tactic is used.
_TINY_UNSAT_NIA = (
    "(set-logic QF_NIA)\n"
    "(declare-fun x () Int)\n"
    "(assert (>= (* x x) 0))\n"
    "(assert (< (* x x) 0))\n"
    "(check-sat)\n"
)


def _write_smt2(content: str) -> str:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".smt2", delete=False)
    f.write(content)
    f.close()
    return f.name


def _write_config(tmp_dir: str, name: str, body: dict) -> None:
    (Path(tmp_dir) / f"{name}.json").write_text(json.dumps(body))


class TestLoadLogicConfig:
    def test_qf_nia_solver_and_preprocess_names(self) -> None:
        cfg = load_logic_config("QF_NIA")
        assert cfg["solver_tactics"] == [
            "smt",
            "qfnra-nlsat",
            "qfnia",
            "qfbv",
            "sat",
        ]
        assert "simplify" in cfg["preprocess_tactics"]
        assert "nla2bv" in cfg["preprocess_tactics"]

    def test_qf_nia_params_keyed_by_name(self) -> None:
        cfg = load_logic_config("QF_NIA")
        assert cfg["params"]["smt"] == {
            "random_seed": {"default": 0, "values": [0, 100, 200, 300, 400, 500]}
        }
        # tactics with no params entry (e.g. "qfnia") are absent from the dict
        assert "qfnia" not in cfg["params"]

    def test_unknown_logic_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_logic_config("NOT_A_REAL_LOGIC")

    def test_missing_solver_field_defaults_to_preprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_config(tmp, "FOO", {"simplify": {}})
            cfg = load_logic_config("FOO", config_dir=tmp)
        assert cfg["solver_tactics"] == []
        assert cfg["preprocess_tactics"] == ["simplify"]
        assert cfg["params"] == {}

    def test_missing_params_field_omitted_from_params_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_config(tmp, "FOO", {"smt": {"solver": True}})
            cfg = load_logic_config("FOO", config_dir=tmp)
        assert cfg["solver_tactics"] == ["smt"]
        assert cfg["params"] == {}

    def test_explicit_solver_and_params(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_config(
                tmp,
                "FOO",
                {
                    "smt": {
                        "solver": True,
                        "params": {"random_seed": {"default": 0, "values": [1, 2]}},
                    }
                },
            )
            cfg = load_logic_config("FOO", config_dir=tmp)
        assert cfg["solver_tactics"] == ["smt"]
        assert cfg["params"]["smt"] == {"random_seed": {"default": 0, "values": [1, 2]}}

    def test_override_dir_takes_precedence_over_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_config(tmp, "QF_NIA", {"smt": {"solver": True}})
            cfg = load_logic_config("QF_NIA", config_dir=tmp)
        assert cfg["solver_tactics"] == ["smt"]
        assert cfg["preprocess_tactics"] == []

    def test_falls_back_to_builtin_when_override_file_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_logic_config("QF_NIA", config_dir=tmp)
        assert cfg == load_logic_config("QF_NIA")


class TestLogicConfigStrategyTreeEndToEnd:
    """Build a strategy from a real logic config and run it through z3."""

    def _params_for(self, cfg: dict, action: int) -> dict | None:
        grid = cfg["params"].get(action)
        if not grid:
            return None
        return {name: spec["default"] for name, spec in grid.items()}

    def test_strategy_omits_declared_defaults(self) -> None:
        cfg = load_logic_config("QF_NIA")
        tree = LinearStrategyTree("QF_NIA", timeout=10, logic_config=cfg)

        tree.apply_rule("simplify", self._params_for(cfg, "simplify"))
        tree.apply_rule("smt", self._params_for(cfg, "smt"))

        assert tree.is_terminal()
        strat_str = str(tree)
        assert "simplify" in strat_str
        assert "smt" in strat_str
        assert strat_str == "(then simplify smt)"

    @pytest.mark.skipif(_Z3_PATH is None, reason="z3 binary not found on PATH")
    def test_synthesized_strategy_solves_real_benchmark(self) -> None:
        cfg = load_logic_config("QF_NIA")
        tree = LinearStrategyTree("QF_NIA", timeout=10, logic_config=cfg)

        tree.apply_rule("simplify", self._params_for(cfg, "simplify"))
        tree.apply_rule("qfnia", self._params_for(cfg, "qfnia"))
        assert tree.is_terminal()

        strat_str = str(tree)
        bench_path = _write_smt2(_TINY_UNSAT_NIA)
        runner = SolverRunner(
            _Z3_PATH, bench_path, timeout=10, run_id=0, z3_strategy=strat_str
        )
        run_id, res, runtime, path = runner.execute()
        assert run_id == 0
        assert path == bench_path
        assert res == "unsat"


def test_snapshot_matches_selected_config(tmp_path):
    source = tmp_path / "QF_NIA.json"
    source.write_bytes(b'{ "smt": {"solver": true} }\n')
    output = tmp_path / "run"
    output.mkdir()
    load_logic_config("QF_NIA", str(tmp_path), snapshot_dir=output)
    assert (output / "tactics.json").read_bytes() == source.read_bytes()


def test_json_roles_override_catalog_roles(tmp_path):
    _write_config(str(tmp_path), "CUSTOM", {"smt": {}, "simplify": {"solver": True}})
    config = load_logic_config("CUSTOM", str(tmp_path))
    tree = LinearStrategyTree("CUSTOM", timeout=1, logic_config=config)
    tree.apply_rule("smt", None)
    assert not tree.is_terminal()
    tree.apply_rule("simplify", None)
    assert tree.is_terminal()
    assert str(tree) == "(then smt simplify)"

@pytest.mark.skipif(_Z3_PATH is None, reason="z3 binary not found on PATH")
def test_search_runs_z3_tactic_added_only_in_json(tmp_path):
    from z3alpha.stage1.search import LinearStrategySearchRun
    from z3alpha.config import MctsConfig

    _write_config(str(tmp_path), "QF_BV", {"qffd": {"solver": True}})
    bench = tmp_path / "example.smt2"
    bench.write_text("(set-logic QF_BV) (declare-const x (_ BitVec 8)) (assert (= x #x08)) (check-sat)")
    run = LinearStrategySearchRun(
        MctsConfig(1, 2, 0.5, 0), [str(bench)], "QF_BV", _Z3_PATH, "par10", tmp_path,
        logic_config=load_logic_config("QF_BV", str(tmp_path)),
    )
    run.start()
    assert list(run.root.children) == ["qffd"]
    assert {str(k): v for k,v in run.res_database.items()}["qffd"][0][2] == "sat"
