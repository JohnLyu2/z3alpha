import json
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest

from z3alpha.config import PortfolioConfig, parse_experiment_config
from z3alpha.strategy import LinearStrategy, Tactic
from z3alpha.strategy.library import StrategyLibrary
from z3alpha.strategy.portfolio import select_portfolio
from z3alpha.synthesize import main

def linear(name):
    return LinearStrategy((Tactic(name),))


SOLVED = (True, 4., "sat")
FAST = (True, .1, "sat")
MISS = (False, 5., "timeout")


def test_objective_threshold_and_deterministic_ties():
    lib = StrategyLibrary("QF_NIA", 5, ["a", "b", "c"], {
        linear("z"): [SOLVED, SOLVED, MISS],
        linear("a"): [FAST, MISS, FAST],
        linear("b"): [MISS, FAST, MISS],
    }, {})
    selection = select_portfolio(lib, PortfolioConfig(min_improvement=1))
    assert selection.strategies == (linear("z"), linear("a"))
    assert selection.gains == (2, 1)
    assert select_portfolio(lib, PortfolioConfig(min_improvement=2)).strategies == (linear("z"),)
    assert select_portfolio(lib, PortfolioConfig(max_size=1)).strategies == (linear("z"),)
    by_time = select_portfolio(lib, PortfolioConfig(objective="par10"))
    assert by_time.strategies == (linear("a"), linear("b"))
    assert by_time.gains == pytest.approx([99.8 / 3, 49.9 / 3])


def test_par10_rewards_speedups_with_no_extra_solves():
    lib = StrategyLibrary("QF_NIA", 5, ["a", "b"], {
        linear("first"): [FAST, SOLVED], linear("second"): [SOLVED, FAST],
    }, {})
    assert select_portfolio(lib, PortfolioConfig()).strategies == (linear("first"),)
    result = select_portfolio(lib, PortfolioConfig(objective="par10"))
    assert result.gains == pytest.approx([47.95, 1.95])
    assert len(select_portfolio(lib, PortfolioConfig(objective="par10", min_improvement=2)).strategies) == 1


def test_portable_library_validates_order_contents_and_shape(tmp_path):
    folder = tmp_path / "train"
    folder.mkdir()
    bench = folder / "file.smt2"
    bench.write_text("(check-sat)")
    lib = StrategyLibrary("QF_BV", 5, [str(bench)], {linear("z"): [MISS], linear("a"): [SOLVED]}, {})
    path = tmp_path / "library.jsonl"
    lib.save(path, str(folder))
    dest = tmp_path / "copy"
    shutil.copytree(folder, dest)
    def load(timeout=5):
        return StrategyLibrary.load(path, logic="QF_BV", timeout=timeout, train_dir=str(dest))
    assert list(load().results.items()) == list(lib.results.items())
    with pytest.raises(ValueError, match="timeout"):
        load(6)
    (dest / bench.name).write_text("changed")
    with pytest.raises(ValueError, match="contents"):
        load()
    shutil.copyfile(bench, dest / bench.name)
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Incomplete"):
        load()
    with pytest.raises(ValueError, match="matrix"):
        StrategyLibrary("QF_BV", 5, ["a"], {linear("smt"): []}, {})
    with pytest.raises(ValueError, match="measurement"):
        StrategyLibrary("QF_BV", 5, ["a"], {linear("smt"): [(True, 1., "timeout")]}, {})


def test_invalid_sections():
    raw = dict(logic="QF_BV", train_dir="train", timeout=5, stage1={"simulations": 2},
               stage2={"algorithm": "single"})
    assert parse_experiment_config(raw).stage2.algorithm == "single"
    for override in (dict(mcts_sims=2), dict(stage2={"algorithm": "bad"}),
                     dict(portfolio={"objective": "bad"}), dict(portfolio={"max_size": 0}),
                     dict(portfolio={"min_improvement": -1}), dict(stage1={"simulations": -1})):
        with pytest.raises(ValueError):
            parse_experiment_config(raw | override)


@pytest.mark.skipif(not shutil.which("z3"), reason="requires a Z3 binary for discovery")
def test_cli_replay_all_modes_without_discovery_or_solver(tmp_path, monkeypatch):
    from z3alpha.config.env import EnvConfig
    from z3alpha.stage2.search import Stage2MCTSRun

    source = Path(__file__).resolve().parents[1] / "examples/quickstart/benchmarks/QF_NIA"
    raw = dict(logic="QF_NIA", train_dir=str(source), timeout=2,
               stage1=dict(simulations=3, random_seed=3, c_uct=.7),
               portfolio=dict(max_size=2, objective="solved"),
               stage2=dict(simulations=4, random_seed=42, c_uct=.2))
    config = tmp_path / "config.json"
    def invoke(name, *args):
        parent = tmp_path / name
        config.write_text(json.dumps(raw | dict(parent_log_dir=str(parent))))
        monkeypatch.setattr("sys.argv", ["synthesize", str(config), *args])
        main()
        folder, = parent.iterdir()
        return folder

    with patch("z3alpha.synthesize.load_env_config", return_value=EnvConfig(workers=2)):
        original = invoke("discover", "--stop-after", "discovery", "--random-seed", "17")
    library = original / "discovery/library.jsonl"
    meta = json.loads(library.read_text().splitlines()[0])["provenance"]
    assert meta["solver_version"] and meta["search"]["random_seed"] == 17
    assert not (original / "portfolio.json").exists()
    raw["train_dir"] = str(shutil.copytree(source, tmp_path / "relocated"))
    raw["z3path"] = "/missing/z3"
    replay = ("--from-library", str(library))
    with patch("z3alpha.synthesize.discover", side_effect=AssertionError), \
            patch("z3alpha.evaluation.solver.SolverEvaluator.evaluate", side_effect=AssertionError):
        selected = invoke("portfolio", *replay, "--stop-after", "portfolio")
        assert "stage2" not in json.loads((selected / "summary.json").read_text())
        output = tmp_path / "nested folder" / "strategy.txt"
        single = invoke("single", *replay, "--stage2", "single", "--output", str(output))
        assert output.read_bytes() == (single / "strategy.txt").read_bytes()
        ml = invoke("ml", *replay, "--stage2", "ml-selector")
        seen = []
        start = Stage2MCTSRun.start
        def capture(run):
            seen.append(run.config)
            return start(run)
        with patch.object(Stage2MCTSRun, "start", capture):
            output.write_text("previous strategy")
            branch = invoke("branch", *replay, "--output", str(output))
            assert output.read_bytes() == (branch / "strategy.txt").read_bytes()
    assert (ml / "selector.pkl").is_file()
    assert (branch / "strategy.txt").read_text()
    assert (single / "strategy.txt").read_text() == str(LinearStrategy.from_json(
        json.loads((selected / "portfolio.json").read_text())["strategies"][0]))
    for folder in (single, ml, branch):
        assert (folder / "portfolio.json").read_bytes() == (selected / "portfolio.json").read_bytes()
        assert not (folder / "logs/stage1.log").exists()
        assert not (folder / "discovery").exists()
        settings = json.loads((folder / "config.json").read_text())
        assert settings["from_library"] == str(library.resolve())
        assert settings["stage1"]["random_seed"] == 17
        assert settings["stage1"]["simulations"] == 3
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["stage1"]["reused"] is True
        assert summary["stage1"]["elapsed_seconds"] == 0
        assert summary["library_load_seconds"] >= 0
    stage2, = seen
    assert (stage2.random_seed, stage2.c_uct, stage2.simulations) == (42, .2, 4)
    assert stage2.algorithm == "branched-mcts"


def test_matrix_preserves_strategy_and_benchmark_alignment():
    a, b = linear("a"), linear("b")
    library = StrategyLibrary("QF_BV", 5, ["first", "second"], {
        a: [FAST, MISS], b: [(False, .2, "unknown"), SOLVED],
    }, {})
    matrix = library.performance_matrix().subset([b, a])
    assert matrix.strategies == (b, a)
    assert matrix.benchmarks == ("first", "second")
    assert matrix.outcomes.tolist() == [["unknown", "sat"], ["sat", "timeout"]]
    assert matrix.penalized_times(2).tolist() == [[10, 4], [.1, 10]]
    assert matrix.penalized_times(10).tolist() == [[50, 4], [.1, 50]]
    with pytest.raises(ValueError):
        matrix.runtimes[0, 0] = 0


@pytest.mark.parametrize("options", [
    ["--stop-after", "discovery"], ["--stop-after", "portfolio"],
    ["--stage2", "ml-selector"],
])
def test_output_requires_strategy(tmp_path, monkeypatch, options):
    output = tmp_path / "strategy.txt"
    output.write_text("previous strategy")
    monkeypatch.setattr("sys.argv", ["synthesize", "examples/quickstart/synthesis.json",
                                    "--output", str(output), *options])
    with patch("z3alpha.synthesize.synthesize") as run, pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    run.assert_not_called()
    assert output.read_text() == "previous strategy"
