"""Check the paper recipes without downloading the benchmark archives."""

import json
from pathlib import Path

import pytest

from scripts.eval_solvers import benchmark_paths
from z3alpha.config import parse_experiment_config
from z3alpha.utils import create_benchmark_list


ROOT = Path(__file__).resolve().parents[1] / "artifacts/ijcai24/configs"
RECIPES = sorted((ROOT / "synthesis").glob("*.json"))


def test_paired_recipes():
    assert len(RECIPES) == 14
    assert {p.name for p in RECIPES} == {p.name for p in (ROOT / "evaluation").glob("*.json")}


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: p.stem)
def test_held_out_recipe(recipe, tmp_path, monkeypatch):
    train = parse_experiment_config(json.loads(recipe.read_text()))
    evaluation = json.loads((ROOT / "evaluation" / recipe.name).read_text())
    monkeypatch.chdir(tmp_path)
    dataset = Path(evaluation["eval_dir"]).parent
    assert not dataset.is_absolute()
    for split in ("all", "train", "test"):
        folder = dataset / split
        folder.mkdir(parents=True)
        (folder / "problem.smt2").touch()

    assert create_benchmark_list([train.train_dir]) == [str(dataset / "train/problem.smt2")]
    assert benchmark_paths(evaluation) == [str((dataset / "test/problem.smt2").resolve())]
    assert evaluation["solvers"] == {
        "z3": {},
        "z3alpha": {"strategy_file": f"experiments/ijcai24/{recipe.stem}/strategy.txt"},
    }
