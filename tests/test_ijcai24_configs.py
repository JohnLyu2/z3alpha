"""Exercise the paper workflow without downloading the benchmark collections."""

import csv
import io
import json
from pathlib import Path
import random
import shutil
import subprocess
import tarfile

import pytest

from artifacts.ijcai24 import benchmarks, reproduce
from z3alpha.config.env import EnvConfig


@pytest.fixture(autouse=True)
def local_only(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmarks, "ROOT", tmp_path / "benchmarks")
    monkeypatch.setattr(reproduce, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(benchmarks, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))


@pytest.mark.parametrize("name", sorted(reproduce.EXPERIMENTS))
def test_paper_settings(name, tmp_path):
    spec = reproduce.EXPERIMENTS[name]
    run = reproduce.synthesis_run(spec, tmp_path)
    exp = run.experiment
    assert exp.train_dir == str(tmp_path / "train")
    assert exp.logic == spec["logic"]
    assert (run.mcts.sim_num, exp.stage2.simulations, exp.portfolio.max_size) == (800, 300000, 20)
    assert exp.timeout == 10
    if name == "qfs":
        assert (Path(exp.logic_config_dir) / "QF_S.json").is_file()


def archive(paths, mode="w:gz"):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode=mode) as tar:
        for i, path in enumerate(paths):
            body = f"(set-logic QF_NIA)\n(assert (= {i} {i}))\n(check-sat)\n".encode()
            entry = tarfile.TarInfo(path)
            entry.size = len(body)
            tar.addfile(entry, io.BytesIO(body))
    return data.getvalue()


def fastsmt(monkeypatch):
    data = archive([f"smt_data/{family}/{split}/{split}.smt2"
                    for family in ("sage2", "qf_nia/leipzig")
                    for split in ("train", "valid", "test")])
    monkeypatch.setattr(benchmarks, "urlopen", lambda *a, **kw: io.BytesIO(data))


def test_fastsmt_merge_reuse_and_check(monkeypatch):
    fastsmt(monkeypatch)
    spec = reproduce.EXPERIMENTS["leipzig"]
    dataset = benchmarks.prepare(spec)
    assert sorted(p.stem for p in (dataset / "train").iterdir()) == ["train", "valid"]
    monkeypatch.setattr(benchmarks, "urlopen", lambda *a, **kw: pytest.fail("downloaded twice"))
    assert benchmarks.prepare(spec) == dataset
    benchmarks.prepare(reproduce.EXPERIMENTS["Sage2"])
    (dataset / "train/valid.smt2").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        benchmarks.prepare(spec)


@pytest.mark.skipif(not shutil.which("zstd"), reason="zstd not installed")
def test_zenodo_archive_and_seeded_split(monkeypatch):
    paths = [f"non-incremental/QF_NRA/LassoRanker/{i}.smt2" for i in range(6)]
    data = subprocess.check_output(["zstd", "-c"], input=archive(paths, "w"))
    monkeypatch.setattr(benchmarks, "urlopen", lambda *a, **kw: io.BytesIO(data))
    spec = dict(reproduce.EXPERIMENTS["LassoRanker"], train_size=2)
    dataset = benchmarks.prepare(spec)
    random.Random(42).shuffle(paths)
    assert [(dataset / f"train/benchmark{i}.smt2").resolve().name for i in range(2)] == [
        Path(path).name for path in paths[:2]]
    assert len(list((dataset / "test").iterdir())) == 4
    monkeypatch.setattr(benchmarks, "urlopen", lambda *a, **kw: pytest.fail("downloaded twice"))
    benchmarks.prepare(dict(reproduce.EXPERIMENTS["qfnra"], train_size=3))


def test_invalid_archive_never_published(monkeypatch):
    data = archive(["smt_data/../escape.smt2"])
    monkeypatch.setattr(benchmarks, "urlopen", lambda *a, **kw: io.BytesIO(data))
    with pytest.raises(ValueError, match="Invalid archive"):
        benchmarks.prepare(reproduce.EXPERIMENTS["leipzig"])
    assert not (benchmarks.ROOT / "sources/fastsmt").exists()


def test_sage2_shares_one_strategy(monkeypatch):
    fastsmt(monkeypatch)
    calls = []

    def fit(run, folder, env):
        calls.append("fit")
        (folder / "strategy.txt").write_text("smt")
        (folder / "summary.json").write_text("{}")

    def evaluate(config, env):
        calls.append(config["timeout"])
        assert Path(config["eval_dir"]).name == "test"
        assert config["solvers"]["z3"] == {}
        assert Path(config["solvers"]["z3alpha"]["strategy_file"]).read_text() == "smt"
        folder = reproduce.create_run_dir(Path(config["res_dir"]))
        (folder / "summary.csv").touch()
        return folder

    monkeypatch.setattr(reproduce, "synthesize", fit)
    monkeypatch.setattr(reproduce, "evaluate", evaluate)
    reproduce.reproduce("Sage2", prepare_only=True)
    assert not calls
    run = reproduce.reproduce("Sage2")
    assert calls == ["fit", 10, 60, 300]
    assert reproduce.reproduce("Sage2", evaluate_only=True) == run
    assert calls == ["fit", 10, 60, 300, 10, 60, 300]
    assert len(list(run.glob("evaluation/*/*/summary.csv"))) == 6


@pytest.mark.skipif(not shutil.which("z3"), reason="z3 not installed")
def test_leipzig_end_to_end(monkeypatch, tmp_path):
    fastsmt(monkeypatch)
    (tmp_path / "synthesis.json").write_text(json.dumps({
        "timeout": 2, "stage1": {"simulations": 3}, "stage2": {"simulations": 3},
        "portfolio": {"max_size": 1},
    }))
    monkeypatch.setattr(reproduce, "CONFIG", tmp_path)
    monkeypatch.setattr(reproduce, "load_env_config", lambda: EnvConfig(workers=1))
    run = reproduce.reproduce("leipzig")
    assert (run / "synthesis/strategy.txt").is_file()
    with next(run.glob("evaluation/*/measurements.csv")).open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["solver"] for row in rows] == ["z3", "z3alpha"]
    assert all(Path(row["path"]).name == "test.smt2" for row in rows)
