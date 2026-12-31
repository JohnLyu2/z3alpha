import csv

import pytest

from scripts.eval_solvers import evaluate
from z3alpha.config.env import EnvConfig


def test_single_and_comparison_runs_share_metrics_and_keep_their_outputs(tmp_path):
    for name in ("yes", "unknown"):
        (tmp_path / f"{name}.smt2").touch()
    listing = tmp_path / "list.txt"
    listing.write_text("# test inputs\nyes.smt2\nunknown.smt2\n")
    executable = tmp_path / "solver"
    executable.write_text('#!/bin/sh\nfor last do :; done\ncase "$last" in *yes.smt2) echo sat;; *) echo unknown;; esac\n')
    executable.chmod(0o755)
    env = EnvConfig(workers=1, z3_path=str(executable))
    config = {"eval_list_file": str(listing), "benchmark_root": str(tmp_path),
              "timeout": 2, "res_dir": str(tmp_path / "runs"), "solvers": {"base": {}}}
    first = evaluate(config, env)
    config["solvers"]["variant"] = {"strategy": "smt", "args": ["smt.random_seed=1"]}
    second = evaluate(config, env)
    assert first != second
    for run, names in [(first, ["base"]), (second, ["base", "variant"])]:
        assert {p.name for p in run.iterdir()} == {"config.json", "summary.csv", "measurements.csv"}
        with (run / "measurements.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (run / "summary.csv").open() as f:
            summary = list(csv.DictReader(f))
        assert [s["solver"] for s in summary] == names
        for s in summary:
            details = [r for r in rows if r["solver"] == s["solver"]]
            assert len(details) == int(s["instances_total"]) == 2
            assert int(s["solved"]) == 1
            elapsed = float(next(r["time_s"] for r in details if r["status"] == "sat"))
            assert float(s["par2_mean_s"]) == pytest.approx((elapsed + 4) / 2)
            assert float(s["par10_mean_s"]) == pytest.approx((elapsed + 20) / 2)
