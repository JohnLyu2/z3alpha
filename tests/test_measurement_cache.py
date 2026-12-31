from pathlib import Path

import pytest

from z3alpha.evaluation.solver import SolverEvaluator


@pytest.fixture
def setup_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("Z3ALPHA_RESULT_CACHE", str(tmp_path / "results.sqlite3"))
    solver = tmp_path / "solver"
    solver.write_text("build 1")
    solver.chmod(0o755)
    calls = []

    def run(evaluator, index, strategy):
        path = Path(evaluator.benchmark_list[index])
        calls.append((strategy, path.name))
        return index, path.read_text(), len(calls) / 10, path

    monkeypatch.setattr(SolverEvaluator, "_run_single", run)
    return solver, calls


def test_shared_rows_partial_overlap_order_and_progress(tmp_path, setup_cache):
    solver, calls = setup_cache
    a, b, c = [tmp_path / name for name in ("a", "b", "c")]
    a.write_text("sat")
    b.write_text("timeout")
    c.write_text("unsat")
    old = SolverEvaluator(solver, [a, b], 10, 1).evaluate("smt")
    progress = []
    new = SolverEvaluator(solver, [b, c, a, b], 10, 1).evaluate(
        "smt", lambda *event: progress.append(event)
    )
    assert new == [old[1], (True, 0.3, "unsat"), old[0], old[1]]
    assert calls == [("smt", "a"), ("smt", "b"), ("smt", "c")]
    assert [event[0] for event in progress] == [1, 2, 3, 4]
    assert progress[-1] == (4, 4, 2)


def test_identity_errors_and_opt_out(tmp_path, setup_cache, monkeypatch):
    solver, calls = setup_cache
    path = tmp_path / "benchmark"
    path.write_text("sat")
    def evaluate(strategy=None, timeout=10, args=None, workers=1):
        return SolverEvaluator(solver, [path], timeout, workers, args).evaluate(strategy)
    original = evaluate()
    assert evaluate() == original
    evaluate("smt")
    evaluate(timeout=20)
    evaluate(args=["seed=1"])
    evaluate(workers=2)
    solver.write_text("build 2")
    evaluate()
    path.write_text("error")
    evaluate()
    evaluate()
    assert len(calls) == 8
    monkeypatch.setenv("Z3ALPHA_RESULT_CACHE", "off")
    path.write_text("sat")
    evaluate()
    evaluate()
    assert len(calls) == 10
