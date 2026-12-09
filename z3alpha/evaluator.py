import subprocess
import time
import logging
import concurrent.futures
from contextlib import closing, nullcontext

from z3alpha.measurement_cache import benchmark_key, measurement_key_prefix, open_measurement_cache

logger = logging.getLogger(__name__)

__all__ = ["SolverEvaluator", "SolverRunner"]


class SolverRunner:
    """Runner which executes a solver on a single formula via subprocess.

    If z3_strategy is not None, the solver is assumed to be Z3 and the
    strategy is passed via the tactic.default_tactic parameter.

    z3_extra_params are additional Z3 command-line arguments (e.g.
    ``smt.random_seed=1`` or ``-v:10``), inserted before the benchmark path.
    """

    def __init__(
        self,
        solver_path,
        smt_file,
        timeout,
        run_id,
        z3_strategy=None,
        z3_extra_params=None,
    ):
        self.solver_path = solver_path
        self.smt_file = smt_file
        self.timeout = timeout
        self.z3_strategy = z3_strategy
        self.z3_extra_params = list(z3_extra_params or [])
        self.run_id = run_id

    def _build_cmd(self) -> list[str]:
        cmd = [self.solver_path]
        cmd.extend(self.z3_extra_params)
        if self.z3_strategy is not None:
            cmd.append(f"tactic.default_tactic={self.z3_strategy}")
        cmd.append(self.smt_file)
        return cmd

    def _parse_output(self, out: bytes | None, runtime: float):
        """Parse solver stdout into a result tuple (run_id, result_str, runtime, smt_file)."""
        if not out:
            logger.warning(
                f"Empty output from solver: {self.solver_path}\n strategy: {self.z3_strategy}\ninstance: {self.smt_file}"
            )
            return self.run_id, "error", runtime, self.smt_file

        try:
            text = out.decode("utf-8", errors="replace")
        except Exception as e:
            logger.warning(
                f"Failed to decode solver output: {self.solver_path}\ninstance: {self.smt_file}\n{e}"
            )
            return self.run_id, "error", runtime, self.smt_file

        lines = text.splitlines()
        if not lines or not lines[0].strip():
            logger.warning(
                f"No lines in solver output: {self.solver_path}\ninstance: {self.smt_file}"
            )
            return self.run_id, "error", runtime, self.smt_file

        res = lines[0].strip()
        if res.startswith("(error"):
            logger.warning(
                f"Error occurred when solver: {self.solver_path}\n strategy: {self.z3_strategy}\ninstance: {self.smt_file}\nMessage: {res}"
            )
            return self.run_id, "error", runtime, self.smt_file

        return self.run_id, res, runtime, self.smt_file

    def execute(self):
        """Run solver synchronously with self-managed timeout.

        Returns (run_id, result_str, runtime, smt_file).
        Suitable for use inside a ThreadPoolExecutor.
        """
        time_before = time.time()
        p = subprocess.Popen(self._build_cmd(), stdout=subprocess.PIPE)
        try:
            out, _ = p.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.communicate()
            return self.run_id, "timeout", self.timeout, self.smt_file
        return self._parse_output(out, time.time() - time_before)


class SolverEvaluator:
    """Evaluates a solver on a benchmark list.

    Timeout (seconds) is enforced per instance via subprocess and used for
    PAR scoring.
    """

    def __init__(
        self,
        solver_path,
        benchmark_lst,
        timeout,
        batch_size,
        z3_extra_params=None,
    ):
        self.solver_path = solver_path
        self.benchmark_list = benchmark_lst
        assert self.get_benchmark_size() > 0
        self.timeout = timeout
        assert self.timeout > 0
        self.batch_size = batch_size
        self.z3_extra_params = list(z3_extra_params or [])

    def get_benchmark_size(self):
        return len(self.benchmark_list)

    def _run_single(self, run_id, strat_str):
        """Create a SolverRunner and execute it synchronously (for pool use)."""
        runner = SolverRunner(
            self.solver_path,
            self.benchmark_list[run_id],
            self.timeout,
            run_id,
            strat_str,
            self.z3_extra_params,
        )
        return runner.execute()

    def evaluate(self, strat_str, progress_callback=None):
        """Run the solver/strategy across ``benchmark_list`` and return one
        ``(solved, time, result_str)`` tuple per instance, in benchmark order.
        """
        size = self.get_benchmark_size()
        results = [None] * size
        completed = solved_count = 0

        def deliver(indices, status, runtime):
            nonlocal completed, solved_count
            solved = status in {"sat", "unsat"}
            for index in indices:
                results[index] = (solved, runtime, status)
                completed += 1
                solved_count += solved
                if progress_callback is not None:
                    progress_callback(completed, size, solved_count)

        cache = open_measurement_cache()
        with closing(cache) if cache is not None else nullcontext():
            groups = {}
            if cache is not None:
                settings = measurement_key_prefix(
                    self.solver_path, self.z3_extra_params, self.timeout, self.batch_size, strat_str,
                )
                for index, path in enumerate(self.benchmark_list):
                    groups.setdefault(benchmark_key(path), []).append(index)
            else:
                groups = {index: [index] for index in range(size)}

            with concurrent.futures.ThreadPoolExecutor(max_workers=self.batch_size) as executor:
                pending = {}
                for key, indices in groups.items():
                    saved = cache.get(settings, key) if cache is not None else None
                    if saved is not None:
                        deliver(indices, *saved)
                    else:
                        future = executor.submit(self._run_single, indices[0], strat_str)
                        pending[future] = key
                for future in concurrent.futures.as_completed(pending):
                    key = pending[future]
                    _, status, runtime, _ = future.result()
                    if cache is not None:
                        status, runtime = cache.record(settings, key, status, runtime)
                    deliver(groups[key], status, runtime)
        return results
