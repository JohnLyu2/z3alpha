"""Branched (conditional) MCTS: context from benchmarks + shortlist, game env, and high-level run."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

from z3 import Goal, Probe, parse_smt2_file

from z3alpha.mcts import BaseMCTSRun
from z3alpha.stage2.strategy_tree import (
    PERCENTILES,
    Prefix,
    BranchedStrategyTree,
    Stage2Context,
)
from z3alpha.strategy import Tactic, LinearStrategy
from z3alpha.config.synthesis import Stage2Config
from z3alpha.strategy_portfolio import Portfolio
from z3alpha.utils import calculate_percentile, reward_dispatcher

log = logging.getLogger(__name__)


def create_probe_stats(bench_lst):
    num_consts_lst = []
    num_exprs_lst = []
    size_lst = []
    probe_records = []
    for smt_path in bench_lst:
        instance_dict = {}
        formula = parse_smt2_file(smt_path)
        const_probe = Probe("num-consts")
        expr_probe = Probe("num-exprs")
        size_probe = Probe("size")
        goal = Goal()
        goal.add(formula)
        num_consts = const_probe(goal)
        num_consts_lst.append(num_consts)
        instance_dict["num-consts"] = num_consts
        num_exprs = expr_probe(goal)
        num_exprs_lst.append(num_exprs)
        instance_dict["num-exprs"] = num_exprs
        size = size_probe(goal)
        size_lst.append(size)
        instance_dict["size"] = size
        probe_records.append(instance_dict)
    probe_stats = {}
    probe_stats["num-consts"] = {
        percentile: calculate_percentile(num_consts_lst, percentile)
        for percentile in PERCENTILES
    }
    probe_stats["num-exprs"] = {
        percentile: calculate_percentile(num_exprs_lst, percentile)
        for percentile in PERCENTILES
    }
    probe_stats["size"] = {
        percentile: calculate_percentile(size_lst, percentile)
        for percentile in PERCENTILES
    }
    return probe_stats, probe_records


def build_stage2_context(portfolio: Portfolio):
    probe_stats, probe_records = create_probe_stats(portfolio.library.benchmarks)
    return Stage2Context(
        root=Prefix.build(portfolio.strategies),
        result_cache=dict(portfolio.shortlist),
        probe_stats=probe_stats,
        probe_records=probe_records,
    )


# --- Cached evaluation of terminal strategies (shortlist sim)

def solve_with_cache(
    bench_id: int,
    linear_strategies: list[tuple[list[Tactic], int]],
    cache_database: dict[LinearStrategy, list[tuple[bool, float, str]]],
    timeout: int,
) -> tuple[bool, float]:
    time_remain = timeout
    solved = False
    time_used = 0
    for strategy, strategy_timeout in linear_strategies:
        cache_solved, cache_time, _ = cache_database[LinearStrategy(tuple(strategy))][bench_id]
        if strategy_timeout < cache_time:
            time_remain -= strategy_timeout
            time_used += strategy_timeout
        elif time_remain < cache_time:
            time_used += time_remain
            time_remain = 0
        else:
            if cache_solved:
                solved = True
                time_used += cache_time
                break
            time_remain -= cache_time
            time_used += cache_time
        if time_used >= timeout:
            break
    return solved, time_used


def evaluate_stage2_with_cache(
    benchmark_count: int,
    get_linear_strategies_for_bench,
    cache_database: dict[LinearStrategy, list[tuple[bool, float, str]]],
    timeout: int,
) -> list[tuple[bool, float]]:
    results = []
    for bench_id in range(benchmark_count):
        linear_strategies = get_linear_strategies_for_bench(bench_id)
        results.append(
            solve_with_cache(bench_id, linear_strategies, cache_database, timeout)
        )
    return results


class Stage2StrategyGame(BranchedStrategyTree):
    def __init__(self, logic, timeout, context, reward):
        super().__init__(logic, timeout, context=context)
        self.context = context
        self.reward = reward

    def step(self, action):
        self.apply_rule(action, None)

    def evaluate(self) -> float:
        records = self.context.probe_records
        rows = evaluate_stage2_with_cache(
            len(records), lambda i: self.get_linear_strategies(records[i]),
            self.context.result_cache, self.timeout,
        )
        return self.reward(rows)


class Stage2MCTSRun(BaseMCTSRun):
    def __init__(self, config: Stage2Config, portfolio: Portfolio, value_type: str, log_folder: Path):
        self.config = config
        self.context = build_stage2_context(portfolio)
        self.logic = portfolio.library.logic
        self.timeout = portfolio.library.timeout
        self.reward = reward_dispatcher(self.timeout)[value_type]
        super().__init__(
            simulations=config.simulations, seed=config.random_seed, c_uct=config.c_uct,
            use_uct=False, is_mean=False, trace_path=log_folder / "stage2_mcts_trace.log",
        )

    def _create_env(self):
        return Stage2StrategyGame(self.logic, self.timeout, self.context, self.reward)


def run_branched_synthesis(
    portfolio: Portfolio,
    config: Stage2Config,
    log_folder: Path,
    value_type: str,
) -> str:
    """Fit a conditional strategy using the selected measurements and probes."""
    branched_start = time.time()
    log.info("Branched MCTS search starts")
    mcts_run = Stage2MCTSRun(config, portfolio, value_type, log_folder)
    mcts_run.start()
    best_strategy = mcts_run.get_best_strat()

    strat_path = Path(log_folder) / "synthesized_strategy.txt"
    with open(strat_path, "w") as f:
        f.write(best_strategy)
    log.info(f"Best final strategy saved to: {strat_path}")

    elapsed = time.time() - branched_start
    log.info(f"Branched MCTS time: {elapsed:.0f}")
    return best_strategy
