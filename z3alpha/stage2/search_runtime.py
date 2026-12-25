"""Branched (conditional) MCTS: context from benchmarks + shortlist, game env, and high-level run."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

from z3 import Goal, Probe, parse_smt2_file

from z3alpha.mcts import BaseMCTSRun, MctsConfig
from z3alpha.stage2.strategy_tree import (
    PERCENTILES,
    BranchedStrategyTree,
    Stage2Context,
)
from z3alpha.stage2.utils import encode_linear_strategies
from z3alpha.config.synthesis import Stage2Config
from z3alpha.strategy_portfolio import Portfolio
from z3alpha.utils import calculate_percentile, reward_dispatcher

log = logging.getLogger(__name__)


def _no_params(action: Any) -> dict | None:
    return None


# --- Shortlist + benchmarks → :class:`Stage2Context` (probes, caches)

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
    results = portfolio.shortlist
    bench_list = portfolio.library.benchmarks
    result_by_strategy = {strat: res_lst for strat, res_lst in results}
    selected_strategies = list(result_by_strategy.keys())
    action_lists, solver_actions, preprocess_actions, strategy_to_actions = (
        encode_linear_strategies(selected_strategies)
    )
    result_cache = {
        strategy_to_actions[strategy]: result_by_strategy[strategy]
        for strategy in strategy_to_actions
    }
    probe_stats, probe_records = create_probe_stats(bench_list)
    return Stage2Context(
        seed_action_sequences=action_lists,
        solver_actions=solver_actions,
        preprocess_actions=preprocess_actions,
        result_cache=result_cache,
        probe_stats=probe_stats,
        probe_records=probe_records,
    )


# --- Cached evaluation of terminal strategies (shortlist sim)

def solve_with_cache(
    bench_id: int,
    linear_strategies: list[tuple[list[int], int]],
    cache_database: dict[tuple[int, ...], list[tuple[bool, float, str]]],
    timeout: int,
) -> tuple[bool, float]:
    time_remain = timeout
    solved = False
    time_used = 0
    for strategy, strategy_timeout in linear_strategies:
        cache_solved, cache_time, _ = cache_database[tuple(strategy)][bench_id]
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
    cache_database: dict[tuple[int, ...], list[tuple[bool, float, str]]],
    timeout: int,
) -> list[tuple[bool, float]]:
    results = []
    for bench_id in range(benchmark_count):
        linear_strategies = get_linear_strategies_for_bench(bench_id)
        results.append(
            solve_with_cache(bench_id, linear_strategies, cache_database, timeout)
        )
    return results


class Stage2StrategyGame:
    def __init__(
        self,
        training_lst,
        logic,
        timeout,
        stage2_context: Stage2Context,
        params_for: Callable[[Any], dict | None] = _no_params,
    ):
        self.benchmarks = training_lst
        self.strat_ast = BranchedStrategyTree(
            logic,
            timeout,
            context=stage2_context,
        )
        self.stage2_context: Stage2Context = stage2_context
        self.probe_records = self.stage2_context.probe_records
        self.timeout = timeout
        self._params_for = params_for

    def __str__(self) -> str:
        return str(self.strat_ast)

    def is_terminal(self):
        return self.strat_ast.is_terminal()

    def legal_actions(self, rollout=False):
        return self.strat_ast.legal_actions(rollout)

    def step(self, action):
        self.strat_ast.apply_rule(action, self._params_for(action))

    def _get_linear_strategies(self, bench_id):
        probe_record = self.probe_records[bench_id]
        return self.strat_ast.get_linear_strategies(probe_record)

    def get_s2_res_list(self, database):
        return evaluate_stage2_with_cache(
            len(self.benchmarks),
            self._get_linear_strategies,
            database,
            self.timeout,
        )

    def get_value(self, database: dict, reward_type: str) -> float:
        assert self.is_terminal()
        res_lst = self.get_s2_res_list(database)
        reward_fn_by_type = reward_dispatcher(self.timeout)
        if reward_type not in reward_fn_by_type:
            raise Exception(f"Unknown value type {reward_type}")
        return reward_fn_by_type[reward_type](res_lst)


class Stage2MCTSRun(BaseMCTSRun):
    stage = 2

    def __init__(
        self,
        config: MctsConfig,
        stage2_context: Stage2Context,
        bench_lst,
        logic,
        z3path,
        value_type,
        log_folder,
        batch_size: int = 1,
    ) -> None:
        self._stage2_context = stage2_context
        super().__init__(
            config,
            bench_lst,
            logic,
            z3path,
            value_type,
            log_folder,
            batch_size=batch_size,
        )

    def _init_stage_state(self) -> None:
        self.res_database = self._stage2_context.result_cache

    def _create_env(self):
        return Stage2StrategyGame(
            self.training_list,
            self.logic,
            self.timeout,
            self._stage2_context,
            params_for=self.params_for,
        )


def run_branched_synthesis(
    portfolio: Portfolio,
    config: Stage2Config,
    log_folder: Path,
    value_type: str,
) -> str:
    """Fit a conditional strategy using the selected measurements and probes."""
    library = portfolio.library
    context = build_stage2_context(portfolio)
    branched_start = time.time()
    log.info("Branched MCTS search starts")
    branched_config = MctsConfig(
        sim_num=config.simulations, timeout=library.timeout, c_uct=config.c_uct,
        random_seed=config.random_seed, search_mode="layered-puct",
    )
    mcts_run = Stage2MCTSRun(
        branched_config, context, library.benchmarks, library.logic, None, value_type, log_folder,
    )
    mcts_run.start()
    best_strategy = mcts_run.get_best_strat()

    strat_path = Path(log_folder) / "synthesized_strategy.txt"
    with open(strat_path, "w") as f:
        f.write(best_strategy)
    log.info(f"Best final strategy saved to: {strat_path}")

    elapsed = time.time() - branched_start
    log.info(f"Branched MCTS time: {elapsed:.0f}")
    return best_strategy
