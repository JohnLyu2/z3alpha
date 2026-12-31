"""Stage-1 (linear) MCTS run: ``LinearStrategySearchRun``."""

from __future__ import annotations

import csv
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from z3alpha.config import MctsConfig
from z3alpha.mcts import BaseMCTSRun
from z3alpha.stage1.environment import LinearStrategyGame
from z3alpha.stage1.llm_prior import LLMPriorScorer
from z3alpha.stage1.param_selection import MabParamSelector, ParamSelector, ParamSelectionConfig, UctParamSelector
from z3alpha.strategy import LinearStrategy
from z3alpha.utils import mean_par_n, solved_num

logger = logging.getLogger(__name__)


class LinearStrategySearchRun(BaseMCTSRun):
    TRACE_LOG_FILENAME = "logs/stage1.log"

    def __init__(
        self,
        config: MctsConfig,
        bench_lst,
        logic,
        z3path,
        value_type,
        log_folder,
        batch_size: int = 1,
        logic_config=None,
    ) -> None:
        self.config = config
        self.training_list = bench_lst
        self.logic = logic
        self.timeout = config.timeout
        self.logic_config = logic_config
        self.z3path = z3path
        self.batch_size = batch_size
        self.value_type = value_type
        super().__init__(
            simulations=config.sim_num, seed=config.random_seed, c_uct=config.c_uct,
            use_uct=config.search_mode == "layered-uct", is_mean=config.is_mean,
            trace_path=Path(log_folder) / self.TRACE_LOG_FILENAME,
        )
        self.res_database: dict = {}
        self._strat_first_sim: dict[LinearStrategy, int] = {}
        discovery = Path(log_folder) / "discovery"
        discovery.mkdir(parents=True, exist_ok=True)
        self._summary_csv_path = discovery / "strategies.csv"
        self._per_bench_csv_path = discovery / "measurements.csv"
        self._written_strats: set = set()
        with open(self._summary_csv_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["id", "strategy", "n_solved", "par2_avg", "par10_avg"]
            )
        with open(self._per_bench_csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["strat", "benchmark", "status", "time_s", "solved"])
        self._scorer: LLMPriorScorer | None = None
        lp = self.config.llm_prior
        if lp is not None and lp.enabled:
            llm_log_path = str(self.log_folder / "llm_prior_qa.log")
            self._scorer = LLMPriorScorer(replace(lp, qa_log_path=llm_log_path))
        self._param_selector: ParamSelector | None = None
        ps = self.config.param_selector
        if self.use_uct:
            self._param_selector = UctParamSelector((ps or ParamSelectionConfig()).c_ucb, is_mean=False, rng=self.rng)
        elif ps is not None and ps.enabled:
            self._param_selector = MabParamSelector(c_ucb=ps.c_ucb, is_mean=self.is_mean, rng=self.rng)

    def _step_tree(self, action, child):
        if self.use_uct:
            prefix = tuple(child.action_history[:-1])
            self.env.step_with_params(action, self._select_params(action, prefix))
        else:
            super()._step_tree(action, child)

    def params_for(self, action):
        # The UCT tree supplies settings explicitly. Its random suffix uses defaults.
        if self.use_uct:
            return None
        return self._select_params(action, str(self.env))

    def _select_params(self, action, prefix):
        if self._param_selector is None:
            return None
        grid = (self.logic_config or {}).get("params", {}).get(action)
        if not grid:
            return None
        selected = self._param_selector.select(
            self.logic,
            prefix,
            action,
            grid,
            sim_id=self.num_sim,
        )
        return selected

    def _after_backup(self, value: float) -> None:
        if self._param_selector is not None:
            self._param_selector.backup_episode(value)

    def _priors_for(self, actions: list) -> dict[Any, float] | None:
        if self._scorer is None:
            return None
        by_name = self._scorer.score(
            self.logic, str(self.env), actions, sim_id=self.num_sim
        )
        return {a: float(by_name[a]) for a in actions}

    def _candidate_row_bucket(self, action):
        if action in self.logic_config["solver_tactics"]:
            return 0
        if action in self.logic_config["preprocess_tactics"]:
            return 1
        return 2

    def _create_env(self):
        return LinearStrategyGame(
            self.training_list,
            self.logic,
            self.timeout,
            self.batch_size,
            database=self.res_database, reward_type=self.value_type,
            z3path=self.z3path,
            logic_config=self.logic_config,
            params_for=self.params_for,
        )

    def _per_simulation_log(self, sim_index: int) -> None:
        logger.info(f"Simulation {sim_index} starts")

    def _after_simulation(self) -> None:
        for strat in self.res_database:
            if strat not in self._strat_first_sim:
                self._strat_first_sim[strat] = self.num_sim
        self._write_new_results()

    def _write_summary_table(self) -> None:
        with open(self._summary_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["id", "strategy", "n_solved", "par2_avg", "par10_avg"]
            )
            for strat in sorted(self.res_database.keys(), key=lambda s: (self._strat_first_sim[s], str(s))):
                res = self.res_database[strat]
                ns = solved_num(res)
                par2_avg = mean_par_n(res, 2, self.timeout)
                par10_avg = mean_par_n(res, 10, self.timeout)
                writer.writerow(
                    [self._strat_first_sim[strat], strat, ns, par2_avg, par10_avg]
                )

    def _write_new_results(self) -> None:
        """Append per-benchmark rows for new strategies; refresh summary table."""
        new_strats = set(self.res_database.keys()) - self._written_strats
        if not new_strats:
            return
        with open(self._per_bench_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            for strat in sorted(new_strats, key=lambda s: (self._strat_first_sim[s], str(s))):
                row_list = self.res_database[strat]
                for bench, row in zip(self.training_list, row_list):
                    solved_b, time_s, status = row[0], row[1], row[2]
                    writer.writerow([strat, bench, status, time_s, solved_b])
        self._written_strats.update(new_strats)
        self._write_summary_table()
