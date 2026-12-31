"""Branched (conditional) MCTS: context from benchmarks + shortlist, game env, and high-level run."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from z3alpha.config import Stage2Config
from z3alpha.mcts import BaseMCTSRun
from z3alpha.stage2.evaluator import CachedEvaluator
from z3alpha.stage2.probes import extract_probes
from z3alpha.stage2.strategy_tree import BranchedStrategyTree, Prefix, Stage2Action, Stage2Context
from z3alpha.strategy_portfolio import Portfolio
from z3alpha.utils import reward_dispatcher

log = logging.getLogger(__name__)


class Stage2StrategyGame(BranchedStrategyTree):
    def __init__(self, logic, timeout, context, evaluator, reward):
        super().__init__(logic, timeout, context=context)
        self.evaluator = evaluator
        self.reward = reward

    def step(self, action):
        self.apply_rule(action, None)

    def evaluate(self) -> float:
        return self.reward(self.evaluator.evaluate(self))


class Stage2MCTSRun(BaseMCTSRun):
    def __init__(self, config: Stage2Config, portfolio: Portfolio, value_type: str, log_folder: Path):
        self.config = config
        probes, thresholds = extract_probes(portfolio.matrix.benchmarks, config)
        self.context = Stage2Context(Prefix.build(portfolio.strategies), config, thresholds)
        self.evaluator = CachedEvaluator(portfolio.matrix, probes)
        # Seeded ties historically visit solver tactics first, then preprocessors,
        # in order of first appearance within each group.
        solvers = [s.tactics[-1] for s in portfolio.strategies]
        preprocessors = [t for s in portfolio.strategies for t in s.tactics[:-1]]
        self.tactic_order = {t: i for i, t in enumerate(dict.fromkeys(solvers + preprocessors))}
        self.logic = portfolio.logic
        self.timeout = portfolio.matrix.timeout
        self.reward = reward_dispatcher(self.timeout)[value_type]
        super().__init__(
            simulations=config.simulations, seed=config.random_seed, c_uct=config.c_uct,
            use_uct=False, is_mean=False, trace_path=log_folder / "stage2_mcts_trace.log",
        )

    def _action_key(self, action):
        if isinstance(action, Stage2Action) and action.kind == "tactic":
            return (action.kind, self.tactic_order[action.value])
        return (str(action),)

    def _create_env(self):
        return Stage2StrategyGame(self.logic, self.timeout, self.context, self.evaluator, self.reward)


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
