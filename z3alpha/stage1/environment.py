from typing import Any, Callable
from z3alpha.stage1.grammar import LinearStrategyTree
from z3alpha.evaluation.solver import SolverEvaluator
from z3alpha.utils import reward_dispatcher


def _no_params(action: Any) -> dict | None:
    return None


class LinearStrategyGame:
    def __init__(
        self,
        training_lst,
        logic,
        timeout,
        batch_size,
        z3path,
        database,
        reward_type,
        logic_config=None,
        params_for: Callable[[Any], dict | None] = _no_params,
    ):
        self.database = database
        self.reward = reward_dispatcher(timeout)[reward_type]
        self.strat_ast = LinearStrategyTree(
            logic,
            timeout,
            logic_config=logic_config,
        )
        self.simulator = SolverEvaluator(
            z3path,
            training_lst,
            timeout,
            batch_size,
        )
        self.timeout = timeout
        self._params_for = params_for

    def __str__(self) -> str:
        return str(self.strat_ast)

    def is_terminal(self):
        return self.strat_ast.is_terminal()

    def legal_actions(self, rollout=False):
        return self.strat_ast.legal_actions(rollout)

    def step(self, action):
        self.step_with_params(action, self._params_for(action))

    def step_with_params(self, action, params):
        self.strat_ast.apply_rule(action, params)

    def evaluate(self) -> float:
        strategy = self.strat_ast.strategy()
        if strategy not in self.database:
            self.database[strategy] = self.simulator.evaluate(strategy)
        return self.reward(self.database[strategy])
