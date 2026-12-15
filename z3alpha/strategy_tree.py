from __future__ import annotations

from z3alpha.ast_nodes import ASTNode, StrategyTree, TacticNode


class LinearStrategy(ASTNode):
    def __init__(self, logic, logic_config):
        super().__init__()
        self.logic = logic
        self.logic_config = logic_config

    def __str__(self):
        return f"<LinearStrategy>({self.logic})"

    def is_terminal(self):
        return False

    def legal_actions(self, rollout=False):
        return self.logic_config["solver_tactics"] + self.logic_config["preprocess_tactics"]

    def apply_rule(self, action, params):
        assert self.is_leaf()
        assert action in self.legal_actions()
        selected = TacticNode(action, params, action)
        self.parent.replace_child(selected, self.pos)
        if action in self.logic_config["preprocess_tactics"]:
            selected.add_children([LinearStrategy(self.logic, self.logic_config)])


class LinearStrategyTree(StrategyTree):
    """MCTS search tree for linear (non-conditional) strategies only."""

    def __init__(self, logic, timeout, *, logic_config=None):
        super().__init__(logic, timeout, LinearStrategy(logic, logic_config))
