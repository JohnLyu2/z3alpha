from dataclasses import dataclass, field
from typing import Any

from z3alpha.config import Stage2Config
from z3alpha.strategy.ast import ASTNode, StrategyTree, TacticNode
from z3alpha.strategy import LinearStrategy, Tactic

# try-for in SMT-LIB2 uses milliseconds; internal timeouts are in seconds
TRY_FOR_MS_PER_SEC = 1000


@dataclass
class Prefix:
    children: dict[Tactic, "Prefix"] = field(default_factory=dict)
    strategy: LinearStrategy | None = None

    @classmethod
    def build(cls, strategies):
        root = cls()
        for strategy in strategies:
            node = root
            for tactic in strategy.tactics:
                if node.strategy is not None:
                    raise ValueError("A terminal strategy cannot be a prefix")
                node = node.children.setdefault(tactic, cls())
            if node.children:
                raise ValueError("A terminal strategy cannot be a prefix")
            node.strategy = strategy
        return root


@dataclass(frozen=True)
class Stage2Context:
    root: Prefix
    config: Stage2Config
    probe_stats: dict[str, dict[int, int]]


@dataclass(frozen=True)
class Stage2Action:
    kind: str
    value: Tactic | int | None = None

    def __str__(self) -> str:
        if self.kind == "if_rule":
            return "if_rule"
        return f"{self.kind}:{self.value}"


class OrElseNode(ASTNode):
    def __init__(self, timeout):
        super().__init__()
        self.timeout = timeout

    def __str__(self):
        return (
            f"(or-else (try-for {self.children[0]} {self.timeout * TRY_FOR_MS_PER_SEC}) "
            f"{self.children[1]})"
        )

    def is_terminal(self):
        return True


class PredicateNode(ASTNode):
    def __init__(self, name, prob_stats):
        super().__init__()
        self.name = name
        self.prob_stats = prob_stats
        self.is_selected = False

    def __str__(self):
        value_str = "<Value>"
        if self.is_selected:
            value_str = str(self.value)
        return f"(if (> {self.name} {value_str}) {self.children[0]} {self.children[1]})"

    def is_terminal(self):
        return self.is_selected

    def legal_actions(self, rollout: bool = False) -> list[int]:
        return list(self.prob_stats[self.name])

    def apply_rule(self, action: int, params: Any) -> None:
        assert not self.is_terminal()
        assert action in self.legal_actions()
        self.value = int(self.prob_stats[self.name][action])
        self.is_selected = True


class ProbeNode(ASTNode):
    def __init__(self, depth, timeout, stage2_context: Stage2Context):
        super().__init__()
        self.if_depth = depth
        self.timeout = timeout
        self.stage2_context = stage2_context
        self.probe_stats = stage2_context.probe_stats

    def __str__(self):
        return "<ProbeNode>"

    def is_terminal(self):
        return False

    def legal_actions(self, rollout: bool = False) -> list[str]:
        return list(self.probe_stats)

    def apply_rule(self, action: str, params: Any) -> None:
        assert action in self.legal_actions()
        pred_node = PredicateNode(action, self.probe_stats)
        self.parent.replace_child(pred_node, self.pos)
        left_strat = Stage2StrategyNode(self.timeout, self.stage2_context, self.if_depth)
        right_strat = Stage2StrategyNode(self.timeout, self.stage2_context, self.if_depth)
        pred_node.add_children([left_strat, right_strat])


class Stage2StrategyNode(ASTNode):
    def __init__(self, timeout, stage2_context: Stage2Context, if_depth, prefix=None):
        super().__init__()
        self.timeout = timeout
        self.stage2_context = stage2_context
        self.prefix = prefix if prefix is not None else stage2_context.root
        self.if_depth = if_depth

    def __str__(self):
        return "<Stage2StrategyNode>"

    def is_terminal(self):
        return False

    def legal_timeout_actions(self) -> list[int]:
        return [t for t in self.stage2_context.config.timeouts if t <= self.timeout]

    def legal_actions(self, rollout: bool = False) -> list[Stage2Action]:
        tac_actions = self.prefix.children
        legal_actions: list[Stage2Action] = [
            Stage2Action("tactic", tac_action) for tac_action in tac_actions
        ]
        if (not rollout) and (len(tac_actions) > 1):
            legal_actions += [
                Stage2Action("timeout", timeout_value)
                for timeout_value in self.legal_timeout_actions()
            ]
        if (not rollout) and (self.if_depth < self.stage2_context.config.max_if_depth):
            legal_actions.append(Stage2Action("if_rule"))
        return legal_actions

    def apply_tactic(self, tactic: Tactic) -> None:
        prefix = self.prefix.children[tactic]
        node = TacticNode(tactic)
        self.parent.replace_child(node, self.pos)
        if prefix.children:
            node.add_children([Stage2StrategyNode(
                self.timeout, self.stage2_context, self.stage2_context.config.max_if_depth, prefix
            )])

    def apply_timeout_rule(self, timeout_value: int) -> None:
        branching_node = OrElseNode(timeout_value)
        depth = self.stage2_context.config.max_if_depth
        tryout_strat = Stage2StrategyNode(timeout_value, self.stage2_context, depth, self.prefix)
        default_strat = Stage2StrategyNode(
            self.timeout - timeout_value, self.stage2_context, depth, self.prefix
        )
        self.parent.replace_child(branching_node, self.pos)
        branching_node.add_children([tryout_strat, default_strat])

    def apply_if_rule(self) -> None:
        self.parent.replace_child(
            ProbeNode(self.if_depth + 1, self.timeout, self.stage2_context), self.pos
        )

    def apply_rule(self, action: Stage2Action, params: Any) -> None:
        assert self.is_leaf()
        assert action in self.legal_actions()
        if action.kind == "if_rule":
            self.apply_if_rule()
        elif action.kind == "timeout":
            self.apply_timeout_rule(action.value)
        elif action.kind == "tactic":
            self.apply_tactic(action.value)
        else:
            raise Exception("unexpected action")


class BranchedStrategyTree(StrategyTree):
    """MCTS search tree for conditional (if / probe) strategies."""

    def __init__(self, logic, timeout, *, context: Stage2Context):
        super().__init__(logic, timeout, Stage2StrategyNode(timeout, context, if_depth=0))
