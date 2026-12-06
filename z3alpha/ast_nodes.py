class ASTNode:
    def __init__(self):
        self.children = []
        self.parent = None

    def is_leaf(self):
        return len(self.children) == 0

    def is_tactic(self):
        return False

    # only used for leaf nodes
    def add_children(self, children):
        assert self.is_leaf()
        assert len(children) > 0
        self.children = children
        for i in range(len(children)):
            children[i].parent = self
            children[i].pos = i

    # replace the pos'th child with the new children
    def replace_child(self, child, pos):
        assert not self.is_leaf()
        assert pos < len(self.children)
        self.children[pos] = child
        child.parent = self
        child.pos = pos



class Root(ASTNode):
    def __init__(self):
        super().__init__()

    def __str__(self):
        assert len(self.children) == 1
        return str(self.children[0])

    def is_terminal(self):
        return True

    def get_ln_strats(self, timeout, probe_record):
        return self.children[0].get_ln_strats([([], timeout)], probe_record)



class TacticNode(ASTNode):
    def __init__(
        self, name, params, action_id=None
    ):  # tactic terminals do not have children
        super().__init__()
        self.name = name
        self.params = params
        self.action_id = action_id

    def _tactic_str(self):
        if not self.params:
            return f"{self.name}"
        tactic_str = f"(using-params {self.name}"
        for param in self.params:
            paramStr = " :" + param + " " + str(self.params[param])
            tactic_str += paramStr
        tactic_str += ")"
        return tactic_str

    def __str__(self):
        tactic_str = self._tactic_str()
        if self.is_leaf():
            return tactic_str
        elif self._is_first_then():
            return f"(then {tactic_str} {self.children[0]})"
        else:
            return f"{tactic_str} {self.children[0]}"

    def is_tactic(self):
        return True

    def _is_first_then(self):
        if self.is_leaf():
            return False
        if self.parent.is_tactic():
            return False
        return True

    def is_terminal(self):
        return True

    def get_ln_strats(self, precede_strats, probe_record):
        for strat_tup in precede_strats:
            strat_tup[0].append(self.action_id)
        if self.is_leaf():
            return precede_strats
        return self.children[0].get_ln_strats(precede_strats, probe_record)


class StrategyTree:
    """Traverse a strategy in execution order to find its next grammar decision."""

    def __init__(self, logic, timeout, first_node):
        self.logic = logic
        self.timeout = timeout
        self.root = Root()
        self.root.add_children([first_node])

    def __str__(self):
        return str(self.root)

    def find_first_nonterminal(self):
        nonterm_stack = [self.root]
        while nonterm_stack:
            node_to_search = nonterm_stack.pop()
            if not node_to_search.is_terminal():
                return node_to_search
            for child_node in reversed(node_to_search.children):
                nonterm_stack.append(child_node)
        return None

    def current_decision_node(self):
        return self.find_first_nonterminal()

    def is_terminal(self):
        return not bool(self.current_decision_node())

    def legal_actions(self, rollout: bool = False) -> list:
        node = self.current_decision_node()
        if node is None:
            return []
        return node.legal_actions(rollout)

    def apply_rule(self, action, params) -> None:
        node = self.current_decision_node()
        assert node is not None
        node.apply_rule(action, params)
