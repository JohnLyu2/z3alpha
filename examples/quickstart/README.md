# Quick start

After [installation](../../README.md#installation), run these commands from
the repository root.

```bash
z3alpha-synthesize examples/quickstart/synthesis.json --output strategy.txt
z3 "tactic.default_tactic=$(cat strategy.txt)" examples/quickstart/problem.smt2
python scripts/eval_solvers.py examples/quickstart/evaluation.json
```

The [synthesis configuration](synthesis.json) runs 10 linear and 50 branched
search simulations on 10 QF_NIA instances from Leipzig and AProVE, with a
two-second timeout per instance. The first command writes `strategy.txt` and keeps
the full run in the printed output directory. The second command uses the
strategy on a separate [problem](problem.smt2). Z3 should print `sat`.

The [evaluation example](evaluation.json) runs default Z3 on the same inputs.
See the [evaluation guide](../../docs/evaluation.md) to add the synthesized
strategy or use a separate test set.
