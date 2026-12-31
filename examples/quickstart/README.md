# Quick start

After [installation](../../README.md#installation), run these commands from
the repository root.

```bash
python -m z3alpha.synthesize examples/quickstart/synthesis.json
python scripts/eval_solvers.py examples/quickstart/evaluation.json
```

The [synthesis configuration](synthesis.json) runs 10 linear and 50 branched
search simulations on 10 QF_NIA instances from Leipzig and AProVE, with a
two-second timeout per instance. The final strategy is in
`synthesized_strategy.txt` in the printed output directory.

The [evaluation example](evaluation.json) runs default Z3 on the same inputs.
See the [evaluation guide](../../docs/evaluation.md) to add the synthesized
strategy or use a separate test set.
