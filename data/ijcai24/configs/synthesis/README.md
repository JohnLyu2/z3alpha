# Z3-alpha synthesis configuration

Run a configuration from the repository root after downloading the corresponding
[benchmarks](../../../../README.md#benchmarks).

```bash
python -m z3alpha.synthesize data/ijcai24/configs/synthesis/leipzig.json
```

These files use `mcts_sims` for linear search, `max_ln_strategies` for the
portfolio size limit and `branched_sims` for branched synthesis.
See the [synthesis guide](../../../../docs/synthesis.md) for all settings and
[replay instructions](../../../../docs/synthesis.md#reusing-a-strategy-library).
