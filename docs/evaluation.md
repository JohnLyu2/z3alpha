# Evaluating solvers and strategies

After [installation](../README.md#installation), run the following command
from the repository root to evaluate default Z3 on the bundled benchmarks.

```bash
python scripts/eval_solvers.py examples/quickstart/evaluation.json
```

To evaluate a synthesized strategy, copy the [example recipe](../examples/quickstart/evaluation.json)
and replace its `solvers` object with the following, using the output path
from [synthesis](synthesis.md).

```json
{
  "z3": {},
  "z3alpha": {"strategy_file": "<output-directory>/synthesized_strategy.txt"}
}
```

The bundled instances are for checking the workflow. For a held-out comparison,
point `eval_dir` to a separate test set.

## Recipe fields

Each key in `solvers` names a result row. An empty object runs the Z3 binary
from `env_config.json`. Set `strategy_file` or inline `strategy` for a Z3
tactic, `solver` for another executable, and `args` for additional argv tokens.
A single entry runs one solver. The machine config supplies the worker count
and expected Z3 version. Override its location with `--env-config`.

Set `timeout` in seconds, `res_dir`, and either `eval_dir` (recursive SMT2
discovery) or `eval_list_file` (one benchmark per line). Relative list entries
use `benchmark_root` or the working directory. For SMT-COMP lists, set
`benchmark_root` to the dataset's `non-incremental` directory.

Each execution creates a fresh directory with `run.json` (resolved settings),
`instances.csv` (one row per solver and benchmark), and `summary.csv`
(solved count and mean PAR-2 and PAR-10 in seconds per instance).

See [measurement caching](synthesis.md#measurement-cache) to control timing reuse
and the [IJCAI-24 guide](../artifacts/ijcai24/README.md#evaluation) for the paper recipes.
