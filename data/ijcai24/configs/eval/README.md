# Evaluation recipes

Run from the repository root with the package installed.

```sh
python scripts/eval_solvers.py data/ijcai24/configs/eval/leipzig.json
```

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
