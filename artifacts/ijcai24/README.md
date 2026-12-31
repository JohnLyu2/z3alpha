# Reproducing the IJCAI-24 experiments

Follow the [installation instructions](../../README.md#installation) and run the commands
below from the repository root. This example uses the Leipzig benchmarks
from Section 5.3 of the [IJCAI-24 paper](https://arxiv.org/abs/2401.17159).

## Benchmarks

Choose a [download script](benchmarks/download_scripts/) for your dataset.
For Leipzig and the other FastSMT benchmarks, run

```bash
./artifacts/ijcai24/benchmarks/download_scripts/download_fastsmt_benchmarks.sh
```

The script uses `wget` and `tar`. It merges the validation instances into
`train/` and keeps `test/` separate under each benchmark family.

## Synthesis

Copy the [Leipzig synthesis configuration](configs/synthesis/leipzig.json)
and set `train_dir` to the `train/` subdirectory. Z3-alpha searches
recursively, so pointing it at the family directory would include test instances.

```bash
cp artifacts/ijcai24/configs/synthesis/leipzig.json leipzig-train.json
```

In `leipzig-train.json`, replace the `train_dir` field with

```json
"train_dir": "artifacts/ijcai24/benchmarks/fastsmt_benchmarks/qf_nia/leipzig/train"
```

Then run

```bash
python -m z3alpha.synthesize leipzig-train.json
```

The output directory printed by the command contains `synthesized_strategy.txt`.
For [other synthesis configurations](configs/synthesis/), check that
`train_dir` contains only training instances before running the same command.

## Evaluation

Copy the [Leipzig evaluation recipe](configs/evaluation/leipzig.json) to
`leipzig-eval.json`. The recipe references sample strategies that are
absent from this checkout. To compare your strategy with default Z3, replace
the `solvers` field with the following entries, substituting your output path.

```json
{
  "z3alpha": {"strategy_file": "<output-directory>/synthesized_strategy.txt"},
  "z3": {}
}
```

Keep the recipe's `eval_dir`, `timeout`, and `res_dir` unchanged. To include
FastSMT or cvc5, supply the FastSMT strategy file or install the cvc5 executable
and retain the corresponding [solver entries](../../docs/evaluation.md).

```bash
python scripts/eval_solvers.py leipzig-eval.json
```

Each run creates a directory under `res_dir` with resolved settings in
`run.json`, per-instance results in `instances.csv`, and solved counts and
mean PAR-2 and PAR-10 scores in `summary.csv`.

Synthesis and evaluation share a [measurement cache](../../docs/synthesis.md#measurement-cache).
For fresh timings, run `export Z3ALPHA_RESULT_CACHE=off` before synthesis and evaluation.
