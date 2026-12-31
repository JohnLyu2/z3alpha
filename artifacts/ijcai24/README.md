# Reproducing the IJCAI-24 experiments

Follow the [installation instructions](../../README.md#installation) and run
the commands from the repository root. The example below uses Leipzig from
Section 5.3 of the [IJCAI-24 paper](https://arxiv.org/abs/2401.17159).
The supplied recipes compare a newly synthesized strategy with default Z3.
The paper's additional baselines require [separate setup](#additional-baselines).

## Benchmarks

For Leipzig, download the FastSMT benchmarks once with `wget` and `tar` installed.

```bash
./artifacts/ijcai24/benchmarks/download_scripts/download_fastsmt_benchmarks.sh
```

Choose the matching [download script](benchmarks/download_scripts/) for other
experiments. Run the scripts one at a time because they share extraction paths.

| Configuration name | Download script |
| --- | --- |
| `leipzig`, `AProVE`, `core`, `hycomp`, `Sage2`, `Sage2_1min`, `Sage2_5min` | `download_fastsmt_benchmarks.sh` |
| `LassoRanker` | `download_lassoranker.sh` |
| `qfbv`, `qflia`, `qflra`, `qfnia`, `qfnra`, `qfs` | `download_<name>.sh`, for example `download_qflia.sh` |

The FastSMT script merges validation instances into `train/`. The other
scripts also require `zstd` and create separate `train/` and `test/` directories.
All recipes train only on `train/` and evaluate only on `test/`.

For `qfs`, the [string tactics](configs/z3str4/QF_S.json) require the
study's custom Z3str4 build. Set `z3_path` and `z3_version` in
[env_config.json](../../env_config.json) to match that build before running.

## Synthesis

Set `name` to the configuration name from the table, preserving capitalization.
For fresh timings, run `export Z3ALPHA_RESULT_CACHE=off` before both steps.
See [measurement caching](../../docs/synthesis.md#measurement-cache) for details.

```bash
name=leipzig
z3alpha-synthesize "artifacts/ijcai24/configs/synthesis/$name.json" \
  --output "experiments/ijcai24/$name/strategy.txt"
```

Each [synthesis recipe](configs/synthesis/) has a matching
[evaluation recipe](configs/evaluation/) that reads the file written by
`--output`. Repeating a run replaces that copy. The timestamped synthesis
directory retains the original strategy and training measurements.

## Evaluation

After synthesis succeeds, run the following command in the same shell.

```bash
python scripts/eval_solvers.py "artifacts/ijcai24/configs/evaluation/$name.json"
```

The printed directory contains `summary.csv` with solved counts and mean
PAR-2 and PAR-10, `instances.csv` with individual outcomes, and `run.json`
with the resolved settings. The three Sage2 recipes use a 10-second training
timeout and evaluation timeouts of 10, 60, and 300 seconds respectively.

## Additional baselines

To include other solvers, copy the evaluation recipe and add the relevant
entries to its `solvers` object. Run the evaluator with the copied recipe.
See the [evaluation guide](../../docs/evaluation.md) for the full format.

| Baseline | Entry | Requirement |
| --- | --- | --- |
| FastSMT | `"fastsmt": {"strategy_file": "fastsmt.txt"}` | Supply a compatible strategy for the same benchmark split. |
| cvc5 | `"cvc5": {"solver": "cvc5"}` | Install cvc5 on `PATH`. |
| Z3str4 (QF_S) | `"z3str4": {"args": ["smt.string_solver=z3str3", "smt.str.tactic=3probe"]}` | Use the custom build described above. |
