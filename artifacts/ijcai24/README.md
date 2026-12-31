# Reproducing the IJCAI-24 and Acta Informatica Experiments

Use this guide to rerun experiments from our [IJCAI-24 paper](https://arxiv.org/abs/2401.17159)
and its [Acta Informatica extension](https://doi.org/10.1007/s00236-025-00495-x)
with the current version of Z3-alpha.

**Scope of reproduction.** The current implementation follows the methodology
of the original papers and incorporates architectural improvements. Exact
reproduction of the published results is therefore not guaranteed.

## 1. Running an experiment

Follow the [installation instructions](../../README.md#installation) and run
the following command from the repository root to reproduce the Leipzig experiment.

```bash
python artifacts/ijcai24/reproduce.py leipzig
```

The first run downloads the FastSMT collection (about 1.6 GB compressed).
The script prepares the training and test sets, synthesizes a strategy and
compares it with default Z3 on the test set. It prints the results and the
directory where they were saved.

To list the available experiments and options, run

```bash
python artifacts/ijcai24/reproduce.py --help
```

### Preparing benchmarks or repeating evaluation

To download and check the benchmarks without starting synthesis, run

```bash
python artifacts/ijcai24/reproduce.py leipzig --prepare-only
```

To evaluate the latest completed synthesis for this experiment again, run

```bash
python artifacts/ijcai24/reproduce.py leipzig --evaluate-only
```

The runner saves each evaluation separately under the same synthesis run.
It can reuse cached measurements. To measure runtimes again, run

```bash
Z3ALPHA_RESULT_CACHE=off python artifacts/ijcai24/reproduce.py leipzig --evaluate-only
```

## 2. Available experiments

Replace `leipzig` with an experiment name below. Names are case-sensitive.
Install the `zstd` command for LassoRanker and the SMT-LIB logics.
The runner reuses datasets in `artifacts/ijcai24/benchmarks/`.

### Benchmark families

| Experiment | Logic |
| --- | --- |
| `leipzig` | QF_NIA |
| `AProVE` | QF_NIA |
| `core` | QF_BV |
| `Sage2` | QF_BV |
| `hycomp` | QF_NRA |
| `LassoRanker` | QF_NRA |

For the first five families, the runner combines the FastSMT training and
validation sets and preserves the original test set. For LassoRanker, it
randomly selects 500 training instances and reserves the rest for testing.

### SMT-LIB logics

| Experiment | Logic |
| --- | --- |
| `qfbv` | QF_BV |
| `qflia` | QF_LIA |
| `qflra` | QF_LRA |
| `qfnia` | QF_NIA |
| `qfnra` | QF_NRA |
| `qfs` | QF_S |

Each logic uses 750 randomly selected training instances and the remainder
for testing. All random splits use seed 42.

**QF_S requires the study’s custom Z3str4 build.** Set `z3_path` and
`z3_version` in [env_config.json](../../env_config.json) to match that build.
The runner selects the [string tactics](configs/z3str4/QF_S.json) automatically.

## 3. Settings and results

The [shared synthesis settings](configs/synthesis.json) apply to all
[experiments](configs/experiments.json).

| Setting | Value |
| --- | ---: |
| Stage 1 simulations | 800 |
| Stage 2 simulations | 300,000 |
| Maximum portfolio size | 20 |
| Training timeout | 10 seconds |
| Evaluation timeout | 10 seconds |

For Sage2, the runner evaluates the same synthesized strategy at 10, 60 and
300 seconds. Run all three comparisons with one command.

```bash
python artifacts/ijcai24/reproduce.py Sage2
```

The results are grouped by timeout under `evaluation/10s/`, `evaluation/60s/`
and `evaluation/300s/`.

A Leipzig run produces the following files.

```text
experiments/ijcai24/leipzig/<timestamp>/
├── synthesis/
│   ├── strategy.txt
│   ├── summary.json
│   └── ...
└── evaluation/
    └── <timestamp>/
        ├── summary.csv
        ├── measurements.csv
        └── config.json
```

Find the synthesized strategy in **`synthesis/strategy.txt`**.
Open **`evaluation/<timestamp>/summary.csv`** to compare solved counts and
runtime scores. See the [evaluation guide](../../docs/evaluation.md) for the
metrics and the [synthesis guide](../../docs/synthesis.md) for search settings
and [strategy library reuse](../../docs/synthesis.md#reusing-a-strategy-library).

## 4. Additional baselines

The runner compares the synthesized strategy with default Z3. To include
other baselines, copy the `config` object from the evaluation’s `config.json`
into a new file named `evaluation.json`. Add the desired entries to `solvers`.

| Baseline | Configuration entry | Requirement |
| --- | --- | --- |
| FastSMT | `"fastsmt": {"strategy_file": "fastsmt.txt"}` | Supply a compatible strategy trained on the same split. |
| cvc5 | `"cvc5": {"solver": "cvc5"}` | Install cvc5 on `PATH`. |
| Z3str4 | `"z3str4": {"args": ["smt.string_solver=z3str3", "smt.str.tactic=3probe"]}` | Use the custom build for QF_S. |

Run the modified comparison from the repository root.

```bash
python scripts/eval_solvers.py evaluation.json
```
